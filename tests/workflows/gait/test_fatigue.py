"""The 3CC-r fatigue stage on synthetic constant-activation rollouts."""

import builtins
import csv
from pathlib import Path

import numpy as np
import pytest

from mm_evalkit.policies import PolicySpec
from mm_evalkit.workflows.gait import fatigue
from mm_evalkit.workflows.gait.channels import muscle_names_myo
from mm_evalkit.workflows.gait.state import GaitChannels

from .conftest import make_analysis, make_cohort, make_run

GAIT_MUSCLES = ("soleus_r", "tibant_r")
SUBJECTS = [51, 52]
DT = 0.01


def _write_rollout(path: Path, levels: dict, frames: dict[int, int]) -> Path:
    """One episode per level: a constant, a series over frames, or a (frames, muscles) array."""
    arrays = {"dt": np.array(DT)}
    for episode, level in levels.items():
        values = np.asarray(level, dtype=float)
        if values.ndim < 2:
            values = np.broadcast_to(values.reshape(-1, 1), (frames[episode], len(muscle_names_myo)))
        arrays[f"episode_{episode}_muscle_activations"] = values
    np.savez(path, **arrays)
    return path


def _analysis(tmp_path, levels, frames=None):
    frames = frames or dict.fromkeys(levels, 200)
    run = make_run("policy")
    run.policy = PolicySpec(
        id="policy",
        label="policy",
        trajectory_path=_write_rollout(tmp_path / "rollout.npz", levels, frames),
        color="#2a78d6",
    )
    run.episode_gait_records = [
        {"episode": episode, "subject_id": SUBJECTS[episode % len(SUBJECTS)], "reason": "ok", "gait_indexes": []}
        for episode in levels
    ]
    channels = GaitChannels(
        joint_names=(),
        muscle_names=GAIT_MUSCLES,
        joint_indices_myo=(),
        muscle_indices_myo=tuple(muscle_names_myo.index(name) for name in GAIT_MUSCLES),
    )
    cohort = make_cohort(SUBJECTS, muscles=GAIT_MUSCLES)
    return make_analysis(policies=[run], cohort=cohort, plots_dir=tmp_path, channels=channels)


def _value(rows, metric, channel=fatigue.ALL_MUSCLES, unit_id="51"):
    (row,) = [r for r in rows if r["metric"] == metric and r["channel"] == channel and r["unit_id"] == unit_id]
    return row["value"]


def test_missing_myo_sim_prints_the_install_hint_and_returns_none(tmp_path, monkeypatch, capsys):
    real_import = builtins.__import__

    def fail_import(name, *args, **kwargs):
        if name.startswith("myo_sim"):
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fail_import)
    assert fatigue.write_fatigue_metrics(_analysis(tmp_path, {0: 0.5})) is None
    assert "mm-evalkit[fatigue]" in capsys.readouterr().out
    assert not (tmp_path / fatigue.FATIGUE_FILE).exists()


class TestWithMyoSim:
    @pytest.fixture(autouse=True)
    def _require_myo_sim(self):
        pytest.importorskip("myo_sim")

    def test_zero_activation_gives_zero_fatigue(self, tmp_path):
        rows = fatigue.compute_fatigue_rows(_analysis(tmp_path, {0: 0.0}))
        assert _value(rows, "mean_final_mf") == 0.0
        assert _value(rows, "mf_rate") == 0.0
        assert _value(rows, "mean_activation") == 0.0
        assert _value(rows, "final_mf", "soleus_r") == 0.0

    def test_fatigue_grows_with_activation_level(self, tmp_path):
        rows = fatigue.compute_fatigue_rows(_analysis(tmp_path, {0: 0.2, 1: 0.8}))
        low = _value(rows, "mean_final_mf", unit_id="51")
        high = _value(rows, "mean_final_mf", unit_id="52")
        assert 0.0 < low < high < 1.0
        assert _value(rows, "mean_activation", unit_id="52") == pytest.approx(0.8)

    def test_fatigue_grows_with_duration(self, tmp_path):
        analysis = _analysis(tmp_path, {0: 0.5, 1: 0.5}, {0: 100, 1: 1000})
        rows = fatigue.compute_fatigue_rows(analysis)
        short = _value(rows, "final_mf", "tibant_r", "51")
        long = _value(rows, "final_mf", "tibant_r", "52")
        assert 0.0 < short < long

    def test_each_episode_starts_rested(self, tmp_path):
        rows = fatigue.compute_fatigue_rows(_analysis(tmp_path, {0: 0.5, 1: 0.5, 2: 0.5}))
        # Episodes 0 and 2 belong to subject 51 and are identical, so the mean equals one episode.
        single = fatigue.compute_fatigue_rows(_analysis(tmp_path, {0: 0.5}))
        assert _value(rows, "mean_final_mf", unit_id="51") == pytest.approx(_value(single, "mean_final_mf"))

    def test_rate_is_final_fatigue_per_second(self, tmp_path):
        rows = fatigue.compute_fatigue_rows(_analysis(tmp_path, {0: 0.5}, {0: 300}))
        assert _value(rows, "mf_rate") == pytest.approx(_value(rows, "mean_final_mf") / (300 * DT))

    def test_population_analysis_has_one_unit(self, tmp_path):
        from .conftest import make_config

        analysis = _analysis(tmp_path, {0: 0.5, 1: 0.5})
        analysis.config = make_config(dataset_name="Wang", subject_based=False)
        for record in analysis.policies[0].episode_gait_records:
            record["subject_id"] = None
        rows = fatigue.compute_fatigue_rows(analysis)
        assert {r["scope"] for r in rows} == {"population"}
        assert {r["unit_id"] for r in rows} == {"population"}

    def test_the_csv_is_written(self, tmp_path):
        path = fatigue.write_fatigue_metrics(_analysis(tmp_path, {0: 0.5}))
        assert path == tmp_path / fatigue.FATIGUE_FILE
        with path.open(encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            rows = list(reader)
        assert tuple(reader.fieldnames) == fatigue.FIELDS
        assert {r["channel"] for r in rows if r["metric"] == "final_mf"} == set(GAIT_MUSCLES)
        assert {r["channel"] for r in rows if r["metric"] == "mean_final_mf"} == {
            fatigue.LOWER_LIMB,
            fatigue.ALL_MUSCLES,
        }

    def test_the_tracker_follows_the_exported_activation(self, tmp_path):
        from myo_sim.physics.fatigue import MUSCLE_FATIGUE_PARAMS

        # 50 ms on and 50 ms off. The time constants of soleus in the model (10 and 40 ms) gave
        # 37 % more MF than F times the activation integral; recovery during the off
        # phases lowers pass-through MF by about 1 %.
        frames = 300
        square = 0.6 * (np.arange(frames) // 5 % 2 == 0)
        rows = fatigue.compute_fatigue_rows(_analysis(tmp_path, {0: square}, {0: frames}))
        rate = MUSCLE_FATIGUE_PARAMS["Ankle-Plantarflexor"]["F"]
        expected = rate * square.sum() * DT
        assert _value(rows, "final_mf", "soleus_r") == pytest.approx(expected, rel=0.02)
        assert _value(rows, "mf_rate", "soleus_r") == pytest.approx(expected / (frames * DT), rel=0.02)

    def test_lower_limb_means_exclude_trunk_and_arm_muscles(self, tmp_path):
        legs = list(fatigue.lower_limb_indices())
        assert len(legs) == 80
        assert {muscle_names_myo.index(name) for name in GAIT_MUSCLES} <= set(legs)
        activation = np.zeros((200, len(muscle_names_myo)))
        activation[:, legs] = 0.5
        rows = fatigue.compute_fatigue_rows(_analysis(tmp_path, {0: activation}, {0: 200}))
        assert _value(rows, "mean_activation", fatigue.LOWER_LIMB) == pytest.approx(0.5)
        assert _value(rows, "mean_activation") == pytest.approx(0.5 * 80 / len(muscle_names_myo))
        assert _value(rows, "mf_rate", fatigue.LOWER_LIMB) > _value(rows, "mf_rate") > 0
