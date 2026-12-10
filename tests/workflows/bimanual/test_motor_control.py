"""Smoothness and co-contraction of synthetic policy and human trials."""

import csv
from types import SimpleNamespace

import numpy as np
import pytest

from mm_evalkit.workflows.bimanual.constants import CONTROL_FREQUENCY_HZ as FS
from mm_evalkit.workflows.bimanual.models import TrialData
from mm_evalkit.workflows.bimanual.motor_control import (
    METRICS_FILE,
    TESTS_FILE,
    compute_motor_control,
    write_motor_control_metrics,
)
from mm_evalkit.workflows.bimanual.muscles import build_muscle_groups

from .conftest import Policy

MUSCLES = ["BIClong", "BICshort", "TRIlong", "DELT2"]
GROUPS, MUSCLE_COLUMNS = build_muscle_groups(MUSCLES, "")
N_JOINTS = 7
N_CYCLES = 4
CYCLE = 200
SUBJECTS = [f"P{i}" for i in range(11, 19)]
JOINTS = list(range(N_JOINTS))


def _bump(center, width=0.15, n=100):
    phase = np.linspace(0.0, 1.0, n)
    return np.exp(-0.5 * ((phase - center) / width) ** 2)


def _trial(subject, rng, tremor_hz=None, triceps_center=0.7):
    """One trial: smooth human reference, policy with optional tremor."""
    n = N_CYCLES * CYCLE
    t = np.arange(n) / FS
    base = 20.0 * np.sin(2 * np.pi * t / (CYCLE / FS))[:, None] * np.linspace(0.5, 1.5, N_JOINTS)
    reference = base + 1e-3 * rng.normal(size=base.shape)
    policy = base + 1e-3 * rng.normal(size=base.shape)
    if tremor_hz is not None:
        policy += 1.0 * np.sin(2 * np.pi * tremor_hz * t)[:, None]
    boundaries = tuple((i * CYCLE, (i + 1) * CYCLE) for i in range(N_CYCLES))

    def cycles(triceps):
        out = np.empty((N_CYCLES, 4, 100))
        for c in range(N_CYCLES):
            jitter = rng.uniform(0.02, 0.08)
            out[c, 0] = _bump(0.3) + jitter
            out[c, 1] = _bump(0.3) + jitter
            out[c, 2] = _bump(triceps) + jitter
            out[c, 3] = _bump(0.5) + jitter
        return out

    activation = cycles(triceps_center)
    emg = cycles(0.7)[:, [0, 2, 3], :] * 50.0
    return TrialData(
        episode=0,
        stem=f"{subject}_ArmSwing_Slow",
        subject=subject,
        movement="ArmSwing",
        condition="Slow",
        rollout_frames=n,
        reference_frames=n,
        early_stop_label="",
        policy_qpos=policy,
        reference_qpos=reference,
        policy_activation=np.zeros((n, 4)),
        emg=None,
        exclusion_reason=None,
        cycle_boundaries=boundaries,
        muscle_cycle_boundaries=boundaries,
        activation_cycles=activation,
        emg_cycles=emg,
    )


def _results(tremor_hz=None, triceps_center=0.7, seed=0):
    rng = np.random.default_rng(seed)
    trials = {}
    for subject in SUBJECTS:
        trial = _trial(subject, rng, tremor_hz, triceps_center)
        trials[trial.key] = trial
    return SimpleNamespace(trials=trials)


def _test(tests, metric, policy_id):
    return next(t for t in tests if t["metric"] == metric and t["policy_id"] == policy_id)


def test_tremor_lowers_smoothness():
    policies = [Policy("smooth"), Policy("tremor")]
    results = {"smooth": _results(None), "tremor": _results(8.0)}
    _, tests = compute_motor_control(results, policies, GROUPS, JOINTS)
    for metric in ("smoothness_sparc", "smoothness_ldlj"):
        tremor = _test(tests, metric, "tremor")
        assert tremor["median_diff"] < 0
        assert tremor["p"] < 0.05
        assert tremor["n"] == len(SUBJECTS)
    smooth = _test(tests, "smoothness_sparc", "smooth")
    assert abs(smooth["median_diff"]) < 0.5


def test_cocontracting_policy_raises_cci():
    policies = [Policy("reciprocal"), Policy("cocontract")]
    results = {"reciprocal": _results(), "cocontract": _results(triceps_center=0.3)}
    rows, tests = compute_motor_control(results, policies, GROUPS, JOINTS)
    cocontract = _test(tests, "cocontraction_index", "cocontract")
    assert cocontract["median_diff"] > 30
    assert cocontract["p"] < 0.05
    assert cocontract["p_holm"] >= cocontract["p"]
    assert abs(_test(tests, "cocontraction_index", "reciprocal")["median_diff"]) < 10
    cci = [r for r in rows if r["metric"] == "cocontraction_index" and r["unit"] == "trial"]
    assert all(0.0 <= r["value"] <= 100.0 for r in cci)


def test_null_case_has_no_difference():
    # Policy equals human in kinematics and EMG pattern, so smoothness differences stay tiny.
    policies = [Policy("same")]
    results = {"same": _results()}
    _, tests = compute_motor_control(results, policies, GROUPS, JOINTS)
    assert _test(tests, "smoothness_sparc", "same")["p"] > 0.05
    assert _test(tests, "smoothness_ldlj", "same")["p"] > 0.05
    assert abs(_test(tests, "cocontraction_index", "same")["median_diff"]) < 10


def test_csv_contents(tmp_path):
    policies = [Policy("tremor")]
    results = {"tremor": _results(8.0)}
    paths = write_motor_control_metrics(results, policies, GROUPS, JOINTS, tmp_path)
    assert [p.name for p in paths] == [METRICS_FILE, TESTS_FILE]
    with paths[0].open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert {r["metric"] for r in rows} == {"smoothness_sparc", "smoothness_ldlj", "cocontraction_index"}
    assert {r["source"] for r in rows} == {"policy", "human"}
    assert {r["unit"] for r in rows} == {"trial", "subject"}
    trial_rows = [r for r in rows if r["unit"] == "trial" and r["source"] == "policy"]
    assert len(trial_rows) == 3 * len(SUBJECTS)
    assert {r["n_cycles"] for r in trial_rows} == {str(N_CYCLES)}
    with paths[1].open(encoding="utf-8") as stream:
        tests = list(csv.DictReader(stream))
    assert [t["metric"] for t in tests] == ["smoothness_sparc", "smoothness_ldlj", "cocontraction_index"]
    assert all(t["comparison"] == "policy vs human" for t in tests)


def test_skips_cleanly_without_inputs(tmp_path):
    results = {"p": SimpleNamespace(trials={})}
    assert write_motor_control_metrics(results, [Policy("p")], GROUPS, JOINTS, tmp_path) is None
    assert not list(tmp_path.iterdir())

    # Missing EMG cycles and no joint selection leave nothing to score.
    trial = _trial("P11", np.random.default_rng(0))
    trial = TrialData(**{**trial.__dict__, "activation_cycles": None, "emg_cycles": None})
    results = {"p": SimpleNamespace(trials={trial.key: trial})}
    assert write_motor_control_metrics(results, [Policy("p")], GROUPS, [], tmp_path) is None


def test_missing_emg_keeps_smoothness():
    trial = _trial("P11", np.random.default_rng(0), tremor_hz=8.0)
    trial = TrialData(**{**trial.__dict__, "activation_cycles": None, "emg_cycles": None})
    results = {"p": SimpleNamespace(trials={trial.key: trial})}
    rows, _ = compute_motor_control(results, [Policy("p")], GROUPS, JOINTS)
    assert {r["metric"] for r in rows} == {"smoothness_sparc", "smoothness_ldlj"}
    assert pytest.approx(len(rows)) == 2 * 2 * 2


def test_an_emg_noise_floor_does_not_count_as_cocontraction():
    # The human envelopes get a constant floor of 10 % of their peak.
    results = _results()
    for trial in results.trials.values():
        trial.emg_cycles[:] += 5.0
    _, tests = compute_motor_control({"same": results}, [Policy("same")], GROUPS, JOINTS)
    assert abs(_test(tests, "cocontraction_index", "same")["median_diff"]) < 10


def test_fewer_than_six_subjects_give_descriptive_rows():
    results = _results()
    results.trials = {key: trial for key, trial in results.trials.items() if trial.subject in SUBJECTS[:5]}
    _, tests = compute_motor_control({"tremor": results}, [Policy("tremor")], GROUPS, JOINTS)
    assert all(t["n"] == 5 and np.isnan(t["p"]) and np.isnan(t["p_holm"]) for t in tests)
    assert all(t["note"].startswith("underpowered") for t in tests)
