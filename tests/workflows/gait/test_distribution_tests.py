"""The gait distribution-test stage on synthetic per-subject profiles."""

import csv
from dataclasses import replace

import numpy as np

from mm_evalkit.workflows.gait import distribution_tests

from .conftest import empty_profiles, make_analysis, make_channels, make_cohort, make_config, make_run

JOINTS = ["hip", "knee"]
MUSCLES = ["m1", "m2"]
SUBJECTS = list(range(51, 63))
PHASE = np.linspace(0.0, 1.0, 100)


def _analysis(tmp_path, *, spread=1.0, shift=0.0, subjects=SUBJECTS, subject_based=True):
    """Policy profiles keep the human mean and scale each subject's deviation by ``spread``."""
    rng = np.random.default_rng(0)
    n = len(subjects)
    cohort = make_cohort(subjects, joints=JOINTS, muscles=MUSCLES)
    base = np.stack([20 * np.sin(2 * np.pi * PHASE), 30 * np.cos(2 * np.pi * PHASE)])
    cohort.joint_data = base + rng.normal(scale=5.0, size=(n, 2, 100))
    burst = np.stack([np.exp(-(((PHASE - c) / 0.1) ** 2)) for c in (0.3, 0.7)])
    cohort.muscle_data = burst + rng.normal(scale=0.1, size=(n, 2, 100))

    def policy(data):
        center = data.mean(axis=0)
        return center + spread * (data - center) + shift

    joint = policy(cohort.joint_data)
    muscle = 4.0 * policy(cohort.muscle_data).clip(min=0)
    run = make_run("policy")
    run.profiles = replace(
        empty_profiles(joints=JOINTS, muscles=MUSCLES),
        per_subject_joint={s: joint[i] for i, s in enumerate(subjects)},
        per_subject_muscle={s: muscle[i] for i, s in enumerate(subjects)},
    )
    return make_analysis(
        policies=[run],
        cohort=cohort,
        config=make_config(subject_based=subject_based),
        plots_dir=tmp_path,
        channels=make_channels(JOINTS, MUSCLES),
    )


def _all(rows):
    return {r["signal"]: r for r in rows if r["channel"] == "all"}


def _rows(analysis):
    return distribution_tests.compute_distribution_rows(analysis, reps=199, resamples=200)


def test_matching_spread_is_not_flagged(tmp_path):
    rows = _all(_rows(_analysis(tmp_path)))
    assert abs(rows["joint"]["dispersion_ratio"] - 1.0) < 1e-9
    assert rows["joint"]["p"] > 0.05
    assert rows["joint"]["n_subjects"] == len(SUBJECTS)


def test_compressed_spread_is_reported_by_the_ratio_with_an_interval(tmp_path):
    rows = _rows(_analysis(tmp_path, spread=0.3))
    joint = _all(rows)["joint"]
    assert joint["dispersion_ratio"] < 0.35
    assert joint["ratio_ci_low"] <= joint["dispersion_ratio"] <= joint["ratio_ci_high"]
    assert joint["p"] <= 0.01
    channels = {r["channel"]: r for r in rows if r["signal"] == "joint"}
    assert set(channels) == {"all", *JOINTS}
    assert all(channels[j]["dispersion_ratio"] < 0.35 for j in JOINTS)
    assert all(np.isnan(channels[j]["p"]) for j in JOINTS)


def test_interval_is_empty_below_ten_subjects(tmp_path):
    rows = _rows(_analysis(tmp_path, spread=0.3, subjects=SUBJECTS[:8]))
    assert rows
    assert all(np.isnan(r["ratio_ci_low"]) and np.isnan(r["ratio_ci_high"]) for r in rows)
    assert all(np.isfinite(r["dispersion_ratio"]) for r in rows)


def test_location_shift_is_detected_in_joints_and_amplitude_is_normalized_in_muscles(tmp_path):
    rows = _all(_rows(_analysis(tmp_path, shift=0.0)))
    # Muscle curves are 4x the human scale and still match after peak normalization.
    assert rows["muscle"]["p"] > 0.05
    assert _all(_rows(_analysis(tmp_path, shift=8.0)))["joint"]["p"] <= 0.01


def test_holm_is_over_the_all_rows_of_a_policy(tmp_path):
    rows = _rows(_analysis(tmp_path, spread=0.3))
    totals = [r for r in rows if r["channel"] == "all"]
    assert len(totals) == 2
    ordered = sorted(r["p"] for r in totals)
    assert min(r["p_holm"] for r in totals) == min(1.0, 2 * ordered[0])
    assert max(r["p_holm"] for r in totals) >= max(r["p"] for r in totals)
    assert all(np.isnan(r["p_holm"]) for r in rows if r["channel"] != "all")


def test_silent_muscle_subject_is_dropped_for_the_muscle_signal_only(tmp_path):
    analysis = _analysis(tmp_path)
    analysis.human.muscle_data[0, 0, :] = 0.0
    rows = _all(_rows(analysis))
    assert rows["muscle"]["n_subjects"] == len(SUBJECTS) - 1
    assert rows["joint"]["n_subjects"] == len(SUBJECTS)


def test_population_mode_and_small_cohorts_are_skipped(tmp_path):
    assert distribution_tests.write_distribution_tests(_analysis(tmp_path, subject_based=False)) is None
    assert distribution_tests.write_distribution_tests(_analysis(tmp_path, subjects=SUBJECTS[:6])) is None
    assert not list(tmp_path.iterdir())


def test_csv_has_the_documented_columns(tmp_path):
    path = distribution_tests.write_distribution_tests(_analysis(tmp_path, spread=0.3))
    assert path == tmp_path / distribution_tests.FILE
    with path.open(encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
        assert tuple(reader.fieldnames) == distribution_tests.FIELDS
    assert distribution_tests.FIELDS[:4] == ("policy_id", "label", "signal", "channel")
    assert len(rows) == 2 + len(JOINTS) + len(MUSCLES)
    totals = [r for r in rows if r["channel"] == "all"]
    assert {r["signal"] for r in totals} == {"joint", "muscle"}
    assert all(float(r["p_holm"]) >= float(r["p"]) for r in totals)
