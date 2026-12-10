"""The gait curve-test stage on synthetic per-subject profiles."""

import csv
from dataclasses import replace

import numpy as np

from mm_evalkit.stats.wilcoxon import holm_correction
from mm_evalkit.workflows.gait import curve_tests

from .conftest import empty_profiles, make_analysis, make_channels, make_cohort, make_config, make_run

JOINTS = ["hip", "knee"]
MUSCLES = ["m1", "m2", "m3"]
SUBJECTS = [51, 52, 53, 54, 55, 56, 57, 58]
PHASE = np.linspace(0.0, 1.0, 100)


def _analysis(tmp_path, *, subject_based=True, subjects=SUBJECTS):
    rng = np.random.default_rng(0)
    n = len(subjects)
    cohort = make_cohort(subjects, joints=JOINTS, muscles=MUSCLES)
    base = np.stack([20 * np.sin(2 * np.pi * PHASE), 30 * np.cos(2 * np.pi * PHASE)])
    cohort.joint_data = base + rng.normal(scale=2.0, size=(n, 2, 100))
    bursts = np.stack([np.exp(-(((PHASE - c) / 0.1) ** 2)) for c in (0.2, 0.5, 0.8)])
    cohort.muscle_data = 3.0 * bursts + rng.normal(scale=0.02, size=(n, 3, 100))

    joint = cohort.joint_data + rng.normal(scale=0.5, size=(n, 2, 100))
    joint[:, 0, 30:50] += 15.0
    # Muscle 1 is the human curve at another amplitude plus its own noise, so its
    # difference has nonzero variance. Muscle 2 is shifted in phase.
    muscle = cohort.muscle_data * 7.0 + rng.normal(scale=0.05, size=(n, 3, 100))
    muscle[:, 2, :] = 3.0 * np.roll(bursts[2], 25) + rng.normal(scale=0.02, size=(n, 100))
    per_joint = {s: joint[i] for i, s in enumerate(subjects)}
    per_muscle = {s: muscle[i] for i, s in enumerate(subjects)}

    run = make_run("policy")
    run.profiles = replace(
        empty_profiles(joints=JOINTS, muscles=MUSCLES),
        subject_ids=np.array(subjects),
        per_subject_joint=per_joint,
        per_subject_muscle=per_muscle,
        avg_joint_gaits=joint.mean(axis=0),
        avg_muscle_gaits=muscle.mean(axis=0),
    )
    config = make_config(subject_based=subject_based)
    return make_analysis(
        policies=[run], cohort=cohort, config=config, plots_dir=tmp_path, channels=make_channels(JOINTS, MUSCLES)
    )


def _rows(rows, **match):
    return [r for r in rows if all(r[k] == v for k, v in match.items())]


def test_planted_joint_deviation_is_located_and_other_channels_are_clean(tmp_path):
    clusters, summary = curve_tests.compute_curve_rows(_analysis(tmp_path))
    hip = _rows(clusters, signal="joint", channel="hip")
    best = min(hip, key=lambda r: r["p"])
    assert best["p"] < 0.05
    assert 25 <= best["cluster_start_pct"] <= 35
    assert 48 <= best["cluster_end_pct"] <= 55
    assert _rows(summary, signal="joint", channel="hip")[0]["significant_fraction"] > 0.15
    assert _rows(summary, signal="joint", channel="knee")[0]["significant_fraction"] == 0.0
    assert {r["scope"] for r in summary} == {"subject_matched"}


def test_muscle_amplitude_is_normalized_away_but_phase_shift_is_found(tmp_path):
    _, summary = curve_tests.compute_curve_rows(_analysis(tmp_path))
    fractions = {r["channel"]: r["significant_fraction"] for r in _rows(summary, signal="muscle")}
    assert set(fractions) == set(MUSCLES)
    assert fractions["m1"] == 0.0
    assert fractions["m3"] > 0.1


def test_silent_channel_removes_only_that_subject_from_that_channel(tmp_path):
    analysis = _analysis(tmp_path)
    analysis.human.muscle_data[0, 1, :] = 0.0
    _, summary = curve_tests.compute_curve_rows(analysis)
    n = {r["channel"]: r["n_subjects"] for r in _rows(summary, signal="muscle")}
    assert n == {"m1": 8, "m2": 7, "m3": 8}


def test_channels_below_the_minimum_subject_count_are_skipped(tmp_path):
    analysis = _analysis(tmp_path)
    analysis.human.muscle_data[: len(SUBJECTS) - curve_tests.MIN_SUBJECTS + 1, 1, :] = 0.0
    _, summary = curve_tests.compute_curve_rows(analysis)
    assert "m2" not in {r["channel"] for r in _rows(summary, signal="muscle")}


def test_population_mode_tests_joints_and_skips_muscles(tmp_path):
    analysis = _analysis(tmp_path, subject_based=False)
    _, summary = curve_tests.compute_curve_rows(analysis)
    assert {r["scope"] for r in summary} == {"population"}
    assert {r["signal"] for r in summary} == {"joint"}
    assert {r["n_subjects"] for r in summary} == {len(SUBJECTS)}


def test_population_only_cohort_without_subject_ids_tests_joints(tmp_path):
    analysis = _analysis(tmp_path, subject_based=False)
    analysis.human.subjects = []
    _, summary = curve_tests.compute_curve_rows(analysis)
    assert {r["n_subjects"] for r in _rows(summary, signal="joint")} == {len(SUBJECTS)}


def test_channel_p_is_the_smallest_cluster_p_and_holm_runs_over_channels(tmp_path):
    clusters, summary = curve_tests.compute_curve_rows(_analysis(tmp_path))
    for row in summary:
        found = _rows(clusters, signal=row["signal"], channel=row["channel"])
        assert row["p_min"] == min((c["p"] for c in found), default=1.0)
    for signal in curve_tests.SIGNALS:
        rows = _rows(summary, signal=signal)
        assert np.allclose([r["p_holm"] for r in rows], holm_correction([r["p_min"] for r in rows]))
    hip = _rows(summary, signal="joint", channel="hip")[0]
    assert hip["significant"]
    assert hip["min_p"] == 2.0 ** -(len(SUBJECTS) - 1)
    for row in summary:
        assert row["significant"] or row["significant_fraction"] == 0.0


def test_files_have_the_documented_columns_and_holm_never_lowers_p(tmp_path):
    paths = curve_tests.write_curve_tests(_analysis(tmp_path))
    assert paths == (tmp_path / curve_tests.CLUSTERS_FILE, tmp_path / curve_tests.SUMMARY_FILE)
    with paths[0].open(encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        clusters = list(reader)
        assert tuple(reader.fieldnames) == curve_tests.CLUSTER_FIELDS
    with paths[1].open(encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        summary = list(reader)
        assert tuple(reader.fieldnames) == curve_tests.SUMMARY_FIELDS
    assert clusters
    assert "p_holm" not in clusters[0]
    assert all(float(r["p_holm"]) >= float(r["p_min"]) for r in summary)
    assert len(summary) == len(JOINTS) + len(MUSCLES)
    assert {r["policy_id"] for r in summary} == {"policy"}


def test_nothing_is_written_when_no_channel_can_be_tested(tmp_path):
    analysis = _analysis(tmp_path, subjects=SUBJECTS[:2])
    assert curve_tests.write_curve_tests(analysis) is None
    assert not list(tmp_path.iterdir())
