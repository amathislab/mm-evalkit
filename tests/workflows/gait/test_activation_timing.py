"""The activation-timing stage on synthetic profiles."""

import csv
from dataclasses import replace

import numpy as np

from mm_evalkit.workflows.gait import activation_timing

from .conftest import empty_profiles, make_analysis, make_channels, make_cohort, make_config, make_run

MUSCLES = ["tibant_r", "soleus_r"]
SUBJECTS = [51, 52, 53, 54, 55, 56]
PHASE = np.linspace(0.0, 1.0, 100)


def _human(shift):
    """Tibialis anterior at heel strike, soleus in mid stance; shift in samples."""
    tibant = np.exp(-(((PHASE - 0.05) / 0.06) ** 2)) + np.exp(-(((PHASE - 0.95) / 0.06) ** 2))
    soleus = np.exp(-(((PHASE - 0.35) / 0.08) ** 2))
    return np.roll(np.stack([tibant, soleus]), shift, axis=1)


def _analysis(tmp_path, *, subject_based=True):
    cohort = make_cohort(SUBJECTS, joints=["hip"], muscles=MUSCLES)
    cohort.muscle_data = np.stack([_human(i % 3) for i in range(len(SUBJECTS))])
    # The policy matches the human soleus and fires tibialis anterior in swing.
    per_subject = {
        s: np.stack([np.roll(cohort.muscle_data[i][0], 50), cohort.muscle_data[i][1]]) for i, s in enumerate(SUBJECTS)
    }
    run = make_run("policy")
    run.profiles = replace(
        empty_profiles(joints=["hip"], muscles=MUSCLES),
        subject_ids=np.array(SUBJECTS),
        per_subject_muscle=per_subject,
        avg_muscle_gaits=np.mean(list(per_subject.values()), axis=0),
    )
    config = make_config(subject_based=subject_based)
    return make_analysis(
        policies=[run], cohort=cohort, config=config, plots_dir=tmp_path, channels=make_channels(["hip"], MUSCLES)
    )


def _values(rows, scope, metric, channel, threshold=activation_timing.ACTIVATION_THRESHOLD):
    return {
        r["unit_id"]: r["value"]
        for r in rows
        if r["scope"] == scope and r["metric"] == metric and r["channel"] == channel and r["threshold"] == threshold
    }


def test_shifted_muscle_has_equal_duty_cycle_and_low_overlap(tmp_path):
    rows = activation_timing.compute_activation_timing_rows(_analysis(tmp_path))
    duty_p = _values(rows, "subject_matched", "duty_cycle_policy", "tibant_r")
    duty_h = _values(rows, "human", "duty_cycle_human", "tibant_r")
    assert duty_p == duty_h
    assert all(v < 0.2 for v in _values(rows, "subject_matched", "jaccard", "tibant_r").values())
    assert all(v == 1.0 for v in _values(rows, "subject_matched", "jaccard", "soleus_r").values())
    # Human-human overlap exists only for the three disjoint pairs.
    reference = _values(rows, "human_human", "jaccard_human_human", "soleus_r")
    pairs = [key.split("-") for key in reference]
    assert len(pairs) == 3 and sorted(u for pair in pairs for u in pair) == sorted(str(s) for s in SUBJECTS)
    assert all(0.5 < v <= 1.0 for v in reference.values())


def test_every_value_is_reported_at_three_thresholds(tmp_path):
    rows = activation_timing.compute_activation_timing_rows(_analysis(tmp_path))
    assert {r["threshold"] for r in rows if r["metric"] != "peak_activation"} == set(activation_timing.THRESHOLDS)
    low, mid, high = (
        _values(rows, "human", "duty_cycle_human", "soleus_r", threshold)["51"]
        for threshold in activation_timing.THRESHOLDS
    )
    assert low > mid > high > 0


def test_near_silent_policy_muscles_count_as_silent(tmp_path):
    analysis = _analysis(tmp_path)
    run = analysis.policies[0]
    quiet = {s: np.stack([0.005 * p[0] / p[0].max(), p[1]]) for s, p in run.profiles.per_subject_muscle.items()}
    run.profiles = replace(run.profiles, per_subject_muscle=quiet)
    rows = activation_timing.compute_activation_timing_rows(analysis)
    assert set(_values(rows, "subject_matched", "duty_cycle_policy", "tibant_r").values()) == {0.0}
    peaks = {r["unit_id"]: r["value"] for r in rows if r["metric"] == "peak_activation" and r["channel"] == "tibant_r"}
    assert set(peaks) == {str(s) for s in SUBJECTS} and all(v == 0.0 for v in peaks.values())


def test_metrics_and_tests_are_written(tmp_path):
    metrics_path, tests_path = activation_timing.write_activation_timing(_analysis(tmp_path))
    with metrics_path.open(encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        assert tuple(reader.fieldnames) == activation_timing.METRIC_FIELDS
        assert {r["metric"] for r in reader} == {
            "peak_activation",
            "duty_cycle_human",
            "duty_cycle_policy",
            "jaccard",
            "jaccard_human_human",
        }
    with tests_path.open(encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        assert tuple(reader.fieldnames) == activation_timing.TEST_FIELDS
        tests = list(reader)
    assert len(tests) == 4
    assert {float(t["threshold"]) for t in tests} == {activation_timing.ACTIVATION_THRESHOLD}
    duty = next(t for t in tests if t["metric"] == "duty_cycle" and t["channel"] == "tibant_r")
    assert int(duty["n"]) == len(SUBJECTS)
    overlap = next(t for t in tests if t["metric"] == "jaccard" and t["channel"] == "tibant_r")
    assert int(overlap["n"]) == len(SUBJECTS) // 2
    assert float(overlap["median_diff"]) < 0
    # Three pairs cannot reach p < 0.05, so the test is descriptive and stays out of Holm.
    assert np.isnan(float(overlap["p"])) and np.isnan(float(overlap["p_holm"]))
    assert overlap["note"].startswith("underpowered")
    # The shifted burst keeps its duration, so every duty-cycle difference is zero.
    assert int(duty["n_nonzero"]) == 0
    assert overlap["comparison"] == "policy-human vs human-human, disjoint subject pairs"


def test_population_runs_compare_against_the_human_mean(tmp_path):
    analysis = _analysis(tmp_path, subject_based=False)
    rows = activation_timing.compute_activation_timing_rows(analysis)
    assert set(_values(rows, "population", "duty_cycle_policy", "soleus_r")) == {"population"}
    assert set(_values(rows, "population", "jaccard", "soleus_r")) == {"population"}
    assert set(_values(rows, "human_population", "duty_cycle_human", "soleus_r")) == {"population"}
    assert activation_timing.compute_activation_timing_tests(analysis, rows) == []
    _, tests_path = activation_timing.write_activation_timing(analysis)
    assert tests_path is None


def test_population_only_cohorts_are_scored_by_position(tmp_path):
    analysis = _analysis(tmp_path, subject_based=False)
    analysis.human.subjects = []
    rows = activation_timing.compute_activation_timing_rows(analysis)
    assert set(_values(rows, "human", "duty_cycle_human", "soleus_r")) == {str(i) for i in range(len(SUBJECTS))}
    assert activation_timing.write_activation_timing(analysis) is not None


def test_nothing_is_written_without_policies(tmp_path):
    analysis = _analysis(tmp_path)
    analysis.policies = []
    assert activation_timing.write_activation_timing(analysis) is None
    assert not list(tmp_path.glob("*.csv"))
