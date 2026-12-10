"""The gait motor-control stage on synthetic profiles and a synthetic rollout archive."""

import csv
from dataclasses import replace
from pathlib import Path

import numpy as np

from mm_evalkit.policies import PolicySpec
from mm_evalkit.workflows.gait import motor_control

from .conftest import empty_profiles, make_analysis, make_channels, make_cohort, make_run

JOINTS = ["hip", "knee", "ankle"]
MUSCLES = ["tibant_r", "soleus_r", "vaslat_r", "bflh_r"]
SUBJECTS = [51, 52, 53, 54, 55, 56]
PHASE = np.linspace(0.0, 1.0, 100)


def _burst(center, width=0.07):
    return np.exp(-(((PHASE - center) / width) ** 2))


def _human_profile(shift):
    """Alternating antagonists: little overlap within each pair."""
    return np.stack(
        [
            _burst(0.05 + shift) + _burst(0.65 + shift),
            _burst(0.40 + shift),
            _burst(0.10 + shift),
            _burst(0.85 + shift),
        ]
    )


def _co_contracting(profile):
    """The policy adds the antagonist's burst to each agonist."""
    return np.stack([profile[0] + profile[1], profile[1] + profile[0], profile[2] + profile[3], profile[3]])


def _write_rollout(path: Path, n_subjects: int) -> Path:
    """One episode per subject with two 100-frame cycles; the policy trembles at 8 Hz."""
    t = np.arange(200) * 0.01
    reference = np.column_stack([np.zeros((200, 6)), *(np.sin(2 * np.pi * t + k) for k in range(len(JOINTS)))])
    tremor = 0.02 * np.sin(2 * np.pi * 8.0 * t)[:, None]
    arrays = {"dt": np.array(0.01)}
    for episode in range(n_subjects):
        arrays[f"episode_{episode}_traj_qpos"] = reference
        arrays[f"episode_{episode}_joint_positions"] = reference + np.pad(tremor, ((0, 0), (6, len(JOINTS) - 1)))
    np.savez(path, **arrays)
    return path


def _analysis(tmp_path):
    rng = np.random.default_rng(0)
    cohort = make_cohort(SUBJECTS, joints=JOINTS, muscles=MUSCLES)
    shifts = rng.uniform(-0.02, 0.02, len(SUBJECTS))
    cohort.muscle_data = np.stack([_human_profile(shift) for shift in shifts])

    run = make_run("policy")
    run.policy = PolicySpec(
        id="policy",
        label="policy",
        trajectory_path=_write_rollout(tmp_path / "rollout.npz", len(SUBJECTS)),
        color="#2a78d6",
    )
    per_subject = {subject: _co_contracting(cohort.muscle_data[i]) for i, subject in enumerate(SUBJECTS)}
    run.profiles = replace(
        empty_profiles(joints=JOINTS, muscles=MUSCLES),
        subject_ids=np.array(SUBJECTS),
        per_subject_muscle=per_subject,
        avg_muscle_gaits=np.mean(list(per_subject.values()), axis=0),
    )
    run.episode_gait_records = [
        {"episode": episode, "subject_id": subject, "reason": "ok", "gait_indexes": [(0, 100), (100, 200)]}
        for episode, subject in enumerate(SUBJECTS)
    ]
    analysis = make_analysis(policies=[run], cohort=cohort, plots_dir=tmp_path, channels=make_channels(JOINTS, MUSCLES))
    analysis.gait_position = None
    return analysis


def _by_unit(rows, scope, metric, channel, policy_id=""):
    return {
        row["unit_id"]: row["value"]
        for row in rows
        if row["scope"] == scope
        and row["metric"] == metric
        and row["channel"] == channel
        and row["policy_id"] == policy_id
    }


def test_only_pairs_with_both_muscles_are_scored():
    assert motor_control.available_pairs(["tibant_r", "soleus_r", "vasmed_r"]) == (("tibant_r", "soleus_r"),)


def test_co_contraction_synergies_and_smoothness_are_scored_per_subject(tmp_path):
    analysis = _analysis(tmp_path)
    rows = motor_control.compute_motor_control_rows(analysis)

    for pair in ("tibant_r-soleus_r", "vaslat_r-bflh_r"):
        human = _by_unit(rows, "human", "cocontraction_index", pair)
        policy = _by_unit(rows, "subject_matched", "cocontraction_index", pair, "policy")
        assert set(human) == set(policy) == {str(s) for s in SUBJECTS}
        assert all(policy[s] > human[s] + 20 for s in human)

    assert set(_by_unit(rows, "human", "synergy_vaf", "k=1")) == {str(s) for s in SUBJECTS}
    similarity = [row for row in rows if row["metric"] == "synergy_similarity"]
    assert {row["scope"] for row in similarity} == {"human_human", "subject_matched"}
    assert all(0.0 <= row["value"] <= 1.0 + 1e-9 for row in similarity)

    policy = _by_unit(rows, "subject_matched", "smoothness_sparc", "joint_space", "policy")
    reference = _by_unit(rows, "reference", "smoothness_sparc", "joint_space", "policy")
    assert set(policy) == set(reference) == {str(s) for s in SUBJECTS}
    assert all(policy[s] < reference[s] for s in policy)


def test_the_gait_selection_limits_smoothness_to_its_cycles(tmp_path):
    analysis = _analysis(tmp_path)
    analysis.gait_position = 0
    scores = motor_control._cycle_smoothness(analysis, analysis.policies[0])
    assert all(len(cycles) == 1 for cycles in scores.values())


def test_reference_synergy_count_is_the_rounded_up_median():
    class Fit:
        def __init__(self, vaf):
            self.vaf = vaf

    human = {
        1: [Fit(0.5), Fit(0.95)],
        2: [Fit(0.95), Fit(0.99)],
        3: [Fit(0.5), Fit(0.6)],  # never reaches 0.90: censored at one above the largest count, 3
        4: None,
    }
    assert motor_control.reference_synergy_count(human) == 2


def test_metrics_and_paired_tests_are_written(tmp_path):
    analysis = _analysis(tmp_path)
    metrics_path, tests_path = motor_control.write_motor_control_metrics(analysis)

    with metrics_path.open(encoding="utf-8") as stream:
        assert set(next(csv.reader(stream))) == set(motor_control.METRIC_FIELDS)
    with tests_path.open(encoding="utf-8") as stream:
        tests = list(csv.DictReader(stream))
    cci = next(t for t in tests if t["metric"] == "cocontraction_index" and t["channel"] == "tibant_r-soleus_r")
    assert int(cci["n"]) == len(SUBJECTS)
    assert float(cci["median_diff"]) > 0
    assert all(float(t["p_holm"]) >= float(t["p"]) for t in tests if t["p"] != "nan")


def test_population_datasets_get_no_paired_tests(tmp_path):
    from .conftest import make_config

    analysis = _analysis(tmp_path)
    analysis.config = make_config(dataset_name="Wang", subject_based=False)
    for record in analysis.policies[0].episode_gait_records:
        record["subject_id"] = None
    rows = motor_control.compute_motor_control_rows(analysis)
    assert {
        row["unit_id"] for row in rows if row["scope"] == "population" and row["metric"] != "synergy_similarity"
    } == {"population"}
    assert motor_control.compute_motor_control_tests(analysis, rows) == []


def test_equivalence_columns_are_written_and_holm_corrected(tmp_path):
    analysis = _analysis(tmp_path)
    _, tests_path = motor_control.write_motor_control_metrics(analysis)
    with tests_path.open(encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        tests = list(reader)
    assert {"equivalence_bound", "p_tost", "p_tost_holm", "equivalent"} <= set(reader.fieldnames)
    assert tuple(reader.fieldnames) == motor_control.TEST_FIELDS
    finite = [t for t in tests if t["p_tost"] != "nan"]
    assert finite
    for test in finite:
        assert float(test["p_tost_holm"]) >= float(test["p_tost"])
        assert float(test["equivalence_bound"]) > 0
        assert (test["equivalent"] == "True") == (float(test["p_tost_holm"]) < motor_control.TOST_ALPHA)


def test_equivalence_bound_is_half_a_lower_confidence_limit_of_the_reference_sd():
    values = np.random.default_rng(0).normal(size=40)
    bound = motor_control.equivalence_bound([*values, np.nan])
    assert 0 < bound < 0.5 * np.std(values, ddof=1)
    # More tests per policy push the limit further down.
    assert motor_control.equivalence_bound(values, n_tests=10) < bound
    assert np.isnan(motor_control.equivalence_bound([1.0, 2.0, np.nan]))
    assert np.isnan(motor_control.equivalence_bound([1.0, 1.0, 1.0, 1.0]))


def test_an_unreached_vaf_threshold_gives_a_censored_count():
    class Fit:
        def __init__(self, vaf):
            self.vaf = vaf

    assert motor_control._synergy_count([Fit(0.5), Fit(0.6)]) == 3
    assert motor_control._synergy_count([Fit(0.5), Fit(0.95)]) == 2
    assert motor_control._synergy_count(None) is None


def test_population_only_cohorts_get_human_rows_by_position(tmp_path):
    from .conftest import make_config

    analysis = _analysis(tmp_path)
    analysis.config = make_config(dataset_name="Wang", subject_based=False)
    analysis.human.subjects = []
    rows = motor_control.compute_motor_control_rows(analysis)
    positions = {str(i) for i in range(len(SUBJECTS))}
    human = [row for row in rows if row["scope"] == "human"]
    assert {row["unit_id"] for row in human} == positions
    assert {row["unit"] for row in human} == {"profile"}
    # Wang EMG has no MVC scale, so only the policy gets coactivation rows.
    assert not [row for row in human if row["metric"] == "coactivation"]
    assert _by_unit(rows, "population", "coactivation", "tibant_r-soleus_r", "policy")
    similarity = {
        row["unit_id"] for row in rows if row["scope"] == "population" and row["metric"] == "synergy_similarity"
    }
    assert similarity == positions


def test_near_silent_policy_muscles_count_as_silent(tmp_path):
    analysis = _analysis(tmp_path)
    run = analysis.policies[0]
    quiet = {}
    for subject, profile in run.profiles.per_subject_muscle.items():
        profile = profile.copy()
        profile[1] *= 0.005 / profile[1].max()  # soleus peaks at 0.5 % activation
        quiet[subject] = profile
    run.profiles = replace(run.profiles, per_subject_muscle=quiet)
    rows = motor_control.compute_motor_control_rows(analysis)
    cci = _by_unit(rows, "subject_matched", "cocontraction_index", "tibant_r-soleus_r", "policy")
    assert set(cci.values()) == {0.0}
    # The silent muscle is a zero row of the factorization, so every subject keeps its synergies.
    vaf = _by_unit(rows, "subject_matched", "synergy_vaf", "k=1", "policy")
    assert set(vaf) == {str(s) for s in SUBJECTS}


def test_human_coactivation_is_reported_for_mvc_normalized_emg(tmp_path):
    rows = motor_control.compute_motor_control_rows(_analysis(tmp_path))
    human = _by_unit(rows, "human", "coactivation", "vaslat_r-bflh_r")
    policy = _by_unit(rows, "subject_matched", "coactivation", "vaslat_r-bflh_r", "policy")
    assert set(human) == set(policy) == {str(s) for s in SUBJECTS}
    assert all(policy[s] > human[s] for s in human)


def test_disjoint_pairs_use_every_unit_once():
    units = [str(u) for u in range(7)]
    pairs = motor_control.disjoint_pairs(units)
    flat = [u for pair in pairs for u in pair]
    assert len(pairs) == 3 and len(set(flat)) == 6 and set(flat) <= set(units)
    assert motor_control.disjoint_pairs(units) == pairs


def test_similarity_uses_disjoint_pairs_and_tost_a_lower_sd_limit(tmp_path):
    analysis = _analysis(tmp_path)
    rows = motor_control.compute_motor_control_rows(analysis)
    tests = motor_control.compute_motor_control_tests(analysis, rows)
    similarity = next(t for t in tests if t["metric"] == "synergy_similarity")
    assert similarity["n"] == len(SUBJECTS) // 2
    cci = next(t for t in tests if t["channel"] == "tibant_r-soleus_r")
    human = _by_unit(rows, "human", "cocontraction_index", "tibant_r-soleus_r")
    assert cci["n_tost"] == len(SUBJECTS)
    expected = motor_control.equivalence_bound(list(human.values()), n_tests=len(tests))
    assert cci["equivalence_bound"] == expected
    assert np.isfinite(cci["hl_diff"]) and cci["hl_diff"] > 0
