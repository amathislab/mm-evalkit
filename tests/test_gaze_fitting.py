"""Synthetic trial errors for participant calibration with separate test data."""

import numpy as np
import pandas as pd
import pytest

from mm_evalkit.workflows.gaze.fitting import fit_gaze_parameters


@pytest.fixture
def parameters():
    return pd.DataFrame({"policy": ["slow", "fast"], "rate_hz": [2, 5], "gain": [0.8, 0.9]})


@pytest.fixture
def trials():
    rows = []
    for person, visit, part, trial, count, slow, fast in [
        ("A", 1, "practice", 1, 1, 0, 6),
        ("A", 1, "practice", 2, 50, 4, 0),
        ("A", 1, "test", 3, 7, 9, 0),
        ("A", 1, "test", 4, 1, 1, 2),
        ("B", 1, "practice", 1, 1, 7, 1),
        ("B", 1, "test", 2, 3, 0, 4),
    ]:
        for policy, error in [("slow", slow), ("fast", fast)]:
            rows.append((person, visit, 1, trial, part, policy, count, float(error)))
    return pd.DataFrame(
        rows, columns=["participant", "session", "episode", "trial", "split", "policy", "samples", "mae_deg"]
    )


def test_uses_practice_trial_means_and_scores_selected_parameters_on_test_only(trials, parameters):
    result = fit_gaze_parameters(trials, parameters).set_index(["participant", "session", "method"])
    assert len(result) == 4
    a = result.loc[("A", 1, "personalized")]
    assert (a.policy, a.rate_hz, a.gain) == ("slow", 2, 0.8)
    assert (a.fit_mae_deg, a.test_mae_deg, a.fit_trials, a.test_trials, a.test_samples) == (2, 5, 2, 2, 8)
    held = result.loc[("A", 1, "held_out")]
    assert (held.policy, held.rate_hz, held.gain) == ("fast", 5, 0.9)
    assert (held.fit_mae_deg, held.test_mae_deg, held.fit_trials) == (1, 1, 1)
    assert result.loc[("B", 1, "personalized"), "test_mae_deg"] == 4
    assert result.loc[("B", 1, "held_out"), "test_mae_deg"] == 0


def test_rejects_an_observation_reused_on_both_sides(trials, parameters):
    overlap = trials.loc[trials.trial.eq(3)].assign(split="practice")
    with pytest.raises(ValueError, match="disjoint"):
        fit_gaze_parameters(pd.concat([trials, overlap]), parameters)


@pytest.mark.parametrize("label", [None, "unassigned", ""])
def test_requires_two_explicit_partitions(trials, parameters, label):
    trials.loc[trials.trial.eq(3), "split"] = label
    with pytest.raises(ValueError, match="split"):
        fit_gaze_parameters(trials, parameters)


def test_cannot_reuse_practice_as_test(trials, parameters):
    with pytest.raises(ValueError, match="distinct"):
        fit_gaze_parameters(trials, parameters, test="practice")


@pytest.mark.parametrize("missing", ["practice", "test"])
def test_each_session_needs_both_partitions(trials, parameters, missing):
    trials = trials[~(trials.participant.eq("B") & trials.split.eq(missing))]
    with pytest.raises(ValueError, match="session"):
        fit_gaze_parameters(trials, parameters)


def test_shared_estimate_requires_another_person(trials, parameters):
    single = trials[trials.participant == "A"]
    with pytest.raises(ValueError, match="participants"):
        fit_gaze_parameters(pd.concat([single, single.assign(session=2)]), parameters)


def test_shared_fit_excludes_all_sessions_of_test_participant(trials, parameters):
    repeat = trials[trials.participant == "A"].assign(session=2)
    repeat.loc[repeat.policy.eq("fast"), "mae_deg"] = 20
    data = pd.concat([trials, repeat]).rename(columns={"split": "role"})
    result = fit_gaze_parameters(data, parameters, split="role")
    held = result[result.participant.eq("A") & result.method.eq("held_out")]
    assert held.session.tolist() == [1, 2]
    assert held.policy.tolist() == ["fast", "fast"]
    assert held.fit_trials.tolist() == [1, 1]
    assert held.test_mae_deg.tolist() == [1, 20]


def test_shared_fit_weights_people_equally_and_breaks_ties_by_policy(trials, parameters):
    # A has twice as many practice trials and favours slow by one degree.
    # B favours fast by one degree. Their equal-weight tie goes to fast.
    trials.loc[trials.participant.eq("B") & trials.policy.eq("slow") & trials.split.eq("practice"), "mae_deg"] = 2
    data = pd.concat([trials, trials.loc[trials.participant.eq("B")].assign(participant="C")])
    result = fit_gaze_parameters(data.sample(frac=1, random_state=3), parameters)
    held = result[result.participant.eq("C") & result.method.eq("held_out")].iloc[0]
    assert (held.policy, held.fit_mae_deg, held.fit_trials) == ("fast", 2, 3)


@pytest.mark.parametrize("invalid", [None, np.nan, np.inf, -np.inf, "text"])
def test_parameter_values_must_be_finite_numbers(trials, parameters, invalid):
    with pytest.raises(ValueError, match="finite"):
        fit_gaze_parameters(trials, parameters.assign(gain=invalid))


@pytest.mark.parametrize(
    "candidates",
    [
        pd.DataFrame({"policy": ["fast", "fast"], "gain": [1, 2]}),
        pd.DataFrame({"policy": ["fast", "slow"], "gain": [1, 1]}),
        pd.DataFrame({"policy": ["fast", "slow"], "test_mae_deg": [1, 2]}),
        pd.DataFrame({"policy": ["fast", "slow"]}),
        pd.DataFrame({"policy": ["fast"], "gain": [1]}),
    ],
)
def test_rejects_invalid_parameter_grids(trials, candidates):
    with pytest.raises(ValueError):
        fit_gaze_parameters(trials, candidates)


def test_requires_all_grid_candidates_and_no_extra_policies(trials, parameters):
    extra = pd.concat([parameters, pd.DataFrame({"policy": ["other"], "rate_hz": [4], "gain": [1]})])
    with pytest.raises(ValueError, match="policies"):
        fit_gaze_parameters(trials, extra)
    with pytest.raises(ValueError, match="policies"):
        fit_gaze_parameters(pd.concat([trials, trials[trials.policy.eq("slow")].assign(policy="extra")]), parameters)
    with pytest.raises(ValueError, match="policies"):
        fit_gaze_parameters(trials[~(trials.split.eq("practice") & trials.policy.eq("fast"))], parameters)


def test_fits_require_matched_trial_counts_and_finite_errors(trials, parameters):
    trials.loc[0, "samples"] += 1
    with pytest.raises(ValueError, match="sample counts"):
        fit_gaze_parameters(trials, parameters)
    trials.loc[0, "samples"] -= 1
    trials.loc[0, "mae_deg"] = np.inf
    with pytest.raises(ValueError, match="finite"):
        fit_gaze_parameters(trials, parameters)


@pytest.mark.parametrize("column", ["participant", "session", "episode", "trial"])
def test_invalid_identifiers_do_not_create_independent_sessions(trials, parameters, column):
    mask = trials.participant.eq("B") & trials.trial.eq(1)
    if column != "trial":
        mask = trials.participant.eq("B")
    trials[column] = trials[column].astype(object)
    trials.loc[mask, column] = np.inf
    with pytest.raises(ValueError, match="finite trial identifiers"):
        fit_gaze_parameters(trials, parameters)


def test_held_out_person_and_test_errors_cannot_change_the_shared_fit(trials, parameters):
    data = trials.rename(columns={"split": "condition"}).replace({"practice": "train", "test": "assessment"})
    original = fit_gaze_parameters(trials, parameters)
    data.loc[data.participant.eq("A") | data.condition.eq("assessment"), "mae_deg"] = 12
    changed = fit_gaze_parameters(data, parameters, split="condition", fit="train", test="assessment")
    a = original.participant.eq("A") & original.method.eq("held_out")
    columns = ["policy", "fit_mae_deg", "fit_trials", "gain", "rate_hz"]
    pd.testing.assert_frame_equal(original.loc[a, columns], changed.loc[a, columns])
    assert changed.test_mae_deg.eq(12).all()
