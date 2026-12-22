"""Synthetic checks for paired gaze policy comparisons."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import ttest_1samp

from mm_evalkit.stats.gaze import summarize_gaze


@pytest.fixture
def trials():
    return pd.DataFrame(
        [
            ("A", 1, 1, 1, "ref", 1, 2.0),
            ("A", 1, 1, 1, "model", 1, 6.0),
            ("A", 1, 2, 1, "model", 9, 0.0),
            ("A", 1, 2, 1, "ref", 9, 2.0),
            ("B", 1, 1, 1, "ref", 100, 10.0),
            ("B", 1, 1, 1, "model", 100, 10.0),
        ],
        columns=["participant", "session", "episode", "trial", "policy", "samples", "mae_deg"],
    )


def test_weighting_reverses_ranking_with_equal_participant_contributions(trials):
    people, cohort = summarize_gaze(trials, reference="ref")
    model = people.set_index(["participant", "policy", "weighting"]).sort_index().loc[("A", "model")]
    assert (model["trials"] == 2).all()
    assert (model["samples"] == 10).all()
    assert model.loc["trial", "mae_deg"] == 3.0
    assert model.loc["sample", "mae_deg"] == pytest.approx(0.6)

    assert (cohort["participants"] == 2).all()
    summary = cohort.set_index(["policy", "weighting"])
    columns = ["mae_deg", "delta_deg", "lower_deg", "upper_deg"]
    np.testing.assert_allclose(summary.loc[("model", "trial"), columns], [6.5, 0.5, -5.853102, 6.853102])
    np.testing.assert_allclose(summary.loc[("model", "sample"), columns], [5.3, -0.7, -9.594343, 8.194343])
    np.testing.assert_allclose(summary.loc["ref", columns[1:]], 0)


def test_single_participant_has_no_interval(trials):
    _, cohort = summarize_gaze(trials[trials["participant"] == "A"], reference="ref")
    assert (cohort["participants"] == 1).all()
    assert cohort[["lower_deg", "upper_deg"]].isna().all().all()
    assert cohort["delta_deg"].notna().all()


def test_intervals_match_the_paired_t_test_in_any_row_order(trials):
    person = trials[trials["participant"] == "A"]
    data = pd.concat([person.assign(participant=i, mae_deg=person["mae_deg"] * i) for i in range(12)])
    expected = summarize_gaze(data, reference="ref")
    actual = summarize_gaze(data.sample(frac=1, random_state=42), reference="ref")
    for left, right in zip(expected, actual, strict=True):
        pd.testing.assert_frame_equal(left, right)
    people, cohort = expected
    deltas = people.query("policy == 'model' and weighting == 'trial'")["delta_deg"]
    interval = ttest_1samp(deltas, 0).confidence_interval(0.95)
    row = cohort.set_index(["policy", "weighting"]).loc[("model", "trial")]
    np.testing.assert_allclose(row[["lower_deg", "upper_deg"]].astype(float), [interval.low, interval.high])


@pytest.mark.parametrize("column", ["participant", "session", "episode", "trial", "samples"])
def test_rejects_misaligned_trials_even_with_same_row_counts(trials, column):
    trials.loc[0, column] = "C" if column == "participant" else 3
    with pytest.raises(ValueError, match="identical trials"):
        summarize_gaze(trials, reference="ref")


def test_rejects_missing_or_duplicate_observations(trials):
    with pytest.raises(ValueError, match="identical trials"):
        summarize_gaze(trials.iloc[1:], reference="ref")
    with pytest.raises(ValueError, match="Duplicate"):
        summarize_gaze(pd.concat([trials, trials.iloc[:1]]), reference="ref")
    with pytest.raises(ValueError, match="reference"):
        summarize_gaze(trials, reference="absent")
    with pytest.raises(ValueError, match="columns"):
        summarize_gaze(trials.drop(columns="episode"), reference="ref")
    with pytest.raises(ValueError, match="complete"):
        summarize_gaze(trials.iloc[:0], reference="ref")


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("samples", 0),
        ("samples", -2),
        ("samples", 1.5),
        ("samples", True),
        ("samples", np.inf),
        ("samples", np.nan),
        ("mae_deg", -0.1),
        ("mae_deg", np.inf),
        ("mae_deg", np.nan),
        ("participant", None),
        ("session", ""),
        ("trial", np.nan),
    ],
)
def test_rejects_invalid_inputs(trials, column, value):
    trials[column] = value
    with pytest.raises(ValueError):
        summarize_gaze(trials, reference="ref")
