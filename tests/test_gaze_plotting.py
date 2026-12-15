"""Synthetic checks for gaze figures and balanced time bins."""

import numpy as np
import pandas as pd
import pytest
from matplotlib.image import imread
from matplotlib.text import Text

from mm_evalkit.stats.gaze import summarize_gaze
from mm_evalkit.workflows.gaze.plotting import _first_trial, _time_bins, plot_gaze


@pytest.fixture
def samples():
    observed = pd.DataFrame(
        [
            ("synthetic_B", 1, 0.00, 10.0),
            ("synthetic_A", 2, 0.00, 6.0),
            ("synthetic_A", 1, 0.15, 4.0),
            ("synthetic_A", 1, 0.02, 3.0),
            ("synthetic_A", 1, 0.01, 1.0),
        ],
        columns=["participant", "trial", "elapsed_s", "error_deg"],
    ).assign(session="example_session", episode=1, task="step", condition="example", event="onset")
    observed["measured_yaw_deg"] = observed["error_deg"]
    observed["measured_pitch_deg"] = -observed["error_deg"]
    observed["target_yaw_deg"] = 3.0
    observed["target_pitch_deg"] = -1.0
    return pd.concat(
        [
            observed.assign(policy="baseline", predicted_yaw_deg=0.0, predicted_pitch_deg=0.0),
            observed.assign(policy="candidate", predicted_yaw_deg=1.0, predicted_pitch_deg=-2.0, error_deg=2.0),
        ],
        ignore_index=True,
    )


def test_time_bins_balance_trials_and_people_and_retain_empty_intervals(samples):
    bins = _time_bins(samples).set_index(["policy", "bin"])
    # First trial mean 2, second trial mean 6. The two people contribute 4 and 10.
    np.testing.assert_allclose(bins.loc[("baseline", 0)], [7, 2, 3])
    np.testing.assert_allclose(bins.loc[("candidate", 0)], [2, 2, 3])
    np.testing.assert_allclose(bins.loc[("baseline", 3)], [4, 1, 1])
    assert len(bins) == 4


def test_first_trial_uses_sorted_keys_and_omits_recording_identifiers(samples):
    figure = _first_trial(samples.sample(frac=1, random_state=0))
    for axis, sign in zip(figure.axes, [1, -1], strict=True):
        measured = next(line for line in axis.lines if line.get_label() == "Measured")
        np.testing.assert_allclose(measured.get_xdata(), [0.01, 0.02, 0.15])
        np.testing.assert_allclose(measured.get_ydata(), np.array([1, 3, 4]) * sign)
    labels = " ".join(text.get_text() for text in figure.findobj(Text))
    assert "synthetic_" not in labels and "example_session" not in labels


@pytest.mark.parametrize("single", [False, True])
def test_saves_nonempty_offline_figures(samples, tmp_path, single):
    if single:
        samples = samples[(samples["participant"] == "synthetic_A") & (samples["policy"] == "baseline")]
    keys = ["participant", "session", "episode", "trial", "policy"]
    trials = samples.groupby(keys, as_index=False).agg(samples=("error_deg", "size"), mae_deg=("error_deg", "mean"))
    _, cohort = summarize_gaze(trials, reference="baseline")
    plot_gaze(samples, cohort, tmp_path, include_trace=True)
    expected = {"gaze_summary.png", "gaze_timecourse.png", "gaze_first_trial.png"}
    assert {path.name for path in tmp_path.iterdir()} == expected
    for name in expected:
        image = imread(tmp_path / name)
        assert image.shape[0] >= 400
        assert np.ptp(image[..., :3]) > 0.5
