"""Local response of a synthetic direction to two independent parameters."""

import numpy as np
import pandas as pd
import pytest


def grid():
    return pd.DataFrame(
        {
            "policy": ["center", "slower", "faster", "lower", "higher"],
            "speed": [10, 9, 11, 10, 10],
            "height": [2, 2, 2, 1.5, 2.5],
        }
    )


def sample():
    return pd.DataFrame(
        {
            "participant": "a",
            "session": "session",
            "episode": 1,
            "trial": 1,
            "frame": 15,
            "policy": grid().policy,
            "predicted_yaw_deg": [179, 177, -179, 179, 179],
            "predicted_pitch_deg": [0, 0, 0, -1, 1],
        }
    )


def test_two_orthogonal_responses_across_yaw_wrap():
    from mm_evalkit.workflows.gaze.sensitivity import gaze_sensitivity

    report = gaze_sensitivity(sample().sample(frac=1, random_state=8), grid(), reference="center")
    table = report["parameters"].set_index("parameter")
    assert table.loc["speed", "rms_deg"] == pytest.approx(2)
    assert table.loc["speed", "sensitivity_deg"] == pytest.approx(20)
    assert table.loc["height", "sensitivity_deg"] == pytest.approx(4)
    assert report["design"].iloc[0]["rank"] == 2
    assert report["design"].iloc[0]["condition_number"] == pytest.approx(5)
    np.testing.assert_allclose(report["spectrum"].singular_value, [20.0, 4.0])


def test_dependent_and_inactive_parameters_have_a_null_direction():
    from mm_evalkit.workflows.gaze.sensitivity import gaze_sensitivity

    f = sample()
    f.predicted_pitch_deg = 0
    f.predicted_yaw_deg = [0, -2, 2, -5, 5]
    report = gaze_sensitivity(f, grid(), reference="center")
    assert report["design"].iloc[0]["rank"] == 1
    assert np.isinf(report["design"].iloc[0].condition_number)
    null = report["loadings"].query("mode==2").coefficient
    assert null.sum() == pytest.approx(0, abs=1e-10)
    f.predicted_yaw_deg = 0
    zero = gaze_sensitivity(f, grid(), reference="center")
    assert zero["design"]["rank"].item() == 0
    assert zero["parameters"].asymmetry.isna().all()


@pytest.mark.parametrize("rtol", [-1, 1, np.nan, True])
def test_invalid_cutoff(rtol):
    from mm_evalkit.workflows.gaze.sensitivity import gaze_sensitivity

    with pytest.raises(ValueError, match="rtol"):
        gaze_sensitivity(sample(), grid(), reference="center", rtol=rtol)


def test_zero_first_derivative_can_hide_a_nonlinear_response():
    from mm_evalkit.workflows.gaze.sensitivity import gaze_sensitivity

    f = sample()
    f.predicted_yaw_deg = [0, 1, 1, 0, 0]
    report = gaze_sensitivity(f, grid(), reference="center")
    r = report["parameters"].set_index("parameter").loc["speed"]
    assert r.sensitivity_deg == pytest.approx(0)
    assert r.asymmetry == pytest.approx(1)
    assert r.rms_deg == pytest.approx(1)


def test_frames_with_same_count_cannot_be_substituted():
    from mm_evalkit.workflows.gaze.sensitivity import gaze_sensitivity

    f = sample()
    f.loc[1, "frame"] = 14
    with pytest.raises(ValueError, match="identical frames"):
        gaze_sensitivity(f, grid(), reference="center")


def test_preserve_equal_participant_and_trial_weight():
    from mm_evalkit.workflows.gaze.sensitivity import gaze_sensitivity

    a = sample()
    b = a.assign(participant="b", predicted_yaw_deg=179)
    frames = pd.concat([a, b, b.assign(frame=18), b.assign(trial=2, frame=19)])
    report = gaze_sensitivity(frames, grid(), reference="center")
    assert report["parameters"].set_index("parameter").loc["speed", "rms_deg"] == pytest.approx(np.sqrt(2))
    assert report["design"].observations.item() == 4


@pytest.mark.parametrize("bad", ["mixed", "asymmetric", "missing", "nonpositive", "duplicate", "antipodal"])
def test_invalid_design_or_directions(bad):
    from mm_evalkit.workflows.gaze.sensitivity import gaze_sensitivity

    f = sample()
    g = grid()
    if bad == "mixed":
        g.loc[1, "height"] = 1
    if bad == "asymmetric":
        g.loc[2, "speed"] = 13
    if bad == "missing":
        g = g.iloc[:-1]
    if bad == "nonpositive":
        g.loc[1, "speed"] = 0
    if bad == "duplicate":
        f = pd.concat([f, f])
    if bad == "antipodal":
        f.loc[1, "predicted_yaw_deg"] = -1
    with pytest.raises(ValueError):
        gaze_sensitivity(f, g, reference="center")
