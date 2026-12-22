"""Timing, participant calibration, and common eligibility on synthetic directions."""

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.transform import Rotation

from mm_evalkit.datasets.gaze import GAZE, QUAT, TARGET
from mm_evalkit.workflows.gaze import Study
from mm_evalkit.workflows.gaze.analysis import score_gaze


def _trace(n=60):
    t = np.arange(n) / 60
    rows = pd.DataFrame(
        {
            "participant": "a",
            "session": "s",
            "episode": "e",
            "trial": "0",
            "task": "step",
            "role": "test",
            "valid": 1,
            "time_s": t,
            "sample_time_s": t,
        }
    )
    rows[TARGET] = np.tile([1.0, 0, 0], (n, 1))
    rows[GAZE] = rows[TARGET].to_numpy()
    return rows


def _score(rows, **options):
    study = Study.prepare(rows)
    return score_gaze(study, {"exact": study.stimulus["target_head"]}, **options)


def _grid():
    grid = _trace(30)
    grid["episode"] = "points"
    grid["role"] = "calibration"
    grid["task"] = "fixation"
    grid["trial"] = np.repeat(np.arange(5), 6)
    grid["time_s"] -= 1
    grid["sample_time_s"] -= 1
    values = np.repeat([[1, 0, 0], [1, 0.2, 0], [1, -0.2, 0], [1, 0, 0.2], [1, 0, -0.2]], 6, axis=0)
    grid[TARGET] = values
    grid[GAZE] = values
    return grid


def test_rotation_fits_independent_windows_and_applies_to_event_detection():
    rows = pd.concat([_grid(), _trace()], ignore_index=True)
    rows[GAZE] = Rotation.from_rotvec([0, np.radians(10), 0]).apply(rows[GAZE].to_numpy())
    roll = np.maximum(rows.time_s, 0) * np.radians(150)
    rows[QUAT] = Rotation.from_rotvec(roll.to_numpy()[:, None] * [1, 0, 0]).as_quat()
    samples, _, fit = _score(rows)
    assert fit.samples.item() == 30
    assert fit.fixations.item() == 5
    assert fit.rotation_deg.item() == pytest.approx(10)
    np.testing.assert_allclose(samples.raw_error_deg, 10, atol=1e-10)
    np.testing.assert_allclose(samples.error_deg, 0, atol=1e-10)
    assert set(samples.event) == {"fixation_candidate"}
    assert set(samples.episode) == {"e"}


@pytest.mark.parametrize("error", ["coverage", "overlap", "later", "wrong person", "reuse"])
def test_reject_invalid_calibration(error):
    grid = _grid()
    if error == "coverage":
        grid[GAZE] = np.tile([1, 0, 0], (len(grid), 1))
    if error == "overlap":
        grid["time_s"] += 1
    if error == "later":
        grid[["time_s", "sample_time_s"]] += 3
    if error == "wrong person":
        grid["participant"] = "b"
    if error == "reuse":
        grid["episode"] = "e"
        grid["trial"] += 20
    with pytest.raises(ValueError):
        _score(pd.concat([grid, _trace()], ignore_index=True))


@pytest.mark.parametrize("clock", ["arrival", "offset"])
def test_large_epochs_and_exact_delay(clock):
    rows = _trace(600)
    yaw = np.arange(len(rows)) * 0.001
    rows[TARGET] = np.column_stack((np.cos(yaw), np.zeros_like(yaw), np.sin(yaw)))
    rows[GAZE] = rows[TARGET].shift(9).fillna(0).to_numpy()
    rows["time_s"] += 1.7e9
    rows["sample_time_s"] += 1.5e6
    samples, _, _ = _score(rows, delay_s=0.15, clock=clock)
    delayed = samples[samples.policy.eq("delayed")]
    assert len(delayed) == 576
    np.testing.assert_allclose(delayed.error_deg, 0, atol=1e-10)


def test_shift_excludes_rows_crossing_target_or_episode_boundary():
    rows = _trace()
    rows.loc[30:, "trial"] = "1"
    samples, _, _ = _score(rows, delay_s=0, warmup_s=0, shift_s=1 / 60)
    for _, s in samples.groupby("policy"):
        assert set(s.frame) == set(range(60)) - {29, 59}


def test_inconsistent_trial_filters_and_invalid_times_are_rejected():
    rows = _trace()
    rows["outcome"] = "miss"
    rows.loc[59, "outcome"] = "hit"
    with pytest.raises(ValueError, match="outcome"):
        _score(rows, outcomes=["hit"])
    rows.loc[45, "time_s"] = -1
    with pytest.raises(ValueError, match="clock"):
        Study.prepare(rows)


def test_excluded_leadin_and_long_gaps():
    rows = _trace(120)
    rows.loc[:29, "role"] = "exclude"
    rows.loc[:29, "trial"] = "lead"
    rows.loc[60:, ["time_s", "sample_time_s"]] += 1
    samples, _, _ = _score(rows)
    assert set(samples.frame) == set(range(30, 60)) | set(range(84, 120))
