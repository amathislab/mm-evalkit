"""Synthetic gaze trajectories with known sampling clocks and rotations."""

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.transform import Rotation

from mm_evalkit.datasets.gaze import GAZE, QUAT, TARGET, normalize_gaze
from mm_evalkit.workflows.gaze.events import classify_gaze


def _rays(degrees):
    radians = np.deg2rad(degrees)
    return np.column_stack((np.cos(radians), np.zeros_like(radians), np.sin(radians)))


def _frames(task="step", time=None):
    if time is None:
        time = np.arange(19) * 0.01
    rows = pd.DataFrame(
        {"participant": "synthetic", "session": "0", "trial": "0", "task": task, "time_s": time, "valid": True}
    )
    rows[GAZE] = rows[TARGET] = _rays(np.zeros(len(time)))
    return normalize_gaze(rows)


def test_irregular_sampling_uses_elapsed_time_and_splits_at_target_steps():
    rows = _frames(time=[0, 0.019, 0.061, 0.1, 0.12, 0.15, 0.18])
    rows.loc[4:, TARGET] = _rays([10, 10, 10])
    labels = classify_gaze(rows)
    assert labels.tolist() == ["unclassified", *(["fixation_candidate"] * 3), *(["unclassified"] * 3)]
    assert (classify_gaze(rows, min_duration_s=0.2) == "unclassified").all()


def test_saccade_speed_uses_tracker_time_and_skips_cached_samples():
    rows = _frames("unknown", time=[0, 0.01, 0.02, 0.03])
    rows["sample_time_s"] = [0, 0.02, 0.02, 0.03]
    rows["fresh"] = [True, True, False, True]
    rows[GAZE] = _rays([0, 1.5, 1.5, 3])
    np.testing.assert_array_equal(classify_gaze(rows), ["unclassified"] * 3 + ["saccade_candidate"])
    assert (classify_gaze(rows, saccade_dps=200) == "unclassified").all()


def test_valid_cached_frames_preserve_continuity_across_fresh_samples():
    rows = _frames("fixation")
    rows.loc[1::2, "fresh"] = False
    rows.loc[1::2, "sample_time_s"] = rows.sample_time_s.to_numpy()[:-1:2]
    labels = classify_gaze(rows)
    assert (labels[2::2] == "fixation_candidate").all()
    assert (labels[1::2] == "unclassified").all()
    rows.loc[9, "valid"] = False
    assert (classify_gaze(rows) == "unclassified").all()


@pytest.mark.parametrize("boundary", ["valid", "trial", "episode", "session", "time_s", "sample_time_s", "role"])
def test_short_segments_do_not_join_across_boundaries(boundary):
    rows = _frames()
    if boundary == "valid":
        rows.loc[9, "valid"] = False
        rows.loc[9, GAZE] = np.nan
    elif boundary == "role":
        rows["role"] = "exclude"
    elif boundary.endswith("_s"):
        rows.loc[9:, boundary] += 0.2
    else:
        rows.loc[9:, boundary] = "1"
    assert (classify_gaze(rows) == "unclassified").all()


@pytest.mark.parametrize(
    ("task", "rate"), [("pursuit", 0), ("pursuit", -25), ("pursuit", 70), ("unknown", 25), ("step", 25)]
)
def test_pursuit_requires_matching_protocol_direction_and_speed(task, rate):
    rows = _frames(task)
    rows[TARGET] = 2 * _rays(rows.time_s * 25)
    rows[GAZE] = _rays(rows.time_s * rate)
    assert (classify_gaze(rows) == "unclassified").all()


def test_pursuit_follows_a_moving_direction_despite_changing_target_depth():
    rows = _frames("pursuit")
    rows[GAZE] = _rays(rows.time_s * 25)
    rows[TARGET] = rows[GAZE].to_numpy() * (1 + rows.time_s.to_numpy()[:, None])
    assert (classify_gaze(rows)[1:] == "pursuit_candidate").all()


def test_compensation_requires_pose_stabilization_and_a_corresponding_task():
    rows = _frames("vor")
    angle = rows.time_s.to_numpy() * 120
    rows[GAZE] = rows[TARGET] = _rays(angle)
    rows[QUAT] = Rotation.from_euler("y", angle[:, None], degrees=True).as_quat()
    assert (classify_gaze(rows)[1:] == "head_compensation_candidate").all()
    assert (classify_gaze(rows.assign(task="unknown")) == "unclassified").all()
    assert (classify_gaze(rows.assign(task="fixation"))[1:] == "fixation_candidate").all()
    assert (classify_gaze(rows.drop(columns=QUAT)) != "head_compensation_candidate").all()
    rows[GAZE] = _rays(np.zeros(len(rows)))
    assert (classify_gaze(rows) == "unclassified").all()


def test_copied_tables_with_poses_are_accepted():
    rows = _frames()
    rows[QUAT] = Rotation.identity(len(rows)).as_quat()
    assert (classify_gaze(rows.copy())[1:] == "fixation_candidate").all()


def test_weak_head_compensation_and_stationary_eyes_remain_unclassified():
    rows = _frames("vor")
    angle = rows.time_s.to_numpy() * 20
    rows[TARGET] = _rays(angle)
    rows[QUAT] = Rotation.from_euler("y", angle[:, None], degrees=True).as_quat()
    rows[GAZE] = _rays(angle * 0.5)
    assert (classify_gaze(rows) == "unclassified").all()
    rows[QUAT] = Rotation.identity(len(rows)).as_quat()
    rows[GAZE] = rows[TARGET] = _rays(np.zeros(len(rows)))
    assert (classify_gaze(rows) == "unclassified").all()


@pytest.mark.parametrize("rate", [75, 120, 250])
@pytest.mark.parametrize(("task", "speed"), [("fixation", 0), ("pursuit", 10)])
def test_slow_events_survive_tracker_noise(task, speed, rate):
    """GazeBaseVR has a median precision of 0.03 to 0.04 degrees (RMS between samples, 250 Hz)."""
    rows = _frames(task, time=np.arange(4 * rate) / rate)
    angle = rows.time_s.to_numpy() * speed
    rows[TARGET] = _rays(angle)
    noise = np.random.default_rng(0).normal(0, 0.04 / 2, (2, len(rows)))
    rows[GAZE] = _rays(angle + noise[0]) + np.outer(np.deg2rad(noise[1]), [0, 1, 0])
    assert (classify_gaze(normalize_gaze(rows))[1:] == f"{task}_candidate").all()


def test_speed_windows_exclude_saccades():
    rows = _frames(time=np.arange(60) * 0.004)
    rows[GAZE] = _rays(np.clip(np.arange(60) - 29, 0, 5))
    labels = classify_gaze(rows)
    assert (labels[30:35] == "saccade_candidate").all()
    assert (np.delete(labels, np.r_[0, 30:35]) == "fixation_candidate").all()
    # The samples after the saccade now span less than 100 ms.
    assert (classify_gaze(rows[:-1])[35:] == "unclassified").all()


def test_speed_windows_exclude_gaps():
    rows = _frames(time=np.arange(60) * 0.01)
    rows[GAZE] = _rays(np.where(np.arange(60) < 30, 0, 5))
    rows.loc[30, "valid"] = False
    labels = classify_gaze(rows)
    assert (np.delete(labels, [0, 30, 31]) == "fixation_candidate").all()
    assert (labels[[0, 30, 31]] == "unclassified").all()


def test_pursuit_accepts_a_target_updated_at_the_display_rate():
    rows = _frames("pursuit", time=np.arange(100) * 0.004)
    rows[GAZE] = _rays(rows.time_s * 30)
    rows[TARGET] = _rays(np.floor(rows.time_s * 60 + 1e-9) / 60 * 30)
    assert (classify_gaze(rows)[1:] == "pursuit_candidate").all()


@pytest.mark.parametrize("time", [np.arange(26) * 0.004, np.arange(3) * 0.1])
def test_rounding_of_a_large_clock_epoch_keeps_events(time):
    assert (classify_gaze(_frames(time=1.7e9 + time))[1:] == "fixation_candidate").all()


def test_a_single_interval_is_not_an_event():
    assert (classify_gaze(_frames(time=[0, 0.1])) == "unclassified").all()


def test_slow_gaze_shifts_blur_fixation_borders_by_at_most_half_a_window():
    rows = _frames(time=np.arange(150) * 0.004)
    rows[GAZE] = _rays(np.clip((rows.time_s - 0.2) * 30, 0, 4.5))
    labels = classify_gaze(rows)
    assert (labels[np.r_[1:51, 89:150]] == "fixation_candidate").all()
    assert (labels[63:77] == "unclassified").all()


@pytest.mark.parametrize("time", [[0, 0.01, 0.02, 0.115], np.r_[np.arange(25) * 0.004, 0.0999, 0.104]])
def test_irregular_runs_keep_every_interval(time):
    assert (classify_gaze(_frames(time=time))[1:] == "fixation_candidate").all()


@pytest.mark.parametrize("rate", [0.5, 2])
def test_gaze_uses_the_tracker_clock_and_targets_use_the_frame_clock(rate):
    rows = _frames("pursuit", time=np.arange(40) * 0.01)
    rows["sample_time_s"] = rows.time_s * rate
    rows[TARGET] = _rays(rows.time_s * 8)
    rows[GAZE] = _rays(rows.sample_time_s * 8)
    rows[QUAT] = Rotation.identity(len(rows)).as_quat()
    assert (classify_gaze(rows)[1:] == "pursuit_candidate").all()


def test_head_rotation_uses_the_frame_clock():
    rows = _frames("vor", time=np.arange(40) * 0.01)
    rows["sample_time_s"] = rows.time_s / 2
    angle = rows.time_s.to_numpy() * 4
    rows[GAZE] = rows[TARGET] = _rays(angle)
    rows[QUAT] = Rotation.from_euler("y", angle[:, None], degrees=True).as_quat()
    assert (classify_gaze(rows) == "unclassified").all()


@pytest.mark.parametrize(("head", "label"), [(50, "pursuit_candidate"), (100, "unclassified")])
def test_pursuit_limits_eye_speed_in_the_head(head, label):
    rows = _frames("pursuit")
    rows[GAZE] = rows[TARGET] = _rays(rows.time_s * (25 + head))
    rows[QUAT] = Rotation.from_euler("y", rows.time_s.to_numpy()[:, None] * head, degrees=True).as_quat()
    assert (classify_gaze(rows)[1:] == label).all()


@pytest.mark.parametrize("parameters", [{"saccade_dps": 10}, {"max_gap_s": np.nan}, {"max_relative_error": 2}])
def test_invalid_thresholds(parameters):
    with pytest.raises(ValueError, match="thresholds"):
        classify_gaze(_frames(), **parameters)
