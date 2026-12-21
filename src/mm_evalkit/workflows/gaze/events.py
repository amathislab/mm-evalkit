"""Descriptive eye movement candidates for normalized gaze recordings."""

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from ...datasets.gaze import GAZE, QUAT, TARGET, TRIAL

# Seconds. A clock with an epoch of 1.7e9 s resolves 0.24 microseconds.
_ROUNDING_S = 1e-6


def _speed(start, end, dt):
    """Great circle speed of unit vectors in degrees per second."""
    angle = 2 * np.arctan2(np.linalg.norm(end - start, axis=1), np.linalg.norm(end + start, axis=1))
    return np.rad2deg(angle) / dt


def classify_gaze(
    frames: pd.DataFrame,
    *,
    saccade_dps: float = 100,
    fixation_dps: float = 20,
    static_dps: float = 2,
    motion_dps: float = 5,
    max_relative_error: float = 0.35,
    min_duration_s: float = 0.1,
    max_gap_s: float = 0.1,
) -> np.ndarray:
    """Label each fresh measurement by the interval ending at that sample.

    Gaze uses the tracker clock. Targets and head poses use the frame clock.
    Directions use world coordinates when poses are present and head coordinates
    otherwise. Both clocks must advance by at most 100 ms per interval by default.
    Invalid measurements and trial changes interrupt detection. Cached samples
    remain unclassified between consecutive fresh measurements.

    Speeds are in degrees per second. A saccade candidate compares consecutive
    samples. All other speeds describe the displacement over min_duration_s around
    an interval, because tracker noise dominates the speed between samples a few
    milliseconds apart. Gaps and saccades bound this window. Target jumps at
    saccade speed bound it in all tasks except pursuit. Slower motion can move an
    event border by up to one window and hide an event shorter than two windows.

    By default, a saccade candidate requires at least 100 in both eye and gaze
    speed. All other candidates require at least two consecutive intervals
    spanning 100 ms. Fixations require gaze below 20 and target speed at most 2
    during a step or fixation task. Pursuit requires eye, gaze and target speeds of
    at least 5 and agreement of directional velocities within 35% of target speed.
    Head compensation requires a VOR task, a stable target and eye and head speeds
    of at least 5. Residual gaze speed must stay below 20 and within 35% of the
    expected drift from head rotation. These thresholds describe motion and require
    calibration for each protocol.
    """
    settings = [saccade_dps, fixation_dps, static_dps, motion_dps, max_relative_error, min_duration_s, max_gap_s]
    if not np.isfinite(settings).all() or not (
        0 <= static_dps < motion_dps < saccade_dps
        and 0 < fixation_dps < saccade_dps
        and 0 < max_relative_error < 1
        and min_duration_s >= 0
        and max_gap_s > 0
    ):
        raise ValueError("Invalid gaze event thresholds")

    labels = np.full(len(frames), "unclassified", dtype=object)
    usable = frames.valid.to_numpy() & frames.role.ne("exclude").to_numpy()
    trial = frames[TRIAL]
    boundary = trial.ne(trial.shift()).any(axis=1).to_numpy()
    segment = np.cumsum(boundary | ~usable)
    rows = np.flatnonzero(usable & frames.fresh.to_numpy())
    sample = frames.sample_time_s.to_numpy()
    clock = frames.time_s.to_numpy()
    dt = np.diff(sample[rows])
    frame_dt = np.diff(clock[rows])
    keep = (
        (np.diff(segment[rows]) == 0)
        & (dt > 0)
        & (frame_dt > 0)
        & (dt <= max_gap_s + _ROUNDING_S)
        & (frame_dt <= max_gap_s + _ROUNDING_S)
    )
    if not keep.any():
        return labels

    left, right = rows[:-1][keep], rows[1:][keep]
    dt, frame_dt = dt[keep], frame_dt[keep]
    task = frames.task.to_numpy()[right]
    eye = frames[GAZE].to_numpy(dtype=float, copy=True)  # Rotation.apply rejects read-only arrays.
    target = frames[TARGET].to_numpy(dtype=float)
    target = target / np.linalg.norm(target, axis=1, keepdims=True)
    pose = Rotation.from_quat(frames[QUAT].to_numpy()) if set(QUAT) <= set(frames) else None
    gaze = eye
    if pose is not None:
        gaze = pose.apply(eye)
        target = pose.apply(target)

    fast = (_speed(eye[left], eye[right], dt) >= saccade_dps) & (_speed(gaze[left], gaze[right], dt) >= saccade_dps)
    labels[right[fast]] = "saccade_candidate"

    # Center a window on each interval and shift it into the run between two jumps.
    # A pursuit target moves in steps if the display is slower than the tracker.
    jump = fast | ((task != "pursuit") & (_speed(target[left], target[right], frame_dt) >= saccade_dps))
    start, end = left.copy(), right.copy()
    for run in np.split(np.arange(len(right)), np.flatnonzero((right[:-1] != left[1:]) | jump[:-1] | jump[1:]) + 1):
        points = np.append(left[run], right[run[-1]])
        time = sample[points] - sample[points[0]]
        if time[-1] + _ROUNDING_S < min_duration_s:
            continue
        begin = np.clip((time[:-1] + time[1:] - min_duration_s) / 2, 0, time[-1] - min_duration_s)
        start[run] = points[np.searchsorted(time, begin + _ROUNDING_S, side="right") - 1]
        end[run] = points[np.searchsorted(time, begin + min_duration_s - _ROUNDING_S)]
    dt, frame_dt = sample[end] - sample[start], clock[end] - clock[start]

    eye_speed = _speed(eye[start], eye[end], dt)
    gaze_speed = _speed(gaze[start], gaze[end], dt) if pose is not None else eye_speed
    target_speed = _speed(target[start], target[end], frame_dt)
    stable = (gaze_speed < fixation_dps) & (target_speed <= static_dps)
    labels[right[stable & np.isin(task, ["step", "fixation"])]] = "fixation_candidate"

    # Compare vector changes. Equal speeds in opposing directions do not match.
    tracking = (
        (task == "pursuit")
        & (eye_speed >= motion_dps)
        & (eye_speed < saccade_dps)
        & (gaze_speed >= motion_dps)
        & (gaze_speed < saccade_dps)
        & (target_speed >= motion_dps)
        & (target_speed < saccade_dps)
    )
    if tracking.any():
        i, j = start[tracking], end[tracking]
        observed = (gaze[j] - gaze[i]) / dt[tracking, None]
        expected = (target[j] - target[i]) / frame_dt[tracking, None]
        matches = np.linalg.norm(observed - expected, axis=1) <= max_relative_error * np.linalg.norm(expected, axis=1)
        labels[right[tracking][matches]] = "pursuit_candidate"

    compensating = (task == "vor") & stable & (eye_speed >= motion_dps)
    if pose is not None and compensating.any():
        i, j = start[compensating], end[compensating]
        # Predict the drift if the eye kept its previous direction in the head.
        drift = _speed(gaze[i], pose[j].apply(eye[i]), frame_dt[compensating])
        matches = (drift >= motion_dps) & (gaze_speed[compensating] <= max_relative_error * drift)
        labels[right[compensating][matches]] = "head_compensation_candidate"

    # Test elapsed time across contiguous runs, including the first interval.
    states = labels[right]
    breaks = (right[:-1] != left[1:]) | (states[:-1] != states[1:])
    edges = np.r_[0, np.flatnonzero(breaks) + 1, len(right)]
    counts = np.diff(edges)
    durations = sample[right[edges[1:] - 1]] - sample[left[edges[:-1]]]
    short = np.repeat((counts < 2) | (durations + _ROUNDING_S < min_duration_s), counts)
    labels[right[short & ~fast]] = "unclassified"
    return labels
