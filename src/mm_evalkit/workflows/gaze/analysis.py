"""Matched scoring on a common clock and one eligibility mask per recording."""

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from scipy.spatial.transform import Rotation

from ...datasets.gaze import GAZE, SESSION, TARGET, TRIAL
from .events import classify_gaze
from .rollout import Study


def _unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def angular_error(a, b):
    """Great circle angle in degrees between corresponding directions."""
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1), np.sum(a * b, axis=-1)))


def _angles(x):
    forward, up, right = x.T
    return np.degrees(np.arctan2(right, forward)), np.degrees(np.arctan2(up, np.hypot(forward, right)))


def calibrate(study: Study) -> tuple[np.ndarray, pd.DataFrame]:
    """Fit one head-relative rotation per person and session on explicit fixation windows."""
    frames = study.frames
    rays = frames[GAZE].to_numpy(copy=True)
    fits = []
    grid = study.calibration
    if not grid.empty:
        for key, rows in frames.groupby(SESSION).groups.items():
            block = grid[(grid.participant == key[0]) & (grid.session == key[1])]
            if block.empty or not block.task.eq("fixation").all():
                raise ValueError("Each session requires its own calibration fixations")
            if block.time_s.max() >= frames.loc[rows].time_s.min():
                raise ValueError("Calibration must precede the test episodes")
            good = block[block.fresh & block.valid]
            points = good.groupby(TRIAL).ngroup().to_numpy()
            points, counts = np.unique(points, return_counts=True)
            if len(points) < 5 or counts.min() < 3:
                raise ValueError("Calibration requires five fixation windows with at least three valid updates each")
            expected = _unit(good[TARGET].to_numpy())
            observed = good[GAZE].to_numpy()
            weights = 1 / good.groupby(TRIAL).trial.transform("size").to_numpy()
            for directions in (expected, observed):
                means = pd.DataFrame(directions).groupby(good.groupby(TRIAL).ngroup().to_numpy()).mean()
                # Require three pairwise-separated fixation directions.
                unit = _unit(means.to_numpy())
                separation = np.cos(np.deg2rad(5))
                if not any(
                    len(others := unit[unit @ ray < separation]) >= 2
                    and np.max(pdist(others, "cosine")) > 1 - separation
                    for ray in unit
                ):
                    raise ValueError("Insufficient angular coverage for calibration")
            rotation, _ = Rotation.align_vectors(expected, observed, weights=weights)
            rays[rows] = rotation.apply(rays[rows])
            fits.append(
                {
                    "participant": key[0],
                    "session": key[1],
                    "fixations": len(points),
                    "samples": len(good),
                    "rotation_deg": np.degrees(rotation.magnitude()),
                    **dict(zip(["rx_rad", "ry_rad", "rz_rad"], rotation.as_rotvec(), strict=True)),
                }
            )
    return rays, pd.DataFrame(fits)


def _lookup(episode, time, query, tolerance):
    # A query never crosses an episode or uses future data. The tolerance
    # accounts for rounding when subtracting absolute clock epochs.
    out = np.empty(len(time), dtype=np.int64)
    for rows in np.split(np.arange(len(time)), np.flatnonzero(np.diff(episode)) + 1):
        indices = np.searchsorted(time[rows], query[rows] + tolerance[rows], side="right") - 1
        out[rows] = np.where((indices >= 0) & (query[rows] <= time[rows[-1]] + tolerance[rows]), rows[0] + indices, -1)
    return out


def _alignment(study: Study, clock: str, shift_s: float):
    f = study.frames
    time = study.stimulus["time_s"]
    if clock not in {"arrival", "offset"} or not np.isfinite(shift_s):
        raise ValueError("Use arrival or offset timing and a finite time shift")
    # Subtract each epoch before comparing clocks. A relative timestamp
    # retains the precision of the original floating point clock.
    sessions = f.groupby(SESSION)
    device = f.sample_time_s - sessions.sample_time_s.transform("first")
    app = f.time_s - sessions.time_s.transform("first")
    difference = (device - app).where(f.fresh)
    magnitude = f[["sample_time_s", "time_s"]].abs().max(axis=1)
    epoch = magnitude.groupby([f[c] for c in SESSION]).transform("max").to_numpy()
    tolerance = np.maximum(1e-10, 2 * np.spacing(epoch))
    if (tolerance > 1e-6).any():
        raise ValueError("Insufficient clock precision. Supply relative seconds.")
    centered = difference - difference.groupby([f[col] for col in SESSION]).transform("median")
    query = time + shift_s
    if clock == "offset":
        query = query + centered.to_numpy()
    index = _lookup(study.stimulus["episode"], time, query, tolerance)
    # Keep target labels tied to the original trial for timing sensitivity.
    trial = f.trial.to_numpy()
    usable = (index >= 0) & (trial[index] == trial)
    return index, usable, centered, tolerance


def score_gaze(
    study: Study,
    predictions: dict[str, np.ndarray],
    *,
    delay_s=0.152,
    pose_delay_s=0.008,
    warmup_s=0.4,
    clock="arrival",
    shift_s=0.0,
    conditions=(),
    exclude_initiating=False,
    outcomes=(),
):
    """Return aligned per-sample errors, coverage and local calibration diagnostics."""
    if not predictions or set(predictions) & {"current", "delayed", "rotated"}:
        raise ValueError("Supply distinct policy IDs. current, delayed and rotated are reserved.")
    if not np.isfinite([delay_s, pose_delay_s, warmup_s]).all() or min(delay_s, pose_delay_s, warmup_s) < 0:
        raise ValueError("Timing settings must be finite and nonnegative")
    f = study.frames
    rays, fit = calibrate(study)
    stim = study.stimulus
    time, episode, targets = stim["time_s"], stim["episode"], stim["target_head"]
    index, aligned, residual, tolerance = _alignment(study, clock, shift_s)
    delayed = _lookup(episode, time, time - delay_s, tolerance)
    refs = {"current": targets, "delayed": targets[delayed]}
    if "head_to_world" in stim:
        if pose_delay_s > delay_s:
            raise ValueError("Pose delay exceeds target delay")
        pose = stim["head_to_world"]
        recent = _lookup(episode, time, time - pose_delay_s, tolerance)
        refs["rotated"] = (pose[recent].transpose(0, 2, 1) @ pose[delayed] @ targets[delayed, :, None])[:, :, 0]
    eligible = f.role.eq("test")
    for column, selected in [("initiating", exclude_initiating), ("outcome", bool(outcomes))]:
        if selected and (
            column not in f
            or f.loc[eligible, column].isna().any()
            or f.loc[eligible].groupby(TRIAL)[column].nunique().gt(1).any()
        ):
            raise ValueError(f"Each trial needs a consistent {column} value")
    if exclude_initiating:
        if "initiating" not in f or not f.loc[eligible, "initiating"].isin([0, 1]).all():
            raise ValueError("Expected trial initiation flags")
        eligible &= f.initiating.eq(0)
    if outcomes:
        if "outcome" not in f or set(outcomes) - set(f.outcome):
            raise ValueError("Unknown trial outcomes")
        eligible &= f.outcome.isin(outcomes)
    if conditions:
        unknown = set(conditions) - set(f.condition)
        if unknown:
            raise ValueError(f"Unknown conditions: {sorted(unknown)}")
        eligible &= f.condition.isin(conditions)
    eligible &= aligned & (time[index] >= warmup_s - tolerance) & (delayed[index] >= 0)
    keep = eligible & f.valid & f.fresh
    if not keep.any():
        raise ValueError("No common observations after eligibility, warmup and clock alignment")
    common = [*TRIAL, "condition", "task"]
    audit = f[common].assign(
        rows=1,
        repeated=(~f.fresh).astype(int),
        invalid=(~f.valid).astype(int),
        eligible=eligible.astype(int),
        samples=keep.astype(int),
        max_clock_residual_s=residual.abs(),
    )
    audit = audit.groupby(common, as_index=False).agg(
        {**dict.fromkeys(["rows", "repeated", "invalid", "eligible", "samples"], "sum"), "max_clock_residual_s": "max"}
    )
    event_frames = f.copy()
    event_frames[GAZE] = rays
    labels = classify_gaze(event_frames)
    samples = f.loc[keep, common].copy()
    samples["frame"] = samples.index
    samples["elapsed_s"] = (f.time_s - f.groupby(TRIAL).time_s.transform("first"))[keep]
    samples["event"] = labels[keep.to_numpy()]
    truth = rays[keep]
    raw = f.loc[keep, GAZE].to_numpy()
    samples["measured_yaw_deg"], samples["measured_pitch_deg"] = _angles(truth)
    q = index[keep]
    samples["target_yaw_deg"], samples["target_pitch_deg"] = _angles(targets[q])
    tables = []
    for name, directions in (predictions | refs).items():
        if (
            directions.shape != targets.shape
            or not np.isfinite(directions).all()
            or (np.linalg.norm(directions, axis=1) <= 1e-12).any()
        ):
            raise ValueError(f"Invalid predictions for {name}")
        prediction = _unit(directions[q])
        yaw, pitch = _angles(prediction)
        tables.append(
            samples.assign(
                policy=name,
                error_deg=angular_error(prediction, truth),
                raw_error_deg=angular_error(prediction, raw),
                predicted_yaw_deg=yaw,
                predicted_pitch_deg=pitch,
            )
        )
    return pd.concat(tables, ignore_index=True), audit, fit
