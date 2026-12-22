"""Analytical comparisons that use stimuli and external predictions alone."""

import math
from dataclasses import dataclass

import numpy as np

from ...policies import _POLICY_ID


@dataclass(frozen=True)
class Control:
    """A delayed and optionally smoothed version of a named source."""

    id: str
    source: str
    delay_s: float = 0
    tau_s: float = 0

    def __post_init__(self):
        if not isinstance(self.id, str) or not _POLICY_ID.fullmatch(self.id):
            raise ValueError("Use a lowercase policy ID for each control")
        if not isinstance(self.source, str) or not self.source.strip():
            raise ValueError("Provide a control source ID")
        for value in (self.delay_s, self.tau_s):
            if not isinstance(value, (float, int)) or isinstance(value, bool) or not math.isfinite(value) or value < 0:
                raise ValueError("Control delay and time constant must be finite and nonnegative")


def lookup(episode, time, query, tolerance):
    # A query never crosses an episode or uses future data. The tolerance
    # accounts for rounding when subtracting absolute clock epochs.
    out = np.empty(len(time), dtype=np.int64)
    for rows in np.split(np.arange(len(time)), np.flatnonzero(np.diff(episode)) + 1):
        indices = np.searchsorted(time[rows], query[rows] + tolerance[rows], side="right") - 1
        out[rows] = np.where((indices >= 0) & (query[rows] <= time[rows[-1]] + tolerance[rows]), rows[0] + indices, -1)
    return out


def _check(name, vectors, shape):
    if (
        not isinstance(vectors, np.ndarray)
        or vectors.shape != shape
        or vectors.dtype.kind not in "fiu"
        or not np.isfinite(vectors).all()
    ):
        raise ValueError(f"Invalid predictions for {name}")
    lengths = np.linalg.norm(vectors, axis=1)
    if (lengths <= 1e-12).any() or not np.isfinite(lengths).all():
        raise ValueError(f"Invalid predictions for {name}")


def _low_pass(vectors, episode, time, valid, tau_s):
    # Exponential smoothing on the observed frame clock. Avoid wrapping at 180 degrees.
    state = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    update = valid[1:] & valid[:-1] & (episode[1:] == episode[:-1])
    # Use the full history before applying gaze validity or trial filters.
    for i in np.flatnonzero(update) + 1:
        alpha = -math.expm1(-float(time[i] - time[i - 1]) / tau_s)
        state[i] = (1 - alpha) * state[i - 1] + alpha * state[i]
    return state


def build_controls(stimulus, predictions, delay_s, pose_delay_s, tolerance, controls, translate):
    """Return reference directions and the common mask of available history."""
    time, episode, targets = (stimulus[name] for name in ("time_s", "episode", "target_head"))
    if translate and "head_position_world" not in stimulus:
        raise ValueError("Translation requires head positions and rotations")
    if translate and "translated" in predictions:
        raise ValueError("Reserved control ID 'translated'")
    delayed = lookup(episode, time, time - delay_s, tolerance)
    ready = delayed >= 0
    # Keep unavailable entries in their own episode. They are masked before scoring.
    delayed[~ready] = np.flatnonzero(~ready)
    refs = {"current": targets, "delayed": targets[delayed]}
    if "head_to_world" in stimulus:
        if pose_delay_s > delay_s:
            raise ValueError("Pose delay exceeds target delay")
        pose = stimulus["head_to_world"]
        recent = lookup(episode, time, time - pose_delay_s, tolerance)
        recent[~ready] = np.flatnonzero(~ready)
        to_recent = pose[recent].transpose(0, 2, 1)
        refs["rotated"] = (to_recent @ pose[delayed] @ targets[delayed, :, None])[:, :, 0]
        if translate:
            positions = stimulus["head_position_world"]
            displacement = positions[delayed] - positions[recent]
            refs["translated"] = refs["rotated"] + (to_recent @ displacement[:, :, None])[:, :, 0]

    sources = predictions | refs
    for name, vectors in sources.items():
        _check(name, vectors, targets.shape)
    common = ready.copy()
    for control in controls:
        if not isinstance(control, Control):
            raise ValueError("Supply Control instances")
        if control.id in predictions or control.id in refs or control.id == "rotated":
            raise ValueError(f"Duplicate or reserved control ID {control.id!r}")
        if control.source not in sources:
            raise ValueError(f"Unknown control source {control.source!r}")
        indices = lookup(episode, time, time - control.delay_s, tolerance)
        valid = indices >= 0
        indices[~valid] = np.flatnonzero(~valid)
        if control.source in refs and control.source != "current":
            valid &= ready[indices]
        common &= valid
        vectors = sources[control.source][indices]
        if control.tau_s:
            vectors = _low_pass(vectors, episode, time, valid, control.tau_s)
            _check(control.id, vectors, targets.shape)
        refs[control.id] = vectors
    return refs, common
