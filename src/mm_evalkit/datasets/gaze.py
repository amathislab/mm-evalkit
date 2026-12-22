"""Device-independent combined gaze, plus an OpenXR view-space CSV adapter."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

TARGET = ["target_x", "target_y", "target_z"]
GAZE = ["gaze_x", "gaze_y", "gaze_z"]
QUAT = ["head_qx", "head_qy", "head_qz", "head_qw"]
POSITION = ["head_position_x", "head_position_y", "head_position_z"]
SESSION = ["participant", "session"]
EPISODE = [*SESSION, "episode"]
TRIAL = [*EPISODE, "trial"]


def _flags(values: pd.Series) -> np.ndarray:
    if not values.isin([0, 1, True, False]).all():
        raise ValueError(f"{values.name} requires boolean flags or 0/1")
    return values.to_numpy(dtype=bool)


def _unit(x: np.ndarray) -> np.ndarray:
    length = np.linalg.norm(x, axis=1, keepdims=True)
    return np.divide(x, length, out=np.full_like(x, np.nan), where=(length > 1e-12) & np.isfinite(length))


def _positions(df: pd.DataFrame) -> np.ndarray:
    """Require a complete head pose even on frames with missing gaze."""
    if not set(QUAT) <= set(df):
        raise ValueError("World positions require head quaternions")
    if not set(POSITION) <= set(df):
        raise ValueError("World positions require all three coordinates")
    points = df[POSITION].to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(points).all():
        raise ValueError("World positions must be finite on every frame")
    return points


def read_openxr_gaze(path: str | Path) -> pd.DataFrame:
    """Read metric targets and one combined ray or two valid view-space eye rays."""
    df = pd.read_csv(path, dtype=dict.fromkeys(TRIAL, str), keep_default_na=False)
    if df.empty or not pd.api.types.is_integer_dtype(df["gaze_time_ns"]):
        raise ValueError("OpenXR timestamps require integer nanoseconds")
    if len(df[SESSION].drop_duplicates()) != 1:
        raise ValueError("Use one OpenXR clock and session per file")
    # Convert integer differences before casting to double. Large absolute XrTime
    # values lose precision if represented as floating point seconds first.
    origin = int(df.gaze_time_ns.iloc[0])
    seconds = np.array([int(value) - origin for value in df.gaze_time_ns], dtype=float) * 1e-9
    if np.any(np.diff(seconds) <= 0):
        raise ValueError("OpenXR requires distinct ordered captures. Use the two-clock schema for cached frames.")
    df["time_s"] = seconds
    df["sample_time_s"] = seconds
    basis = np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]], dtype=float)

    def project(cols):
        return df[cols].replace("", np.nan).to_numpy(dtype=float) @ basis.T

    df[TARGET] = project(TARGET)
    if any(col in df for col in GAZE):
        df[GAZE] = project(GAZE)
    else:
        eyes = [_unit(project([f"{eye}_{a}" for a in "xyz"])) for eye in ("right", "left")]
        df["valid"] = _flags(df.right_valid) & _flags(df.left_valid)
        df[GAZE] = _unit(eyes[0] + eyes[1])
    if any(c in df for c in POSITION):
        df[POSITION] = _positions(df) @ basis.T
    if any(q in df for q in QUAT):
        pose = Rotation.from_quat(df[QUAT].to_numpy(dtype=float)).as_matrix()
        df[QUAT] = Rotation.from_matrix(basis @ pose @ basis.T).as_quat()
    return df


def read_gaze_csv(path: str | Path) -> pd.DataFrame:
    """Read canonical CSV. Preserve identifiers including zero prefixes."""
    return pd.read_csv(path, dtype=dict.fromkeys(TRIAL, str), keep_default_na=False)


def normalize_gaze(rows: pd.DataFrame) -> pd.DataFrame:
    """Check input and order frames before selecting calibration and scoring rows.

    Direction axes are forward, up, right. The target starts at the eye midpoint.
    Time is in seconds. Each head pose maps the head basis into the world basis.
    """
    df = rows.copy()
    defaults = {"episode": "0", "task": "step", "condition": "all", "role": "test"}
    for col, default in defaults.items():
        if col not in df:
            df[col] = default
    required = {*TRIAL, *TARGET, *GAZE, "time_s", "valid"}
    missing = required - set(df)
    if missing or df.empty:
        raise ValueError(f"Expected nonempty gaze rows. Missing columns: {sorted(missing)}")
    for col in (*TRIAL, "task", "condition", "role"):
        if df[col].isna().any() or df[col].astype(str).str.strip().eq("").any():
            raise ValueError(f"Missing {col} in gaze rows")
        df[col] = df[col].astype(str)
    if not df.role.isin(["test", "calibration", "exclude"]).all():
        raise ValueError("Expected test, calibration or exclude roles")
    if not df.task.isin(["step", "fixation", "pursuit", "vor", "unknown"]).all():
        raise ValueError("Unknown gaze task")
    if "sample_time_s" not in df:
        df["sample_time_s"] = df.time_s
    for col in ("time_s", "sample_time_s", *TARGET, *GAZE):
        df[col] = pd.to_numeric(df[col], errors="raise").astype(float)
    if not np.isfinite(df[["time_s", *TARGET]]).all().all() or (df.target_x <= 0).any():
        raise ValueError("Require finite frame times and forward metric targets")
    if df.duplicated([*SESSION, "time_s"]).any():
        raise ValueError("Overlapping frames in one recording session")
    if (df.groupby(EPISODE).time_s.diff() <= 0).any():
        raise ValueError("Non-increasing application clock")
    df = df.sort_values([*SESSION, "time_s"], ignore_index=True)
    if df[EPISODE].ne(df[EPISODE].shift()).any(axis=1).sum() != df.groupby(EPISODE).ngroups:
        raise ValueError("Episodes cannot interleave")
    if df[TRIAL].ne(df[TRIAL].shift()).any(axis=1).sum() != df.groupby(TRIAL).ngroups:
        raise ValueError("Give each target presentation a distinct trial identifier")
    if (df.groupby(TRIAL)[["task", "role", "condition"]].nunique() > 1).any().any():
        raise ValueError("Each trial requires one task, role and condition")
    if any(q in df for q in QUAT):
        if not set(QUAT) <= set(df) or not np.isfinite(df[QUAT].to_numpy(dtype=float)).all():
            raise ValueError("Expected complete finite quaternions in xyzw order")
        df[QUAT] = Rotation.from_quat(df[QUAT].to_numpy(dtype=float)).as_quat()
    if any(c in df for c in POSITION):
        df[POSITION] = _positions(df)
    gaze = _unit(df[GAZE].to_numpy(dtype=float))
    df[GAZE] = gaze
    valid = _flags(df.valid)
    if not np.isfinite(df.sample_time_s[valid]).all():
        raise ValueError("Valid measurements require a tracker timestamp")
    df["valid"] = valid & np.isfinite(gaze).all(axis=1)
    # Preserve a reader's knowledge of earlier frames outside the selected block.
    fresh = _flags(df.fresh) if "fresh" in df else np.ones(len(df), bool)
    seen = np.isfinite(df.sample_time_s) & (fresh | df.valid)
    if (df[seen].groupby(SESSION).sample_time_s.diff() < 0).any():
        raise ValueError("Tracker clock reset. Split the recording into sessions.")
    df["fresh"] = fresh & np.isfinite(df.sample_time_s) & ~df.duplicated([*SESSION, "sample_time_s"])
    return df
