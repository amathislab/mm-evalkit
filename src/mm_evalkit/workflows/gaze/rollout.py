"""Exchange stimulus-only input and timestamped predictions with external policies."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from ...datasets.gaze import EPISODE, POSITION, QUAT, TARGET, normalize_gaze


@dataclass
class Study:
    """Normalized reference data and the subset of fields that a policy can see."""

    frames: pd.DataFrame
    calibration: pd.DataFrame
    stimulus: dict[str, np.ndarray]

    @classmethod
    def prepare(cls, rows: pd.DataFrame) -> "Study":
        df = normalize_gaze(rows)
        calibration = df.role.eq("calibration")
        if calibration.groupby([df[col] for col in EPISODE]).nunique().gt(1).any():
            raise ValueError("Calibration requires separate episodes")
        # Retain unscored context from the same episode. Dropping initiating
        # trials changes the initial state for every subsequent target step.
        test = df.role.eq("test")
        keep = test.groupby([df[col] for col in EPISODE]).transform("any")
        frames = df[keep].reset_index(drop=True)
        if frames.empty:
            raise ValueError("No test episodes")
        starts = frames[EPISODE].ne(frames[EPISODE].shift()).any(axis=1) | frames.time_s.diff().gt(0.25)
        episode = starts.cumsum() - 1
        seconds = frames.time_s - frames.time_s.groupby(episode).transform("first")
        arrays = {
            "episode": episode.to_numpy(dtype="<i8"),
            "time_s": seconds.to_numpy(dtype="<f8"),
            "target_head": frames[TARGET].to_numpy(dtype="<f8"),
        }
        if set(QUAT) <= set(frames):
            arrays["head_to_world"] = Rotation.from_quat(frames[QUAT].to_numpy()).as_matrix().astype("<f8")
        if set(POSITION) <= set(frames):
            # Remove each world origin after splitting gaps and omitting calibration.
            points = frames[POSITION]
            with np.errstate(over="ignore"):
                motion = (points - points.groupby(episode).transform("first")).to_numpy(dtype="<f8")
            if not np.isfinite(motion).all():
                raise ValueError("Relative world positions must be finite")
            arrays["head_position_world"] = motion
        digest = hashlib.sha256(b"mm_evalkit.gaze.v1")
        for name, data in arrays.items():
            digest.update(name.encode("ascii"))
            digest.update(data.tobytes())
        arrays["stimulus_id"] = np.array(digest.hexdigest())
        return cls(frames, df[calibration].copy(), arrays)

    def export(self, path: Path) -> None:
        """Export targets and poses. Omit measurements, outcomes and identifiers."""
        with Path(path).open("xb") as stream:
            np.savez(stream, **self.stimulus)

    def load_prediction(self, path: Path) -> np.ndarray:
        """Require a finite prediction at every input frame in original order."""
        with np.load(path, allow_pickle=False) as data:
            if len(data.files) != 4 or set(data.files) != {"stimulus_id", "episode", "time_s", "predicted_head"}:
                raise ValueError("Expected stimulus_id, episode, time_s and predicted_head")
            for key in ("stimulus_id", "episode", "time_s"):
                if not np.array_equal(data[key], self.stimulus[key]):
                    raise ValueError(f"Mismatched gaze rollout {key} in {path}")
            rays = data["predicted_head"]
        if rays.shape != (len(self.frames), 3) or rays.dtype.kind not in "fiu":
            raise ValueError("predicted_head requires one real 3D direction per frame")
        norm = np.linalg.norm(rays.astype(float), axis=1, keepdims=True)
        if not np.isfinite(norm).all() or (norm <= 1e-12).any():
            raise ValueError("Predictions must be finite and nonzero on every frame")
        return rays / norm
