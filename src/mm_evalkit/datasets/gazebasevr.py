"""GazeBaseVR random saccade and smooth pursuit recordings.

Lohr et al. (2023), equations 1 and 2 and tables 4 and 5:
https://doi.org/10.1038/s41597-023-02075-5
Data (CC BY 4.0): https://doi.org/10.6084/m9.figshare.21308391.v2
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd

from mm_evalkit.arrays import FloatArray
from mm_evalkit.datasets.gaze import GAZE, TARGET


def _rays(angles: FloatArray) -> FloatArray:
    """Invert the reported angles in the forward, up, right basis."""
    horizontal, vertical = np.deg2rad(angles.T)
    radial = np.cos(horizontal)
    return np.column_stack((radial * np.cos(vertical), radial * np.sin(vertical), np.sin(horizontal)))


def read_gazebasevr(path: str | Path) -> pd.DataFrame:
    """Read one GazeBaseVR CSV with its original filename and sample clock.

    Each random saccade target presentation defines one trial. Smooth pursuit
    uses the complete trace as a single trial. All samples retain the reported
    cyclopean direction. Scoring requires finite angles for both eyes and the
    cyclopean ray. Targets are displacements in metres from the cyclopean eye.
    """
    path = Path(path)
    match = re.fullmatch(r"S_([123])([0-9]{3})_S([12])_(5_RAN|2_PUR)\.csv", path.name)
    if match is None:
        raise ValueError("Expected a GazeBaseVR filename S_rxxx_Sy_5_RAN.csv or S_rxxx_Sy_2_PUR.csv")
    round_id, participant, visit, task = match.groups()
    gaze_columns = ["x", "y", "lx", "ly", "rx", "ry"]
    stimulus_columns = ["xT", "yT", "zT"]
    data = pd.read_csv(path, usecols=["n", *gaze_columns, *stimulus_columns], dtype=float)
    seconds = data.n.to_numpy() / 1000
    if data.empty or not np.isfinite(seconds).all() or seconds[0] < 0 or (np.diff(seconds) <= 0).any():
        raise ValueError("Expected nonnegative, strictly increasing GazeBaseVR timestamps in milliseconds")

    stimulus = data[stimulus_columns].to_numpy()
    if not np.isfinite(stimulus).all() or (np.abs(stimulus[:, :2]) >= 90).any() or (stimulus[:, 2] <= 0).any():
        raise ValueError("Expected finite forward target angles and positive stimulus depth")
    direction = _rays(stimulus[:, :2])
    # zT is the Unity Z coordinate. Scale the ray to the stimulus plane.
    target = direction * (stimulus[:, 2:3] / direction[:, :1])
    pursuit = task == "2_PUR"
    trial = np.zeros(len(data), dtype=int)
    if not pursuit:
        trial[1:] = np.any(np.diff(stimulus, axis=0) != 0, axis=1).cumsum()

    gaze = data[gaze_columns].to_numpy()
    valid = np.isfinite(gaze).all(axis=1)
    rows = pd.DataFrame(
        {
            "participant": participant,
            "session": f"R{round_id}_S{visit}_{task}",
            "episode": 0,
            "trial": trial,
            "task": "pursuit" if pursuit else "step",
            "condition": task.split("_")[1],
            "role": "test",
            "time_s": seconds,
            "sample_time_s": seconds,
            "valid": valid,
        }
    )
    rows[TARGET] = target
    rows[GAZE] = _rays(np.where(np.isfinite(gaze[:, :2]), gaze[:, :2], np.nan))
    return rows
