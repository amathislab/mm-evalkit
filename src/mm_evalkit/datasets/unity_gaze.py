"""Read synchronized binocular Unity recordings directly from a single session ZIP."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from mm_evalkit.arrays import FloatArray
from mm_evalkit.datasets.gaze import GAZE, POSITION, QUAT, TARGET

_XYZ = ("x", "y", "z")
_BASIS = np.eye(3)[::-1]  # Unity right, up, forward to forward, up, right.
_MAX_GAP_S = 0.25


def _members(archive: ZipFile, include_check: bool) -> dict[str, str]:
    names = archive.namelist()
    if len(set(names)) != len(names):
        raise ValueError("Duplicate ZIP member.")
    paths = list(map(PurePosixPath, names))
    files = {}
    keys = ["frames", "gaze", "events", "trials"]
    if include_check:
        keys.append("gazecheck")
    for key in keys:
        extension = ".jsonl" if key == "events" else ".csv"
        matches = [
            p for p in paths if p.parent.name == "unity" and p.stem.partition("_")[0] == key and p.suffix == extension
        ]
        if len(matches) != 1:
            raise ValueError(f"Expected one Unity {key} file.")
        files[key] = matches[0]
    if len({(p.parent, p.stem.partition("_")[2]) for p in files.values()}) != 1:
        raise ValueError("Unity files must belong to the same session.")

    manifests = [p for p in paths if p.name == "SHA256SUMS"]
    if manifests:
        if len(manifests) != 1:
            raise ValueError("Ambiguous checksum manifest.")
        manifest = manifests[0]
        checksums = {}
        for line in archive.read(str(manifest)).decode("utf-8-sig").splitlines():
            if line.strip():
                digest, name = line.split(maxsplit=1)
                member = manifest.parent / name.removeprefix("*")
                if member in checksums:
                    raise ValueError("Duplicate checksum entry.")
                checksums[member] = digest.lower()
        for key, member in files.items():
            with archive.open(str(member)) as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != checksums.get(member):
                    raise ValueError(f"Missing or incorrect checksum for {key}.")
    return {key: str(member) for key, member in files.items()}


def _vectors(table: pd.DataFrame, prefix: str, suffix: str = "") -> FloatArray:
    return table[[prefix + axis + suffix for axis in _XYZ]].to_numpy(dtype=float)


def _directions(vectors: FloatArray) -> FloatArray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def _synchronize(frames: pd.DataFrame, gaze: pd.DataFrame) -> pd.DataFrame:
    for name in ("frame", "realtime_s", "gaze_time_s"):
        column = "gaze_tracker_time_s" if name == "gaze_time_s" else name
        values = frames[column].to_numpy(dtype=float)
        if not np.array_equal(values, gaze[name].to_numpy(dtype=float), equal_nan=True):
            raise ValueError(f"Frame and gaze tables disagree on {name}.")
        if name != "gaze_time_s" and not (np.isfinite(values).all() and (np.diff(values) > 0).all()):
            raise ValueError(f"Expected strictly increasing {name}.")
    if frames.participant.isna().any() or frames.participant.nunique() != 1:
        raise ValueError("Expected one participant per recording.")
    sample = gaze.gaze_time_s
    positive = sample.gt(0) & np.isfinite(sample)
    if not sample[positive].is_monotonic_increasing:
        raise ValueError("Tracker clock moved backwards.")
    valid = positive & gaze.status.eq("sample") & frames.gaze_valid.eq(1)
    for eye in ("left", "right"):
        valid &= gaze[f"{eye}_valid"].eq(1) & gaze[f"{eye}_confidence"].ge(0.5)
        valid &= np.isfinite(_vectors(gaze, f"{eye}_origin_", "_m")).all(axis=1)
        valid &= np.isfinite(_directions(_vectors(gaze, f"{eye}_dir_"))).all(axis=1)
    valid &= np.isfinite(_directions(_vectors(frames, "gaze_dir_"))).all(axis=1)
    return pd.DataFrame(
        {
            "participant": frames.participant,
            "time_s": frames.realtime_s,
            "sample_time_s": sample,
            "valid": valid,
            "fresh": positive & ~sample.duplicated(),
        }
    )


def _active_trials(frames: pd.DataFrame, trials: pd.DataFrame, placements: FloatArray) -> pd.DataFrame:
    active = frames.loc[frames.trial_active.eq(1)]
    if active.empty or not len(placements):
        raise ValueError("Expected active trials and board placement events.")
    if not np.isfinite(placements).all() or not (np.diff(placements[:, 0]) > 0).all():
        raise ValueError("Board placements must be finite and ordered by frame.")
    placement = np.searchsorted(placements[:, 0], active.frame, side="right") - 1
    if (placement < 0).any():
        raise ValueError("An active frame precedes board placement.")
    yaw = Rotation.from_euler("y", placements[placement, 1:2], degrees=True)
    offsets = np.column_stack([active.target_x_m, active.target_y_m, np.zeros(len(active))])
    targets = _vectors(active, "board_") + yaw.apply(offsets)

    run = np.r_[True, np.diff(active.index) > 1]
    starts = run | active.target_index.diff().ne(0).to_numpy()
    first = active.loc[starts].reset_index(drop=True)
    last = active.realtime_s.to_numpy()[np.r_[starts[1:], True]]
    if len(first) != len(trials):
        raise ValueError("Trial count disagrees with the active frame sequence.")
    for field in (
        "participant",
        "stage",
        "design",
        "block",
        "trial_in_sequence",
        "target_index",
        "technique",
        "leg",
        "condition_in_block",
    ):
        if field not in first or field not in trials:
            continue
        same = first[field].eq(trials[field]) | (first[field].isna() & trials[field].isna())
        if not same.all():
            raise ValueError(f"Trial metadata disagree on {field}.")
    delay = trials.realtime_s.to_numpy() - last
    if not ((delay >= 0) & (delay < 0.1)).all():
        raise ValueError("Trial outcome time disagrees with the final active frame.")
    ordinal = np.cumsum(starts) - 1
    result = trials.iloc[ordinal].filter(items=["initiating", "outcome", "stage", "design"]).set_axis(active.index)
    condition = result.stage.astype(str)
    if "design" in result:
        condition = condition.where(result.design.isna(), condition + "/" + result.design.astype(str))
    result[list(_XYZ)] = targets
    return result.assign(
        episode=np.cumsum(run | active.realtime_s.diff().gt(_MAX_GAP_S).to_numpy()) - 1,
        trial=ordinal,
        condition=condition,
        task="step",
        role="test",
    )


def _calibration_points(frames: pd.DataFrame, checks: pd.DataFrame, selection: tuple[str, int]) -> pd.DataFrame:
    name, attempt = selection
    points = checks.loc[checks.check.eq(name) & checks.attempt.eq(attempt)]
    if points.empty or not points.passed.eq(1).all() or points.point.isna().any() or points.point.duplicated().any():
        raise ValueError("Select one accepted calibration check with unique points.")
    if "participant" in points and not points.participant.eq(frames.participant.iloc[0]).all():
        raise ValueError("Calibration participant does not match the recording.")
    windows = []
    for point in points.itertuples():
        rows = frames.index[frames.time_s.between(point.start_s, point.end_s)]
        if not len(rows) or len(rows) != point.frames or frames.trial_active.loc[rows].eq(1).any():
            raise ValueError("Calibration window has missing frames or overlaps active trials.")
        windows.append(
            pd.DataFrame(
                {
                    "x": point.point_x,
                    "y": point.point_y,
                    "z": point.point_z,
                    "trial": point.point,
                    "condition": name,
                    "task": "fixation",
                    "role": "calibration",
                },
                index=rows,
            )
        )
    result = pd.concat(windows, verify_integrity=True).sort_index()
    gaps = frames.realtime_s.loc[result.index].diff().gt(_MAX_GAP_S)
    result["episode"] = -(result.trial.ne(result.trial.shift()) | gaps).cumsum()
    return result


def read_unity_gaze(
    path: str | Path, *, session: str, calibration: tuple[str, int] | None = None, include_position: bool = False
) -> pd.DataFrame:
    """Read one Unity export and label it with the supplied session ID.

    Each active frame retains application and tracker time in seconds. A new
    episode starts after inactivity or a gap over 250 ms. Trial numbers start
    at zero across the recording. Optional calibration selects a passed
    (check, attempt) by inclusive simulation time windows. Its episodes are
    negative and its trials retain point IDs. Freshness uses the full tracker
    timeline independently of validity (both eyes valid, confidence >= 0.5).

    Gaze is a unit direction. Target is the displacement from the midpoint
    between eye origins in metres. Both use head coordinates (forward, up,
    right). The xyzw quaternion rotates these axes into world coordinates.
    Set include_position to retain the eye midpoint in world coordinates.
    """
    if not session.strip():
        raise ValueError("A nonempty session label is required.")
    with ZipFile(path) as archive:
        members = _members(archive, calibration is not None)
        tables = {}
        for key, member in members.items():
            with archive.open(member) as stream:
                if key == "events":
                    placements = np.asarray(
                        [
                            [event["frame"], event["yaw_deg"]]
                            for event in map(json.loads, stream)
                            if event["type"] == "place"
                        ],
                        dtype=float,
                    )
                else:
                    tables[key] = pd.read_csv(stream, dtype={"participant": str}, low_memory=False)
    frames, gaze = tables["frames"], tables["gaze"]
    timeline = _synchronize(frames, gaze)
    data = _active_trials(frames, tables["trials"], placements)
    if calibration is not None:
        checks = _calibration_points(frames, tables["gazecheck"], calibration)
        data = pd.concat([data, checks], verify_integrity=True).sort_index()

    selected = frames.loc[data.index]
    eyes = gaze.loc[data.index]
    center = (_vectors(eyes, "left_origin_", "_m") + _vectors(eyes, "right_origin_", "_m")) / 2
    orientation = Rotation.from_quat(selected[QUAT].to_numpy(dtype=float))
    target = data[list(_XYZ)].to_numpy() - center
    if not np.isfinite(target).all() or (np.linalg.norm(target, axis=1) == 0).any():
        raise ValueError("Target displacement must be finite and nonzero.")
    output = timeline.loc[data.index].assign(session=session).join(data.drop(columns=list(_XYZ)))
    output[GAZE] = orientation.apply(_directions(_vectors(selected, "gaze_dir_")), inverse=True)[:, ::-1]
    output[TARGET] = orientation.apply(target, inverse=True)[:, ::-1]
    rotation = Rotation.from_matrix(_BASIS @ orientation.as_matrix() @ _BASIS.T)
    output[QUAT] = rotation.as_quat()
    if include_position:
        output[POSITION] = center[:, ::-1]
    return output.reset_index(drop=True)
