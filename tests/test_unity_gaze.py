"""Synthetic Unity export with distinct application, simulation and tracker clocks."""

import hashlib
import json
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.transform import Rotation

from mm_evalkit.datasets.unity_gaze import read_unity_gaze
from mm_evalkit.workflows.gaze.cli import main


@pytest.fixture
def recording():
    clock = np.array([10, 10.01, 10.02, 10.03, 10.04, 10.05, 10.35, 10.36, 10.37, 10.38])
    samples = [1, 2, 3, 3, 4, 5, 6, 7, 7, 8]
    frames = pd.DataFrame(
        {
            "participant": "synthetic",
            "frame": np.arange(10),
            "time_s": np.arange(10) / 10,
            "realtime_s": clock,
            "gaze_tracker_time_s": samples,
            "trial_active": [0, 0, 0, 1, 1, 1, 1, 0, 1, 1],
            "stage": "A",
            "target_index": [0, 0, 0, 1, 1, 2, 2, 0, 2, 2],
            "target_x_m": 1,
            "target_y_m": 2,
            "gaze_valid": 1,
        }
    )
    frames[["head_qx", "head_qy", "head_qz", "head_qw"]] = np.array([0.0, 0.0, 0.0, 1.0])
    frames.loc[8:, ["head_qy", "head_qw"]] = np.sqrt(0.5)
    frames[["board_x", "board_y", "board_z"]] = [3, 3, 6]
    frames[["gaze_dir_x", "gaze_dir_y", "gaze_dir_z"]] = [2, 0, 0]
    gaze = frames[["frame", "realtime_s"]].assign(gaze_time_s=samples, status="sample")
    for eye, x in (("left", 0.97), ("right", 1.03)):
        gaze[[f"{eye}_origin_{axis}_m" for axis in "xyz"]] = [x, 2, 3]
        gaze[[f"{eye}_dir_{axis}" for axis in "xyz"]] = [1, 0, 0]
        gaze[f"{eye}_valid"] = 1
        gaze[f"{eye}_confidence"] = 0.9
    gaze.loc[4, "left_confidence"] = 0.49
    trials = frames.loc[[4, 6, 9], ["realtime_s", "stage", "target_index"]].reset_index(drop=True)
    trials["design"] = ["B", "B", None]
    trials["initiating"] = [1, 0, 0]
    trials["outcome"] = "ok"
    checks = pd.DataFrame(
        {
            "check": "grid",
            "attempt": 2,
            "passed": 1,
            "point": [4, 5],
            "start_s": [0.0, 0.2],
            "end_s": [0.1, 0.2],
            "frames": [2, 1],
            "point_x": 1,
            "point_y": 2,
            "point_z": [5, 6],
        }
    )
    events = [{"type": "place", "frame": i, "yaw_deg": yaw} for i, yaw in [(0, 0), (5, 90)]]
    return {"frames": frames, "gaze": gaze, "trials": trials, "gazecheck": checks, "events": events}


def _write(tmp_path, recording, *, manifest=True):
    members = {}
    for name, table in recording.items():
        if name == "events":
            members["unity/events_run.jsonl"] = "\n".join(map(json.dumps, table)).encode()
        else:
            members[f"unity/{name}_run.csv"] = table.to_csv(index=False).encode()
    path = tmp_path / "export.zip"
    with ZipFile(path, "w") as archive:
        for name, contents in members.items():
            archive.writestr("export/" + name, contents)
        if manifest:
            sums = [f"{hashlib.sha256(data).hexdigest()}  {name}" for name, data in members.items()]
            archive.writestr("export/SHA256SUMS", "\n".join(sums))
    return path


def test_keeps_active_frames_and_global_sample_freshness(tmp_path, recording):
    data = read_unity_gaze(_write(tmp_path, recording), session="run")
    assert data.session.eq("run").all()
    assert data.participant.eq("synthetic").all()
    assert data.role.eq("test").all() and data.task.eq("step").all()
    assert data.episode.tolist() == [0, 0, 0, 1, 2, 2]
    assert data.trial.tolist() == [0, 0, 1, 1, 2, 2]
    assert data.condition.tolist() == ["A/B"] * 4 + ["A", "A"]
    assert data.initiating.tolist() == [1, 1, 0, 0, 0, 0]
    assert data.valid.tolist() == [True, False, True, True, True, True]
    assert data.fresh.tolist() == [False, True, True, True, False, True]
    assert data.sample_time_s.tolist() == [3, 4, 5, 6, 7, 8]
    assert data.time_s.tolist() == [10.03, 10.04, 10.05, 10.35, 10.37, 10.38]
    assert list(tmp_path.iterdir()) == [tmp_path / "export.zip"]


def test_placement_head_basis_and_metric_displacement(tmp_path, recording):
    del recording["gazecheck"]
    data = read_unity_gaze(_write(tmp_path, recording, manifest=False), session="run")
    targets = data[["target_x", "target_y", "target_z"]]
    np.testing.assert_allclose(targets, [[3, 3, 3]] * 2 + [[2, 3, 2]] * 2 + [[2, 3, -2]] * 2)
    gaze = data[["gaze_x", "gaze_y", "gaze_z"]]
    np.testing.assert_allclose(gaze, [[0, 0, 1]] * 4 + [[1, 0, 0]] * 2, atol=1e-12)
    head = Rotation.from_quat(data[["head_qx", "head_qy", "head_qz", "head_qw"]].to_numpy())
    np.testing.assert_allclose(head.apply(gaze.to_numpy()), [[0, 0, 1]] * 6, atol=1e-12)


def test_selects_explicit_calibration_on_simulation_clock(tmp_path, recording):
    path = _write(tmp_path, recording)
    data = read_unity_gaze(path, session="run", calibration=("grid", 2))
    check = data.loc[data.role == "calibration"]
    assert check.time_s.tolist() == [10.0, 10.01, 10.02]
    assert check.episode.tolist() == [-1, -1, -2]
    assert check.trial.tolist() == [4, 4, 5]
    assert check.task.eq("fixation").all()
    assert check.target_x.tolist() == [2, 2, 3]
    assert data.loc[data.role == "test", "trial"].min() == 0
    with pytest.raises(ValueError, match="accepted calibration"):
        read_unity_gaze(path, session="run", calibration=("grid", 1))


@pytest.mark.parametrize(
    ("table", "column", "value", "message"),
    [
        ("gaze", "frame", 99, "frame"),
        ("gaze", "realtime_s", 0, "realtime_s"),
        ("gaze", "gaze_time_s", 0, "gaze_time_s"),
        ("trials", "target_index", 99, "target_index"),
        ("trials", "realtime_s", 12, "outcome time"),
        ("gazecheck", "passed", 0, "accepted calibration"),
        ("gazecheck", "frames", 3, "Calibration window"),
    ],
)
def test_rejects_mismatches(tmp_path, recording, table, column, value, message):
    recording[table].loc[0, column] = value
    with pytest.raises(ValueError, match=message):
        read_unity_gaze(_write(tmp_path, recording), session="run", calibration=("grid", 2))


def test_checks_manifest_before_reading(tmp_path, recording):
    path = _write(tmp_path, recording, manifest=False)
    with ZipFile(path, "a") as archive:
        archive.writestr("export/SHA256SUMS", "0" * 64 + "  unity/frames_run.csv")
    with pytest.raises(ValueError, match="checksum"):
        read_unity_gaze(path, session="run")


def test_rejects_clock_reset_even_outside_active_frames(tmp_path, recording):
    recording["gaze"].loc[7, "gaze_time_s"] = 1
    recording["frames"].loc[7, "gaze_tracker_time_s"] = 1
    with pytest.raises(ValueError, match="clock"):
        read_unity_gaze(_write(tmp_path, recording), session="run")


def test_rejects_missing_prior_placement(tmp_path, recording):
    recording["events"].pop(0)
    with pytest.raises(ValueError, match="precedes board placement"):
        read_unity_gaze(_write(tmp_path, recording), session="run")


def test_rejects_calibration_overlap_with_test(tmp_path, recording):
    recording["gazecheck"].loc[1, ["start_s", "end_s"]] = 0.3
    with pytest.raises(ValueError, match="overlaps active trials"):
        read_unity_gaze(_write(tmp_path, recording), session="run", calibration=("grid", 2))


def test_optional_unity_position_is_world_midpoint_and_export_is_relative(tmp_path, recording):
    for eye in ("left", "right"):
        recording["gaze"].loc[9, f"{eye}_origin_z_m"] = 4
    path = _write(tmp_path, recording)
    assert "head_position_x" not in read_unity_gaze(path, session="run")
    exported = read_unity_gaze(path, session="run", include_position=True)
    np.testing.assert_allclose(
        exported[["head_position_x", "head_position_y", "head_position_z"]], [[3, 2, 1]] * 5 + [[4, 2, 1]]
    )
    out = tmp_path / "input.npz"
    assert (
        main(
            [
                "--format",
                "unity",
                "--session",
                "run",
                "--input",
                str(path),
                "--include-position",
                "--export-stimulus",
                str(out),
            ]
        )
        == 0
    )
    with np.load(out, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["head_position_world"], [[0, 0, 0]] * 5 + [[1, 0, 0]])
