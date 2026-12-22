"""Exercise the public gaze commands with synthetic observations and policies."""

import json
import re

import numpy as np
import pandas as pd
import pytest
import yaml

from mm_evalkit.cli import main


def _gaze(source, *args):
    return main(["evaluate", "gaze", "--input", str(source), *map(str, args)])


def _prediction(stimulus, yaw_deg):
    angle = np.deg2rad(yaw_deg)
    with np.load(stimulus, allow_pickle=False) as data:
        prediction = {key: data[key] for key in ("episode", "time_s", "stimulus_id")}
    prediction["predicted_head"] = np.tile([np.cos(angle), 0, np.sin(angle)], (len(prediction["time_s"]), 1))
    return prediction


@pytest.fixture
def recording(tmp_path):
    time = np.tile(np.arange(13) / 20, 2)
    yaw = np.deg2rad(np.repeat([2, 7], 13))
    rows = pd.DataFrame(
        {
            "participant": np.repeat(["01", "02"], 13),
            "session": "0",
            "trial": "0",
            "time_s": time,
            "sample_time_s": time,
            "target_x": 2,
            "target_y": 0,
            "target_z": 0,
            "gaze_x": np.cos(yaw),
            "gaze_y": 0,
            "gaze_z": np.sin(yaw),
            "valid": 1,
        }
    )
    # One cached sample and one dropout after the 400 ms warmup.
    rows.loc[9, "sample_time_s"] = rows.loc[8, "sample_time_s"]
    rows.loc[11, "valid"] = 0
    source, stimulus = tmp_path / "recording.csv", tmp_path / "stimulus.npz"
    rows.to_csv(source, index=False)
    assert _gaze(source, "--export_stimulus", stimulus) == 0
    return source, stimulus


def test_stimulus_is_independent_of_observations_and_cannot_be_overwritten(recording, tmp_path):
    source, stimulus = recording
    rows = pd.read_csv(source, dtype={"participant": str})
    rows[["gaze_x", "gaze_y", "gaze_z"]] = [0, 1, 0]
    rows["valid"] = 0
    rows["sample_time_s"] = rows["time_s"] + 42
    changed = tmp_path / "changed.csv"
    rows.to_csv(changed, index=False)
    second = tmp_path / "second.npz"
    assert _gaze(changed, "--export-stimulus", second) == 0
    with np.load(stimulus, allow_pickle=False) as original, np.load(second, allow_pickle=False) as repeated:
        assert set(original.files) == set(repeated.files) == {"episode", "time_s", "target_head", "stimulus_id"}
        np.testing.assert_array_equal(original["episode"], np.repeat([0, 1], 13))
        np.testing.assert_allclose(original["time_s"], np.tile(np.arange(13) / 20, 2))
        np.testing.assert_array_equal(original["target_head"], np.tile([2, 0, 0], (26, 1)))
        assert re.fullmatch("[a-f0-9]{64}", original["stimulus_id"].item())
        for key in original.files:
            np.testing.assert_array_equal(original[key], repeated[key], strict=True)

    before = stimulus.read_bytes()
    with pytest.raises(SystemExit) as error:
        _gaze(source, "--export-stimulus", stimulus)
    assert error.value.code == 2
    assert stimulus.read_bytes() == before


def test_yaml_policies_match_known_cohort_errors_and_preserve_outputs(recording, tmp_path, capsys):
    source, stimulus = recording
    policies = []
    for name, yaw in (("near", 3), ("far", 10)):
        path = tmp_path / f"{name}.npz"
        np.savez(path, **_prediction(stimulus, yaw))
        policies.append({"id": name, "label": name.title(), "trajectory_data_path": str(path)})
    config = tmp_path / "policies.yaml"
    config.write_text(yaml.safe_dump({"policies": policies}), encoding="utf8")
    results = tmp_path / "results"
    args = ["--policy_config_file", config, "--plots_dir", results, "--select-policy", "--no-plots"]
    assert _gaze(source, *args) == 0
    assert not (results / "samples.csv").exists()
    protocol = json.loads((results / "protocol.json").read_text(encoding="utf8"))
    assert protocol["policies"] == ["near", "far"]
    with np.load(stimulus, allow_pickle=False) as data:
        assert protocol["stimulus_id"] == data["stimulus_id"].item()

    coverage = pd.read_csv(results / "coverage.csv")
    assert coverage["samples"].tolist() == [3, 5]
    assert coverage["repeated"].tolist() == [1, 0]
    assert coverage["invalid"].tolist() == [1, 0]
    summary = pd.read_csv(results / "summary.csv")
    assert (summary["participants"] == 2).all()
    assert set(summary["weighting"]) == {"trial", "sample"}
    # Each person contributes equally despite the different numbers of samples.
    expected = {"near": 2.5, "far": 5.5, "current": 4.5, "delayed": 4.5}
    for _, block in summary.groupby("weighting"):
        assert block.set_index("policy")["mae_deg"].to_dict() == pytest.approx(expected)
        assert block.set_index("policy")["delta_deg"].to_dict() == pytest.approx(
            {k: v - 4.5 for k, v in expected.items()}
        )
    folds = pd.read_csv(results / "held_out.csv", dtype={"participant": str}).set_index("participant")
    assert folds["policy"].to_dict() == {"01": "far", "02": "near"}
    assert folds["test_mae_deg"].to_dict() == pytest.approx({"01": 8, "02": 4})

    before = (results / "summary.csv").read_bytes()
    with pytest.raises(SystemExit) as error:
        _gaze(source, *args)
    assert error.value.code == 2
    assert "already exists" in capsys.readouterr().err
    assert (results / "summary.csv").read_bytes() == before


@pytest.mark.parametrize("field", ["time_s", "episode", "stimulus_id", "predicted_head"])
def test_refuse_misaligned_or_malformed_prediction(recording, tmp_path, field, capsys):
    source, stimulus = recording
    prediction = _prediction(stimulus, 3)
    if field == "time_s":
        prediction[field] = prediction[field].reshape(2, 13)[:, ::-1].ravel()
    elif field == "episode":
        prediction[field] = prediction[field][::-1]
    elif field == "stimulus_id":
        prediction[field] = np.array("f" * 64)
    else:
        prediction[field] = prediction[field][:-1]
    path, results = tmp_path / "bad.npz", tmp_path / "results"
    np.savez(path, **prediction)
    with pytest.raises(SystemExit) as error:
        _gaze(source, "--trajectory-path", path, "--plots-dir", results)
    assert error.value.code == 2
    assert field in capsys.readouterr().err
    assert not results.exists()


def test_openxr_binocular_rays_pose_and_large_clock_origin(tmp_path):
    rows = pd.DataFrame(
        {
            "participant": "synthetic",
            "session": "0",
            "trial": "0",
            "gaze_time_ns": 2**60 + np.arange(13, dtype=np.int64) * 50_000_000,
            "target_x": 2,
            "target_y": 0,
            "target_z": -2,
            "left_x": 1.01,
            "left_y": 0,
            "left_z": -0.99,
            "left_valid": 1,
            "right_x": 0.99,
            "right_y": 0,
            "right_z": -1.01,
            "right_valid": 1,
            "head_qx": 0,
            "head_qy": 0,
            "head_qz": 1,
            "head_qw": 1,
        }
    )
    rows.loc[10, "right_valid"] = 0
    source, stimulus = tmp_path / "openxr.csv", tmp_path / "stimulus.npz"
    rows.to_csv(source, index=False)
    assert _gaze(source, "--format", "openxr", "--export-stimulus", stimulus) == 0
    with np.load(stimulus, allow_pickle=False) as data:
        np.testing.assert_allclose(data["time_s"], np.arange(13) / 20, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(data["target_head"], np.tile([2, 0, 2], (13, 1)))
        np.testing.assert_allclose(data["head_to_world"][0], [[1, 0, 0], [0, 0, 1], [0, -1, 0]], atol=1e-12)
    path, results = tmp_path / "diagonal.npz", tmp_path / "results"
    np.savez(path, **_prediction(stimulus, 45))
    assert (
        _gaze(
            source,
            "--format",
            "openxr",
            "--trajectory-path",
            path,
            "--plots-dir",
            results,
            "--save-samples",
            "--no-plots",
        )
        == 0
    )
    samples = pd.read_csv(results / "samples.csv")
    assert "rotated" in set(samples["policy"])
    assert all(block["frame"].tolist() == [8, 9, 11, 12] for _, block in samples.groupby("policy"))
    np.testing.assert_allclose(samples["error_deg"], 0, atol=1e-12)


def test_sensitivity_output_requires_explicit_symmetric_grid(recording, tmp_path):
    source, stimulus = recording
    specs = []
    for name, angle in (("center", 0), ("positive", 2), ("negative", -2)):
        path = tmp_path / f"{name}.npz"
        np.savez(path, **_prediction(stimulus, angle))
        specs.append({"id": name, "label": name, "trajectory_data_path": str(path)})
    config = tmp_path / "models.yml"
    config.write_text(yaml.safe_dump({"policies": specs}), encoding="utf8")
    grid = tmp_path / "grid.csv"
    grid.write_text("policy,speed\ncenter,10\nnegative,9\npositive,11\n", encoding="utf8")
    output = tmp_path / "report"
    assert (
        _gaze(
            source,
            "--policy-config-file",
            config,
            "--reference",
            "center",
            "--sensitivity-grid",
            grid,
            "--plots-dir",
            output,
            "--no-plots",
        )
        == 0
    )
    assert pd.read_csv(output / "sensitivity_parameters.csv").sensitivity_deg.item() == pytest.approx(20)
    assert pd.read_csv(output / "sensitivity_design.csv")["rank"].item() == 1
    assert not (output / "samples.csv").exists()
    protocol = json.loads((output / "protocol.json").read_text(encoding="utf8"))
    assert protocol["options"]["sensitivity_grid"][0] == {"policy": "center", "speed": 10}
