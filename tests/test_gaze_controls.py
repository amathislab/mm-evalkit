"""Matched controls for irregularly timed, synthetic gaze stimuli."""

import numpy as np
import pandas as pd
import pytest

from mm_evalkit.datasets.gaze import GAZE, TARGET
from mm_evalkit.workflows.gaze import Control, Study
from mm_evalkit.workflows.gaze.analysis import score_gaze


def _rows(times):
    rows = pd.DataFrame(
        {"time_s": times, "participant": "a", "session": "one", "trial": "t", "role": "test", "valid": 1}
    )
    rows[TARGET] = np.tile([2.0, 0, 0], (len(times), 1))
    rows[GAZE] = rows[TARGET].to_numpy()
    return rows


def test_command_lag_uses_common_history_and_resets_at_gaps():
    rows = _rows([0, 0.05, 0.12, 0.17, 0.5, 0.55, 0.62, 0.67])
    # An external command changes from right to forward. The second episode starts forward.
    command = np.tile([1.0, 0, 0], (8, 1))
    command[:2] = [0, 0, 1]
    samples, audit, _ = score_gaze(
        Study.prepare(rows),
        {"command": command},
        delay_s=0.05,
        warmup_s=0,
        controls=[Control("lag", "command", delay_s=0.1)],
    )
    assert set(samples.policy) == {"current", "delayed", "command", "lag"}
    for _, group in samples.groupby("policy"):
        assert group.frame.tolist() == [2, 3, 6, 7]
    assert audit.samples.sum() == 4
    np.testing.assert_allclose(samples[samples.policy.eq("lag")].error_deg, [90, 90, 0, 0])
    np.testing.assert_allclose(samples[samples.policy.eq("command")].error_deg, 0)


def test_smoothing_respects_irregular_sampling_unscored_history_and_resets():
    rows = _rows([0, 0.05, 0.15, 0.2, 0.6, 0.7])
    rows.loc[0, "role"] = "exclude"
    rows.loc[0, "trial"] = "lead"
    rows.loc[2, "valid"] = 0
    # Each 50 ms halves the remaining distance to the commanded unit vector.
    command = np.tile([0.0, 0.0, 3.0], (len(rows), 1))
    command[0] = [1, 0, 0]
    command[4:] = [1, 0, 0]
    samples, _, _ = score_gaze(
        Study.prepare(rows),
        {"cmd": command},
        delay_s=0,
        warmup_s=0,
        controls=[Control("slow", "cmd", tau_s=0.05 / np.log(2))],
    )
    slow = samples[samples.policy.eq("slow")]
    assert slow.frame.tolist() == [1, 3, 4, 5]
    np.testing.assert_allclose(slow.predicted_yaw_deg, [45, np.degrees(np.arctan(15)), 0, 0])


def test_translation_compensates_displacement_at_delayed_pose():
    rows = _rows([0, 0.05, 0.1, 0.15])
    rows[["head_qx", "head_qy", "head_qz", "head_qw"]] = [0.0, 0, 0, 1.0]
    rows[["head_position_x", "head_position_y", "head_position_z"]] = [1.0, 0, 0]
    rows["head_position_z"] = [0.0, 1.0, 2.0, 3.0]
    rows[TARGET] = np.array([[1, 0, 0], [1, 0, -1], [1, 0, -2], [1, 0, -3]])
    samples, _, _ = score_gaze(
        Study.prepare(rows),
        {"cmd": rows[TARGET].to_numpy()},
        delay_s=0.1,
        pose_delay_s=0.05,
        warmup_s=0,
        translate=True,
    )
    yaw = samples.pivot(index="frame", columns="policy", values="predicted_yaw_deg")
    np.testing.assert_allclose(yaw.rotated, [0, -45])
    np.testing.assert_allclose(yaw.translated, [-45, np.degrees(np.arctan(-2))])


def test_cli_reports_paired_external_and_target_controls(tmp_path):
    import json

    from mm_evalkit.cli import main

    rows = _rows([0, 0.05, 0.1, 0.15, 0.2])
    rows[["head_qx", "head_qy", "head_qz", "head_qw"]] = [0.0, 0.0, 0.0, 1.0]
    rows[["head_position_x", "head_position_y", "head_position_z"]] = [1.0, 0.0, 0.0]
    two = pd.concat([rows, rows.assign(participant="b")], ignore_index=True)
    source, rollout, dest = tmp_path / "frames.csv", tmp_path / "command.npz", tmp_path / "out"
    two.to_csv(source, index=False)
    study = Study.prepare(two)
    keys = {k: study.stimulus[k] for k in ("time_s", "episode", "stimulus_id")}
    command = np.tile([1.0, 0, 0], (len(two), 1))
    command[[2, 7]] = [0, 0, 1]
    np.savez(rollout, **keys, predicted_head=command)
    assert (
        main(
            [
                "evaluate",
                "gaze",
                "--input",
                str(source),
                "--trajectory-path",
                str(rollout),
                "--reference",
                "external",
                "--delay-ms",
                "50",
                "--warmup-ms",
                "0",
                "--translate",
                "--control",
                "lag",
                "external",
                "50",
                "0",
                "--control",
                "smooth",
                "translated",
                "50",
                "20",
                "--plots-dir",
                str(dest),
                "--no-plots",
            ]
        )
        == 0
    )
    protocol = json.loads((dest / "protocol.json").read_text(encoding="utf8"))
    assert protocol["options"]["controls"] == [
        {"id": "lag", "source": "external", "delay_s": 0.05, "tau_s": 0},
        {"id": "smooth", "source": "translated", "delay_s": 0.05, "tau_s": 0.02},
    ]
    assert protocol["options"]["translate"] is True
    people = pd.read_csv(dest / "participants.csv")
    assert people.samples.eq(3).all()
    assert set(people.policy) == {"external", "lag", "smooth", "current", "delayed", "rotated", "translated"}
    assert people.groupby(["participant", "weighting"]).policy.nunique().eq(7).all()
    cohort = pd.read_csv(dest / "summary.csv")
    np.testing.assert_allclose(cohort.loc[cohort.policy.eq("lag"), "mae_deg"], 30)
    np.testing.assert_allclose(cohort.loc[cohort.policy.eq("smooth"), "delta_deg"], -30)


@pytest.mark.parametrize(
    "options, message",
    [
        ({"translate": True}, "positions"),
        ({"controls": [Control("lag", "measured_yaw_deg")]}, "source"),
        ({"controls": [Control("lag", "rotated")]}, "source"),
        ({"controls": [Control("lag", "command"), Control("other", "lag")]}, "source"),
        ({"controls": [Control("command", "current")]}, "reserved"),
        ({"controls": [Control("current", "command")]}, "reserved"),
        ({"controls": [Control("lag", "command"), Control("lag", "current")]}, "reserved"),
        ({"controls": [Control("lag", "command", delay_s=0.2)]}, "No common observations"),
        ({"controls": [{"id": "lag", "source": "current"}]}, "Control"),
    ],
)
def test_reject_unavailable_and_ambiguous_controls(options, message):
    rows = _rows([0, 0.05, 0.1])
    with pytest.raises(ValueError, match=message):
        score_gaze(Study.prepare(rows), {"command": rows[GAZE].to_numpy()}, warmup_s=0, delay_s=0, **options)


@pytest.mark.parametrize("delay,tau", [(-1, 0), (0, -1), (np.nan, 0), (0, np.inf), (True, 0)])
def test_reject_invalid_timing(delay, tau):
    with pytest.raises(ValueError, match="nonnegative"):
        Control("slow", "current", delay, tau)


def test_reject_undefined_control_without_removing_observations():
    rows = _rows([0, 0.1])
    command = np.array([[1.0, 0, 0], [-1.0, 0, 0]])
    with pytest.raises(ValueError, match="filtered"):
        score_gaze(
            Study.prepare(rows),
            {"cmd": command},
            delay_s=0,
            warmup_s=0,
            controls=[Control("filtered", "cmd", tau_s=0.1 / np.log(2))],
        )
    rows[["head_qx", "head_qy", "head_qz", "head_qw"]] = [0.0, 0.0, 0.0, 1.0]
    rows[["head_position_x", "head_position_y", "head_position_z"]] = [0.0, 0.0, 0.0]
    rows.loc[1, "head_position_x"] = 2.0
    with pytest.raises(ValueError, match="translated"):
        score_gaze(Study.prepare(rows), {"cmd": command}, delay_s=0.1, pose_delay_s=0, warmup_s=0, translate=True)


def test_translated_control_uses_recent_head_frame_with_combined_motion():
    rows = _rows([0, 0.1])
    rows[["head_qx", "head_qy", "head_qz", "head_qw"]] = [[0, 0, 0, 1], [0, 0, 1, 1]]
    rows[["head_position_x", "head_position_y", "head_position_z"]] = [[0, 0, 0], [1, -1, 0]]
    # A target at (2,0,0) seen after a quarter turn about the right axis.
    rows.loc[1, TARGET] = [1.0, -1.0, 0.0]
    samples, _, _ = score_gaze(
        Study.prepare(rows), {"cmd": rows[GAZE].to_numpy()}, delay_s=0.1, pose_delay_s=0, warmup_s=0, translate=True
    )
    assert samples[samples.policy.eq("translated")].predicted_pitch_deg.item() == pytest.approx(-45)


def test_ctrl_ignores_future_measurements_and_goals():
    rows = _rows([0, 0.05, 0.1, 0.2])

    def predict():
        samples, _, _ = score_gaze(
            Study.prepare(rows),
            {"cmd": rows[TARGET].to_numpy()},
            delay_s=0.05,
            warmup_s=0,
            controls=[Control("slow", "delayed", tau_s=0.03)],
        )
        return samples.loc[samples.policy.eq("slow"), "predicted_yaw_deg"].to_numpy()

    first = predict()
    rows[GAZE] = [0.0, 1, 0]
    rows.loc[3, TARGET] = [1.0, 0.0, 1.0]
    np.testing.assert_allclose(first, predict(), atol=1e-12)


def test_unusable_analytical_direction_is_rejected():
    rows = _rows([0, 0.1])
    rows["target_x"] = 1e-15
    with pytest.raises(ValueError, match="current"):
        score_gaze(Study.prepare(rows), {"cmd": rows[GAZE].to_numpy()}, delay_s=0, warmup_s=0)
