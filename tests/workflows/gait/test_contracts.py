"""Cross-policy identity and cohort contracts for the full-body adapter."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from mm_evalkit.policies import PolicySpec
from mm_evalkit.workflows.gait.human_data import select_gait_subset
from mm_evalkit.workflows.gait.metrics import compute_human_to_model_metrics_per_subject
from mm_evalkit.workflows.gait.retargeted import load_retargeted_joint_profiles
from mm_evalkit.workflows.gait.rollout_validation import (
    validate_policy_rollouts,
)
from mm_evalkit.workflows.gait.state import PolicyCycles

from .conftest import make_analysis, make_channels, make_cohort, make_config, make_run


def _write_rollout(
    path: Path,
    *,
    reference: np.ndarray | None = None,
    motion_group: str = "TEST_GROUP",
) -> None:
    reference = np.zeros((4, 8), dtype=float) if reference is None else np.asarray(reference, dtype=float)
    np.savez(
        path,
        n_episodes=np.array(1),
        dt=np.array(0.01),
        joint_names=np.array(["hip", "knee"]),
        motion_group=np.array(motion_group),
        episode_0_traj_id=np.array(0),
        episode_0_traj_length=np.array(len(reference)),
        episode_0_joint_positions=np.zeros((len(reference), 8)),
        episode_0_traj_qpos=reference,
        episode_0_muscle_activations=np.zeros((len(reference), 12)),
        episode_0_touch_observations=np.zeros((len(reference), 4)),
    )


def _policy(policy_id: str, path: Path) -> PolicySpec:
    return PolicySpec(policy_id, policy_id.title(), path, "blue")


def _validate(policies: list[PolicySpec]) -> None:
    validate_policy_rollouts(
        policies,
        subject_based=True,
        motion_count=1,
        expected_joint_names=("hip", "knee"),
        expected_joint_width=8,
        expected_activation_width=12,
        expected_motion_group="TEST_GROUP",
    )


def test_policy_rollouts_require_identical_references(tmp_path):
    first = tmp_path / "first.npz"
    second = tmp_path / "second.npz"
    _write_rollout(first)
    _write_rollout(second, reference=np.ones((4, 8)))

    with pytest.raises(ValueError, match="trajectory ID or reference waveform"):
        _validate([_policy("first", first), _policy("second", second)])


def test_policy_rollout_motion_group_is_explicit_provenance(tmp_path):
    path = tmp_path / "rollout.npz"
    _write_rollout(path, motion_group="OTHER_GROUP")

    with pytest.raises(ValueError, match="expected 'TEST_GROUP'"):
        _validate([_policy("policy", path)])


def test_retargeted_profiles_follow_the_source_trc_boundary(tmp_path):
    trial = tmp_path / "Gait120_011_to_020/S011/MotionCapture/LevelWalking/TRC/Trial05"
    trial.mkdir(parents=True)
    for step, start, count in ((1, 100, 111), (2, 210, 101)):
        (trial / f"Step{step:02d}.trc").write_text(
            f"PathFileType\nDataRate NumFrames OrigDataStartFrame\n100 {count} {start}\n",
            encoding="utf-8",
        )
    qpos = np.zeros((204, 7))
    qpos[:, 6] = np.deg2rad(np.arange(len(qpos)))
    profiles = load_retargeted_joint_profiles(
        tmp_path,
        ("Gait120_EMG/Gait120_011_to_020/S011/LevelWalking/TRC/Trial05/AllSteps_stageii",),
        ((0, qpos), (0, qpos)),
        make_channels(joints=["hip"]),
        {11: {}},
    )

    assert tuple(profiles[11]) == (0, 1)
    np.testing.assert_allclose(profiles[11][0][0, [0, -1]], [0, 106])
    np.testing.assert_allclose(profiles[11][1][0, [0, -1]], [106, 203])


def test_shared_mfb_reference_and_scores_are_stable_when_adding_a_policy():
    reference = np.arange(300, dtype=float).reshape(3, 100)
    muscle = np.broadcast_to(np.linspace(0, 1, 100), (4, 100))
    first = make_run(
        "first",
        cycles=PolicyCycles(
            reference[None], reference[None], muscle[None], np.array([11]), np.array([5]), np.array([0])
        ),
    )
    second = make_run(
        "second",
        cycles=PolicyCycles(
            reference[None], reference[None] + 100, muscle[None], np.array([11]), np.array([5]), np.array([1])
        ),
    )

    def evaluate(policies):
        analysis = make_analysis(
            policies=policies,
            cohort=make_cohort([11], by_step=({11: {0: reference}}, {11: {0: muscle}})),
            config=make_config(kinematics_source="mfb-retargeted"),
        )
        analysis.retargeted_joint_by_step = {11: {0: reference, 1: reference + 10}}
        select_gait_subset(analysis, None)
        compute_human_to_model_metrics_per_subject(analysis)
        return analysis.human.joint_data.copy(), dict(first.per_subject.joint_rmse)

    target, scores = evaluate([first])
    added_target, added_scores = evaluate([first, second])

    np.testing.assert_array_equal(target, [reference + 5])
    np.testing.assert_array_equal(target, added_target)
    assert scores == added_scores
