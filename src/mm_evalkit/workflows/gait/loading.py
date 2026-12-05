"""Assemble a validated :class:`GaitAnalysis` from a configuration.

Loading is a function rather than a constructor so the state object can be built
directly in tests without touching a dataset, and so every file this run reads or
writes is visible in one place.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from mm_evalkit.datasets.gait120 import Gait120_muscle_map, Gait120_muscle_names
from mm_evalkit.datasets.gait120_kinetics import EXTENDED_TORQUE_JOINTS, TORQUE_JOINTS, load_gait120_kinetics_trial
from mm_evalkit.datasets.wang import Wang_muscle_map

from . import diagnostics, human_data, kinetics_data, policy_data
from .channels import (
    common_joint_names,
    common_muscle_names,
    gait120_extended_joint_names,
    joint_names_myo,
    muscle_names_myo,
)
from .config import FullBodyConfig
from .constants import MOTION_SETS
from .motion_identity import subject_from_trajectory
from .retargeted import _trc_stride_times, load_retargeted_joint_profiles
from .rollout_validation import validate_policy_rollouts
from .state import GaitAnalysis, GaitChannels, PlotStyle


def required_indices(requested, available, *, signal: str) -> list[int]:
    """Resolve model columns and fail once with every missing channel."""
    missing = [name for name in requested if name not in available]
    if missing:
        raise ValueError(f"MyoFullBody is missing required {signal} channel(s): {', '.join(missing)}.")
    return [available.index(name) for name in requested]


def build_channels(dataset_name: str, *, extended: bool = False) -> GaitChannels:
    """Select the joint and muscle channels this dataset can be compared on.

    Gait120 records every muscle that has a MyoFullBody counterpart; Wang is
    compared on the subset both datasets share. ``extended`` adds the Gait120
    subtalar and MTP angles.
    """
    joint_names = list(gait120_extended_joint_names if extended else common_joint_names)
    muscle_names = list(Gait120_muscle_names if dataset_name == "Gait120" else common_muscle_names)
    return GaitChannels(
        joint_names=tuple(joint_names),
        muscle_names=tuple(muscle_names),
        joint_indices_myo=tuple(required_indices(joint_names, joint_names_myo, signal="joint")),
        muscle_indices_myo=tuple(required_indices(muscle_names, muscle_names_myo, signal="muscle")),
    )


def build_style(kinematics_source: str) -> PlotStyle:
    """Name each reference band after the ground truth it was computed from."""
    retargeted = kinematics_source == "mfb-retargeted"
    return PlotStyle(
        kin_gt_label="MFB-retargeted" if retargeted else "OpenSim-IK",
        kin_gt_pair_label=(
            "Dataset variability \n (Pairwise MFB-retargeted)"
            if retargeted
            else "Dataset variability \n (Pairwise human-human)"
        ),
        muscle_gt_pair_label="Dataset variability \n (Pairwise human-human)",
    )


def prepare_output_dir(config: FullBodyConfig) -> Path:
    """Create this run's output directory, refusing to mix in stale artifacts."""
    output_dir = config.plots_root / config.dataset_name
    if output_dir.exists():
        if not output_dir.is_dir():
            raise NotADirectoryError(f"Full-body output path is not a directory: {output_dir}")
        if any(output_dir.iterdir()):
            raise FileExistsError(
                f"Full-body output directory is not empty: {output_dir}. "
                "Choose a new plots directory or empty this directory before running; "
                "the analysis will not mix new results with stale artifacts."
            )
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def requested_subjects(motion_list) -> list[int] | None:
    """Subjects named by the configured motion list, in ascending order."""
    if motion_list is None:
        return None
    return np.unique([subject_from_trajectory(index, motion_list) for index in range(len(motion_list))]).tolist()


def load_gait_analysis(config: FullBodyConfig) -> GaitAnalysis:
    """Validate every configured input, then load the rollouts and human data."""
    policy_specs = config.load_policies()
    output_dir = prepare_output_dir(config)
    channels = build_channels(config.dataset_name, extended=config.extended_channels)
    muscle_map = Gait120_muscle_map if config.dataset_name == "Gait120" else Wang_muscle_map
    motion_list = MOTION_SETS[config.motion_set_name] if config.motion_set_name is not None else None

    reference_motions = validate_policy_rollouts(
        policy_specs,
        subject_based=config.subject_based,
        motion_count=(len(motion_list) if motion_list is not None else None),
        expected_joint_names=tuple(joint_names_myo),
        expected_joint_width=len(joint_names_myo) + 6,
        expected_activation_width=len(muscle_names_myo),
        expected_motion_group=config.motion_set_name,
    )
    policies = [
        policy_data.load_policy_run(
            channels,
            policy,
            subject_based=config.subject_based,
            motion_list=motion_list,
            muscle_signal=config.muscle_signal,
        )
        for policy in policy_specs
    ]
    cohort = human_data.load_human_cohort(
        config,
        channels,
        muscle_map,
        requested_subjects(motion_list),
        output_dir,
    )
    kinetics = kinetics_data.load_kinetics_cohort(
        policies,
        reference_dir=config.kinetics_reference_dir,
        motion_list=motion_list,
        kinetics_window=config.kinetics_window,
        torque_joints=EXTENDED_TORQUE_JOINTS if config.extended_channels else TORQUE_JOINTS,
        aligned_channels=channels if config.shared_simulated_stride else None,
        muscle_signal=config.muscle_signal,
    )
    retargeted_joint_by_step = {}
    if config.kinematics_source == "mfb-retargeted":
        reference_paths = None
        if config.shared_simulated_stride:
            if kinetics is None:
                raise ValueError("Force-plate-aligned retargeted cycles require Gait120 kinetics.")
            reference_paths = kinetics.reference_paths
        retargeted_joint_by_step = load_retargeted_joint_profiles(
            config.dataset_dir,
            motion_list,
            reference_motions,
            channels,
            cohort.joint_by_step,
            force_plate_reference_paths=reference_paths,
            kinetics_window=config.kinetics_window,
        )
        if config.shared_simulated_stride:
            _align_step02_emg(cohort, config.dataset_dir, motion_list, reference_paths)
    del reference_motions
    kinetics_data.write_kinetics_omission_audit(policies, output_dir)

    analysis = GaitAnalysis(
        config=config,
        channels=channels,
        style=build_style(config.kinematics_source),
        human=cohort,
        policies=policies,
        plots_dir=output_dir,
        motion_list=motion_list,
        muscle_map=muscle_map,
        kinetics=kinetics,
        retargeted_joint_by_step=retargeted_joint_by_step,
    )
    human_data.choose_plot_subjects(cohort, analysis.style.max_plot_subjects)
    diagnostics.build_and_save_gait_count_table(analysis)
    return analysis


def _align_step02_emg(cohort, dataset_dir, motion_list, reference_paths):
    """Sample the released Step02 EMG on the matched force-plate phase grid."""
    motions = {Path(motion).parts[2]: Path(motion).parts[1:-1] for motion in motion_list}
    aligned = {}
    for path in reference_paths:
        reference = load_gait120_kinetics_trial(path, window="right_stride")
        emg = cohort.muscle_by_step.get(reference.subject, {}).get(1)
        if emg is None:
            continue
        subject = f"S{reference.subject:03d}"
        group, _, *trial_parts = motions[subject]
        source = dataset_dir / group / subject / "MotionCapture" / Path(*trial_parts)
        _, (_, (emg_start, emg_end)) = _trc_stride_times(source)
        start, end = reference.gait_windows[0]
        time = reference.time - reference.time[0]
        target = np.linspace(time[start], time[end - 1], 100)
        source_time = np.linspace(emg_start, emg_end, emg.shape[1])
        target = np.where(np.isclose(target, emg_start), emg_start, target)
        target = np.where(np.isclose(target, emg_end), emg_end, target)
        aligned[reference.subject] = {
            0: np.stack([np.interp(target, source_time, channel, left=np.nan, right=np.nan) for channel in emg])
        }
    cohort.muscle_by_step = aligned
