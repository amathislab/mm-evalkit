"""ULTRA-MoCap adapter for the dataset-neutral video renderer."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np

from mm_evalkit.activation import activation_sample_phase, align_activation_to_observation_timeline
from mm_evalkit.datasets.motion_sets import ULTRAMOCAP_MOTION_SETS
from mm_evalkit.datasets.ultra_mocap import find_preprocessed_emg, load_aligned_emg
from mm_evalkit.paths import resolve_dataset_path
from mm_evalkit.rendering.models import CameraConfig, RenderClip, SignalComparison, TendonSignal
from mm_evalkit.workflows.bimanual.segmentation import (
    complete_cycle_boundaries,
    movement_from_trial_stem,
    select_declared_critical_joint,
)

from .constants import CONTROL_FREQUENCY_HZ, EMG_MUSCLE_GROUPS
from .muscles import load_muscle_names
from .rollout import _embedded_motion_group, open_rollout, resolve_trial_stems

CHANNELS = ("IM EMG4", "IM EMG5", "IM EMG6")
COLORS = ("#4c9aff", "#ff9f43", "#45d483")
TENDON_COLORS = (
    (0.30, 0.60, 1.00),
    (1.00, 0.46, 0.14),
    (0.28, 1.00, 0.50),
)


def _check_trial_stem(archive, metadata, episode: int, trial_stem: str) -> None:
    """Fail when the archive's own provenance names a different trial.

    ``traj_id`` only has a meaning relative to the motion group used for the
    export, so an archive without a known ULTRA-MoCap ``motion_group`` is not checked.
    """
    group = _embedded_motion_group(archive, metadata.path)
    if group not in ULTRAMOCAP_MOTION_SETS:
        reason = "no motion_group," if group is None else f"motion_group {group!r}, not an ULTRA-MoCap group,"
        warnings.warn(
            f"{metadata.path} records {reason} so episode {episode} cannot be checked against trial {trial_stem!r}.",
            stacklevel=3,
        )
        return
    recorded = resolve_trial_stems(archive, metadata, ULTRAMOCAP_MOTION_SETS[group], episodes=(episode,))[episode]
    # find_preprocessed_emg matches stems case-insensitively.
    if recorded.casefold() != trial_stem.casefold():
        raise ValueError(
            f"Episode {episode} of {metadata.path} is {recorded!r} in {group}, but the render requested {trial_stem!r}."
        )


def prepare_clip(
    *,
    trajectory_path: str | Path,
    episode: int,
    trial_stem: str,
    dataset_dir: str | Path | None = None,
    cycles: int = 4,
    cycle_offset: int = 0,
    camera_azimuth: float = 90.0,
    camera_elevation: float = -8.0,
    camera_distance: float = 0.88,
) -> RenderClip:
    """Prepare a clock-synchronized ULTRA-MoCap render clip."""
    if cycles < 1:
        raise ValueError("cycles must be at least one.")
    if cycle_offset < 0:
        raise ValueError("cycle_offset cannot be negative.")
    source = Path(trajectory_path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Rollout archive does not exist: {source}")
    root = resolve_dataset_path("ultra-mocap", dataset_dir)
    muscle_names = load_muscle_names()

    # Validates dt (100 Hz is assumed below), shapes and the activation width.
    with open_rollout(source, expected_activation_count=len(muscle_names)) as (archive, metadata):
        if not 0 <= episode < metadata.n_episodes:
            raise ValueError(f"Episode {episode} is outside the rollout range [0, {metadata.n_episodes - 1}].")
        _check_trial_stem(archive, metadata, episode, trial_stem)
        prefix = f"episode_{episode}"
        qpos = np.asarray(archive[f"{prefix}_joint_positions"], dtype=float)
        exported = np.asarray(archive[f"{prefix}_muscle_activations"], dtype=float)
        reference = np.asarray(archive[f"{prefix}_traj_qpos"], dtype=float)[: len(qpos)]
        joint_names = [str(name) for name in archive["joint_names"]]
        activation = align_activation_to_observation_timeline(
            exported,
            activation_sample_phase(archive),
        )
    if len(activation) != len(qpos):
        raise ValueError("The rollout must contain one activation row per qpos row.")

    movement = movement_from_trial_stem(trial_stem)
    selected = select_declared_critical_joint(
        reference * 180.0 / np.pi,
        joint_names,
        movement,
        arm="right",
        fs=100.0,
    )
    if selected is None:
        raise RuntimeError(f"Could not segment periodic cycles for {trial_stem}.")

    subject = trial_stem.split("_")[0]
    emg_path = find_preprocessed_emg(subject, trial_stem, [root])
    aligned_emg = load_aligned_emg(emg_path, len(qpos), CONTROL_FREQUENCY_HZ, required_channels=CHANNELS)
    human = aligned_emg[list(CHANNELS)].to_numpy(dtype=float)
    group_columns = [[muscle_names.index(name) for name in EMG_MUSCLE_GROUPS[channel][1]] for channel in CHANNELS]
    policy = np.column_stack([activation[:, columns].mean(axis=1) for columns in group_columns])
    valid = complete_cycle_boundaries(np.concatenate((human, policy), axis=1), selected[3])
    chosen = valid[cycle_offset : cycle_offset + cycles]
    if len(chosen) != cycles:
        raise ValueError(
            f"Requested cycles {cycle_offset}:{cycle_offset + cycles}, but only {len(valid)} complete cycles exist."
        )
    start, stop = chosen[0][0], chosen[-1][1]
    qpos_clip = qpos[start : stop + 1]
    activation_clip = activation[start : stop + 1]
    human_clip = human[start : stop + 1]
    policy_clip = policy[start : stop + 1]
    x = np.arange(len(qpos_clip), dtype=float) / 100.0
    boundaries = (*((boundary[0] - start) / 100.0 for boundary in chosen), x[-1])

    labels = (
        "Biceps Brachii | BIClong + BICshort",
        "Triceps Brachii | TRIlong",
        "Middle Deltoid | DELT2",
    )
    comparisons = tuple(
        SignalComparison(
            label=label,
            human=human_clip[:, index],
            policy=policy_clip[:, index],
            color=COLORS[index],
            human_label="Recorded sEMG",
            policy_label="Artificial activation",
        )
        for index, label in enumerate(labels)
    )
    tendon_signals = tuple(
        TendonSignal(
            tendon_name=f"{muscle}_tendon",
            activation_index=muscle_names.index(muscle),
            color=TENDON_COLORS[channel_index],
        )
        for channel_index, channel in enumerate(CHANNELS)
        for muscle in EMG_MUSCLE_GROUPS[channel][1]
    )
    return RenderClip(
        qpos=qpos_clip,
        activations=activation_clip,
        sample_hz=100.0,
        x=x,
        x_label="clip time (s)",
        comparisons=comparisons,
        model_name="bimanual",
        camera=CameraConfig(
            body_names=("thorax", "humerus_r", "ulna_r", "capitate_r"),
            distance=camera_distance,
            azimuth=camera_azimuth,
            elevation=camera_elevation,
        ),
        title="Synchronized neuromuscular signals",
        subtitle=f"{trial_stem} | recorded right-arm sEMG",
        tendon_signals=tendon_signals,
        boundaries=boundaries,
        metadata={"dataset": "ultra-mocap", "trial": trial_stem, "emg_path": str(emg_path)},
    )
