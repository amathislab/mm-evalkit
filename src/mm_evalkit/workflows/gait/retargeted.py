"""Phase-normalize the shared MyoFullBody targets using Gait120 source strides."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from mm_evalkit.datasets.gait120_kinetics import KineticsWindow, load_gait120_kinetics_trial

from .cycles import interpolate_gait_cycle
from .motion_identity import subject_from_trajectory, trial_from_trajectory
from .rollout_validation import ROLLOUT_DT
from .state import GaitChannels


def _trc_stride_times(trial_dir: Path) -> tuple[float, list[tuple[float, float]]]:
    """Read right heel-strike boundaries on the source trial clock."""
    spans = []
    for step in (1, 2):
        path = trial_dir / f"Step{step:02d}.trc"
        if step == 2 and not path.exists():
            break
        with path.open(encoding="utf-8-sig") as stream:
            next(stream, "")
            labels = next(stream, "").split()
            values = next(stream, "").split()
        try:
            header = dict(zip(labels, values, strict=True))
            rate = float(header["DataRate"])
            first = int(header["OrigDataStartFrame"])
            count = int(header["NumFrames"])
        except (ValueError, KeyError) as exc:
            raise ValueError(f"Invalid Gait120 TRC header in {path}.") from exc
        if not np.isfinite(rate) or rate <= 0 or count < 2:
            raise ValueError(f"Invalid Gait120 frame count or rate in {path}.")
        if spans and (first != spans[-1][1] or rate != spans[-1][2]):
            raise ValueError(f"Gait120 TRC strides must share their boundary frame and sampling rate in {trial_dir}.")
        spans.append((first, first + count - 1, rate))

    first_frame = spans[0][0]
    duration = (spans[-1][1] - first_frame) / spans[0][2]
    return duration, [((start - first_frame) / rate, (end - first_frame) / rate) for start, end, rate in spans]


def _retargeted_stride_indexes(
    source: Path, duration: float, windows: Sequence[tuple[float, float]], length: int
) -> list[tuple[int, int]]:
    """Map source events by aligning the outer endpoints of the two clips."""
    # The legacy targets observed in Gait120 are up to seven rollout frames
    # shorter than their source clips. Endpoint alignment approximates the
    # event times inside those clips.
    if length < 2 or duration <= 0 or abs((length - 1) * ROLLOUT_DT - duration) > 7 * ROLLOUT_DT + 1e-8:
        raise ValueError(f"Retargeted clip duration does not match the Gait120 source in {source}.")
    scale = (length - 1) / duration
    indexes = [(round(start * scale), round(end * scale) + 1) for start, end in windows]
    if any(end - start < 2 for start, end in indexes):
        raise ValueError(f"Retargeted stride is shorter than two frames in {source}.")
    return indexes


def load_retargeted_joint_profiles(
    dataset_dir: Path,
    motion_list: Sequence[str],
    reference_motions: tuple[tuple[int, np.ndarray], ...],
    channels: GaitChannels,
    human_joint_by_step: dict[int, dict[int, np.ndarray]],
    *,
    force_plate_reference_paths: Sequence[Path] | None = None,
    kinetics_window: KineticsWindow = "left_heel_strike",
) -> dict[int, dict[int, np.ndarray]]:
    """Build one profile per source stride, independent of rollout outcomes."""
    by_subject: dict[int, dict[int, np.ndarray]] = {}
    unique_motions: dict[int, np.ndarray] = {}
    force_plate_paths = {path.stem: path for path in force_plate_reference_paths or ()}
    for motion_id, qpos in reference_motions:
        subject = subject_from_trajectory(motion_id, motion_list)
        if subject not in human_joint_by_step:
            continue
        if motion_id in unique_motions:
            if not np.array_equal(qpos, unique_motions[motion_id]):
                raise ValueError(f"Repeated Gait120 motion {motion_list[motion_id]} has different reference frames.")
            continue
        unique_motions[motion_id] = qpos

        _, group, subject_dir, *trial_dir, _ = Path(motion_list[motion_id]).parts
        if force_plate_reference_paths is None:
            source = dataset_dir / group / subject_dir / "MotionCapture" / Path(*trial_dir)
            duration, windows = _trc_stride_times(source)
        else:
            trial = trial_from_trajectory(motion_id, motion_list)
            source = force_plate_paths.get(f"{subject_dir}_Trial{trial:02d}_Step01_Step02")
            if source is None:
                continue
            reference = load_gait120_kinetics_trial(source, window=kinetics_window)
            time = reference.time - reference.time[0]
            duration = time[-1]
            windows = [(time[start], time[end - 1]) for start, end in reference.gait_windows]
        indexes = _retargeted_stride_indexes(source, duration, windows, len(qpos))
        joint_degrees = np.rad2deg(qpos[:, np.asarray(channels.joint_indices_myo) + 6])
        profiles = np.asarray(
            [interpolate_gait_cycle(joint_degrees, column, indexes)[0] for column in range(joint_degrees.shape[1])]
        ).transpose(1, 0, 2)
        by_subject[subject] = dict(enumerate(profiles))
    return by_subject
