"""Public API for the ULTRA-MoCap neuromuscular workflow."""

from mm_evalkit.datasets.ultra_mocap import find_preprocessed_emg, load_aligned_emg

from .cli import main
from .muscles import build_muscle_groups, load_muscle_names
from .rollout import open_rollout, resolve_trial_stems, validate_rollout

__all__ = [
    "build_muscle_groups",
    "find_preprocessed_emg",
    "load_aligned_emg",
    "load_muscle_names",
    "main",
    "open_rollout",
    "resolve_trial_stems",
    "validate_rollout",
]
