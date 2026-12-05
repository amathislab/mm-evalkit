"""Phase-free distances between rollout and reference trajectories.

Functions on trajectories of shape ``(T, D)`` or ``(T,)``, which may differ in
length. Distances keep the units of the input coordinates (metres for site
positions, radians for joint angles).

- :func:`discrete_frechet_alignment` and :func:`discrete_frechet_distance`:
  Discrete Fréchet bottleneck distance and coupling (Eiter & Mannila, 1994).
- :func:`dtw_alignment` and :func:`dtw_distance`: multidimensional Dynamic Time
  Warping with an optional Sakoe-Chiba band (Sakoe & Chiba, 1978; Berndt &
  Clifford, 1994).
- :func:`compare_rollout_trajectories`: per-quantity synchronous and
  time-normalized Euclidean error, Discrete Fréchet distance, and caller-supplied
  measures.

The Fréchet and DTW computations use tslearn (``pip install 'mm-evalkit[analysis]'``),
imported on first use. Its numba kernels compile on the first call in each process.
"""

from __future__ import annotations

import operator
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from types import ModuleType

import numpy as np
from scipy.spatial.distance import cdist


def _as_trajectory_2d(positions: np.ndarray) -> np.ndarray:
    arr = np.asarray(positions, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2:
        raise ValueError(f"positions must be 1D or 2D (T, D), got shape {arr.shape}")
    return arr


def _validate_trajectory_pair(
    seq_x: np.ndarray, seq_y: np.ndarray, *, zero_start: bool
) -> tuple[np.ndarray, np.ndarray]:
    x = _as_trajectory_2d(seq_x)
    y = _as_trajectory_2d(seq_y)
    if x.shape[0] == 0 or y.shape[0] == 0 or x.shape[1] == 0 or y.shape[1] == 0:
        raise ValueError(f"Trajectories must be non-empty, got shapes {x.shape} and {y.shape}")
    if x.shape[1] != y.shape[1]:
        raise ValueError(f"Trajectory feature dimension mismatch: {x.shape[1]} vs {y.shape[1]}")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        raise ValueError("Trajectories must contain only finite values.")
    if zero_start:
        x = x - x[:1]
        y = y - y[:1]
    return x, y


def _tslearn_metrics() -> ModuleType:
    """Import ``tslearn.metrics`` on first use (optional ``analysis`` extra)."""
    try:
        from tslearn import metrics
    except ImportError as exc:
        raise ImportError("Fréchet and DTW metrics need tslearn: pip install 'mm-evalkit[analysis]'.") from exc
    return metrics


@dataclass(frozen=True)
class FrechetAlignment:
    """Discrete Fréchet bottleneck distance and monotonic coupling path.

    Attributes:
        distance: Discrete Fréchet bottleneck distance (maximum Euclidean
            distance along the optimal monotonic coupling).
        coupling: Integer index pairs of shape ``(K, 2)`` (``int64``)
            monotonically mapping ``seq_x`` (``0..T1-1``) to ``seq_y``
            (``0..T2-1``) from ``(0, 0)`` to ``(T1 - 1, T2 - 1)``.
    """

    distance: float
    coupling: np.ndarray


@dataclass(frozen=True)
class EntityTrajectoryMetrics:
    """Phase-aligned and phase-free comparison metrics for one trajectory quantity.

    Attributes:
        euclidean_mean: Mean per-step Euclidean distance when ``T1 == T2``,
            otherwise ``nan``.
        interpolated_euclidean_mean: Mean Euclidean distance after linearly
            resampling ``seq_x`` onto ``seq_y``'s normalized ``[0, 1]`` timeline
            (``T2`` samples; equal to ``euclidean_mean`` when ``T1 == T2``).
        discrete_frechet: Phase-free Discrete Fréchet bottleneck distance.
        extra: Additional scalar metrics returned by caller-supplied
            ``custom_measures``.
    """

    euclidean_mean: float
    interpolated_euclidean_mean: float
    discrete_frechet: float
    extra: dict[str, float] = field(default_factory=dict)


def discrete_frechet_alignment(
    seq_x: np.ndarray,
    seq_y: np.ndarray,
    *,
    zero_start: bool = False,
) -> FrechetAlignment:
    """Compute the exact Discrete Fréchet distance and coupling path (Eiter & Mannila, 1994).

    Args:
        seq_x: First trajectory of shape ``(T1, D)`` or ``(T1,)``.
        seq_y: Second trajectory of shape ``(T2, D)`` or ``(T2,)``.
        zero_start: If ``True``, subtract each trajectory's initial sample
            (``seq_x[:1]`` and ``seq_y[:1]``) before evaluating distances.

    Returns:
        :class:`FrechetAlignment` with the bottleneck ``distance`` and the optimal
        monotonic ``coupling`` index array of shape ``(K, 2)`` (``int64``).
    """
    x, y = _validate_trajectory_pair(seq_x, seq_y, zero_start=zero_start)
    path, distance = _tslearn_metrics().frechet_path(x, y)
    return FrechetAlignment(distance=float(distance), coupling=np.asarray(path, dtype=np.int64))


def discrete_frechet_distance(
    seq_x: np.ndarray,
    seq_y: np.ndarray,
    *,
    zero_start: bool = False,
) -> float:
    """Compute the phase-free Discrete Fréchet bottleneck distance (Eiter & Mannila, 1994).

    Args:
        seq_x: First trajectory of shape ``(T1, D)`` or ``(T1,)``.
        seq_y: Second trajectory of shape ``(T2, D)`` or ``(T2,)``.
        zero_start: If ``True``, subtract each trajectory's initial sample
            before evaluating distances.

    Returns:
        Non-negative Discrete Fréchet distance.
    """
    x, y = _validate_trajectory_pair(seq_x, seq_y, zero_start=zero_start)
    return float(_tslearn_metrics().frechet(x, y))


@dataclass(frozen=True)
class DTWAlignment:
    """Dynamic Time Warping alignment between two trajectories.

    Attributes:
        total_cost: Sum of Euclidean distances along the optimal warping path.
        normalized_distance: Mean per-step Euclidean distance ``total_cost / len(path)``.
            Tied optimal paths can differ in length, so with ties this value can
            depend on the argument order; ``total_cost`` does not.
        path: Integer index pairs of shape ``(K, 2)`` (``int64``) monotonically mapping
            ``seq_x`` to ``seq_y`` from ``(0, 0)`` to ``(T1 - 1, T2 - 1)``.
    """

    total_cost: float
    normalized_distance: float
    path: np.ndarray


def dtw_alignment(
    seq_x: np.ndarray,
    seq_y: np.ndarray,
    *,
    window: int | None = None,
    zero_start: bool = False,
) -> DTWAlignment:
    """Align two trajectories with Dynamic Time Warping (Sakoe & Chiba, 1978).

    The local cost is the Euclidean distance between samples, summed (not squared)
    along the path. It is computed with ``scipy.spatial.distance.cdist`` and passed to
    ``tslearn.metrics.dtw_path_from_metric`` as a precomputed matrix.

    Args:
        seq_x: First trajectory of shape ``(T1, D)`` or ``(T1,)``.
        seq_y: Second trajectory of shape ``(T2, D)`` or ``(T2,)``.
        window: Optional non-negative integer Sakoe-Chiba radius in steps. For
            unequal lengths, tslearn widens the band on one side by ``abs(T1 - T2)``
            so that the endpoint stays reachable: with ``T1 >= T2`` it allows
            ``-window <= i - j <= T1 - T2 + window``, and symmetrically otherwise.
            ``None`` leaves the alignment unconstrained.
        zero_start: If ``True``, subtract each trajectory's initial sample before alignment.

    Returns:
        :class:`DTWAlignment` with the total cost, the path-length-normalized
        distance, and the path.
    """
    if window is not None:
        window = operator.index(window)
        if window < 0:
            raise ValueError(f"window must be non-negative or None, got {window}")
    x, y = _validate_trajectory_pair(seq_x, seq_y, zero_start=zero_start)
    band = {} if window is None else {"global_constraint": "sakoe_chiba", "sakoe_chiba_radius": window}
    # cdist subtracts samples directly, so identical samples cost exactly zero, and it
    # needs no (T1, T2, D) temporary. scikit-learn's Euclidean kernel uses the
    # dot-product expansion and leaves ~1e-10 residuals.
    cost = cdist(x, y)
    path, total = _tslearn_metrics().dtw_path_from_metric(cost, metric="precomputed", **band)
    path_arr = np.asarray(path, dtype=np.int64)
    return DTWAlignment(
        total_cost=float(total),
        normalized_distance=float(total) / float(len(path_arr)),
        path=path_arr,
    )


def dtw_distance(
    seq_x: np.ndarray,
    seq_y: np.ndarray,
    *,
    window: int | None = None,
    normalize: bool = True,
    zero_start: bool = False,
) -> float:
    """Compute the scalar Dynamic Time Warping distance between two trajectories.

    Args:
        seq_x: First trajectory of shape ``(T1, D)`` or ``(T1,)``.
        seq_y: Second trajectory of shape ``(T2, D)`` or ``(T2,)``.
        window: Optional non-negative Sakoe-Chiba radius in steps (see :func:`dtw_alignment`).
        normalize: Return the mean per-step distance instead of the total path cost.
        zero_start: If ``True``, subtract each trajectory's initial sample before alignment.

    Returns:
        Non-negative DTW distance.
    """
    result = dtw_alignment(seq_x, seq_y, window=window, zero_start=zero_start)
    return result.normalized_distance if normalize else result.total_cost


def _resample_trajectory_linear(x: np.ndarray, target_len: int) -> np.ndarray:
    grid = np.linspace(0.0, x.shape[0] - 1.0, target_len)
    source = np.arange(x.shape[0])
    return np.column_stack([np.interp(grid, source, column) for column in x.T])


def compare_rollout_trajectories(
    rollout: Mapping[str, np.ndarray],
    reference: Mapping[str, np.ndarray],
    *,
    zero_start_keys: Sequence[str] = (),
    custom_measures: Mapping[str, Callable[[np.ndarray, np.ndarray], float]] | None = None,
) -> dict[str, EntityTrajectoryMetrics]:
    """Compare named rollout trajectories against reference trajectories.

    Evaluates the synchronous ``euclidean_mean`` (when lengths match), the
    time-normalized ``interpolated_euclidean_mean``, the phase-free
    ``discrete_frechet`` distance, and any caller-provided ``custom_measures``
    for quantities such as ``qpos``, ``qvel``, ``site_rpos``, or ``body_rotvec``.
    All inputs are validated before tslearn (the ``analysis`` extra) is imported
    for the Fréchet distance.

    The built-in measures use Euclidean distances between samples. They do not wrap
    angles, and a quantity that mixes units, such as ``qpos`` with a free joint
    (metres and radians), weights each coordinate by its numeric scale. Compare
    positions and unwrapped angles as separate quantities.

    Args:
        rollout: Non-empty mapping from quantity name to a ``(T1, D)`` or ``(T1,)``
            rollout trajectory.
        reference: Non-empty mapping with exactly the keys of ``rollout``, mapping
            each quantity name to a ``(T2, D)`` or ``(T2,)`` reference trajectory.
        zero_start_keys: Names of ``rollout`` quantities whose initial sample is
            subtracted from both ``rollout[key]`` and ``reference[key]`` before
            computing metrics. Unknown names and a bare string raise an error.
        custom_measures: Optional mapping from metric name to a callable
            ``fn(seq_x, seq_y) -> float`` invoked on the validated 2D
            ``(T1, D)`` and ``(T2, D)`` trajectories.

    Returns:
        Dictionary mapping each quantity name to its :class:`EntityTrajectoryMetrics`.
    """
    if not rollout or not reference:
        raise ValueError("rollout and reference must be non-empty mappings.")
    rollout_keys = set(rollout)
    reference_keys = set(reference)
    if rollout_keys != reference_keys:
        only_rollout = sorted(rollout_keys - reference_keys)
        only_reference = sorted(reference_keys - rollout_keys)
        raise ValueError(
            "rollout and reference keys must match; "
            f"only in rollout: {only_rollout}, only in reference: {only_reference}"
        )

    if isinstance(zero_start_keys, str):
        raise TypeError("zero_start_keys must be a sequence of quantity names, not a single string.")
    zero_keys = set(zero_start_keys)
    unknown_zero_keys = sorted(zero_keys - rollout_keys)
    if unknown_zero_keys:
        raise ValueError(f"zero_start_keys names unknown quantities: {unknown_zero_keys}")

    # Validate all pairs before importing tslearn.
    pairs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for key, rollout_seq in rollout.items():
        try:
            pairs[key] = _validate_trajectory_pair(rollout_seq, reference[key], zero_start=(key in zero_keys))
        except ValueError as exc:
            raise ValueError(f"Invalid trajectory pair for key {key!r}: {exc}") from exc

    measures = dict(custom_measures) if custom_measures is not None else {}
    tslearn_metrics = _tslearn_metrics()
    summary: dict[str, EntityTrajectoryMetrics] = {}
    for key, (x, y) in pairs.items():
        if x.shape[0] == y.shape[0]:
            euclidean = float(np.mean(np.linalg.norm(x - y, axis=-1)))
            interpolated_euclidean = euclidean
        else:
            euclidean = float("nan")
            x_resampled = _resample_trajectory_linear(x, y.shape[0])
            interpolated_euclidean = float(np.mean(np.linalg.norm(x_resampled - y, axis=-1)))

        summary[key] = EntityTrajectoryMetrics(
            euclidean_mean=euclidean,
            interpolated_euclidean_mean=interpolated_euclidean,
            discrete_frechet=float(tslearn_metrics.frechet(x, y)),
            extra={name: float(measure(x, y)) for name, measure in measures.items()},
        )

    return summary


__all__ = [
    "DTWAlignment",
    "EntityTrajectoryMetrics",
    "FrechetAlignment",
    "compare_rollout_trajectories",
    "discrete_frechet_alignment",
    "discrete_frechet_distance",
    "dtw_alignment",
    "dtw_distance",
]
