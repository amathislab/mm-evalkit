"""Tests for Discrete Fréchet, DTW, and multi-quantity rollout trajectory comparison."""

from __future__ import annotations

import importlib.util
import sys
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from mm_evalkit.stats.trajectory import (
    DTWAlignment,
    EntityTrajectoryMetrics,
    FrechetAlignment,
    compare_rollout_trajectories,
    discrete_frechet_alignment,
    discrete_frechet_distance,
    dtw_alignment,
    dtw_distance,
)

requires_tslearn = pytest.mark.skipif(
    importlib.util.find_spec("tslearn") is None,
    reason="needs the analysis extra (tslearn)",
)


def _naive_frechet_distance(x: np.ndarray, y: np.ndarray) -> float:
    d = np.linalg.norm(x[:, None, :] - y[None, :, :], axis=-1)
    t1, t2 = d.shape
    ca = np.empty((t1, t2), dtype=np.float64)
    ca[0, 0] = d[0, 0]
    for i in range(1, t1):
        ca[i, 0] = max(ca[i - 1, 0], d[i, 0])
    for j in range(1, t2):
        ca[0, j] = max(ca[0, j - 1], d[0, j])
    for i in range(1, t1):
        for j in range(1, t2):
            ca[i, j] = max(d[i, j], min(ca[i - 1, j], ca[i - 1, j - 1], ca[i, j - 1]))
    return float(ca[-1, -1])


def _naive_dtw_cost(x: np.ndarray, y: np.ndarray, radius: int | None = None) -> float:
    d = np.linalg.norm(x[:, None, :] - y[None, :, :], axis=-1)
    t1, t2 = d.shape
    acc = np.full((t1 + 1, t2 + 1), np.inf)
    acc[0, 0] = 0.0
    for i in range(1, t1 + 1):
        for j in range(1, t2 + 1):
            # Sakoe-Chiba band as documented in dtw_alignment, widened on one side by abs(T1 - T2).
            offset = i - j if t1 >= t2 else j - i
            if radius is not None and not -radius <= offset <= abs(t1 - t2) + radius:
                continue
            acc[i, j] = d[i - 1, j - 1] + min(acc[i - 1, j], acc[i - 1, j - 1], acc[i, j - 1])
    return float(acc[-1, -1])


def _assert_valid_coupling(alignment: FrechetAlignment, x: np.ndarray, y: np.ndarray) -> None:
    coupling = alignment.coupling
    assert coupling.ndim == 2
    assert coupling.shape[1] == 2
    assert coupling.dtype == np.int64
    assert tuple(coupling[0]) == (0, 0)
    assert tuple(coupling[-1]) == (x.shape[0] - 1, y.shape[0] - 1)

    if coupling.shape[0] > 1:
        steps = np.diff(coupling, axis=0)
        allowed = {(1, 0), (0, 1), (1, 1)}
        assert {tuple(row) for row in steps}.issubset(allowed)

    x_2d = x[:, None] if x.ndim == 1 else x
    y_2d = y[:, None] if y.ndim == 1 else y
    paired_dists = np.linalg.norm(x_2d[coupling[:, 0]] - y_2d[coupling[:, 1]], axis=-1)
    assert float(np.max(paired_dists)) == pytest.approx(alignment.distance, abs=1e-12)


def _min_jerk_reach(amplitude: float = 0.35, duration: float = 0.8, dt: float = 0.002) -> np.ndarray:
    t = np.arange(0.0, duration + 0.5 * dt, dt)
    tau = np.clip(t / duration, 0.0, 1.0)
    s = 10.0 * tau**3 - 15.0 * tau**4 + 6.0 * tau**5
    return np.column_stack([amplitude * s, 0.5 * amplitude * s, np.zeros_like(s)])


@requires_tslearn
def test_identical_trajectories_zero_distance_and_diagonal_coupling() -> None:
    t = np.linspace(0.0, 1.0, 40)
    traj_3d = np.column_stack([np.cos(2.0 * t), np.sin(2.0 * t), 0.3 * t])
    # A stationary plateau checks that ties prefer the diagonal.
    traj_3d[15:22] = traj_3d[15]

    align = discrete_frechet_alignment(traj_3d, traj_3d.copy())
    assert isinstance(align, FrechetAlignment)
    assert align.distance == 0.0
    assert discrete_frechet_distance(traj_3d, traj_3d) == 0.0
    expected_diag = np.column_stack([np.arange(traj_3d.shape[0]), np.arange(traj_3d.shape[0])])
    assert np.array_equal(align.coupling, expected_diag)
    _assert_valid_coupling(align, traj_3d, traj_3d)

    traj_1d = np.sin(np.linspace(0.0, np.pi, 18))
    align_1d = discrete_frechet_alignment(traj_1d, traj_1d)
    assert align_1d.distance == 0.0
    assert align_1d.coupling.shape == (18, 2)

    single = np.array([[1.2, -0.4, 0.8]])
    align_single = discrete_frechet_alignment(single, single)
    assert align_single.distance == 0.0
    assert np.array_equal(align_single.coupling, np.array([[0, 0]], dtype=np.int64))

    with pytest.raises(FrozenInstanceError):
        align.distance = 1.0  # type: ignore[misc]


@requires_tslearn
def test_agreement_with_reference_dp_and_temporal_order_sensitivity() -> None:
    rng = np.random.default_rng(17)
    for t1, t2, dim in [(1, 1, 2), (1, 9, 3), (8, 1, 3), (12, 19, 1), (25, 17, 6)]:
        x = rng.normal(size=(t1, dim))
        y = rng.normal(size=(t2, dim))
        align = discrete_frechet_alignment(x, y)
        dist = discrete_frechet_distance(x, y)

        assert dist == align.distance
        assert dist == pytest.approx(_naive_frechet_distance(x, y), abs=1e-12)
        _assert_valid_coupling(align, x, y)

    # A reversed traversal visits the same points (Hausdorff distance 0) but a
    # monotonic coupling must span the full diameter.
    forward = np.column_stack([np.linspace(0.0, 2.0, 11), np.zeros(11)])
    backward = forward[::-1].copy()
    assert discrete_frechet_distance(forward, backward) == pytest.approx(2.0)


@requires_tslearn
def test_time_warped_polyline_stays_small_under_frechet_vs_interpolated_euclidean() -> None:
    u_ref = np.linspace(0.0, 1.0, 120)
    u_warped = np.linspace(0.0, 1.0, 185) ** 3

    def _arc(u: np.ndarray) -> np.ndarray:
        return np.column_stack([np.cos(np.pi * u), np.sin(np.pi * u), 0.5 * u])

    summary = compare_rollout_trajectories({"ee_pos": _arc(u_warped)}, {"ee_pos": _arc(u_ref)})["ee_pos"]

    assert np.isnan(summary.euclidean_mean)
    assert summary.discrete_frechet < 0.03
    assert summary.interpolated_euclidean_mean > 0.70
    assert summary.interpolated_euclidean_mean > 25.0 * summary.discrete_frechet

    # Repeating vertices (stuttering) leaves the Discrete Fréchet distance at zero.
    repeats = np.array([1, 4, 1, 1, 5, 2, 1, 3, 1, 4])
    base_poly = _arc(np.linspace(0.0, 1.0, repeats.size))
    stuttered_poly = np.repeat(base_poly, repeats, axis=0)
    stuttered_align = discrete_frechet_alignment(stuttered_poly, base_poly)
    assert stuttered_align.distance == pytest.approx(0.0, abs=1e-12)
    _assert_valid_coupling(stuttered_align, stuttered_poly, base_poly)


@requires_tslearn
def test_symmetry_triangle_inequality_and_zero_start_translation() -> None:
    rng = np.random.default_rng(99)
    for _ in range(10):
        x = rng.normal(size=(14, 4))
        y = rng.normal(size=(21, 4))
        z = rng.normal(size=(17, 4))

        d_xy = discrete_frechet_distance(x, y)
        d_yz = discrete_frechet_distance(y, z)
        assert d_xy == pytest.approx(discrete_frechet_distance(y, x), abs=1e-13)
        assert discrete_frechet_distance(x, z) <= d_xy + d_yz + 1e-12

    # Y is an exact discrete reparameterization of X (d_F(X, Y) == 0), so
    # d_F(X, Z) == d_F(Y, Z).
    x_base = rng.normal(size=(8, 3))
    y_reparam = np.repeat(x_base, [2, 1, 3, 1, 2, 1, 4, 1], axis=0)
    z_other = rng.normal(size=(11, 3))
    assert discrete_frechet_distance(x_base, y_reparam) == pytest.approx(0.0, abs=1e-12)
    assert discrete_frechet_distance(x_base, z_other) == pytest.approx(
        discrete_frechet_distance(y_reparam, z_other), abs=1e-12
    )

    shifted = x_base + np.array([3.0, -4.0, 12.0])
    assert discrete_frechet_distance(shifted, x_base) == pytest.approx(13.0)
    align_zero = discrete_frechet_alignment(shifted, x_base, zero_start=True)
    assert align_zero.distance == pytest.approx(0.0, abs=1e-12)
    assert discrete_frechet_distance(shifted, x_base, zero_start=True) == pytest.approx(0.0, abs=1e-12)
    assert align_zero.coupling.shape == (x_base.shape[0], 2)


def test_input_validation_errors() -> None:
    valid = np.ones((6, 3))

    for bad in [np.empty((0,)), np.empty((0, 3)), np.empty((6, 0)), np.array(1.0), np.ones((2, 3, 4))]:
        with pytest.raises(ValueError):
            discrete_frechet_distance(bad, valid)
        with pytest.raises(ValueError):
            discrete_frechet_alignment(valid, bad)

    with pytest.raises(ValueError, match="dimension mismatch"):
        discrete_frechet_distance(np.ones((6, 3)), np.ones((6, 2)))
    with pytest.raises(ValueError, match="dimension mismatch"):
        discrete_frechet_alignment(np.ones((6,)), np.ones((6, 2)))

    for non_finite in [np.nan, np.inf, -np.inf]:
        corrupted = valid.copy()
        corrupted[2, 1] = non_finite
        with pytest.raises(ValueError, match="finite"):
            discrete_frechet_distance(corrupted, valid, zero_start=True)
        with pytest.raises(ValueError, match="finite"):
            discrete_frechet_alignment(valid, corrupted)

    with pytest.raises(ValueError, match="non-empty"):
        compare_rollout_trajectories({}, {})
    with pytest.raises(ValueError, match="keys must match"):
        compare_rollout_trajectories({"qpos": valid, "qvel": valid}, {"qpos": valid, "site_rpos": valid})
    with pytest.raises(ValueError, match="site_rpos"):
        compare_rollout_trajectories({"site_rpos": np.ones((6, 3))}, {"site_rpos": np.ones((6, 4))})
    with pytest.raises(TypeError, match="single string"):
        compare_rollout_trajectories({"qpos": valid}, {"qpos": valid}, zero_start_keys="qpos")
    with pytest.raises(ValueError, match="unknown quantities"):
        compare_rollout_trajectories({"qpos": valid}, {"qpos": valid}, zero_start_keys=("qpos_typo",))


@requires_tslearn
def test_compare_rollout_trajectories_equal_and_unequal_lengths() -> None:
    t_eq = np.linspace(0.0, 1.0, 60)
    ref_eq = {
        "qpos": np.column_stack([np.sin(2.0 * np.pi * t_eq), 0.5 * np.cos(t_eq)]),
        "site_rpos": np.column_stack([t_eq, 0.2 * t_eq**2, np.zeros_like(t_eq)]),
        "qvel": 2.0 * np.pi * np.cos(2.0 * np.pi * t_eq),
    }
    rollout_eq = {
        "qpos": ref_eq["qpos"] + np.array([0.1, 0.0]),
        "site_rpos": ref_eq["site_rpos"] + np.array([5.0, -3.0, 1.5]),
        "qvel": ref_eq["qvel"].copy(),
    }

    def terminal_gap(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.linalg.norm(a[-1] - b[-1]))

    res_eq = compare_rollout_trajectories(
        rollout_eq,
        ref_eq,
        zero_start_keys=("site_rpos",),
        custom_measures={"terminal_gap": terminal_gap, "dtw": dtw_distance},
    )

    assert list(res_eq) == ["qpos", "site_rpos", "qvel"]
    assert isinstance(res_eq["qpos"], EntityTrajectoryMetrics)
    assert res_eq["qpos"].euclidean_mean == pytest.approx(0.1)
    assert res_eq["qpos"].interpolated_euclidean_mean == res_eq["qpos"].euclidean_mean
    assert res_eq["qpos"].discrete_frechet == pytest.approx(0.1)
    assert res_eq["qpos"].extra["terminal_gap"] == pytest.approx(0.1)

    # Zero-starting site_rpos cancels a pure translation in every measure.
    for value in (
        res_eq["site_rpos"].euclidean_mean,
        res_eq["site_rpos"].interpolated_euclidean_mean,
        res_eq["site_rpos"].discrete_frechet,
        res_eq["site_rpos"].extra["terminal_gap"],
        res_eq["site_rpos"].extra["dtw"],
    ):
        assert value == pytest.approx(0.0, abs=1e-12)
    assert res_eq["qvel"].discrete_frechet == pytest.approx(0.0, abs=1e-12)

    # Unequal horizons (T1 = 95 vs T2 = 60) and a single-sample rollout.
    t_roll = np.linspace(0.0, 1.0, 95)
    rollout_uneq = {
        "qpos": np.column_stack([np.sin(2.0 * np.pi * t_roll), 0.5 * np.cos(t_roll)]),
        "site_rpos": np.array([[2.0, 2.0, 2.0]]),
        "qvel": 2.0 * np.pi * np.cos(2.0 * np.pi * t_roll),
    }
    res_uneq = compare_rollout_trajectories(
        rollout_uneq,
        ref_eq,
        zero_start_keys=("site_rpos",),
        custom_measures={"terminal_gap": terminal_gap},
    )
    for key in ("qpos", "site_rpos", "qvel"):
        assert np.isnan(res_uneq[key].euclidean_mean)
        assert np.isfinite(res_uneq[key].interpolated_euclidean_mean)
        assert np.isfinite(res_uneq[key].discrete_frechet)

    assert res_uneq["qpos"].interpolated_euclidean_mean < 5e-4
    assert res_uneq["qpos"].discrete_frechet < 0.06
    # A zero-started single sample sits at the origin, where the zero-started reference starts.
    expected_rpos_norms = np.linalg.norm(ref_eq["site_rpos"] - ref_eq["site_rpos"][:1], axis=-1)
    assert res_uneq["site_rpos"].interpolated_euclidean_mean == pytest.approx(float(np.mean(expected_rpos_norms)))
    assert res_uneq["site_rpos"].discrete_frechet == pytest.approx(float(np.max(expected_rpos_norms)))


@requires_tslearn
def test_dtw_alignment_time_warped_reaches_and_sakoe_chiba_band() -> None:
    fast = _min_jerk_reach(amplitude=0.30, duration=0.40, dt=0.01)
    slow = _min_jerk_reach(amplitude=0.30, duration=0.80, dt=0.01)

    assert dtw_distance(fast, fast) == pytest.approx(0.0, abs=1e-12)

    align = dtw_alignment(fast, slow)
    assert isinstance(align, DTWAlignment)
    assert tuple(align.path[0]) == (0, 0)
    assert tuple(align.path[-1]) == (len(fast) - 1, len(slow) - 1)
    steps = np.diff(align.path, axis=0)
    assert np.all((steps >= 0) & (steps <= 1)) and np.all(steps.sum(axis=1) >= 1)
    # The reported cost is the sum of per-step Euclidean distances along the path.
    step_cost = np.linalg.norm(fast[align.path[:, 0]] - slow[align.path[:, 1]], axis=1)
    assert align.total_cost == pytest.approx(step_cost.sum(), rel=1e-9)
    # The unconstrained path is optimal: same cost as a brute-force dynamic program.
    rng = np.random.default_rng(5)
    for t1, t2 in [(1, 7), (9, 4), (23, 31)]:
        x, y = rng.normal(size=(t1, 3)), rng.normal(size=(t2, 3))
        assert dtw_distance(x, y, normalize=False) == pytest.approx(_naive_dtw_cost(x, y), rel=1e-12)
    # With unequal lengths, the band matches the masked brute force, and it binds in at least one case.
    band_binds = []
    for t1, t2, radius in [(9, 5, 0), (25, 40, 1), (40, 30, 2)]:
        x, y = rng.normal(size=(t1, 2)), rng.normal(size=(t2, 2))
        banded = _naive_dtw_cost(x, y, radius)
        assert dtw_distance(x, y, window=radius, normalize=False) == pytest.approx(banded, rel=1e-12)
        band_binds.append(banded > _naive_dtw_cost(x, y) + 1e-9)
    assert any(band_binds)

    # A time-stretched copy of the same path is close; a spatially shifted one is not.
    shifted = slow + np.array([0.0, 0.20, 0.0])
    assert align.normalized_distance < 0.01
    assert dtw_distance(fast, shifted) > 0.18
    assert dtw_distance(fast, shifted, zero_start=True) == pytest.approx(align.normalized_distance, abs=1e-12)

    # A band can only remove paths, so the accumulated cost cannot decrease.
    assert dtw_distance(fast, slow, window=10, normalize=False) >= align.total_cost - 1e-12
    # Zero radius on equal lengths reduces DTW to the lockstep Euclidean sum.
    delayed = np.concatenate([np.repeat(slow[:1], 5, axis=0), slow[:-5]])
    lockstep = np.linalg.norm(slow - delayed, axis=1).sum()
    assert dtw_distance(slow, delayed, window=0, normalize=False) == pytest.approx(lockstep, rel=1e-9)
    assert dtw_distance(slow, delayed, window=1, normalize=False) < lockstep

    with pytest.raises(ValueError, match="non-negative"):
        dtw_distance(fast, slow, window=-1)
    with pytest.raises(TypeError):
        dtw_distance(fast, slow, window=2.9)


def test_frechet_and_dtw_name_the_analysis_extra_without_tslearn(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "tslearn", None)
    with pytest.raises(ImportError, match=r"mm-evalkit\[analysis\]"):
        discrete_frechet_distance(np.zeros((3, 2)), np.ones((4, 2)))
    with pytest.raises(ImportError, match=r"mm-evalkit\[analysis\]"):
        dtw_distance(np.zeros((3, 2)), np.ones((4, 2)))
    with pytest.raises(ImportError, match=r"mm-evalkit\[analysis\]"):
        compare_rollout_trajectories({"qpos": np.zeros((3, 2))}, {"qpos": np.ones((4, 2))})
    # Invalid input is reported before the missing extra.
    with pytest.raises(ValueError, match="qpos"):
        compare_rollout_trajectories({"qpos": np.ones((2, 3, 4))}, {"qpos": np.ones((2, 3))})
