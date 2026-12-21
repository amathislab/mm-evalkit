"""Cluster permutation tests on synthetic difference curves."""

import numpy as np
import pytest

from mm_evalkit.stats.curve_tests import (
    cluster_test,
    covered_fraction,
    is_testable,
    min_attainable_p,
    ring_adjacency,
)

N_PERMUTATIONS = 200


def _noise(n=10, points=100, seed=0):
    return np.random.default_rng(seed).normal(size=(n, points))


def test_planted_cluster_is_located():
    data = _noise()
    data[:, 30:50] += 2.0
    clusters = cluster_test(data, n_permutations=N_PERMUTATIONS)
    best = min(clusters, key=lambda c: c.p)
    assert best.p < 0.05
    assert 28 <= best.start <= 32
    assert 48 <= best.end <= 51
    assert best.t_mass > 0


def test_negative_cluster_has_negative_mass():
    data = _noise()
    data[:, 60:80] -= 2.0
    best = min(cluster_test(data, n_permutations=N_PERMUTATIONS), key=lambda c: c.p)
    assert best.p < 0.05
    assert best.t_mass < 0


def test_null_data_has_no_significant_cluster():
    clusters = cluster_test(_noise(seed=1), n_permutations=N_PERMUTATIONS)
    assert all(cluster.p >= 0.05 for cluster in clusters)


def test_result_is_reproducible():
    data = _noise()
    data[:, 10:20] += 1.5
    assert cluster_test(data, n_permutations=N_PERMUTATIONS) == cluster_test(data, n_permutations=N_PERMUTATIONS)


def test_a_deviation_across_the_cycle_boundary_is_one_wrapping_cluster():
    data = _noise()
    data[:, :10] += 3.0
    data[:, 90:] += 3.0
    clusters = cluster_test(data, n_permutations=N_PERMUTATIONS)
    significant = [c for c in clusters if c.p < 0.05]
    assert [(c.start, c.end) for c in significant] == [(90, 9)]
    assert significant[0].end < significant[0].start


def test_ring_adjacency_joins_the_last_and_first_point():
    adjacency = ring_adjacency(100).toarray()
    assert adjacency[99, 0] == adjacency[0, 99] == 1
    assert adjacency.sum() == 200
    assert (adjacency == adjacency.T).all()


def test_zero_variance_point_is_excluded_without_dropping_the_channel():
    data = _noise()
    data[:, 30:50] += 2.0
    data[:, 70] = 1.0
    assert is_testable(data)
    best = min(cluster_test(data, n_permutations=N_PERMUTATIONS), key=lambda c: c.p)
    assert best.p < 0.05
    assert 28 <= best.start <= 32


def test_a_curve_with_zero_variance_everywhere_is_untestable():
    assert not is_testable(np.ones((8, 100)))
    assert not is_testable(_noise(n=3))


def test_minimum_attainable_p_follows_the_exact_test_switch():
    assert [min_attainable_p(n, 1000) for n in (6, 10)] == [2.0**-5, 2.0**-9]
    assert min_attainable_p(11, 1000) == 0.001
    assert min_attainable_p(30, 1000) == 0.001


def test_edge_cases_give_no_clusters_or_errors():
    assert cluster_test(_noise(n=2), n_permutations=N_PERMUTATIONS) == []
    assert cluster_test(np.ones((6, 100)), n_permutations=N_PERMUTATIONS) == []
    bad = _noise()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        cluster_test(bad)
    with pytest.raises(ValueError, match="shape"):
        cluster_test(np.zeros(5))


def test_no_threshold_crossing_returns_empty_list():
    data = _noise(seed=3) * 0.0 + np.linspace(-1, 1, 10)[:, None] * np.ones(100)
    assert cluster_test(data, n_permutations=N_PERMUTATIONS) == []


def test_covered_fraction_merges_overlapping_spans():
    assert covered_fraction([(0, 9), (5, 19)], 100) == pytest.approx(0.2)
    assert covered_fraction([], 100) == 0.0


def test_covered_fraction_handles_wrapping_spans():
    assert covered_fraction([(95, 4)], 100) == pytest.approx(0.1)
    assert covered_fraction([(95, 4), (0, 9)], 100) == pytest.approx(0.15)
