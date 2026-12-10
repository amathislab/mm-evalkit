"""Paired energy-distance test and dispersion ratio on synthetic samples."""

import numpy as np
import pytest
from scipy.spatial.distance import cdist
from scipy.stats import permutation_test

from mm_evalkit.stats.distribution_tests import (
    MIN_SUBJECTS,
    dispersion_ratio,
    dispersion_ratio_interval,
    energy_test,
    standardize_channels,
)

REPS = 199


def _sample(n=12, p=30, shift=0.0, scale=1.0, seed=0):
    return np.random.default_rng(seed).normal(size=(n, p)) * scale + shift


def _shared_subject_effect(n=15, p=40, shift=0.3, seed=0):
    """Strong subject effect shared by both samples and a small consistent shift."""
    rng = np.random.default_rng(seed)
    subject = rng.normal(scale=5.0, size=(n, p))
    return subject + rng.normal(scale=0.3, size=(n, p)), subject + shift + rng.normal(scale=0.3, size=(n, p))


def _unpaired_p(x, y, reps=999, seed=0):
    pooled = np.vstack([x, y])
    distances = cdist(pooled, pooled)
    n = len(x)

    def energy(a, b):
        return 2 * distances[np.ix_(a, b)].mean() - distances[np.ix_(a, a)].mean() - distances[np.ix_(b, b)].mean()

    return permutation_test(
        (np.arange(n), np.arange(n, 2 * n)),
        energy,
        permutation_type="independent",
        alternative="greater",
        n_resamples=reps,
        rng=np.random.default_rng(seed),
    ).pvalue


def test_shifted_distribution_is_detected():
    result = energy_test(_sample(seed=0), _sample(shift=1.0, seed=1), reps=REPS)
    assert result.p <= 0.01
    assert result.statistic > 0


def test_same_distribution_is_not_flagged():
    assert energy_test(_sample(seed=0), _sample(seed=1), reps=REPS).p > 0.05


def test_p_is_reproducible_for_a_fixed_seed():
    x, y = _sample(n=25, seed=0), _sample(n=25, shift=0.3, seed=1)
    first = energy_test(x, y, reps=REPS, seed=3)
    assert first == energy_test(x, y, reps=REPS, seed=3)
    assert first.p * (REPS + 1) == pytest.approx(round(first.p * (REPS + 1)))


def test_minimum_p_with_seven_subjects_is_two_to_the_minus_six_by_exact_enumeration():
    x = _sample(n=MIN_SUBJECTS, seed=0)
    assert MIN_SUBJECTS == 7
    assert energy_test(x, x + 50.0, reps=1000).p == 2**-6
    assert 2**-6 < 0.025
    assert energy_test(x[:6], x[:6] + 50.0, reps=1000).p == 2**-5


def test_pairing_detects_a_small_consistent_shift_that_the_unpaired_test_misses():
    x, y = _shared_subject_effect()
    assert energy_test(x, y, reps=999, seed=0).p <= 0.01
    assert _unpaired_p(x, y) > 0.2


def test_standardization_makes_the_test_invariant_to_channel_units():
    x, y = _shared_subject_effect(p=40)
    x, y = x.reshape(15, 4, 10), y.reshape(15, 4, 10)
    scaled_x, scaled_y = x.copy(), y.copy()
    scaled_x[:, 0] *= 1000
    scaled_y[:, 0] *= 1000
    first = energy_test(*standardize_channels(x, y)[:2], reps=REPS, seed=1)
    second = energy_test(*standardize_channels(scaled_x, scaled_y)[:2], reps=REPS, seed=1)
    assert first.statistic == pytest.approx(second.statistic)
    assert first.p == second.p


def test_zero_variance_channels_are_dropped():
    x = _sample(n=8, p=30, seed=0).reshape(8, 3, 10)
    y = _sample(n=8, p=30, seed=1).reshape(8, 3, 10)
    x[:, 1], y[:, 1] = 2.0, 2.0
    scaled_x, scaled_y, keep = standardize_channels(x, y)
    assert keep.tolist() == [True, False, True]
    assert scaled_x.shape == scaled_y.shape == (8, 2, 10)


def test_dispersion_ratio_flags_compressed_and_inflated_spread():
    reference = _sample(seed=0)
    center = reference.mean(axis=0)
    assert dispersion_ratio(center + 0.5 * (reference - center), reference) == pytest.approx(0.5)
    assert dispersion_ratio(reference, reference) == pytest.approx(1.0)
    assert dispersion_ratio(center + 2.0 * (reference - center), reference) == pytest.approx(2.0)


def test_interval_needs_ten_subjects_and_contains_the_true_ratio():
    reference = _sample(n=30, seed=0)
    center = reference.mean(axis=0)
    policy = center + 0.5 * (reference - center)
    assert all(np.isnan(dispersion_ratio_interval(policy[:9], reference[:9])))
    low, high = dispersion_ratio_interval(policy[:10], reference[:10], resamples=500)
    assert low <= 0.5 <= high
    assert (low, high) == dispersion_ratio_interval(policy[:10], reference[:10], resamples=500)


def test_degenerate_inputs():
    reference = _sample(seed=0)
    assert np.isnan(dispersion_ratio(reference, np.ones((12, 30))))
    assert np.isnan(dispersion_ratio(reference[:1], reference[:1]))
    bad = reference.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        energy_test(bad, reference)
    with pytest.raises(ValueError, match="equal shapes"):
        energy_test(reference, reference[:5])
