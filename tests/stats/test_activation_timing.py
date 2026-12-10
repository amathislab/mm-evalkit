"""On/off patterns and overlap metrics on synthetic profiles."""

import numpy as np
import pytest
from sklearn.metrics import jaccard_score

from mm_evalkit.stats.activation_timing import (
    ACTIVATION_THRESHOLD,
    MIN_DURATION_SAMPLES,
    activation_pattern,
    activation_patterns,
    duty_cycle,
    jaccard,
    pairwise_jaccard,
)


def _profile(*spans, base=0.0):
    x = np.full(100, base)
    for start, stop in spans:
        x[start:stop] = 1.0
    return x


def _on(pattern):
    return np.flatnonzero(pattern)


def test_threshold_is_applied_to_the_peak_normalized_amplitude():
    x = np.zeros(100)
    x[20:40] = 0.21
    x[60:80] = 0.19
    x[50] = 1.0
    pattern = activation_pattern(x)
    assert ACTIVATION_THRESHOLD == 0.2
    assert pattern[20:40].all()
    assert not pattern[60:80].any()


def test_bursts_shorter_than_the_minimum_duration_are_removed():
    short = MIN_DURATION_SAMPLES - 1
    pattern = activation_pattern(_profile((10, 10 + short), (50, 70)))
    assert not pattern[10 : 10 + short].any()
    assert pattern[50:70].all()
    assert pattern.sum() == 20
    assert activation_pattern(_profile((10, 10 + MIN_DURATION_SAMPLES))).sum() == MIN_DURATION_SAMPLES


def test_gaps_shorter_than_the_minimum_duration_are_filled():
    pattern = activation_pattern(_profile((10, 30), (33, 50)))
    assert _on(pattern).tolist() == list(range(10, 50))


def test_a_phase_wrapping_around_the_cycle_boundary_stays_one_phase():
    pattern = activation_pattern(_profile((0, 10), (90, 100)))
    assert pattern.sum() == 20
    assert pattern[:10].all() and pattern[90:].all()
    assert activation_pattern(_profile((0, 3), (97, 100))).sum() == 6


def test_all_active_and_all_inactive_profiles():
    assert activation_pattern(np.ones(100)).all()
    assert not activation_pattern(np.zeros(100)).any()


def test_silent_and_undefined_channels():
    profiles = np.stack([_profile((10, 30)), np.zeros(100), np.where(np.arange(100) == 3, np.nan, 1.0)])
    patterns = activation_patterns(profiles)
    assert patterns[0].sum() == 20
    assert (patterns[1] == 0).all()
    assert np.isnan(patterns[2]).all()
    assert duty_cycle(patterns[1]) == 0.0
    assert np.isnan(duty_cycle(patterns[2]))
    assert np.isnan(jaccard(patterns[1], patterns[1]))
    assert jaccard(patterns[1], patterns[0]) == 0.0
    assert np.isnan(jaccard(patterns[2], patterns[0]))


def test_amplitude_scale_does_not_change_the_pattern():
    x = _profile((10, 30)) * 0.5 + 0.01
    assert np.array_equal(activation_patterns(x[None] * 7.0), activation_patterns(x[None]))


def test_identical_patterns_give_jaccard_one():
    pattern = activation_pattern(_profile((10, 40)))
    assert jaccard(pattern, pattern) == 1.0


def test_a_phase_shift_lowers_jaccard_and_keeps_the_duty_cycle():
    base = activation_patterns(_profile((10, 40))[None])[0]
    shifted = np.roll(base, 20)
    assert duty_cycle(shifted) == duty_cycle(base) == 30.0
    assert jaccard(base, shifted) == pytest.approx(10 / 50)
    assert jaccard(base, np.roll(base, 50)) == 0.0


def test_jaccard_matches_sklearn_and_the_pairwise_matrix():
    rng = np.random.default_rng(0)
    patterns = (rng.random((6, 100)) > 0.6).astype(float)
    patterns[4] = 0.0
    patterns[5] = np.nan
    matrix = pairwise_jaccard(patterns)
    for i in range(3):
        for j in range(3):
            expected = jaccard_score(patterns[i] > 0.5, patterns[j] > 0.5)
            assert jaccard(patterns[i], patterns[j]) == pytest.approx(expected)
            assert matrix[i, j] == pytest.approx(expected)
    assert np.isnan(matrix[4, 4])
    assert matrix[4, 0] == 0.0
    assert np.isnan(matrix[5]).all() and np.isnan(matrix[:, 5]).all()
    np.testing.assert_allclose(matrix, matrix.T, equal_nan=True)


def test_profiles_need_two_dimensions():
    with pytest.raises(ValueError, match="channels, samples"):
        activation_patterns(np.ones(100))
