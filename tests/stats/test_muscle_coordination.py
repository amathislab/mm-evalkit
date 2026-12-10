import numpy as np
import pytest

from mm_evalkit.stats.muscle_coordination import (
    coactivation,
    cocontraction_index,
    extract_synergies,
    peak_normalize,
    range_normalize,
    silence_below,
    synergies_for_vaf,
    synergy_similarity,
    vaf_curve,
    variance_accounted_for,
)

T = np.linspace(0.0, 1.0, 100)


def _burst(center, width=0.08):
    return np.exp(-(((T - center) / width) ** 2))


def _planted(seed=0, n_muscles=8):
    """Patterns built from three known synergies."""
    weights = np.random.default_rng(seed).random((n_muscles, 3))
    activations = np.stack([_burst(0.15), _burst(0.5), _burst(0.85)])
    return weights, weights @ activations


def test_cci_is_100_for_identical_and_near_0_for_disjoint_profiles():
    assert cocontraction_index(_burst(0.2), _burst(0.2)) == pytest.approx(100.0)
    assert cocontraction_index(_burst(0.1, 0.03), _burst(0.9, 0.03)) == pytest.approx(0.0, abs=1e-6)


def test_cci_matches_the_shared_area_formula():
    agonist = np.array([1.0, 1.0, 0.0, 0.0])
    antagonist = np.array([0.0, 1.0, 1.0, 0.0])
    # shared area 1, total area 4 -> 2 * 1 / 4
    assert cocontraction_index(agonist, antagonist) == pytest.approx(50.0)


def test_cci_is_symmetric_and_amplitude_free_when_normalized():
    a, b = _burst(0.3), 0.2 * _burst(0.4)
    assert cocontraction_index(a, b) == pytest.approx(cocontraction_index(b, a))
    assert cocontraction_index(5 * a, b) == pytest.approx(cocontraction_index(a, b))
    assert cocontraction_index(a, b, normalize=False) < cocontraction_index(a, b)


def test_cci_is_zero_with_one_silent_profile_and_undefined_with_two():
    assert cocontraction_index(np.zeros(100), _burst(0.5)) == 0.0
    assert np.isnan(cocontraction_index(np.zeros(100), np.zeros(100)))
    assert np.isnan(cocontraction_index(np.full(100, np.nan), _burst(0.5)))


def test_silence_below_zeroes_near_silent_channels_before_normalization():
    profiles = np.stack([_burst(0.2), 0.005 * _burst(0.25)])
    # Peak normalization alone scales the near-silent antagonist to full overlap.
    assert cocontraction_index(*profiles) > 50.0
    floored = silence_below(profiles, 0.01)
    np.testing.assert_array_equal(floored[1], 0.0)
    np.testing.assert_array_equal(floored[0], profiles[0])
    assert cocontraction_index(*floored) == 0.0


def test_coactivation_keeps_the_amplitude_that_the_index_removes():
    a, b = _burst(0.4, 0.2), _burst(0.6, 0.2)
    assert cocontraction_index(0.1 * a, 0.1 * b) == pytest.approx(cocontraction_index(a, b))
    assert coactivation(0.1 * a, 0.1 * b) == pytest.approx(0.1 * coactivation(a, b))
    assert coactivation(a, b) == pytest.approx(np.mean(np.minimum(a, b)))


def test_peak_normalize_clips_negatives_and_marks_silent_channels():
    normalized = peak_normalize(np.array([[-0.2, 1.0, 2.0], [0.0, 0.0, 0.0]]))
    np.testing.assert_allclose(normalized[0], [0.0, 0.5, 1.0])
    assert np.isnan(normalized[1]).all()


def test_planted_synergies_are_recovered():
    weights, patterns = _planted()
    curve = vaf_curve(patterns, 5)
    assert curve[2] > 0.999
    assert np.all(np.diff(curve) > -1e-6)
    assert synergies_for_vaf(curve, 0.999) == 3
    recovered = extract_synergies(patterns, 3)
    assert synergy_similarity(recovered.weights, weights) > 0.99
    np.testing.assert_allclose(recovered.weights @ recovered.activations, patterns, atol=1e-3)


def test_similarity_ignores_synergy_order_and_scale():
    weights, _ = _planted()
    assert synergy_similarity(weights, 3.0 * weights[:, ::-1]) == pytest.approx(1.0)


def test_vaf_uses_the_uncentered_total_sum_of_squares():
    data = np.array([[1.0, 1.0], [1.0, 1.0]])
    assert variance_accounted_for(data, np.zeros_like(data)) == pytest.approx(0.0)
    assert variance_accounted_for(data, data) == pytest.approx(1.0)
    assert variance_accounted_for(data, 0.5 * data) == pytest.approx(0.75)


def test_an_unreached_threshold_has_no_count():
    assert synergies_for_vaf([0.5, 0.7], 0.9) is None


def test_synergy_extraction_rejects_invalid_patterns():
    with pytest.raises(ValueError, match="non-negative"):
        extract_synergies(np.array([[1.0, -1.0], [1.0, 1.0]]), 1)
    with pytest.raises(ValueError, match="between 1 and"):
        extract_synergies(np.ones((2, 5)), 3)


def _gaussian(center, sd=0.08, n=100):
    phase = np.linspace(0.0, 1.0, n)
    return np.exp(-0.5 * ((phase - center) / sd) ** 2)


def test_range_normalization_removes_an_envelope_floor_that_peak_normalization_counts():
    agonist, antagonist = _gaussian(0.3), _gaussian(0.7)
    clean = cocontraction_index(agonist, antagonist)
    cycles = np.stack([np.stack([agonist + 0.05, antagonist + 0.05])] * 3)
    (scaled,) = range_normalize([cycles])
    assert cocontraction_index(cycles[0, 0], cycles[0, 1]) == pytest.approx(21.1, abs=0.1)
    assert cocontraction_index(scaled[0, 0], scaled[0, 1], normalize=False) == pytest.approx(clean)
    assert clean == pytest.approx(1.2, abs=0.1)


def test_range_normalization_keeps_amplitude_differences_between_trials():
    burst = _gaussian(0.5)[None, None, :]
    weak, strong = 0.5 * np.repeat(burst, 2, axis=0), np.repeat(burst, 2, axis=0)
    scaled_weak, scaled_strong = range_normalize([weak, strong])
    assert scaled_strong.max() == pytest.approx(1.0)
    assert scaled_weak.max() == pytest.approx(0.5, abs=1e-3)


def test_range_normalization_silences_flat_and_sub_floor_channels():
    burst = _gaussian(0.5)
    cycles = np.stack([np.stack([burst, np.full_like(burst, 0.3), 0.005 * burst])] * 2)
    (scaled,) = range_normalize([cycles], absolute_floor=0.01)
    assert scaled[:, 0].max() == pytest.approx(1.0)
    assert not scaled[:, 1].any() and not scaled[:, 2].any()
    with pytest.raises(ValueError):
        range_normalize([burst])
