"""RSA noise ceiling and bootstrap intervals against the repository's own RSA."""

import numpy as np
import pytest
import rsatoolbox
from scipy.stats import ttest_1samp

from mm_evalkit.stats import rsa_inference as ri
from mm_evalkit.stats.rsa import compute_rsm, rsa

N_BOOT = 30


def _rsms(n_subjects=8, n_muscles=6, seed=0):
    rng = np.random.default_rng(seed)
    shared = rng.normal(size=(n_muscles, 50))
    return [compute_rsm(shared + rng.normal(size=shared.shape)) for _ in range(n_subjects)], shared


def _vectors(rsms):
    return np.array([ri.rsm_to_rdm_vector(r) for r in rsms])


def test_point_evaluation_equals_mean_repo_spearman():
    rsms, shared = _rsms()
    model = compute_rsm(shared + 0.3 * np.random.default_rng(1).normal(size=shared.shape))
    scores = ri.model_scores(ri.rsm_to_rdm_vector(model), _vectors(rsms))
    expected = [rsa(model, rsm)[0] for rsm in rsms]
    np.testing.assert_allclose(scores, expected, atol=1e-10)
    interval = ri.model_interval(ri.rsm_to_rdm_vector(model), _vectors(rsms))
    assert interval.estimate == pytest.approx(np.mean(expected))
    assert interval.ci_low <= interval.ci_high


def test_noise_ceiling_is_ordered():
    rsms, _ = _rsms()
    lower, upper = ri.noise_ceiling(_vectors(rsms))
    assert 0.0 < lower <= upper <= 1.0


def test_model_interval_is_a_t_interval_of_the_scores():
    rsms, shared = _rsms()
    model = ri.rsm_to_rdm_vector(compute_rsm(shared))
    scores = ri.model_scores(model, _vectors(rsms))
    expected = ttest_1samp(scores, 0.0).confidence_interval(confidence_level=ri.CI_LEVEL)
    interval = ri.model_interval(model, _vectors(rsms))
    assert interval == pytest.approx((scores.mean(), expected.low, expected.high))


def test_non_finite_model_pairs_are_dropped_from_every_subject():
    rsms, shared = _rsms(n_muscles=6)
    model = compute_rsm(shared)
    model[3, 1] = model[1, 3] = np.nan
    scores = ri.model_scores(ri.rsm_to_rdm_vector(model), _vectors(rsms))
    expected = [rsa(model, rsm)[0] for rsm in rsms]
    np.testing.assert_allclose(scores, expected, atol=1e-10)


def test_constant_or_all_nan_models_are_unscorable():
    rsms, _ = _rsms()
    vectors = _vectors(rsms)
    assert ri.model_scores(np.full(vectors.shape[1], 0.5), vectors) is None
    assert ri.model_interval(np.full(vectors.shape[1], np.nan), vectors) == ri.NAN_INTERVAL


def test_invalid_subject_rdms_are_flagged():
    rsms, _ = _rsms()
    rsms[0][2, 1] = rsms[0][1, 2] = np.nan
    rsms[1] = np.eye(6)
    mask = ri.valid_rdm_mask(_vectors(rsms))
    assert not mask[0]
    assert not mask[1]
    assert mask[2:].all()


def test_t_interval_matches_scipy_and_needs_three_values():
    values = [0.2, 0.4, 0.5, np.nan, 0.7, 0.9]
    finite = np.array([0.2, 0.4, 0.5, 0.7, 0.9])
    expected = ttest_1samp(finite, 0.0).confidence_interval(confidence_level=0.95)
    assert ri.t_interval(values) == pytest.approx((0.54, expected.low, expected.high))
    two = ri.t_interval([0.5, 0.7, np.nan])
    assert two.estimate == pytest.approx(0.6)
    assert np.isnan(two.ci_low)
    assert np.isnan(ri.t_interval([]).estimate)


def _joint_case(n=20, muscles=11, policy_noise=3.0, seed=0):
    rng = np.random.default_rng(seed)
    shared = rng.normal(size=(muscles, 100))
    policy = shared + 0.8 * rng.normal(size=shared.shape)
    vectors = np.array(
        [ri.rsm_to_rdm_vector(compute_rsm(shared + 1.5 * rng.normal(size=shared.shape))) for _ in range(n)]
    )
    profiles = np.array([policy + policy_noise * rng.normal(size=shared.shape) for _ in range(n)])
    estimate = ri.model_scores(ri.rsm_to_rdm_vector(compute_rsm(profiles.mean(axis=0))), vectors).mean()
    return profiles, vectors, estimate


def test_joint_bootstrap_is_wider_than_the_fixed_model_interval():
    profiles, vectors, estimate = _joint_case()
    joint = ri.joint_bootstrap_interval(profiles, vectors, estimate=estimate, n_bootstrap=100)
    fixed = ri.model_interval(ri.rsm_to_rdm_vector(compute_rsm(profiles.mean(axis=0))), vectors)
    assert joint.estimate == fixed.estimate == pytest.approx(estimate)
    assert joint.ci_high - joint.ci_low > fixed.ci_high - fixed.ci_low


def test_joint_bootstrap_is_reproducible_and_leaves_the_global_rng_alone():
    profiles, vectors, estimate = _joint_case(n=12)
    np.random.seed(123)
    state = np.random.get_state()
    first = ri.joint_bootstrap_interval(profiles, vectors, estimate=estimate, n_bootstrap=N_BOOT)
    after = np.random.get_state()
    assert after[0] == state[0]
    np.testing.assert_array_equal(after[1], state[1])
    assert first == ri.joint_bootstrap_interval(profiles, vectors, estimate=estimate, n_bootstrap=N_BOOT)


def test_joint_bootstrap_gives_no_interval_below_the_subject_minimum():
    profiles, vectors, estimate = _joint_case(n=ri.MIN_BOOTSTRAP_SUBJECTS - 1)
    interval = ri.joint_bootstrap_interval(profiles, vectors, estimate=estimate, n_bootstrap=N_BOOT)
    assert interval.estimate == pytest.approx(estimate)
    assert np.isnan(interval.ci_low) and np.isnan(interval.ci_high)


def test_restricted_ceiling_bounds_a_policy_with_a_silent_muscle():
    rng = np.random.default_rng(11)
    shared = rng.normal(size=(6, 60))
    vectors = np.array([ri.rsm_to_rdm_vector(compute_rsm(shared + rng.normal(size=shared.shape))) for _ in range(8)])
    silent = shared.copy()
    silent[2] = 0.0
    model = ri.rsm_to_rdm_vector(compute_rsm(silent))
    assert np.isnan(model).sum() == 5
    score = ri.model_scores(model, vectors).mean()
    assert score > ri.noise_ceiling(vectors)[1]
    lower, upper = ri.restricted_noise_ceiling(model, vectors)
    assert lower <= score <= upper
    assert ri.restricted_noise_ceiling(np.full(vectors.shape[1], np.nan), vectors) is None


def test_vector_order_equals_rsatoolbox_rdms_of_the_square_matrix():
    rsm = compute_rsm(np.random.default_rng(0).normal(size=(6, 40)))
    rdms = rsatoolbox.rdm.RDMs((1.0 - rsm)[None], dissimilarity_measure="correlation")
    np.testing.assert_allclose(ri.rsm_to_rdm_vector(rsm), rdms.get_vectors()[0])


def test_rsm_to_rdm_vector_rejects_non_square_input():
    with pytest.raises(ValueError, match="square"):
        ri.rsm_to_rdm_vector(np.zeros((3, 4)))
