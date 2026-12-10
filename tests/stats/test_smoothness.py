import numpy as np
import pytest

from mm_evalkit.stats.smoothness import (
    joint_space_smoothness,
    log_dimensionless_jerk,
    segment_smoothness,
    spectral_arc_length,
)

FS = 100.0


def _minimum_jerk(n=101):
    tau = np.linspace(0.0, 1.0, n)
    return 10 * tau**3 - 15 * tau**4 + 6 * tau**5


def _two_joint(position):
    return np.column_stack([position, 0.5 * position])


def test_monalysa_reproduces_the_published_gaussian_values():
    t = np.arange(-1, 1, 0.01)
    speed = np.exp(-5 * t**2)
    assert spectral_arc_length(speed, FS) == pytest.approx(-1.41403, abs=1e-5)
    assert log_dimensionless_jerk(speed, FS) == pytest.approx(-5.81636, abs=1e-5)


def test_tremor_lowers_both_scores():
    smooth = _minimum_jerk()
    tremor = smooth + 0.01 * np.sin(2 * np.pi * 8.0 * np.linspace(0.0, 1.0, smooth.size))
    clean = joint_space_smoothness(_two_joint(smooth), FS)
    noisy = joint_space_smoothness(_two_joint(tremor), FS)
    assert noisy.sparc < clean.sparc - 0.3
    assert noisy.ldlj < clean.ldlj - 3.0


def test_scores_ignore_amplitude_and_angle_unit():
    trajectory = _two_joint(_minimum_jerk())
    reference = joint_space_smoothness(trajectory, FS)
    assert joint_space_smoothness(np.rad2deg(trajectory), FS) == pytest.approx(reference)
    assert joint_space_smoothness(7.0 * trajectory, FS) == pytest.approx(reference)


def test_ldlj_ignores_duration():
    trajectory = _two_joint(_minimum_jerk())
    # The fixed 10 Hz low-pass acts on a different share of the spectrum at each rate.
    slow = joint_space_smoothness(trajectory, 50.0).ldlj
    assert slow == pytest.approx(joint_space_smoothness(trajectory, FS).ldlj, rel=1e-2)


def _sinusoid_periods(n_periods=3, period_s=2.0, fs=FS):
    """Sinusoid that starts at a position peak, with ``n`` samples per period."""
    n = round(period_s * fs)
    t = np.arange(n_periods * n) / fs + period_s / 4
    return np.deg2rad(30.0) * np.sin(2 * np.pi * t / period_s)[:, None], n


def test_segments_are_cut_from_the_whole_trajectory_velocity():
    # One period cut at its position peaks: LDLJ = -ln((2 pi)^4 / 2) analytically.
    angles, n = _sinusoid_periods()
    analytic = -np.log((2 * np.pi) ** 4 / 2)
    (middle,) = segment_smoothness(angles, FS, [(n, 2 * n)])
    assert middle.ldlj == pytest.approx(analytic, abs=0.01)
    # Differentiating the segment alone uses one-sided edge differences.
    assert joint_space_smoothness(angles[n : 2 * n], FS).ldlj < analytic - 1.0


def test_the_low_pass_filter_suppresses_measurement_noise():
    angles, n = _sinusoid_periods()
    noisy = angles + np.deg2rad(0.01) * np.random.default_rng(1).normal(size=angles.shape)
    (clean,) = segment_smoothness(angles, FS, [(n, 2 * n)])
    (filtered,) = segment_smoothness(noisy, FS, [(n, 2 * n)])
    assert filtered.ldlj == pytest.approx(clean.ldlj, abs=0.5)
    unfiltered = log_dimensionless_jerk(np.gradient(noisy, 1 / FS, axis=0)[n : 2 * n], FS)
    assert unfiltered < clean.ldlj - 3.0


def test_segments_shorter_than_three_samples_have_no_score():
    angles, _ = _sinusoid_periods()
    assert segment_smoothness(angles, FS, [(0, 2)]) == [None]


def test_a_still_trajectory_has_no_defined_smoothness():
    scores = joint_space_smoothness(np.ones((50, 3)), FS)
    assert np.isnan(scores.sparc) and np.isnan(scores.ldlj)


@pytest.mark.parametrize(
    ("angles", "fs", "message"),
    [
        (np.ones((2, 1)), FS, "at least 3 samples"),
        (np.array([0.0, np.nan, 1.0]), FS, "finite"),
        (np.ones((5, 1)), 0.0, "fs must be"),
    ],
)
def test_invalid_trajectories_are_rejected(angles, fs, message):
    with pytest.raises(ValueError, match=message):
        joint_space_smoothness(angles, fs)


def test_sparc_rejects_negative_speed():
    with pytest.raises(ValueError, match="non-negative"):
        spectral_arc_length(np.array([0.0, -1.0, 1.0]), FS)


def test_segments_crossing_missing_samples_have_no_score():
    angles, n = _sinusoid_periods()
    angles = angles.copy()
    angles[n + 10] = np.nan
    first, second, third = segment_smoothness(angles, FS, [(0, n), (n, 2 * n), (2 * n, 3 * n)])
    assert second is None
    assert first is not None and third is not None
    assert np.isfinite(third.ldlj)
