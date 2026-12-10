"""Movement smoothness of joint-space trajectories: SPARC and LDLJ.

Joint-angle RMSE and waveform correlation are computed on cycles that are
averaged over repetitions. Averaging cancels fluctuations that differ between
repetitions, and a low-amplitude, high-frequency oscillation adds little to an
RMSE. Both scores therefore miss jittery or intermittent movement. Human arm
movements follow smooth, minimum-jerk speed profiles (Flash & Hogan, 1985), and
continuous-control policies trained with reinforcement learning can converge to
bang-bang control (Seyde et al., 2021). Biomechanical user models in HCI add jerk
penalties for the same reason (Fischer et al., 2021; Miazga et al., 2026). This
module scores smoothness on single repetitions, before any averaging.

Both measures are computed from the joint-space movement of the evaluated joints:

* **SPARC** (spectral arc length; Balasubramanian et al., 2012, 2015) is the arc
  length of the normalized Fourier magnitude spectrum of the speed profile, up to
  an adaptive cut-off frequency. It is the primary measure because it is
  insensitive to amplitude and duration and robust to measurement noise.
* **LDLJ** (log dimensionless jerk; Hogan & Sternad, 2009; Balasubramanian et
  al., 2015) is ``-ln(T^3 / v_peak^2 * integral |d^2 v / dt^2|^2 dt)`` of the
  angular-velocity vector. It is invariant to amplitude and duration but
  sensitive to measurement noise, so it complements SPARC.

Values closer to zero are smoother for both measures. The speed profile is the
Euclidean norm of the angular-velocity vector, so joints with a larger range of
motion carry more weight. Both measures are invariant to the angle unit.

Preprocessing, in this order:

1. A zero-lag fourth-order Butterworth low-pass filter at :data:`LOWPASS_HZ`
   (10 Hz, the SPARC cut-off) is applied to the whole trajectory with
   ``scipy.signal.sosfiltfilt``. LDLJ amplifies measurement noise: in a test with
   a 0.5 Hz sinusoid sampled at 100 Hz, white noise of 0.01 deg moved LDLJ from
   -6.66 to -12.97, and the filter brought it back to -6.90. Policy and
   reference pass through the same filter, so content above 10 Hz is excluded
   from both measures. SPARC ignores it anyway through its cut-off.
2. The velocity is the central difference of the whole filtered trajectory.
3. Segments, such as gait cycles, are cut from that velocity
   (:func:`segment_smoothness`). Differentiating each segment alone uses
   one-sided differences at its edges, which inflate the jerk. For one period of a
   0.5 Hz sinusoid sampled at 100 Hz and cut at its position peaks, LDLJ was
   -8.46 per segment and -6.66, the analytic value, from the whole-trajectory
   velocity.

SPARC and LDLJ were defined for discrete movements that start and end at rest.
Gait cycles start and end in motion, so both values depend on where a cycle is
cut. Policy and reference are cut at the same frames, which keeps their paired
comparison fair. Absolute values are not comparable with values from discrete
reaching movements.

The computations call ``monalysa``, the movement-analysis library maintained by
the authors of SPARC, and SciPy for the filter.

References
----------
Balasubramanian, S., Melendez-Calderon, A., & Burdet, E. (2012). A robust and
    sensitive metric for quantifying movement smoothness. IEEE Transactions on
    Biomedical Engineering, 59(8), 2126-2136. https://doi.org/10.1109/TBME.2011.2179545
Balasubramanian, S., Melendez-Calderon, A., Roby-Brami, A., & Burdet, E. (2015).
    On the analysis of movement smoothness. Journal of NeuroEngineering and
    Rehabilitation, 12, 112. https://doi.org/10.1186/s12984-015-0090-9
Fischer, F., Bachinski, M., Klar, M., Fleig, A., & Mueller, J. (2021).
    Reinforcement learning control of a biomechanical model of the upper
    extremity. Scientific Reports, 11, 14445. https://doi.org/10.1038/s41598-021-93760-1
Flash, T., & Hogan, N. (1985). The coordination of arm movements: An
    experimentally confirmed mathematical model. Journal of Neuroscience, 5(7),
    1688-1703. https://doi.org/10.1523/JNEUROSCI.05-07-01688.1985
Hogan, N., & Sternad, D. (2009). Sensitivity of smoothness measures to movement
    duration, amplitude, and arrests. Journal of Motor Behavior, 41(6), 529-534.
    https://doi.org/10.3200/35-09-004-RC
Miazga, M. P., Bussmann, H., Oulasvirta, A., & Ebel, P. (2026). Log2Motion:
    Biomechanical motion synthesis from touch logs. CHI 2026.
    https://doi.org/10.1145/3772318.3790773
Seyde, T., Gilitschenski, I., Schwarting, W., Stellato, B., Riedmiller, M.,
    Wulfmeier, M., & Rus, D. (2021). Is bang-bang control all you need? Solving
    continuous control with Bernoulli policies. NeurIPS 2021. arXiv:2111.02552
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
from monalysa.quality.smoothness import log_dimensionless_jerk as _monalysa_ldlj
from monalysa.quality.smoothness import sparc as _monalysa_sparc
from numpy.typing import ArrayLike
from scipy.signal import butter, sosfiltfilt

# Defaults recommended by Balasubramanian et al. (2015) for human movement.
SPARC_PADLEVEL = 4
SPARC_CUTOFF_HZ = 10.0
SPARC_AMPLITUDE_THRESHOLD = 0.05
MIN_SAMPLES = 3
LOWPASS_HZ = SPARC_CUTOFF_HZ
LOWPASS_ORDER = 4
# Peak speeds at or below this value (angle units per second) count as no movement;
# filtering a constant trajectory leaves speeds near 1e-14.
SPEED_TOLERANCE = 1e-9
# Jerk below this fraction of the peak speed counts as zero (a constant-velocity profile).
JERK_TOLERANCE = 1e-9


class SmoothnessScores(NamedTuple):
    """SPARC and LDLJ of one movement; values closer to zero are smoother."""

    sparc: float
    ldlj: float


def _validated_trajectory(angles: ArrayLike, fs: float) -> np.ndarray:
    trajectory = np.asarray(angles, dtype=float)
    if trajectory.ndim == 1:
        trajectory = trajectory[:, None]
    if trajectory.ndim != 2 or trajectory.shape[1] == 0:
        raise ValueError(f"Trajectories must have shape (samples,) or (samples, joints), got {trajectory.shape}.")
    if trajectory.shape[0] < MIN_SAMPLES:
        raise ValueError(f"Smoothness requires at least {MIN_SAMPLES} samples, got {trajectory.shape[0]}.")
    if not np.isfinite(trajectory).all():
        raise ValueError("Trajectories must be finite.")
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError(f"fs must be finite and positive, got {fs!r}.")
    return trajectory


def lowpass(angles: ArrayLike, fs: float, cutoff_hz: float = LOWPASS_HZ) -> np.ndarray:
    """Zero-lag Butterworth low-pass of a ``(samples, joints)`` trajectory.

    The trajectory is returned unchanged when ``cutoff_hz`` is at or above the
    Nyquist frequency. Short trajectories use a shorter edge padding.
    """
    trajectory = _validated_trajectory(angles, fs)
    if cutoff_hz >= fs / 2.0:
        return trajectory
    sos = butter(LOWPASS_ORDER, cutoff_hz, btype="low", fs=fs, output="sos")
    padlen = min(3 * (2 * len(sos) + 1), trajectory.shape[0] - 1)
    return sosfiltfilt(sos, trajectory, axis=0, padlen=padlen)


def joint_velocity(angles: ArrayLike, fs: float, cutoff_hz: float = LOWPASS_HZ) -> np.ndarray:
    """Angular velocity ``(samples, joints)``: low-pass, then central differences."""
    return np.gradient(lowpass(angles, fs, cutoff_hz), 1.0 / fs, axis=0)


def spectral_arc_length(
    speed: ArrayLike,
    fs: float,
    *,
    padlevel: int = SPARC_PADLEVEL,
    cutoff_hz: float = SPARC_CUTOFF_HZ,
    amplitude_threshold: float = SPARC_AMPLITUDE_THRESHOLD,
) -> float:
    """SPARC of a non-negative speed profile; ``NaN`` when nothing moves (:data:`SPEED_TOLERANCE`)."""
    profile = np.asarray(speed, dtype=float)
    if profile.ndim != 1 or profile.size < MIN_SAMPLES:
        raise ValueError(f"SPARC requires a 1-D speed profile with at least {MIN_SAMPLES} samples.")
    if not np.isfinite(profile).all() or np.any(profile < 0):
        raise ValueError("SPARC requires a finite, non-negative speed profile.")
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError(f"fs must be finite and positive, got {fs!r}.")
    if np.max(profile) <= SPEED_TOLERANCE:
        return float("nan")
    value, _, _ = _monalysa_sparc(profile, fs, padlevel=padlevel, fc=cutoff_hz, amp_th=amplitude_threshold)
    return float(value)


def log_dimensionless_jerk(velocity: ArrayLike, fs: float) -> float:
    """LDLJ of a velocity profile ``(samples,)`` or ``(samples, dims)``.

    ``NaN`` is returned when the peak speed or the jerk is zero within
    :data:`SPEED_TOLERANCE` and :data:`JERK_TOLERANCE`, where the logarithm is
    undefined.
    """
    profile = _validated_trajectory(velocity, fs)
    peak_speed = float(np.max(np.linalg.norm(profile, axis=1)))
    if peak_speed <= SPEED_TOLERANCE:
        return float("nan")
    jerk = np.diff(profile, n=2, axis=0)
    if np.max(np.abs(jerk)) <= JERK_TOLERANCE * peak_speed:
        return float("nan")
    return float(_monalysa_ldlj(profile, fs, data_type="vel"))


def velocity_smoothness(velocity: ArrayLike, fs: float) -> SmoothnessScores:
    """SPARC of the speed and LDLJ of a ``(samples, joints)`` angular-velocity segment."""
    profile = _validated_trajectory(velocity, fs)
    return SmoothnessScores(
        sparc=spectral_arc_length(np.linalg.norm(profile, axis=1), fs),
        ldlj=log_dimensionless_jerk(profile, fs),
    )


def joint_space_smoothness(angles: ArrayLike, fs: float) -> SmoothnessScores:
    """Smoothness of one whole movement given as joint angles ``(samples, joints)``."""
    return velocity_smoothness(joint_velocity(angles, fs), fs)


def _finite_runs(finite: np.ndarray) -> list[tuple[int, int]]:
    """Half-open ``(start, end)`` runs of ``True`` in a boolean vector."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], finite.astype(np.int8), [0]])))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist(), strict=True))


def segment_smoothness(
    angles: ArrayLike, fs: float, segments: Sequence[tuple[int, int]]
) -> list[SmoothnessScores | None]:
    """Smoothness of each half-open ``(start, end)`` segment of one continuous trajectory.

    The velocity is computed once per run of finite samples and then cut, so
    segment edges use central differences. A segment that contains a non-finite
    sample or is shorter than :data:`MIN_SAMPLES` gives ``None``.
    """
    trajectory = np.asarray(angles, dtype=float)
    if trajectory.ndim == 1:
        trajectory = trajectory[:, None]
    if trajectory.ndim != 2:
        raise ValueError(f"Trajectories must have shape (samples,) or (samples, joints), got {trajectory.shape}.")
    results: list[SmoothnessScores | None] = [None] * len(segments)
    for run_start, run_end in _finite_runs(np.isfinite(trajectory).all(axis=1)):
        inside = [
            (i, start, end)
            for i, (start, end) in enumerate(segments)
            if run_start <= start and end <= run_end and end - start >= MIN_SAMPLES
        ]
        if not inside:
            continue
        velocity = joint_velocity(trajectory[run_start:run_end], fs)
        for i, start, end in inside:
            results[i] = velocity_smoothness(velocity[start - run_start : end - run_start], fs)
    return results
