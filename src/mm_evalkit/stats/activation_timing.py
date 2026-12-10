"""Muscle on/off patterns of phase-normalized gait cycles and their overlap.

Why it matters: correlation rewards a similar waveform shape. Clinical gait
analysis reads EMG as onset and cessation times over the gait cycle (Bogey et al.,
1992). A policy can correlate moderately with human EMG and still be active in the
wrong phase. The duty cycle and the Jaccard overlap of the active phases test the
timing directly.

Computation, per channel of a ``(channels, samples)`` cycle:

1. Peak-normalize with :func:`mm_evalkit.stats.muscle_coordination.peak_normalize`.
2. Mark samples above :data:`ACTIVATION_THRESHOLD` (0.2, or 20 % of the
   channel peak) as active with ``neurokit2.signal_binarize``.
3. Treat the cycle as periodic by tiling it three times and keeping the middle
   copy, so an active phase that wraps around heel strike stays one phase.
4. Fill inactive gaps shorter than :data:`MIN_DURATION_SAMPLES` (5 samples, 5 %
   of a 100-point cycle), then delete active bursts shorter than that, with
   ``neurokit2.events_find``.

The duty cycle is the percentage of active samples. The Jaccard index is the
intersection over the union of the two active sets, computed with
``sklearn.metrics.jaccard_score``. It is NaN when both channels are inactive
throughout, because the overlap is undefined for two empty sets.

Parameter choice: the inputs are ensemble averages over cycles. Bogey et al. (1992)
found that onset and cessation times read from the plain ensemble average of
soleus EMG differed from stride-by-stride values, and that an intensity filtered
average, which removes low-intensity and short-duration activity from the ensemble
average, did not. The threshold relative to the peak and the minimum duration
follow that filtering. The threshold depends on the peak, so a single outlier
sample changes the pattern. The threshold of 0.2 and the 5 % minimum duration are
conventions, and the gait workflow also reports 0.1 and 0.3.

Why not ``neurokit2.emg_activation`` (Makowski et al., 2021), version 0.3.0:

* ``duration_min`` is documented in seconds but compared with run lengths in
  samples.
* An active run that touches the first or last sample is dropped, and an
  all-active input returns no activity.
* An active burst that follows a short inactive gap is dropped.
* A threshold above the signal maximum raises ``ValueError``, so a silent
  channel cannot be processed.

The first three make the result wrong for cyclic data, so the same two steps
are built from the underlying ``signal_binarize`` and ``events_find``.

Limitations: the binary pattern ignores amplitude. Muscle activation of a
policy and surface EMG of a human have different amplitude distributions, and a
fixed relative threshold gives them different duty cycles even with equal
timing. Surface EMG has crosstalk and a low-pass envelope that widens bursts.
The rollouts store the muscle activation state, which lags the
commanded excitation through the activation dynamics of the muscle model, so
policy onsets are late relative to the neural command. EMG reflects that command
before the activation delay, so a policy that matches human timing in its
excitation can appear late here. A channel without any positive sample is
silent: it is all inactive and its Jaccard index with another silent channel is
NaN. A channel with non-finite samples is undefined and yields NaN.

References:

* Bogey, R. A., Barnes, L. A., & Perry, J. (1992). Computer algorithms to
  characterize individual subject EMG profiles during gait. Archives of Physical
  Medicine and Rehabilitation, 73(9), 835-841. PMID 1514893.
* Makowski, D., Pham, T., Lau, Z. J., Brammer, J. C., Lespinasse, F., Pham, H.,
  Schoelzel, C., & Chen, S. H. A. (2021). NeuroKit2: a Python toolbox for
  neurophysiological signal processing. Behavior Research Methods, 53,
  1689-1696. https://doi.org/10.3758/s13428-020-01516-y
"""

from __future__ import annotations

import warnings

import neurokit2 as nk
import numpy as np
from neurokit2.misc import NeuroKitWarning
from numpy.typing import ArrayLike
from sklearn.metrics import jaccard_score, pairwise_distances

from .muscle_coordination import peak_normalize

ACTIVATION_THRESHOLD = 0.2
MIN_DURATION_SAMPLES = 5


def _runs(binary: np.ndarray, *, duration_max: int | None = None, duration_min: int = 1) -> list[tuple[int, int]]:
    """Start and length of each run of ones with a length in the given range."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NeuroKitWarning)
        events = nk.events_find(binary, threshold=0.5, duration_min=duration_min, duration_max=duration_max)
    return list(zip(events["onset"].tolist(), events["duration"].tolist(), strict=True))


def activation_pattern(
    profile: ArrayLike,
    *,
    threshold: float = ACTIVATION_THRESHOLD,
    min_samples: int = MIN_DURATION_SAMPLES,
) -> np.ndarray:
    """Boolean active phases of one peak-normalized, periodic profile.

    ``profile`` must be scaled to a peak of one. Gaps and bursts shorter than
    ``min_samples`` are filled and removed respectively, with the profile
    treated as periodic.
    """
    x = np.asarray(profile, dtype=float)
    n = x.size
    binary = np.asarray(nk.signal_binarize(np.tile(x, 3), method="threshold", threshold=threshold), dtype=float)
    for start, length in _runs(1.0 - binary, duration_max=min_samples - 1):
        binary[start : start + length] = 1.0
    for start, length in _runs(binary, duration_max=min_samples - 1):
        binary[start : start + length] = 0.0
    return binary[n : 2 * n] > 0.5


def activation_patterns(
    profiles: ArrayLike,
    *,
    threshold: float = ACTIVATION_THRESHOLD,
    min_samples: int = MIN_DURATION_SAMPLES,
) -> np.ndarray:
    """Active phases of a ``(channels, samples)`` array as floats (1, 0, NaN).

    A channel with non-finite samples gives a NaN row. A channel without a
    positive sample is silent and gives a row of zeros.
    """
    array = np.asarray(profiles, dtype=float)
    if array.ndim != 2:
        raise ValueError(f"Profiles must have shape (channels, samples), got {array.shape}.")
    out = np.full(array.shape, np.nan)
    for i, row in enumerate(array):
        if not np.isfinite(row).all():
            continue
        if row.max() <= 0:
            out[i] = 0.0
            continue
        pattern = activation_pattern(peak_normalize(row[None])[0], threshold=threshold, min_samples=min_samples)
        out[i] = pattern.astype(float)
    return out


def duty_cycle(pattern: ArrayLike) -> float:
    """Percentage of active samples; NaN for an undefined (NaN) pattern."""
    array = np.asarray(pattern, dtype=float)
    return float("nan") if np.isnan(array).any() else float(100.0 * array.mean())


def jaccard(first: ArrayLike, second: ArrayLike) -> float:
    """Jaccard index of two active patterns; NaN when undefined or both are empty."""
    a = np.asarray(first, dtype=float)
    b = np.asarray(second, dtype=float)
    if np.isnan(a).any() or np.isnan(b).any() or not (a.any() or b.any()):
        return float("nan")
    return float(jaccard_score(a > 0.5, b > 0.5, zero_division=0))


def pairwise_jaccard(patterns: ArrayLike) -> np.ndarray:
    """Symmetric ``(n, n)`` Jaccard matrix of ``n`` patterns with the rules of :func:`jaccard`.

    Equal to calling :func:`jaccard` on every pair, but vectorized.
    """
    array = np.asarray(patterns, dtype=float)
    valid = ~np.isnan(array).any(axis=1)
    active = np.where(valid[:, None], array, 0.0) > 0.5
    matrix = 1.0 - pairwise_distances(active, metric="jaccard")
    empty = ~active.any(axis=1)
    matrix[empty[:, None] & empty[None, :]] = np.nan
    matrix[~valid, :] = np.nan
    matrix[:, ~valid] = np.nan
    return matrix
