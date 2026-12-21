"""Paired energy-distance test and dispersion ratio for gait spread across individuals.

Averaged-profile metrics cannot show whether a policy reproduces the spread of
human gait. A subject-matched policy can match each subject's mean profile and
still compress inter-individual differences. Two quantities address this:

* **Paired energy distance test.** The energy distance between the policy sample
  and the human sample is ``E = 2 mean(D_xy) - mean(D_xx) - mean(D_yy)``, with
  Euclidean distances ``D`` and means over all pairs including zero diagonals
  (Szekely and Rizzo, 2013). Each subject contributes one policy profile and one
  human profile, so the samples are paired. The null hypothesis is that policy
  and human are exchangeable within each subject. The p value comes from
  :func:`scipy.stats.permutation_test` with ``permutation_type="samples"``, which
  swaps the two labels within subjects, with ``alternative="greater"``. The
  Euclidean distance matrix of all ``2n`` profiles is computed once and the
  statistic indexes into it. Swapping every pair leaves ``E`` unchanged, so the
  smallest attainable p value is ``2 ** -(n - 1)``. With ``n`` subjects below
  :data:`MIN_SUBJECTS` this cannot reach ``0.025``, which Holm correction over
  two signals requires for significance. When ``2 ** n <= reps`` the null is
  enumerated exactly.
* **Dispersion ratio.** The mean pairwise Euclidean distance between the policy
  subjects divided by the same quantity for the human subjects
  (:func:`scipy.spatial.distance.pdist`). A value below 1 means the policy
  compresses between-subject variability. The interval is a percentile paired
  subject bootstrap (:func:`scipy.stats.bootstrap`) that resamples subjects for
  both samples together. It is computed from at least
  :data:`MIN_INTERVAL_SUBJECTS` subjects.

Channels have different units and variances. :func:`standardize_channels` divides
each channel by its standard deviation pooled over subjects, both samples, and
phase points before the profiles are flattened. This does not depend on the
labels, so the permutation null stays valid. Channels with zero pooled standard
deviation are dropped from the multivariate test.

Limitations
-----------
* A significant energy test does not separate a difference in location from a
  difference in spread. The dispersion ratio speaks to the spread.
* Standardization gives every channel the same total variance. A channel with
  little biological variation gets the same weight as one with a lot.
* The test has little power with few subjects.

References
----------
Szekely, G. J., & Rizzo, M. L. (2013). Energy statistics: A class of statistics
    based on distances. Journal of Statistical Planning and Inference, 143(8),
    1249-1272. https://doi.org/10.1016/j.jspi.2013.03.018
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import cdist, pdist, squareform
from scipy.stats import bootstrap, permutation_test

REPS = 1000
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_BATCH = 100
SEED = 0
MIN_SUBJECTS = 7
MIN_INTERVAL_SUBJECTS = 10
CONFIDENCE = 0.95


@dataclass(frozen=True)
class EnergyResult:
    statistic: float
    p: float


def _pair(x, y) -> tuple[np.ndarray, np.ndarray]:
    first = np.asarray(x, dtype=float)
    second = np.asarray(y, dtype=float)
    if first.ndim < 2 or first.shape != second.shape:
        raise ValueError(f"Paired samples must have equal shapes (n, ...), got {first.shape} and {second.shape}.")
    if not (np.isfinite(first).all() and np.isfinite(second).all()):
        raise ValueError("Samples must be finite.")
    return first.reshape(len(first), -1), second.reshape(len(second), -1)


def standardize_channels(x, y) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Scale ``(n, channels, points)`` arrays by the pooled SD per channel.

    The SD pools subjects, both samples, and phase points. Returns the scaled
    arrays and a boolean mask of the channels with a positive SD. Dropped
    channels are removed from the returned arrays.
    """
    first, second = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if first.ndim != 3 or first.shape != second.shape:
        raise ValueError(f"Expected equal shapes (n, channels, points), got {first.shape} and {second.shape}.")
    scale = np.concatenate([first, second]).std(axis=(0, 2), ddof=1)
    keep = np.isfinite(scale) & (scale > 0)
    divisor = scale[keep][None, :, None]
    return first[:, keep] / divisor, second[:, keep] / divisor, keep


def energy_test(x, y, *, reps: int = REPS, seed: int = SEED) -> EnergyResult:
    """Paired energy-distance permutation test of ``x`` against ``y``, both ``(n, ...)``.

    Row ``i`` of ``x`` and ``y`` belong to the same subject. Trailing axes are
    flattened. The caller standardizes channels (:func:`standardize_channels`).
    """
    first, second = _pair(x, y)
    n = len(first)
    distances = cdist(np.vstack([first, second]), np.vstack([first, second]))

    def energy(a, b):
        return 2 * distances[np.ix_(a, b)].mean() - distances[np.ix_(a, a)].mean() - distances[np.ix_(b, b)].mean()

    result = permutation_test(
        (np.arange(n), np.arange(n, 2 * n)),
        energy,
        permutation_type="samples",
        alternative="greater",
        n_resamples=reps,
        rng=np.random.default_rng(seed),
    )
    return EnergyResult(float(result.statistic), float(result.pvalue))


def dispersion_ratio(x, y) -> float:
    """Mean pairwise Euclidean distance within ``x`` divided by that within ``y``."""
    first, second = _pair(x, y)
    if len(first) < 2:
        return float("nan")
    within_y = float(np.mean(pdist(second)))
    return float(np.mean(pdist(first))) / within_y if within_y > 0 else float("nan")


def dispersion_ratio_interval(
    x, y, *, resamples: int = BOOTSTRAP_RESAMPLES, seed: int = SEED, confidence: float = CONFIDENCE
) -> tuple[float, float]:
    """Percentile paired subject bootstrap interval of the dispersion ratio.

    Returns ``(nan, nan)`` with fewer than :data:`MIN_INTERVAL_SUBJECTS`
    subjects or when the human distances are all zero.
    """
    first, second = _pair(x, y)
    n = len(first)
    unavailable = (float("nan"), float("nan"))
    if n < MIN_INTERVAL_SUBJECTS or not np.any(pdist(second) > 0):
        return unavailable
    within_x, within_y = squareform(pdist(first)), squareform(pdist(second))

    def ratio(index, axis=-1):
        index = np.moveaxis(index, axis, -1)
        pairs = (index[..., :, None], index[..., None, :])
        with np.errstate(divide="ignore", invalid="ignore"):
            return within_x[pairs].sum(axis=(-2, -1)) / within_y[pairs].sum(axis=(-2, -1))

    result = bootstrap(
        (np.arange(n),),
        ratio,
        vectorized=True,
        paired=True,
        n_resamples=resamples,
        # Each resample holds two (n, n) index arrays, so batches bound the memory.
        batch=BOOTSTRAP_BATCH,
        confidence_level=confidence,
        method="percentile",
        rng=np.random.default_rng(seed),
    )
    low, high = result.confidence_interval
    return float(low), float(high)
