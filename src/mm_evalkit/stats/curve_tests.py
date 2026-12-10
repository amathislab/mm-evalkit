"""Cluster-based permutation tests for phase-normalized gait curves.

RMSE and waveform correlation reduce a gait cycle to one number. They cannot
show where in the cycle a policy departs from human gait. A pointwise test at
each of the 100 cycle points answers that question but needs a correction for
100 correlated tests. The cluster-based permutation test of Maris and
Oostenveld (2007) controls the family-wise error rate over all cycle points of
one curve. Pataky, Vanrenterghem and Robinson (2015) discuss one-dimensional
analysis of biomechanical trajectories. Pataky (2010) is the background for
statistical parametric mapping with random field theory, a parametric
alternative to the permutation test used here.

Computation
-----------
The input is an array of per-subject difference curves ``d_s(t)`` with shape
``(n_subjects, n_points)``. The test is a one-sample test of the mean difference
against zero at every point, computed with
:func:`mne.stats.permutation_cluster_1samp_test`:

1. A two-sided one-sample t statistic is computed at each point. Points with
   zero variance are passed to MNE through ``exclude`` and cannot join a
   cluster.
2. Points with ``|t|`` above the cluster-forming threshold form clusters of
   adjacent points. The threshold is the two-sided ``alpha = 0.05`` critical value
   of the t distribution with ``n - 1`` degrees of freedom, computed with
   :func:`scipy.stats.t.ppf` and passed to MNE explicitly.
3. Adjacency is a ring (:func:`ring_adjacency`). The gait cycle is periodic, so
   point 99 is adjacent to point 0, and a deviation across heel strike forms one
   cluster. Such a cluster has ``end < start``.
4. The cluster statistic is the sum of t over the cluster (``t_mass``).
5. The null distribution of the largest absolute cluster statistic comes from
   random sign flips of whole subject curves. The cluster p value is the share of
   null maxima, including the observed one, that are at least as large as the
   cluster statistic.

MNE runs the exact test over all ``2 ** (n - 1)`` sign patterns when
``2 ** (n - 1) - 1 < n_permutations``. For 1000 permutations this is the case
for 10 subjects or fewer. For 11 or more subjects MNE draws 1000 distinct sign
patterns from a generator seeded with ``seed``, so results are reproducible.

Parameters
----------
* ``n_permutations = 1000``, ``alpha = 0.05``, ``seed = 0``, ``tail = 0``. The
  smallest attainable p is ``2 ** -(n - 1)`` for 10 subjects or fewer (exact
  test) and ``1 / n_permutations`` = 0.001 for 11 or more subjects
  (:func:`min_attainable_p`). A Holm family of ``m`` channels can reach
  ``p_holm < 0.05`` only if ``m * min_p < 0.05``. The largest such family is 1, 3,
  6, 12, 25, and 49 channels for 6, 7, 8, 9, 10, and 11 or more subjects. At
  10000 permutations a channel took 2.5 to 4 s for 14 or more subjects, which
  multiplies over channels, policies, and gait selections.
* Fewer than ``MIN_SUBJECTS = 6`` subjects are not tested. With 5 subjects the
  exact test has 16 sign patterns, so no cluster can reach p < 0.05. A curve is
  untestable if every point has zero variance (:func:`is_testable`).

Limitations
-----------
* A cluster p value supports the statement that a difference exists somewhere in
  the cluster. The extent of a cluster is descriptive. It depends on the
  cluster-forming threshold and does not localize onset and offset.
* The t statistic assumes independent subjects. In population mode every
  difference curve contains the same policy curve, so the test compares one
  policy curve with the human distribution and ignores policy-side variability.

References
----------
Maris, E., & Oostenveld, R. (2007). Nonparametric statistical testing of EEG-
    and MEG-data. Journal of Neuroscience Methods, 164(1), 177-190.
    https://doi.org/10.1016/j.jneumeth.2007.03.024
Pataky, T. C. (2010). Generalized n-dimensional biomechanical field analysis
    using statistical parametric mapping. Journal of Biomechanics, 43(10),
    1976-1982. https://doi.org/10.1016/j.jbiomech.2010.03.008
Pataky, T. C., Vanrenterghem, J., & Robinson, M. A. (2015). Zero- vs.
    one-dimensional, parametric vs. non-parametric, and confidence interval vs.
    hypothesis testing procedures in one-dimensional biomechanical trajectory
    analysis. Journal of Biomechanics, 48(7), 1277-1285.
    https://doi.org/10.1016/j.jbiomech.2015.02.051
Gramfort, A., et al. (2013). MEG and EEG data analysis with MNE-Python.
    Frontiers in Neuroscience, 7, 267. https://doi.org/10.3389/fnins.2013.00267
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from mne.stats import permutation_cluster_1samp_test
from scipy import sparse
from scipy.stats import t as t_distribution

N_PERMUTATIONS = 1000
ALPHA = 0.05
SEED = 0
MIN_SUBJECTS = 6


@dataclass(frozen=True)
class Cluster:
    """One supra-threshold run of cycle points.

    ``start`` and ``end`` are inclusive indices. A cluster that spans the cycle
    boundary has ``end < start``.
    """

    start: int
    end: int
    t_mass: float
    p: float


def ring_adjacency(n_points: int) -> sparse.csr_array:
    """Adjacency of a periodic cycle: point ``i`` neighbors ``i - 1`` and ``i + 1`` modulo ``n_points``."""
    index = np.arange(n_points)
    rows = np.concatenate([index, index])
    cols = np.concatenate([(index - 1) % n_points, (index + 1) % n_points])
    return sparse.coo_array((np.ones(rows.size), (rows, cols)), shape=(n_points, n_points)).tocsr()


def min_attainable_p(n_subjects: int, n_permutations: int = N_PERMUTATIONS) -> float:
    """Smallest p that :func:`cluster_test` can return, from MNE's exact-test switch."""
    if 2 ** (n_subjects - 1) - 1 < n_permutations:
        return 2.0 ** -(n_subjects - 1)
    return 1.0 / n_permutations


def is_testable(differences) -> bool:
    """True with at least :data:`MIN_SUBJECTS` subjects and one point of nonzero variance."""
    data = np.asarray(differences, dtype=float)
    return data.shape[0] >= MIN_SUBJECTS and bool((np.var(data, axis=0, ddof=1) > 0).any())


def _span(mask: np.ndarray) -> tuple[int, int]:
    """First and last index of a run on the ring; the last is smaller than the first when the run wraps."""
    previous = np.roll(mask, 1)
    following = np.roll(mask, -1)
    starts = np.flatnonzero(mask & ~previous)
    ends = np.flatnonzero(mask & ~following)
    if starts.size == 0:
        return 0, mask.size - 1
    return int(starts[0]), int(ends[0])


def cluster_test(
    differences,
    *,
    n_permutations: int = N_PERMUTATIONS,
    alpha: float = ALPHA,
    seed: int = SEED,
) -> list[Cluster]:
    """Clusters of a one-sample cluster permutation test on ``(n_subjects, n_points)`` differences.

    Returns an empty list when the input is not testable (see
    :func:`is_testable`) or when no point passes the cluster-forming threshold.
    Points with zero variance are excluded from clusters. Clusters are ordered by
    their start index.
    """
    data = np.asarray(differences, dtype=float)
    if data.ndim != 2:
        raise ValueError(f"Differences must have shape (subjects, points), got {data.shape}.")
    if not np.isfinite(data).all():
        raise ValueError("Differences must be finite.")
    if not is_testable(data):
        return []
    n, n_points = data.shape
    threshold = float(t_distribution.ppf(1.0 - alpha / 2.0, n - 1))
    with warnings.catch_warnings():
        # MNE warns when no cluster forms; an empty result is the answer. The t
        # statistic divides by zero at excluded points, which never join a cluster.
        warnings.filterwarnings("ignore", message="No clusters found")
        warnings.filterwarnings("ignore", category=RuntimeWarning, module=r"mne\.stats\.parametric")
        t_obs, clusters, p_values, _ = permutation_cluster_1samp_test(
            data,
            threshold=threshold,
            n_permutations=n_permutations,
            tail=0,
            adjacency=ring_adjacency(n_points),
            exclude=np.var(data, axis=0, ddof=1) == 0,
            out_type="mask",
            rng=seed,
            verbose=False,
        )
    result = []
    for mask, p in zip(clusters, p_values, strict=True):
        mask = np.asarray(mask[0] if isinstance(mask, tuple) else mask, dtype=bool)
        start, end = _span(mask)
        result.append(Cluster(start, end, float(np.sum(t_obs[mask])), float(p)))
    return sorted(result, key=lambda cluster: cluster.start)


def covered_fraction(spans, n_points: int) -> float:
    """Share of ``n_points`` inside the union of inclusive ``(start, end)`` index spans.

    A span with ``end < start`` wraps around the cycle boundary.
    """
    covered = np.zeros(n_points, dtype=bool)
    for start, end in spans:
        if end >= start:
            covered[start : end + 1] = True
        else:
            covered[start:] = True
            covered[: end + 1] = True
    return float(covered.mean())
