"""Inference on representational similarity: noise ceiling and intervals.

The point scores of :mod:`mm_evalkit.stats.rsa` say how close a policy muscle RSM is
to a human RSM. They do not say how close any model could get, and they carry no
sampling uncertainty over subjects. This module adds both with rsatoolbox
(Nili et al. 2014; Schutt et al. 2023) and scipy.

Computation
-----------
* Every RSM becomes an RDM vector ``1 - r`` with
  :func:`scipy.spatial.distance.squareform`. This is the pair order of
  :meth:`rsatoolbox.rdm.RDMs.get_vectors`. Spearman similarity is invariant to the
  transform ``1 - r``, so the primary RSA metric of :mod:`mm_evalkit.stats.rsa` is
  unchanged.
* The noise ceiling follows Nili et al. (2014), via
  :func:`rsatoolbox.inference.noise_ceiling.boot_noise_ceiling` with
  ``method="spearman"``. The upper bound correlates each subject RDM with the
  rank-averaged RDM of all subjects. The lower bound correlates each subject RDM
  with the rank-averaged RDM of the other subjects. The ceiling is the range of
  Spearman similarity that a model of the group-level geometry can reach, given
  between-subject variability.
* A policy population RSM is a fixed model
  (:class:`rsatoolbox.model.ModelFixed`). Its score is the mean Spearman
  similarity to the subject RDMs (:func:`rsatoolbox.rdm.compare`).
* Intervals depend on how the policy RSM relates to the human subjects.

  * Means of independent per-subject scores get a t-interval
    (:func:`t_interval`, :func:`scipy.stats.ttest_1samp`) from at least
    ``MIN_T_VALUES`` finite values. This covers subject-matched RSA and a policy RSM
    that is fixed, meaning it was not computed from the human subjects.
    A percentile bootstrap of a mean undercovers at small n.
  * When the policy RSM is the mean of per-subject policy profiles that are matched
    to the human subjects, the fixed-model interval ignores the sampling variance of
    the policy RSM. :func:`joint_bootstrap_interval` resamples matched subjects with
    replacement, rebuilds the mean policy profile and its RSM from the resampled
    subjects, and scores it against the resampled human RDMs. The interval is the
    percentile interval of the mean score over ``N_BOOTSTRAP`` resamples. It needs at
    least ``MIN_BOOTSTRAP_SUBJECTS`` matched subjects. The point estimate stays the
    full-sample score. This differs from
    :func:`rsatoolbox.inference.eval_bootstrap_rdm`, which resamples subjects and
    patterns of fixed-model data and does not rebuild the model.
* The ceiling is a point estimate band without an interval, as in Nili et al.
  (2014). Its sampling uncertainty grows below about 30 subjects. No ceiling
  bootstrap is implemented.

Parameters
----------
``N_BOOTSTRAP = 1000`` resamples, ``CI_LEVEL = 0.95``, and a fixed ``SEED`` for a
local :class:`numpy.random.Generator`. The global numpy RNG stays untouched.

NaN handling
------------
:func:`rsatoolbox.rdm.compare` leaves out a pair position when any RDM of either
compared set has NaN there. It raises ``ValueError`` when the two sets disagree on
which positions are NaN. Subjects with non-finite or constant off-diagonal RSM
entries are therefore excluded by the caller (:func:`valid_rdm_mask`). Pairs that
are non-finite in the model RDM, for example from a silent policy muscle, are set
to NaN in all subject RDMs for that model, so the model is scored on the shared
finite pairs. The noise ceiling of such a model must use the same pairs
(:func:`restricted_noise_ceiling`). A ceiling over all pairs can lie below a score
over fewer pairs.

Limitations
-----------
Subjects are the resampling unit. Muscle pairs are not resampled, and the pairs of
one RSM are not independent. The ceiling is exact only for the Spearman similarity.
The mean score over valid human subjects can differ from
``avg_rsa`` of :mod:`mm_evalkit.workflows.gait.metrics`. ``avg_rsa`` averages
per-subject :func:`mm_evalkit.stats.rsa.rsa` values, each over the pairs that are
finite in the policy RSM and in that subject's RSM, and it drops only subjects
whose score is NaN. The scores here use one shared pair set and drop every subject
whose RSM has any non-finite pair.

References
----------
* Kriegeskorte, N., Mur, M., & Bandettini, P. (2008). Representational similarity
  analysis: connecting the branches of systems neuroscience. Frontiers in Systems
  Neuroscience, 2, 4. https://doi.org/10.3389/neuro.06.004.2008
* Nili, H., Wingfield, C., Walther, A., Su, L., Marslen-Wilson, W., &
  Kriegeskorte, N. (2014). A toolbox for representational similarity analysis.
  PLoS Computational Biology, 10(4), e1003553.
  https://doi.org/10.1371/journal.pcbi.1003553
* Schutt, H. H., Kipnis, A. D., Diedrichsen, J., & Kriegeskorte, N. (2023).
  Statistical inference on representational geometries. eLife, 12, e82566.
  https://doi.org/10.7554/eLife.82566
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import NamedTuple

import numpy as np
from rsatoolbox.inference.noise_ceiling import boot_noise_ceiling
from rsatoolbox.model import ModelFixed
from rsatoolbox.rdm import RDMs, compare
from scipy.spatial.distance import squareform
from scipy.stats import ttest_1samp

from mm_evalkit.stats.rsa import compute_rsm

N_BOOTSTRAP = 1000
CI_LEVEL = 0.95
SEED = 0
METHOD = "spearman"
MIN_PAIRS = 2
MIN_T_VALUES = 3
MIN_BOOTSTRAP_SUBJECTS = 10
_FLAT = 1e-12


class Interval(NamedTuple):
    """A point estimate with an interval; NaN when undefined."""

    estimate: float
    ci_low: float
    ci_high: float


NAN_INTERVAL = Interval(float("nan"), float("nan"), float("nan"))


def rsm_to_rdm_vector(rsm) -> np.ndarray:
    """Vector of ``1 - rsm`` in the pair order of rsatoolbox RDMs."""
    rsm = np.asarray(rsm, dtype=float)
    if rsm.ndim != 2 or rsm.shape[0] != rsm.shape[1]:
        raise ValueError(f"RSM must be square, got {rsm.shape}.")
    return squareform(1.0 - rsm, checks=False)


def valid_rdm_mask(vectors) -> np.ndarray:
    """Subjects whose RDM vector is finite and not constant."""
    vectors = np.asarray(vectors, dtype=float)
    finite = np.isfinite(vectors).all(axis=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        varying = np.nanstd(vectors, axis=1) > _FLAT
    return finite & varying


def _rdms(vectors: np.ndarray) -> RDMs:
    return RDMs(vectors, rdm_descriptors={"index": np.arange(vectors.shape[0])})


def noise_ceiling(vectors) -> tuple[float, float]:
    """Lower and upper Spearman noise ceiling of subject RDM vectors (Nili et al. 2014)."""
    lower, upper = boot_noise_ceiling(_rdms(np.asarray(vectors, dtype=float)), method=METHOD)
    return float(lower), float(upper)


def _shared_pairs(model: np.ndarray, vectors: np.ndarray) -> np.ndarray | None:
    """Subject vectors with pairs that are non-finite in the model set to NaN, or None if unscorable."""
    keep = np.isfinite(model)
    if keep.sum() < MIN_PAIRS or np.std(model[keep]) <= _FLAT:
        return None
    masked = np.where(keep, vectors, np.nan)
    return masked if valid_rdm_mask(masked[:, keep]).all() else None


def restricted_noise_ceiling(model_vector, vectors) -> tuple[float, float] | None:
    """Noise ceiling over the pairs that are finite in the model RDM, or None if unscorable."""
    model_vector = np.asarray(model_vector, dtype=float)
    vectors = np.asarray(vectors, dtype=float)
    if _shared_pairs(model_vector, vectors) is None:
        return None
    return noise_ceiling(vectors[:, np.isfinite(model_vector)])


def model_scores(model_vector, vectors) -> np.ndarray | None:
    """Spearman similarity of a fixed model RDM vector to each subject RDM, or None."""
    model_vector = np.asarray(model_vector, dtype=float)
    masked = _shared_pairs(model_vector, np.asarray(vectors, dtype=float))
    if masked is None:
        return None
    model = ModelFixed("model", np.where(np.isfinite(model_vector), model_vector, np.nan))
    return np.asarray(compare(model.predict_rdm(), _rdms(masked), METHOD), dtype=float).reshape(-1)


def t_interval(values, *, level: float = CI_LEVEL) -> Interval:
    """Mean over finite values with a one-sample t-interval; no interval below ``MIN_T_VALUES`` values."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return NAN_INTERVAL
    estimate = float(values.mean())
    if values.size < MIN_T_VALUES:
        return Interval(estimate, float("nan"), float("nan"))
    interval = ttest_1samp(values, 0.0).confidence_interval(confidence_level=level)
    return Interval(estimate, float(interval.low), float(interval.high))


def model_interval(model_vector, vectors, *, level: float = CI_LEVEL) -> Interval:
    """Mean Spearman similarity of a fixed model to the subject RDMs, with a t-interval over subjects."""
    scores = model_scores(model_vector, vectors)
    return NAN_INTERVAL if scores is None else t_interval(scores, level=level)


def joint_bootstrap_interval(
    profiles,
    vectors,
    *,
    estimate: float,
    to_rsm: Callable = compute_rsm,
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = SEED,
    level: float = CI_LEVEL,
) -> Interval:
    """Percentile interval of the policy score when the policy RSM is rebuilt on every resample.

    ``profiles`` has shape ``(n, muscles, time)`` and ``vectors`` has shape ``(n, pairs)``.
    Row ``i`` of both belongs to the same subject. Each resample draws subjects with
    replacement, averages the drawn policy profiles, converts the mean with ``to_rsm``,
    and scores it against the drawn human RDMs. Resamples that cannot be scored are
    skipped. ``estimate`` is reported as given, and the interval is NaN below
    ``MIN_BOOTSTRAP_SUBJECTS`` subjects.
    """
    profiles = np.asarray(profiles, dtype=float)
    vectors = np.asarray(vectors, dtype=float)
    n = vectors.shape[0]
    if profiles.shape[0] != n:
        raise ValueError(f"profiles and vectors need the same subjects, got {profiles.shape[0]} and {n}.")
    if n < MIN_BOOTSTRAP_SUBJECTS:
        return Interval(float(estimate), float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, n)
        scores = model_scores(rsm_to_rdm_vector(to_rsm(profiles[idx].mean(axis=0))), vectors[idx])
        if scores is not None and np.isfinite(scores).all():
            means.append(scores.mean())
    if not means:
        return Interval(float(estimate), float("nan"), float("nan"))
    low, high = np.percentile(means, [50 * (1 - level), 50 * (1 + level)])
    return Interval(float(estimate), float(low), float(high))
