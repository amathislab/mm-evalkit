"""Noise ceiling and intervals for the muscle RSA of the gait workflow.

The muscle RSA of a policy is a Spearman correlation between muscle RSMs. A value of
0.6 means little without the best score any model could reach on this human cohort,
and without the sampling uncertainty over subjects. This stage adds both. The
rationale, computation, parameters, and references are in
:mod:`mm_evalkit.stats.rsa_inference`.

``rsa_inference.csv`` has one row per quantity. ``n_pairs`` is the number of muscle
pairs behind the row.

* ``noise_ceiling_lower`` and ``noise_ceiling_upper``: Nili et al. (2014) bounds over
  the human subject RDMs of the current selection, without intervals. A policy whose
  RSM has non-finite pairs, for example from a silent muscle, gets its own ceiling
  rows (``policy_id`` set) over the pairs it is scored on. Other policies use the
  global rows.
* ``population_rsa``: the policy population RSM against every valid human RDM. In
  subject-based runs the policy RSM is the RSM of the mean of per-subject policy
  profiles, so the interval is a joint bootstrap over subjects that have a valid
  human RDM and a policy profile. It is reported from ``MIN_BOOTSTRAP_SUBJECTS``
  matched subjects. Otherwise the policy RSM is a fixed model and the interval is a
  t-interval. The estimate is always the full-sample score. Subjects without a
  policy profile stay in the estimate but not in the bootstrap, so the bootstrap
  policy mean covers only the matched subjects.
* ``subject_matched_rsa``: the mean per-subject RSA of subject-matched runs, with a
  t-interval over subjects. Its ``n_pairs`` is the full pair count. Each subject score
  uses the pairs that are finite in both RSMs.

Human subjects whose RSM has non-finite or constant off-diagonal entries are excluded
from the ceiling and from the population scores. The count is printed and recorded in
the ``method`` column of the human rows. This makes ``population_rsa`` differ from
``avg_rsa`` of :mod:`mm_evalkit.workflows.gait.metrics`, as described in the stats
module. Fewer than three valid subjects give no output. Subject-matched scores pair a
policy subject with one human, so they relate to the ceiling only as a rough guide.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from mm_evalkit.stats.rsa_inference import (
    N_BOOTSTRAP,
    Interval,
    joint_bootstrap_interval,
    model_scores,
    noise_ceiling,
    restricted_noise_ceiling,
    rsm_to_rdm_vector,
    t_interval,
    valid_rdm_mask,
)

from .state import GaitAnalysis, PolicyRun

RSA_INFERENCE_FILE = "rsa_inference.csv"
FIELDS = (
    "policy_id",
    "label",
    "quantity",
    "method",
    "estimate",
    "ci_low",
    "ci_high",
    "n_subjects",
    "n_pairs",
    "n_bootstrap",
)
MIN_HUMAN_RSMS = 3
CEILING_METHOD = "rsatoolbox boot_noise_ceiling spearman; no interval"
POPULATION_METHOD = "rsatoolbox ModelFixed compare spearman; scipy t-interval over subjects"
JOINT_METHOD = "rsatoolbox compare spearman; joint percentile bootstrap of matched subjects"
SUBJECT_METHOD = "mean per-subject spearman RSA; scipy t-interval over subjects"


def _row(
    run: PolicyRun | None, quantity: str, method: str, interval: Interval, n_subjects: int, n_pairs: int, n_bootstrap
) -> dict:
    return {
        "policy_id": "" if run is None else run.policy.id,
        "label": "" if run is None else run.label.replace("\n", " "),
        "quantity": quantity,
        "method": method,
        "estimate": interval.estimate,
        "ci_low": interval.ci_low,
        "ci_high": interval.ci_high,
        "n_subjects": n_subjects,
        "n_pairs": n_pairs,
        "n_bootstrap": n_bootstrap,
    }


def _human_vectors(analysis: GaitAnalysis) -> tuple[np.ndarray, list[int], int]:
    """Valid subject RDM vectors, their unit ids, and the number of excluded subjects."""
    rsms = analysis.human.muscle_rsms
    ids = analysis.human.unit_ids
    positions = [i for i in range(analysis.human.n_subjects) if i in rsms]
    if not positions:
        return np.empty((0, 0)), [], analysis.human.n_subjects
    vectors = np.array([rsm_to_rdm_vector(rsms[i]) for i in positions])
    valid = valid_rdm_mask(vectors)
    return (
        vectors[valid],
        [ids[i] for i, ok in zip(positions, valid, strict=True) if ok],
        int(len(positions) - valid.sum()),
    )


def _population_interval(
    analysis: GaitAnalysis, run: PolicyRun, model: np.ndarray, vectors: np.ndarray, ids: list[int], n_bootstrap: int
) -> tuple[Interval, str, int | str]:
    """Interval, method, and ``n_bootstrap`` of the population score."""
    scores = model_scores(model, vectors)
    if scores is None:
        return Interval(float("nan"), float("nan"), float("nan")), POPULATION_METHOD, ""
    profiles = run.profiles.per_subject_muscle
    if not (analysis.subject_based and profiles):
        return t_interval(scores), POPULATION_METHOD, ""
    matched = [j for j, uid in enumerate(ids) if uid in profiles]
    interval = joint_bootstrap_interval(
        np.array([profiles[ids[j]] for j in matched]),
        vectors[matched],
        estimate=float(scores.mean()),
        n_bootstrap=n_bootstrap,
    )
    return interval, f"{JOINT_METHOD}; matched_subjects={len(matched)}", n_bootstrap


def _ceiling_rows(run: PolicyRun | None, bounds: tuple[float, float] | None, method: str, n: int, n_pairs: int) -> list:
    lower, upper = bounds if bounds is not None else (float("nan"), float("nan"))
    return [
        _row(run, name, method, Interval(value, float("nan"), float("nan")), n, n_pairs, "")
        for name, value in (("noise_ceiling_lower", lower), ("noise_ceiling_upper", upper))
    ]


def _policy_rows(analysis: GaitAnalysis, run: PolicyRun, vectors: np.ndarray, ids: list[int], n_bootstrap: int) -> list:
    n, n_all = vectors.shape
    model = rsm_to_rdm_vector(run.profiles.population_muscle_rsm)
    finite = np.isfinite(model)
    n_pairs = int(finite.sum())
    rows = []
    if not finite.all():
        rows += _ceiling_rows(
            run, restricted_noise_ceiling(model, vectors), f"{CEILING_METHOD}; policy pairs", n, n_pairs
        )
    interval, method, boots = _population_interval(analysis, run, model, vectors, ids, n_bootstrap)
    rows.append(_row(run, "population_rsa", method, interval, n, n_pairs, boots))
    per_subject = run.per_subject
    if analysis.subject_based and per_subject is not None and per_subject.rsa:
        values = np.asarray(per_subject.rsa, dtype=float)
        finite_count = int(np.isfinite(values).sum())
        rows.append(_row(run, "subject_matched_rsa", SUBJECT_METHOD, t_interval(values), finite_count, n_all, ""))
    return rows


def compute_rsa_inference(analysis: GaitAnalysis, n_bootstrap: int = N_BOOTSTRAP) -> tuple[list[dict], int] | None:
    """Rows of ``rsa_inference.csv`` and the number of excluded subjects, or ``None``."""
    vectors, ids, excluded = _human_vectors(analysis)
    if vectors.shape[0] < MIN_HUMAN_RSMS:
        return None
    bounds = noise_ceiling(vectors)
    method = f"{CEILING_METHOD}; excluded_subjects={excluded}"
    rows = _ceiling_rows(None, bounds, method, vectors.shape[0], vectors.shape[1])
    for run in analysis.policies:
        rows += _policy_rows(analysis, run, vectors, ids, n_bootstrap)
    return rows, excluded


def _print_summary(rows: list[dict], excluded: int) -> None:
    print(f"\n  RSA inference (Spearman; 95% CI over subjects; {excluded} human subject(s) excluded):")
    for row in rows:
        if np.isnan(row["ci_low"]):
            text = f"{row['estimate']:6.3f}"
        else:
            text = f"{row['estimate']:6.3f} [{row['ci_low']:6.3f}, {row['ci_high']:6.3f}]"
        who = row["label"] or "Human"
        print(f"    {who:24s} {row['quantity']:22s} {text}  n={row['n_subjects']} pairs={row['n_pairs']}")


def write_rsa_inference(analysis: GaitAnalysis, n_bootstrap: int = N_BOOTSTRAP) -> Path | None:
    """Compute, print, and write the RSA noise ceiling and intervals; ``None`` if too few subjects."""
    computed = compute_rsa_inference(analysis, n_bootstrap)
    if computed is None:
        return None
    rows, excluded = computed
    _print_summary(rows, excluded)
    path = Path(analysis.plots_dir) / RSA_INFERENCE_FILE
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return path
