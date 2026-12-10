"""Cluster permutation tests of policy against human gait curves, per channel.

The rationale, computation, parameters, and references are in
:mod:`mm_evalkit.stats.curve_tests`. This module builds the per-subject
difference curves and writes the results:

* Subject-matched runs use ``d_s(t) = policy_s(t) - human_s(t)`` for the subjects
  present in both. Population runs use ``d_s(t) = policy(t) - human_s(t)`` over
  all human units of the selection (subjects, or row positions for a
  population-only dataset).
* Joint angles are compared in degrees. Muscle curves of both sides are
  peak-normalized per channel first, because activations and EMG have different
  scales. A subject whose policy or human curve is silent in a channel is skipped
  for that channel.
* Muscle curves are tested in subject-matched mode only. In population mode the
  policy curve is a mean over subjects, and peak normalization of a mean differs
  from the mean of peak-normalized curves. Each human curve is normalized alone.
  The difference curves then contain an offset that is independent of the policy,
  and a policy equal to the human mean was flagged in every channel in a
  simulation. Peak normalization by the human mean reduced but did not remove the
  false positives (16.5 % at 30 subjects).
* A channel with fewer than ``MIN_SUBJECTS`` usable subjects, or with zero
  variance at every cycle point, is not tested.
* The cluster test controls the error over cycle points within a channel. The
  channel p value (``p_min``) is the smallest cluster p value of the channel, or
  1.0 when no cluster forms. Holm correction runs over the tested channels of one
  policy and one signal (``p_holm``). A channel is significant when
  ``p_holm < 0.05``. Clusters are not a valid Holm family, because their number
  depends on the data and on the cluster-forming threshold.
* ``min_p`` is the smallest p value attainable for the channel's subject count.
  A Holm family of ``m`` channels can reach ``p_holm < 0.05`` only if
  ``m * min_p < 0.05``.

``curve_clusters.csv`` has one row per cluster with the MNE cluster p value.
Cluster extents are descriptive. ``curve_summary.csv`` has one row per tested
channel. ``significant_fraction`` is the share of the 100 cycle points inside
clusters with ``p < 0.05`` for Holm-significant channels, and 0 otherwise.
Cluster positions are percent of the gait cycle, with point ``i`` at
``100 * i / 99``. The cycle is periodic, so a cluster that spans 0 % and 100 %
has ``cluster_end_pct < cluster_start_pct``.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from mm_evalkit.stats.curve_tests import (
    ALPHA,
    MIN_SUBJECTS,
    N_PERMUTATIONS,
    cluster_test,
    covered_fraction,
    is_testable,
    min_attainable_p,
)
from mm_evalkit.stats.muscle_coordination import peak_normalize
from mm_evalkit.stats.wilcoxon import holm_correction

from .state import GaitAnalysis, PolicyRun

CLUSTERS_FILE = "curve_clusters.csv"
SUMMARY_FILE = "curve_summary.csv"
CLUSTER_FIELDS = (
    "policy_id",
    "label",
    "scope",
    "signal",
    "channel",
    "n_subjects",
    "cluster_start_pct",
    "cluster_end_pct",
    "t_mass",
    "p",
)
SUMMARY_FIELDS = (
    "policy_id",
    "label",
    "scope",
    "signal",
    "channel",
    "n_subjects",
    "min_p",
    "p_min",
    "p_holm",
    "significant",
    "significant_fraction",
)
SIGNALS = ("joint", "muscle")


def _pct(index: int, n_points: int) -> float:
    return 100.0 * index / (n_points - 1)


def policy_curves(analysis: GaitAnalysis, run: PolicyRun, signal: str) -> tuple[str, dict]:
    """Policy curves ``(channels, 100)`` keyed by subject, or ``{"population": curve}``."""
    per_subject = run.profiles.per_subject_joint if signal == "joint" else run.profiles.per_subject_muscle
    if analysis.subject_based and per_subject:
        selected = set(analysis.human.unit_ids)
        return "subject_matched", {int(s): p for s, p in per_subject.items() if int(s) in selected}
    average = run.profiles.avg_joint_gaits if signal == "joint" else run.profiles.avg_muscle_gaits
    return "population", {"population": average}


def prepare_curve(curve: np.ndarray, signal: str) -> np.ndarray:
    """Joint angles stay in degrees; muscle curves are peak-normalized per channel."""
    return peak_normalize(curve) if signal == "muscle" else np.asarray(curve, dtype=float)


def difference_curves(analysis: GaitAnalysis, run: PolicyRun, signal: str) -> tuple[str, np.ndarray, np.ndarray]:
    """Per-unit differences ``(units, channels, 100)`` and a validity mask ``(units, channels)``.

    Population-mode muscle curves are not compared and give no rows.
    """
    scope, curves = policy_curves(analysis, run, signal)
    human_data = analysis.human.joint_data if signal == "joint" else analysis.human.muscle_data
    rows = []
    for position, unit in enumerate(analysis.human.unit_ids):
        if scope == "population" and signal == "muscle":
            break
        policy = curves.get(int(unit)) if scope == "subject_matched" else curves["population"]
        if policy is None:
            continue
        rows.append(prepare_curve(policy, signal) - prepare_curve(human_data[position], signal))
    if not rows:
        n_channels = len(analysis.channels.joint_names if signal == "joint" else analysis.channels.muscle_names)
        return scope, np.empty((0, n_channels, 100)), np.empty((0, n_channels), dtype=bool)
    differences = np.stack(rows)
    valid = np.isfinite(differences).all(axis=2)
    return scope, differences, valid


def compute_curve_rows(analysis: GaitAnalysis, n_permutations: int = N_PERMUTATIONS) -> tuple[list[dict], list[dict]]:
    """Cluster rows and per-channel summary rows for every policy and signal."""
    clusters_out, summary_out = [], []
    for run in analysis.policies:
        for signal in SIGNALS:
            names = analysis.channels.joint_names if signal == "joint" else analysis.channels.muscle_names
            scope, differences, valid = difference_curves(analysis, run, signal)
            base = {"policy_id": run.policy.id, "label": run.label, "scope": scope, "signal": signal}
            signal_clusters, signal_summary = [], []
            for channel, name in enumerate(names):
                usable = valid[:, channel]
                n = int(usable.sum())
                if n < MIN_SUBJECTS or not is_testable(differences[usable, channel, :]):
                    continue
                row = {**base, "channel": name, "n_subjects": n, "min_p": min_attainable_p(n, n_permutations)}
                found = cluster_test(differences[usable, channel, :], n_permutations=n_permutations)
                row["p_min"] = min((c.p for c in found), default=1.0)
                row["_spans"] = [(c.start, c.end) for c in found if c.p < ALPHA]
                signal_summary.append(row)
                for cluster in found:
                    signal_clusters.append(
                        {
                            **row,
                            "cluster_start_pct": _pct(cluster.start, 100),
                            "cluster_end_pct": _pct(cluster.end, 100),
                            "t_mass": cluster.t_mass,
                            "p": cluster.p,
                        }
                    )
            holm = holm_correction([r["p_min"] for r in signal_summary])
            for row, corrected in zip(signal_summary, holm, strict=True):
                row["p_holm"] = float(corrected)
                row["significant"] = row["p_holm"] < ALPHA
                fraction = covered_fraction(row.pop("_spans"), 100) if row["significant"] else 0.0
                row["significant_fraction"] = fraction
            summary_out += signal_summary
            clusters_out += signal_clusters
    return clusters_out, summary_out


def _write(path: Path, fields, rows) -> Path:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return path


def _print_summary(analysis: GaitAnalysis, summary: list[dict]) -> None:
    print("\n  Cluster permutation tests (mean share of the cycle in clusters of Holm-significant channels):")
    for run in analysis.policies:
        parts = []
        for signal in SIGNALS:
            fractions = [
                r["significant_fraction"] for r in summary if r["policy_id"] == run.policy.id and r["signal"] == signal
            ]
            if fractions:
                parts.append(f"{signal} {100 * float(np.mean(fractions)):5.1f}% (n={len(fractions)} channels)")
        print(f"    {run.label.replace(chr(10), ' ')}: {'; '.join(parts) or 'no tested channel'}")


def write_curve_tests(analysis: GaitAnalysis) -> tuple[Path, Path] | None:
    """Compute, print, and write the cluster tests; ``None`` if no channel could be tested."""
    clusters, summary = compute_curve_rows(analysis)
    if not summary:
        return None
    _print_summary(analysis, summary)
    out = Path(analysis.plots_dir)
    return _write(out / CLUSTERS_FILE, CLUSTER_FIELDS, clusters), _write(out / SUMMARY_FILE, SUMMARY_FIELDS, summary)
