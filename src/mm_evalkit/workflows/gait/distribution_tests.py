"""Paired energy-distance tests of policy against human spread across subjects.

The rationale, computation, and references are in
:mod:`mm_evalkit.stats.distribution_tests`. Only subject-matched runs apply,
because a population profile has no between-subject spread.

For each policy and signal, ``X`` holds the per-subject policy profiles and ``Y``
the human profiles of the same subjects, both ``(subjects, channels, 100)``.
Muscle curves of both sides are peak-normalized per channel. A subject with any
non-finite value in either profile after normalization, for example a silent
muscle, is dropped. A signal with fewer than ``MIN_SUBJECTS`` remaining subjects
is skipped. Each channel is divided by its pooled standard deviation before the
multivariate test, and channels with zero pooled standard deviation are left out
of it. The test is paired: policy and human are exchangeable within each subject
under the null hypothesis. A significant result does not separate a difference
in location from a difference in spread. The dispersion ratio speaks to the
spread.

``distribution_tests.csv`` has one row per policy, signal, and channel. The
channel ``all`` is the multivariate test on the standardized channels. It carries
``energy_stat``, ``p``, and ``p_holm``, which is corrected over the ``all`` rows
of one policy. Every row has the dispersion ratio. Its interval is empty with
fewer than ten subjects.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from mm_evalkit.stats.distribution_tests import (
    MIN_SUBJECTS,
    dispersion_ratio,
    dispersion_ratio_interval,
    energy_test,
    standardize_channels,
)
from mm_evalkit.stats.wilcoxon import holm_correction

from .curve_tests import SIGNALS, policy_curves, prepare_curve
from .state import GaitAnalysis, PolicyRun

FILE = "distribution_tests.csv"
FIELDS = (
    "policy_id",
    "label",
    "signal",
    "channel",
    "n_subjects",
    "energy_stat",
    "p",
    "p_holm",
    "dispersion_ratio",
    "ratio_ci_low",
    "ratio_ci_high",
)
ALL = "all"


def matched_samples(analysis: GaitAnalysis, run: PolicyRun, signal: str) -> tuple[np.ndarray, np.ndarray] | None:
    """Policy and human profiles ``(subjects, channels, 100)`` of the usable matched subjects, or ``None``."""
    scope, curves = policy_curves(analysis, run, signal)
    if scope != "subject_matched":
        return None
    human_data = analysis.human.joint_data if signal == "joint" else analysis.human.muscle_data
    policy_rows, human_rows = [], []
    for position, subject in enumerate(analysis.human.subjects):
        policy = curves.get(int(subject))
        if policy is None:
            continue
        policy_flat = prepare_curve(policy, signal)
        human_flat = prepare_curve(human_data[position], signal)
        if np.isfinite(policy_flat).all() and np.isfinite(human_flat).all():
            policy_rows.append(policy_flat)
            human_rows.append(human_flat)
    if len(policy_rows) < MIN_SUBJECTS:
        return None
    return np.stack(policy_rows), np.stack(human_rows)


def _spread(x: np.ndarray, y: np.ndarray, resamples: int | None) -> dict:
    options = {} if resamples is None else {"resamples": resamples}
    low, high = dispersion_ratio_interval(x, y, **options)
    return {"dispersion_ratio": dispersion_ratio(x, y), "ratio_ci_low": low, "ratio_ci_high": high}


def compute_distribution_rows(
    analysis: GaitAnalysis, reps: int | None = None, resamples: int | None = None
) -> list[dict]:
    """Rows per policy, signal, and channel: the ``all`` row has the test, every row the ratio."""
    options = {} if reps is None else {"reps": reps}
    rows = []
    for run in analysis.policies:
        policy_rows, all_rows = [], []
        for signal in SIGNALS:
            samples = matched_samples(analysis, run, signal)
            if samples is None:
                continue
            names = analysis.channels.joint_names if signal == "joint" else analysis.channels.muscle_names
            base = {"policy_id": run.policy.id, "label": run.label, "signal": signal, "n_subjects": len(samples[0])}
            blank = {"energy_stat": float("nan"), "p": float("nan"), "p_holm": float("nan")}
            scaled_x, scaled_y, _ = standardize_channels(*samples)
            total, joint_spread = blank, dict.fromkeys(("dispersion_ratio", "ratio_ci_low", "ratio_ci_high"), np.nan)
            if scaled_x.shape[1]:
                result = energy_test(scaled_x, scaled_y, **options)
                total = {**blank, "energy_stat": result.statistic, "p": result.p}
                joint_spread = _spread(scaled_x, scaled_y, resamples)
            all_row = {**base, "channel": ALL, **total, **joint_spread}
            all_rows.append(all_row)
            policy_rows.append(all_row)
            for channel, name in enumerate(names):
                x, y = samples[0][:, channel], samples[1][:, channel]
                policy_rows.append({**base, "channel": name, **blank, **_spread(x, y, resamples)})
        for row, corrected in zip(all_rows, holm_correction([r["p"] for r in all_rows]), strict=True):
            row["p_holm"] = float(corrected)
        rows += policy_rows
    return rows


def _write(path: Path, fields, rows) -> Path:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _print_summary(rows: list[dict]) -> None:
    print("\n  Spread across subjects (dispersion ratio < 1: policy compresses human variability):")
    for row in rows:
        if row["channel"] != ALL:
            continue
        label = row["label"].replace(chr(10), " ")
        print(
            f"    {label} {row['signal']:6s} n={row['n_subjects']:3d} "
            f"ratio={row['dispersion_ratio']:6.3f} energy p_holm={row['p_holm']:.3f}"
        )


def write_distribution_tests(analysis: GaitAnalysis) -> Path | None:
    """Compute, print, and write the distribution tests; ``None`` if no run applies."""
    rows = compute_distribution_rows(analysis)
    if not rows:
        return None
    _print_summary(rows)
    return _write(Path(analysis.plots_dir) / FILE, FIELDS, rows)
