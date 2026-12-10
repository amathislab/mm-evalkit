"""Muscle on/off timing of policies against human EMG, per muscle.

The rationale, computation, parameters, and references are in
:mod:`mm_evalkit.stats.activation_timing`. Each unit is the subject-mean profile of
one subject, matched between policy and human. Policy activations of a muscle whose
peak stays below :data:`~mm_evalkit.stats.muscle_coordination.ACTIVATION_FLOOR`
(1 % of maximal activation) count as silent, because peak normalization would
otherwise turn their noise into a full pattern.

A population run compares the policy population profile with the mean human profile.
Both are averages across subjects, so their on and off phases are widened by the
same kind of between-subject timing variability. Comparing the policy average with
each individual human would widen only the policy side. Population rows are
descriptive and have no test. A population-only dataset such as Wang has no subject
ids, so its human rows are identified by position
(:attr:`~mm_evalkit.workflows.gait.state.HumanCohort.unit_ids`).

Every value is computed at the thresholds :data:`THRESHOLDS` (10, 20, and 30 % of the
channel peak), so the dependence on this convention is visible. Tests use
:data:`~mm_evalkit.stats.activation_timing.ACTIVATION_THRESHOLD` (20 %).

Values written to ``activation_timing_metrics.csv``:

* ``peak_activation``: the policy peak activation of the profile, on the 0 to 1 scale.
  Timing of a channel with a low peak rests on little activity.
* ``duty_cycle_human`` and ``duty_cycle_policy``: percent of the cycle active.
* ``jaccard``: overlap of the policy and the human active phases of the same subject
  (population scope: policy average against the human average).
* ``jaccard_human_human``: overlap of the two human profiles of one disjoint pair
  (unit ``a-b``), the between-subject reference. The human units are shuffled with a
  fixed seed and paired once per analysis.

Subject-matched analyses also write ``activation_timing_tests.csv``: a paired Wilcoxon
signed-rank test per muscle of the policy against the human duty cycle, and of the
policy-human against the human-human Jaccard index, with Holm correction over all
tests of one policy. The Jaccard test uses the disjoint pairs: for the pair
``(a, b)`` the policy value is the mean policy-human Jaccard index of ``a`` and ``b``,
and the reference is the human-human index of ``a`` and ``b``. A pair with an
undefined policy value for either subject is dropped. Each subject enters one unit,
so the units are independent. A mean overlap with all other humans as the reference
would share subjects between units.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from mm_evalkit.stats.activation_timing import ACTIVATION_THRESHOLD, activation_patterns, duty_cycle, jaccard
from mm_evalkit.stats.muscle_coordination import ACTIVATION_FLOOR, silence_below
from mm_evalkit.stats.wilcoxon import holm_correction, informative_p, paired_wilcoxon

from .motor_control import disjoint_pairs
from .numerics import finite_mean
from .state import GaitAnalysis, PolicyRun

THRESHOLDS = (0.1, ACTIVATION_THRESHOLD, 0.3)
METRICS_FILE = "activation_timing_metrics.csv"
TESTS_FILE = "activation_timing_tests.csv"
METRIC_FIELDS = ("policy_id", "label", "scope", "metric", "channel", "threshold", "unit_id", "value")
TEST_FIELDS = (
    "policy_id",
    "label",
    "metric",
    "channel",
    "threshold",
    "comparison",
    "n",
    "n_nonzero",
    "median_policy",
    "median_reference",
    "median_diff",
    "W",
    "p",
    "p_holm",
    "effect_size",
    "note",
)


def _row(run: PolicyRun | None, scope: str, metric: str, channel: str, threshold, unit_id, value) -> dict:
    return {
        "policy_id": "" if run is None else run.policy.id,
        "label": "Human" if run is None else run.label,
        "scope": scope,
        "metric": metric,
        "channel": channel,
        "threshold": "" if threshold is None else float(threshold),
        "unit_id": str(unit_id),
        "value": float(value),
    }


def _policy_profiles(analysis: GaitAnalysis, run: PolicyRun) -> tuple[str, dict]:
    """Subject-mean profiles keyed by subject, or the population profile, with the activation floor applied."""
    per_subject = run.profiles.per_subject_muscle
    if analysis.subject_based and per_subject:
        selected = set(analysis.human.subjects)
        profiles = {int(s): p for s, p in per_subject.items() if int(s) in selected}
        scope = "subject_matched"
    else:
        profiles = {"population": run.profiles.avg_muscle_gaits}
        scope = "population"
    return scope, {unit: silence_below(profile, ACTIVATION_FLOOR) for unit, profile in profiles.items()}


def _human_pair_rows(muscles, pairs, patterns, threshold) -> list[dict]:
    """Human-human Jaccard index of each disjoint pair of human units, per muscle."""
    rows = []
    for first, second in pairs:
        for m, muscle in enumerate(muscles):
            value = jaccard(patterns[first][m], patterns[second][m])
            rows.append(_row(None, "human_human", "jaccard_human_human", muscle, threshold, f"{first}-{second}", value))
    return rows


def compute_activation_timing_rows(analysis: GaitAnalysis) -> list[dict]:
    """Peak activations, duty cycles, and Jaccard overlaps of the current selection."""
    muscles = tuple(analysis.channels.muscle_names)
    human = analysis.human
    units = [str(unit) for unit in human.unit_ids]
    pairs = disjoint_pairs(units)
    human_mean = np.mean(human.muscle_data, axis=0)
    population_runs = [run for run in analysis.policies if _policy_profiles(analysis, run)[0] == "population"]

    rows = []
    for run in analysis.policies:
        scope, profiles = _policy_profiles(analysis, run)
        for unit_id, profile in profiles.items():
            for m, muscle in enumerate(muscles):
                rows.append(_row(run, scope, "peak_activation", muscle, None, unit_id, np.max(profile[m])))
    for threshold in THRESHOLDS:
        human_patterns = {
            unit: activation_patterns(human.muscle_data[i], threshold=threshold) for i, unit in enumerate(units)
        }
        for unit in units:
            for m, muscle in enumerate(muscles):
                rows.append(
                    _row(
                        None, "human", "duty_cycle_human", muscle, threshold, unit, duty_cycle(human_patterns[unit][m])
                    )
                )
        rows += _human_pair_rows(muscles, pairs, human_patterns, threshold)
        mean_patterns = activation_patterns(human_mean, threshold=threshold) if population_runs else None
        if mean_patterns is not None:
            for m, muscle in enumerate(muscles):
                value = duty_cycle(mean_patterns[m])
                rows.append(_row(None, "human_population", "duty_cycle_human", muscle, threshold, "population", value))

        for run in analysis.policies:
            scope, profiles = _policy_profiles(analysis, run)
            for unit_id, profile in profiles.items():
                patterns = activation_patterns(profile, threshold=threshold)
                for m, muscle in enumerate(muscles):
                    rows.append(
                        _row(run, scope, "duty_cycle_policy", muscle, threshold, unit_id, duty_cycle(patterns[m]))
                    )
                    if scope == "population":
                        value = jaccard(patterns[m], mean_patterns[m])
                    else:
                        matched = human_patterns.get(str(unit_id))
                        value = jaccard(patterns[m], matched[m]) if matched is not None else np.nan
                    rows.append(_row(run, scope, "jaccard", muscle, threshold, unit_id, value))
    return rows


def _values(rows, policy_id: str, scope: str, metric: str, channel: str, threshold) -> dict[str, float]:
    return {
        row["unit_id"]: row["value"]
        for row in rows
        if row["policy_id"] == policy_id
        and row["scope"] == scope
        and row["metric"] == metric
        and row["channel"] == channel
        and row["threshold"] == threshold
    }


def jaccard_pairs(rows, policy_id: str, muscle: str, threshold) -> tuple[dict[str, float], dict[str, float]]:
    """Policy-human and human-human Jaccard index per disjoint subject pair of one muscle."""
    policy = _values(rows, policy_id, "subject_matched", "jaccard", muscle, threshold)
    reference = _values(rows, "", "human_human", "jaccard_human_human", muscle, threshold)
    nan = float("nan")
    values = {}
    for key in reference:
        first, second = key.split("-")
        values[key] = (policy.get(first, nan) + policy.get(second, nan)) / 2.0
    return values, reference


def _test_row(run: PolicyRun, metric: str, muscle: str, comparison: str, policy: dict, reference: dict) -> dict:
    units = sorted(set(policy) & set(reference))
    result = paired_wilcoxon([policy[u] for u in units], [reference[u] for u in units])
    return {
        "policy_id": run.policy.id,
        "label": run.label,
        "metric": metric,
        "channel": muscle,
        "threshold": ACTIVATION_THRESHOLD,
        "comparison": comparison,
        "n": result["n"],
        "n_nonzero": result["n_nonzero"],
        "median_policy": result["median_a"],
        "median_reference": result["median_b"],
        "median_diff": result["median_diff"],
        "W": result["W"],
        "p": informative_p(result),
        "p_holm": float("nan"),
        "effect_size": result["effect_size"],
        "note": result["note"],
    }


def compute_activation_timing_tests(analysis: GaitAnalysis, rows: list[dict]) -> list[dict]:
    """Paired Wilcoxon tests per policy and muscle at the primary threshold, Holm-corrected per policy."""
    if not analysis.subject_based:
        return []
    threshold = ACTIVATION_THRESHOLD
    tests = []
    for run in analysis.policies:
        if _policy_profiles(analysis, run)[0] != "subject_matched":
            continue
        run_tests = []
        for muscle in analysis.channels.muscle_names:
            policy = _values(rows, run.policy.id, "subject_matched", "duty_cycle_policy", muscle, threshold)
            reference = _values(rows, "", "human", "duty_cycle_human", muscle, threshold)
            run_tests.append(_test_row(run, "duty_cycle", muscle, "policy vs human", policy, reference))
        for muscle in analysis.channels.muscle_names:
            policy, reference = jaccard_pairs(rows, run.policy.id, muscle, threshold)
            comparison = "policy-human vs human-human, disjoint subject pairs"
            run_tests.append(_test_row(run, "jaccard", muscle, comparison, policy, reference))
        for test, corrected in zip(run_tests, holm_correction([t["p"] for t in run_tests]), strict=True):
            test["p_holm"] = float(corrected)
        tests += run_tests
    return tests


def _write(path: Path, fields, rows) -> Path:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _print_summary(analysis: GaitAnalysis, rows: list[dict]) -> None:
    print("\n  Activation timing at 20 % of peak (mean over muscles and units; human reference in brackets):")
    primary = [row for row in rows if row["threshold"] == ACTIVATION_THRESHOLD]
    for run in analysis.policies:
        scope = _policy_profiles(analysis, run)[0]
        human_scope = "human" if scope == "subject_matched" else "human_population"
        duty = finite_mean(
            [r["value"] for r in primary if r["policy_id"] == run.policy.id and r["metric"] == "duty_cycle_policy"]
        )
        overlap = finite_mean(
            [r["value"] for r in primary if r["policy_id"] == run.policy.id and r["metric"] == "jaccard"]
        )
        human_duty = finite_mean(
            [r["value"] for r in primary if r["scope"] == human_scope and r["metric"] == "duty_cycle_human"]
        )
        human_overlap = finite_mean([r["value"] for r in primary if r["metric"] == "jaccard_human_human"])
        name = run.label.replace(chr(10), " ")
        print(
            f"    {name} ({scope}): duty cycle {duty:5.1f} % [{human_duty:5.1f}], Jaccard {overlap:.2f} [{human_overlap:.2f}]"
        )


def write_activation_timing(analysis: GaitAnalysis) -> tuple[Path, Path | None] | None:
    """Compute, print, and write the timing metrics and paired tests.

    Returns the metrics path and the tests path (``None`` without paired
    tests), or ``None`` when there are no policies, muscles, or human profiles.
    """
    if not analysis.policies or not analysis.channels.muscle_names or analysis.human.n_subjects == 0:
        return None
    rows = compute_activation_timing_rows(analysis)
    _print_summary(analysis, rows)
    metrics_path = _write(Path(analysis.plots_dir) / METRICS_FILE, METRIC_FIELDS, rows)
    tests = compute_activation_timing_tests(analysis, rows)
    tests_path = _write(Path(analysis.plots_dir) / TESTS_FILE, TEST_FIELDS, tests) if tests else None
    return metrics_path, tests_path
