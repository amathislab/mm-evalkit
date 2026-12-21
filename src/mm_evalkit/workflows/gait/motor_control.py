"""Co-contraction, muscle synergies, and movement smoothness for gait analyses.

The rationale and references for each measure are in
:mod:`mm_evalkit.stats.muscle_coordination` and :mod:`mm_evalkit.stats.smoothness`.
Each measure uses the unit that the human data provide:

* Co-contraction and synergies use the subject-mean activation profile of each
  policy subject and the subject-mean EMG profile of the matching human subject. A
  population-only dataset scores the policy population profile against every human
  profile. Human rows carry the subject id, or the row position when the cohort
  lists no subjects (:attr:`~mm_evalkit.workflows.gait.state.HumanCohort.unit_ids`).
* Policy activations of a muscle whose peak stays below :data:`ACTIVATION_FLOOR`
  (1 % of maximal activation) are set to zero first. Peak normalization would
  otherwise scale a near-silent muscle to the range of an active one.
* ``cocontraction_index`` compares peak-normalized profiles. It measures the
  temporal overlap of the two activity patterns and ignores their amplitude. A pair
  with exactly one silent muscle has an index of 0.
* ``coactivation`` is the mean of ``min(a, b)`` over the cycle on the physical
  scale: activation for the policy, and EMG relative to maximal voluntary
  contraction (MVC) for the human datasets in :data:`MVC_NORMALIZED_DATASETS`.
  Gait120 divides each muscle's EMG by the larger of its MVC trial and its task
  peak (Boo et al., 2025). The mapping from EMG to activation is nonlinear and
  muscle-specific (Buchanan et al., 2004), so policy and human values are reported
  side by side without a test.
* Synergy weights are compared at one synergy count for all profiles: the median
  count that reaches :data:`VAF_THRESHOLD` over the human profiles, capped at
  :data:`MAX_SYNERGIES`. A profile whose VAF stays below the threshold at the
  largest extracted count gets that count plus one. This censored value keeps the
  profile in the signed-rank test with the highest rank. Silent muscles enter the
  factorization as zero rows, so a policy with a silent muscle stays in the tests.
* Smoothness uses the raw rollout joint trajectories at the rollout ``dt``. Each
  episode is low-pass filtered and differentiated as a whole, and the velocity is
  then cut into the retained gait cycles
  (:func:`mm_evalkit.stats.smoothness.segment_smoothness`). The reference is the
  trajectory the policy tracked over the same frames. Phase-normalized cycles are
  not used because their linear interpolation adds high-frequency content.

Every value is written to ``motor_control_metrics.csv``. Subject-based analyses
also write ``motor_control_tests.csv`` with paired Wilcoxon signed-rank tests of
the policy against the matching human or tracked reference, Holm-corrected over
all tests of one policy. Each gait selection is a separate analysis, and its tests
are not corrected for the other selections.

Synergy similarity is tested on disjoint subject pairs. The subjects with a finite
policy-human similarity are shuffled with a fixed seed and paired. For the pair
``(a, b)`` the policy value is the mean policy-human similarity of ``a`` and ``b``,
and the reference is the human-human similarity of ``a`` and ``b``. Each subject
enters one unit, so the units are independent. A mean over all other humans as the
reference would share subjects between units.

A non-significant Wilcoxon test does not show that a policy matches the reference.
Each test row therefore also carries a paired equivalence test (two one-sided
Wilcoxon signed-rank tests, TOST, :func:`mm_evalkit.stats.wilcoxon.paired_equivalence`)
of the pseudomedian of the paired differences, estimated by ``hl_diff``
(Hodges-Lehmann). The margin of interest is :data:`EQUIVALENCE_SD_FRACTION` times
the population standard deviation of the reference values: the human values, the
tracked-reference smoothness values, or the human-human similarities. The fraction
is a convention. A smaller fraction demands a closer match and yields fewer
equivalent results, so the fraction must be reported with the conclusion.

The population SD is unknown. A bound of half the sample SD declared equivalence in
27 % to 37 % of simulated datasets whose true difference was exactly half the
population SD with little spread (20 and 120 subjects, normal and exponential
reference values). The bound in
``equivalence_bound`` is therefore :data:`EQUIVALENCE_SD_FRACTION` times a one-sided
lower confidence limit of the SD (BCa bootstrap with :data:`BOUND_RESAMPLES`
resamples, :func:`scipy.stats.bootstrap`). Its level is ``1 - BOUND_ALPHA / m`` for
the ``m`` equivalence tests of one policy. ``p_tost_holm`` is Holm-corrected over the
TOST p-values of one policy, and ``equivalent`` means ``p_tost_holm < TOST_ALPHA``.
A smaller bound only makes equivalence harder to show, so the probability of any
false equivalence claim among the tests of one policy stays below
``BOUND_ALPHA + TOST_ALPHA = 0.05``. In the simulations above, this procedure
declared equivalence in at most 1.6 % of datasets. Without a true difference and
with paired noise of 0.5 SD, it declared equivalence in 70 % (normal) and 46 %
(exponential) of datasets with 20 subjects and in all datasets with 120 subjects.
``scripts/simulations/tost_bound.py`` reproduces these numbers for one test per
policy. The smallest one-sided p of ``n_tost`` pairs is ``2 ** -n_tost``, so
equivalence needs ``2 ** -n_tost < TOST_ALPHA / m``.

* Boo, J., Seo, D., Kim, M., & Koo, S. (2025). Comprehensive human locomotion and
  electromyography dataset: Gait120. Scientific Data, 12, 1023.
  https://doi.org/10.1038/s41597-025-05391-0
* Buchanan, T. S., Lloyd, D. G., Manal, K., & Besier, T. F. (2004).
  Neuromusculoskeletal modeling: estimation of muscle forces and joint moments and
  movements from measurements of neural command. Journal of Applied Biomechanics,
  20(4), 367-395. https://doi.org/10.1123/jab.20.4.367
* Schuirmann, D. J. (1987). A comparison of the two one-sided tests procedure and the
  power approach for assessing the equivalence of average bioavailability. Journal of
  Pharmacokinetics and Biopharmaceutics, 15, 657-680.
  https://doi.org/10.1007/BF01068419
* Lakens, D. (2017). Equivalence tests: a practical primer for t tests, correlations,
  and meta-analyses. Social Psychological and Personality Science, 8, 355-362.
  https://doi.org/10.1177/1948550617697177
* Lakens, D., Scheel, A. M., & Isager, P. M. (2018). Equivalence testing for
  psychological research: a tutorial. Advances in Methods and Practices in
  Psychological Science, 1, 259-269. https://doi.org/10.1177/2515245918770963
"""

from __future__ import annotations

import csv
import math
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import numpy as np
from scipy.stats import bootstrap

from mm_evalkit.stats.muscle_coordination import (
    ACTIVATION_FLOOR,
    Synergies,
    coactivation,
    cocontraction_index,
    extract_synergies,
    peak_normalize,
    silence_below,
    synergies_for_vaf,
    synergy_similarity,
)
from mm_evalkit.stats.smoothness import segment_smoothness
from mm_evalkit.stats.wilcoxon import (
    hodges_lehmann,
    holm_correction,
    informative_p,
    paired_equivalence,
    paired_wilcoxon,
)

from .numerics import finite_mean
from .state import GaitAnalysis, PolicyRun

# Agonist-antagonist pairs: ankle dorsiflexor against plantarflexors, and the
# quadriceps-hamstring and quadriceps-gastrocnemius pairs of Lewek et al. (2004).
# Pairs whose muscles are not both evaluated are skipped.
COCONTRACTION_PAIRS = (
    ("tibant_r", "soleus_r"),
    ("tibant_r", "gasmed_r"),
    ("vaslat_r", "bflh_r"),
    ("vasmed_r", "semiten_r"),
    ("vasmed_r", "semimem_r"),
    ("vaslat_r", "gaslat_r"),
    ("vasmed_r", "gasmed_r"),
)
MAX_SYNERGIES = 6
VAF_THRESHOLD = 0.90
MVC_NORMALIZED_DATASETS = frozenset({"Gait120"})
EQUIVALENCE_SD_FRACTION = 0.5
EQUIVALENCE_ALPHA = 0.05
# One half of the error rate covers the estimated bound, the other the tests.
BOUND_ALPHA = EQUIVALENCE_ALPHA / 2
TOST_ALPHA = EQUIVALENCE_ALPHA - BOUND_ALPHA
BOUND_RESAMPLES = 9999
SPLIT_SEED = 0
# Rollout joint arrays start with six root coordinates (see policy_data and loading).
ROOT_COORDINATES = 6

METRICS_FILE = "motor_control_metrics.csv"
TESTS_FILE = "motor_control_tests.csv"
METRIC_FIELDS = ("policy_id", "label", "scope", "metric", "channel", "unit", "unit_id", "value")
TEST_FIELDS = (
    "policy_id",
    "label",
    "metric",
    "channel",
    "comparison",
    "n",
    "n_nonzero",
    "median_policy",
    "median_reference",
    "median_diff",
    "hl_diff",
    "W",
    "p",
    "p_holm",
    "effect_size",
    "n_tost",
    "equivalence_bound",
    "p_tost",
    "p_tost_holm",
    "equivalent",
    "note",
)

SynergySet = list[Synergies] | None


def available_pairs(muscle_names: Iterable[str]) -> tuple[tuple[str, str], ...]:
    """The configured antagonist pairs whose two muscles are both evaluated."""
    names = set(muscle_names)
    return tuple(pair for pair in COCONTRACTION_PAIRS if pair[0] in names and pair[1] in names)


def _pair_label(pair: tuple[str, str]) -> str:
    return f"{pair[0]}-{pair[1]}"


def _pair_values(function, profile: np.ndarray, muscle_names: tuple[str, ...], pairs) -> dict[str, float]:
    index = {name: i for i, name in enumerate(muscle_names)}
    return {_pair_label(pair): function(profile[index[pair[0]]], profile[index[pair[1]]]) for pair in pairs}


def _synergies(profile: np.ndarray) -> SynergySet:
    """Synergies for 1..MAX_SYNERGIES of one profile; ``None`` if it is not finite or all silent."""
    array = np.asarray(profile, dtype=float)
    if not np.isfinite(array).all():
        return None
    patterns = np.nan_to_num(peak_normalize(array), nan=0.0)
    if not np.any(patterns > 0):
        return None
    upper = min(MAX_SYNERGIES, patterns.shape[0])
    return [extract_synergies(patterns, k) for k in range(1, upper + 1)]


def _synergy_count(synergies: SynergySet) -> int | None:
    """Smallest count reaching the VAF threshold; one more than the largest extracted count if none does."""
    if synergies is None:
        return None
    count = synergies_for_vaf([s.vaf for s in synergies], VAF_THRESHOLD)
    return len(synergies) + 1 if count is None else count


def reference_synergy_count(human: Mapping) -> int | None:
    """Median human synergy count, rounded up and capped at the largest extracted count."""
    sets = [synergies for synergies in human.values() if synergies is not None]
    if not sets:
        return None
    counts = [_synergy_count(synergies) for synergies in sets]
    return min(math.ceil(float(np.median(counts))), min(len(synergies) for synergies in sets))


def _weights(synergies: SynergySet, k: int | None) -> np.ndarray | None:
    if synergies is None or k is None or k > len(synergies):
        return None
    return synergies[k - 1].weights


def _row(run: PolicyRun | None, scope: str, metric: str, channel: str, unit: str, unit_id, value) -> dict:
    return {
        "policy_id": "" if run is None else run.policy.id,
        "label": "Human" if run is None else run.label,
        "scope": scope,
        "metric": metric,
        "channel": channel,
        "unit": unit,
        "unit_id": str(unit_id),
        "value": float(value) if value is not None else float("nan"),
    }


def _coordination_rows(
    run, scope, unit, unit_id, profile, muscles, pairs, *, physical_scale: bool
) -> tuple[list[dict], SynergySet]:
    """Co-contraction, coactivation, and synergy rows of one profile, with its synergies."""
    rows = [
        _row(run, scope, "cocontraction_index", channel, unit, unit_id, value)
        for channel, value in _pair_values(cocontraction_index, profile, muscles, pairs).items()
    ]
    if physical_scale:
        rows += [
            _row(run, scope, "coactivation", channel, unit, unit_id, value)
            for channel, value in _pair_values(coactivation, profile, muscles, pairs).items()
        ]
    synergies = _synergies(profile)
    if synergies is not None:
        rows += [
            _row(run, scope, "synergy_vaf", f"k={k}", unit, unit_id, s.vaf) for k, s in enumerate(synergies, start=1)
        ]
    rows.append(_row(run, scope, "synergy_count_vaf90", "all_muscles", unit, unit_id, _synergy_count(synergies)))
    return rows, synergies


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


def _cycle_smoothness(analysis: GaitAnalysis, run: PolicyRun) -> dict:
    """Policy and tracked-reference smoothness of every selected raw gait cycle."""
    selected = set(analysis.human.subjects) if analysis.subject_based else None
    columns = np.asarray(analysis.channels.joint_indices_myo) + ROOT_COORDINATES
    scores: dict = {}
    if not any(record["reason"] == "ok" and record["gait_indexes"] for record in run.episode_gait_records):
        return scores
    with np.load(run.policy.trajectory_path, allow_pickle=False) as archive:
        fs = 1.0 / float(np.asarray(archive["dt"]).item())
        for record in run.episode_gait_records:
            if record["reason"] != "ok":
                continue
            unit = "population" if selected is None else record["subject_id"]
            if selected is not None and unit not in selected:
                continue
            segments = [
                (start, end)
                for position, (start, end) in enumerate(record["gait_indexes"])
                if analysis.gait_position is None or position == analysis.gait_position
            ]
            if not segments:
                continue
            episode = record["episode"]
            policy = segment_smoothness(
                np.asarray(archive[f"episode_{episode}_joint_positions"])[:, columns], fs, segments
            )
            reference = segment_smoothness(
                np.asarray(archive[f"episode_{episode}_traj_qpos"])[:, columns], fs, segments
            )
            scores.setdefault(unit, []).extend(
                (p, r) for p, r in zip(policy, reference, strict=True) if p is not None and r is not None
            )
    return scores


def _smoothness_rows(run: PolicyRun, scope: str, scores: dict) -> list[dict]:
    rows = []
    unit = "subject" if scope == "subject_matched" else "population"
    for unit_id, cycles in scores.items():
        for metric in ("sparc", "ldlj"):
            policy = finite_mean([getattr(policy, metric) for policy, _ in cycles])
            reference = finite_mean([getattr(reference, metric) for _, reference in cycles])
            rows.append(_row(run, scope, f"smoothness_{metric}", "joint_space", unit, unit_id, policy))
            rows.append(_row(run, "reference", f"smoothness_{metric}", "joint_space", unit, unit_id, reference))
    return rows


def compute_motor_control_rows(analysis: GaitAnalysis) -> list[dict]:
    """Every co-contraction, coactivation, synergy, and smoothness value of the current selection."""
    muscles = tuple(analysis.channels.muscle_names)
    pairs = available_pairs(muscles)
    human = analysis.human
    human_physical = getattr(analysis.config, "dataset_name", None) in MVC_NORMALIZED_DATASETS
    human_unit = "subject" if human.subjects else "profile"

    rows = []
    human_synergies = {}
    for position, unit_id in enumerate(human.unit_ids):
        unit_rows, human_synergies[unit_id] = _coordination_rows(
            None,
            "human",
            human_unit,
            unit_id,
            human.muscle_data[position],
            muscles,
            pairs,
            physical_scale=human_physical,
        )
        rows += unit_rows
    k_ref = reference_synergy_count(human_synergies)
    weights = {unit_id: _weights(s, k_ref) for unit_id, s in human_synergies.items()}
    units = list(weights)
    for i, first in enumerate(units):
        for second in units[i + 1 :]:
            if weights[first] is not None and weights[second] is not None:
                value = synergy_similarity(weights[first], weights[second])
                rows.append(
                    _row(None, "human_human", "synergy_similarity", f"k={k_ref}", "pair", f"{first}-{second}", value)
                )

    for run in analysis.policies:
        scope, profiles = _policy_profiles(analysis, run)
        unit = "subject" if scope == "subject_matched" else "population"
        for unit_id, profile in profiles.items():
            unit_rows, synergies = _coordination_rows(
                run, scope, unit, unit_id, profile, muscles, pairs, physical_scale=True
            )
            rows += unit_rows
            policy_weights = _weights(synergies, k_ref)
            if policy_weights is None:
                continue
            targets = [unit_id] if scope == "subject_matched" else units
            for target in targets:
                if weights.get(target) is not None:
                    value = synergy_similarity(policy_weights, weights[target])
                    rows.append(_row(run, scope, "synergy_similarity", f"k={k_ref}", human_unit, target, value))
        rows += _smoothness_rows(run, scope, _cycle_smoothness(analysis, run))
    return rows


def _values(rows, policy_id: str, scope: str, metric: str, channel: str) -> dict[str, float]:
    return {
        row["unit_id"]: row["value"]
        for row in rows
        if row["policy_id"] == policy_id
        and row["scope"] == scope
        and row["metric"] == metric
        and row["channel"] == channel
    }


def _shuffled(units: Iterable[str], seed: int = SPLIT_SEED) -> list[str]:
    return [str(unit) for unit in np.random.default_rng(seed).permutation(sorted(units))]


def disjoint_pairs(units: Iterable[str], seed: int = SPLIT_SEED) -> list[tuple[str, str]]:
    """Disjoint pairs of the units after a seeded shuffle; an odd unit out is dropped."""
    order = _shuffled(units, seed)
    return [(order[i], order[i + 1]) for i in range(0, len(order) - 1, 2)]


def _similarity_pairs(rows, policy_id: str) -> tuple[dict[str, float], dict[str, float]]:
    """Policy and human-human similarity per disjoint subject pair."""
    policy = {
        row["unit_id"]: row["value"]
        for row in rows
        if row["policy_id"] == policy_id
        and row["scope"] == "subject_matched"
        and row["metric"] == "synergy_similarity"
        and np.isfinite(row["value"])
    }
    human = {
        frozenset(row["unit_id"].split("-")): row["value"]
        for row in rows
        if row["scope"] == "human_human" and row["metric"] == "synergy_similarity"
    }
    policy_values, reference_values = {}, {}
    for first, second in disjoint_pairs(policy):
        key = f"{first}-{second}"
        policy_values[key] = (policy[first] + policy[second]) / 2.0
        reference_values[key] = human.get(frozenset((first, second)), float("nan"))
    return policy_values, reference_values


def _sample_sd(values, axis=-1):
    return np.std(values, ddof=1, axis=axis)


def equivalence_bound(reference_values: Sequence[float], n_tests: int = 1) -> float:
    """:data:`EQUIVALENCE_SD_FRACTION` times a one-sided lower confidence limit of the reference SD.

    The limit is a BCa bootstrap limit at level ``1 - BOUND_ALPHA / n_tests``. NaN
    for fewer than three finite values, constant values, or an undefined limit.
    """
    values = np.asarray(reference_values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size < 3 or np.ptp(values) == 0:
        return float("nan")
    result = bootstrap(
        (values,),
        _sample_sd,
        confidence_level=1.0 - BOUND_ALPHA / n_tests,
        alternative="greater",
        method="BCa",
        n_resamples=BOUND_RESAMPLES,
        rng=np.random.default_rng(SPLIT_SEED),
    )
    low = float(result.confidence_interval.low)
    return EQUIVALENCE_SD_FRACTION * low if np.isfinite(low) and low > 0 else float("nan")


def _test_row(
    run: PolicyRun, metric: str, channel: str, comparison: str, policy: dict, reference: dict, n_tests: int
) -> dict:
    units = sorted(set(policy) & set(reference))
    policy_values = [policy[u] for u in units]
    reference_values = [reference[u] for u in units]
    result = paired_wilcoxon(policy_values, reference_values)
    paired = [r for p, r in zip(policy_values, reference_values, strict=True) if np.isfinite(p) and np.isfinite(r)]
    bound = equivalence_bound(paired, n_tests)
    equivalence = paired_equivalence(policy_values, reference_values, bound, alpha=TOST_ALPHA)
    return {
        "policy_id": run.policy.id,
        "label": run.label,
        "metric": metric,
        "channel": channel,
        "comparison": comparison,
        "n": result["n"],
        "n_nonzero": result["n_nonzero"],
        "median_policy": result["median_a"],
        "median_reference": result["median_b"],
        "median_diff": result["median_diff"],
        "hl_diff": hodges_lehmann(policy_values, reference_values),
        "W": result["W"],
        "p": informative_p(result),
        "p_holm": float("nan"),
        "effect_size": result["effect_size"],
        "n_tost": equivalence["n"],
        "equivalence_bound": equivalence["bound"],
        "p_tost": equivalence["p_tost"],
        "p_tost_holm": float("nan"),
        "equivalent": False,
        "note": result["note"],
    }


def compute_motor_control_tests(analysis: GaitAnalysis, rows: list[dict]) -> list[dict]:
    """Paired Wilcoxon and equivalence tests of each policy against its matched reference, per subject."""
    if not analysis.subject_based:
        return []
    comparisons = [
        *(
            ("cocontraction_index", _pair_label(pair), "human")
            for pair in available_pairs(analysis.channels.muscle_names)
        ),
        ("synergy_vaf", "k=1", "human"),
        ("synergy_count_vaf90", "all_muscles", "human"),
        ("smoothness_sparc", "joint_space", "reference"),
        ("smoothness_ldlj", "joint_space", "reference"),
    ]
    tests = []
    for run in analysis.policies:
        inputs = []
        for metric, channel, reference_scope in comparisons:
            policy = _values(rows, run.policy.id, "subject_matched", metric, channel)
            reference_id = "" if reference_scope == "human" else run.policy.id
            reference = _values(rows, reference_id, reference_scope, metric, channel)
            inputs.append((metric, channel, f"policy vs {reference_scope}", policy, reference))
        if any(row["policy_id"] == run.policy.id and row["metric"] == "synergy_similarity" for row in rows):
            channel = next(
                r["channel"] for r in rows if r["policy_id"] == run.policy.id and r["metric"] == "synergy_similarity"
            )
            policy, reference = _similarity_pairs(rows, run.policy.id)
            comparison = "policy-human vs human-human, disjoint subject pairs"
            inputs.append(("synergy_similarity", channel, comparison, policy, reference))
        policy_tests = [_test_row(run, *test_input, n_tests=len(inputs)) for test_input in inputs]
        for test, corrected in zip(policy_tests, holm_correction([t["p"] for t in policy_tests]), strict=True):
            test["p_holm"] = float(corrected)
        for test, corrected in zip(policy_tests, holm_correction([t["p_tost"] for t in policy_tests]), strict=True):
            test["p_tost_holm"] = float(corrected)
            test["equivalent"] = bool(corrected < TOST_ALPHA)
        tests += policy_tests
    return tests


def _write(path: Path, fields, rows) -> Path:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _print_summary(analysis: GaitAnalysis, rows: list[dict]) -> None:
    print("\n  Motor control (mean over units; human or tracked reference in brackets):")
    scope = "subject_matched" if analysis.subject_based else "population"
    for run in analysis.policies:
        print(f"    {run.label.replace(chr(10), ' ')}:")
        keys = sorted({(r["metric"], r["channel"]) for r in rows if r["policy_id"] == run.policy.id})
        for metric, channel in keys:
            if metric == "synergy_similarity":
                reference_scope, reference_id = "human_human", ""
            elif metric.startswith("smoothness"):
                reference_scope, reference_id = "reference", run.policy.id
            else:
                reference_scope, reference_id = "human", ""
            policy = finite_mean(list(_values(rows, run.policy.id, scope, metric, channel).values()))
            reference = finite_mean(list(_values(rows, reference_id, reference_scope, metric, channel).values()))
            print(f"      {metric:22s} {channel:22s} {policy:8.3f} [{reference:8.3f}]")


def write_motor_control_metrics(analysis: GaitAnalysis) -> tuple[Path, Path | None]:
    """Compute, print, and write the motor-control metrics and their paired tests."""
    rows = compute_motor_control_rows(analysis)
    _print_summary(analysis, rows)
    metrics_path = _write(Path(analysis.plots_dir) / METRICS_FILE, METRIC_FIELDS, rows)
    tests = compute_motor_control_tests(analysis, rows)
    tests_path = _write(Path(analysis.plots_dir) / TESTS_FILE, TEST_FIELDS, tests) if tests else None
    return metrics_path, tests_path
