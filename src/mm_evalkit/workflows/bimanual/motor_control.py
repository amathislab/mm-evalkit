"""Movement smoothness and elbow co-contraction of policies and humans (ULTRA-MoCap).

Why these measures
------------------
Joint-angle RMSE and waveform correlation are computed on repetition-averaged
cycles. Averaging removes fluctuations that differ between repetitions, so a
policy with jitter or bang-bang control can match the human average and still
move unlike a human. Human arm movements are smooth, and biomechanical user
models in HCI use jerk-based costs for this reason. Smoothness is therefore
scored on single repetitions.

Averaged activation correlations also hide how much antagonist muscles are
active together. Co-contraction stiffens the joint and changes movement
accuracy and effort (Gribble et al., 2003). A policy that reaches the human
joint trajectory with a different agonist-antagonist balance is not
human-like, and this affects the effort and fatigue predictions of HCI
movement models.

Computation
-----------
All values are computed per movement cycle. The cycles are the repetitions that
the workflow detects on the reference kinematics (``cycle_boundaries``) and, for
sEMG, the subset fully covered by all electrodes (``muscle_cycle_boundaries``).

* Smoothness: the raw angle trajectory of the :data:`~.constants.PRIMARY_JOINTS` of
  the analyzed arm, before time normalization, is low-pass filtered and
  differentiated as a whole at ``CONTROL_FREQUENCY_HZ`` (100 Hz), and the velocity
  is cut into the cycles (:func:`mm_evalkit.stats.smoothness.segment_smoothness`).
  This returns SPARC of the joint-space speed (Balasubramanian et al., 2012, 2015)
  and LDLJ of the angular-velocity vector (Hogan & Sternad, 2009) per cycle. Values
  closer to zero are smoother. The policy uses ``policy_qpos``. The human uses
  ``reference_qpos``, the retargeted motion capture trajectory that the rollout
  tracks over the same frames. Time normalization is avoided because linear
  interpolation adds its own high-frequency content.
* Co-contraction: for each cycle, the Falconer and Winter (1985) index
  ``CCI = 200 * sum(min(a, b)) / sum(a + b)`` in percent, with biceps brachii as
  ``a`` and triceps brachii (long head) as ``b``. The human signals are the IM
  EMG4 and IM EMG5 envelopes. The policy signals are the electrode-mapped
  actuators combined as in the EMG comparison (:func:`.muscles.combine_groups`):
  the mean of BIClong and BICshort for IM EMG4, and TRIlong for IM EMG5. The
  signals are the time-normalized cycles (100 points) that the EMG comparison
  already uses. The sEMG is not scaled to maximal voluntary contraction, so each
  channel is scaled per subject and source with
  :func:`mm_evalkit.stats.muscle_coordination.range_normalize`: the floor and peak
  of the subject's trial-mean profiles map to 0 and 1. Per-cycle peak
  normalization would scale the noise floor of a quiet triceps envelope to the
  range of an active muscle. For two Gaussian bursts with an SD of 8 % of the cycle,
  centered at 30 % and 70 % of the cycle, a constant envelope floor of 5 % of the
  peak raised the per-cycle peak-normalized index from 1.2 % to 21.1 %. Range
  normalization returned 1.2 %. Policy channels whose peak activation stays below
  :data:`~mm_evalkit.stats.muscle_coordination.ACTIVATION_FLOOR` count as silent.

Unit of analysis and tests
--------------------------
Cycles are averaged to one value per trial (movement, condition, subject). The
tests follow :mod:`.statistics`: trials are matched between policy and human,
averaged within each subject, and compared across subjects with a paired
two-sided Wilcoxon signed-rank test
(:func:`mm_evalkit.stats.wilcoxon.paired_wilcoxon`). Holm correction is applied
over the tests of each policy (:func:`mm_evalkit.stats.wilcoxon.holm_correction`).

Outputs: ``bimanual_motor_control_metrics.csv`` (tidy rows at trial and subject
level) and ``bimanual_motor_control_tests.csv``.

Limitations
-----------
* Three electrodes give one agonist-antagonist pair at the elbow. The index
  does not cover shoulder or wrist muscles.
* Range normalization removes the absolute amplitude of each channel. The index
  then measures the overlap of the two profiles relative to each muscle's range
  in the subject. The floor subtraction also removes tonic co-activation that
  never falls below the subject's lowest level.
* Surface sEMG envelopes include cross-talk and filtering that the policy
  activations lack. Absolute CCI values are not comparable between policy and
  human beyond the paired test, and ULTRA-MoCap provides no MVC reference.
* Human smoothness depends on the filtering and retargeting of the reference
  motion. SPARC and LDLJ differ in noise sensitivity, so both are reported.
* The test unit is the subject. With fewer than six subjects with a non-zero
  difference no two-sided p can fall below 0.05, so ``p`` is NaN and the row is
  descriptive (:func:`mm_evalkit.stats.wilcoxon.informative_p`). The default
  ULTRA-MoCap test split has three subjects.

References
----------
Falconer, K., & Winter, D. A. (1985). Quantitative assessment of co-contraction
    at the ankle joint in walking. Electromyography and Clinical
    Neurophysiology, 25(2-3), 135-149. PMID 3987606.
Gribble, P. L., Mullin, L. I., Cothros, N., & Mattar, A. (2003). Role of
    cocontraction in arm movement accuracy. Journal of Neurophysiology, 89(5),
    2396-2405. https://doi.org/10.1152/jn.01020.2002
Balasubramanian, S., Melendez-Calderon, A., & Burdet, E. (2012). A robust and
    sensitive metric for quantifying movement smoothness. IEEE Transactions on
    Biomedical Engineering, 59(8), 2126-2136. https://doi.org/10.1109/TBME.2011.2179545
Balasubramanian, S., Melendez-Calderon, A., Roby-Brami, A., & Burdet, E. (2015).
    On the analysis of movement smoothness. Journal of NeuroEngineering and
    Rehabilitation, 12, 112. https://doi.org/10.1186/s12984-015-0090-9
Hogan, N., & Sternad, D. (2009). Sensitivity of smoothness measures to movement
    duration, amplitude, and arrests. Journal of Motor Behavior, 41(6), 529-534.
    https://doi.org/10.3200/35-09-004-RC
Burden, A. (2010). How should we normalize electromyograms obtained from healthy
    participants? What we have learned from over 25 years of research. Journal of
    Electromyography and Kinesiology, 20(6), 1023-1035.
    https://doi.org/10.1016/j.jelekin.2010.07.004
"""

from __future__ import annotations

import csv
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from mm_evalkit.stats.muscle_coordination import ACTIVATION_FLOOR, cocontraction_index, range_normalize
from mm_evalkit.stats.smoothness import segment_smoothness
from mm_evalkit.stats.wilcoxon import MetricSamples, holm_correction, informative_p, paired_wilcoxon
from mm_evalkit.workflows.bimanual.segmentation import complete_cycle_boundaries

from .constants import CONTROL_FREQUENCY_HZ
from .models import MuscleGroup, TrialData, TrialKey
from .muscles import combine_groups
from .statistics import _aggregate_matched_trials_by_subject

METRICS_FILE = "bimanual_motor_control_metrics.csv"
TESTS_FILE = "bimanual_motor_control_tests.csv"
BICEPS_CHANNEL = "IM EMG4"
TRICEPS_CHANNEL = "IM EMG5"
CCI_CHANNEL = "biceps-triceps"
JOINT_CHANNEL = "joint_space"
# (metric, channel) in output order.
METRICS = (
    ("smoothness_sparc", JOINT_CHANNEL),
    ("smoothness_ldlj", JOINT_CHANNEL),
    ("cocontraction_index", CCI_CHANNEL),
)
METRIC_FIELDS = (
    "policy_id",
    "label",
    "source",
    "metric",
    "channel",
    "unit",
    "unit_id",
    "subject",
    "n_cycles",
    "value",
)
TEST_FIELDS = (
    "policy_id",
    "label",
    "metric",
    "channel",
    "comparison",
    "n",
    "n_nonzero",
    "median_policy",
    "median_human",
    "median_diff",
    "W",
    "p",
    "p_holm",
    "effect_size",
    "note",
)


def _mean_finite(values) -> float:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return float(values.mean()) if values.size else float("nan")


def cycle_smoothness(
    qpos: np.ndarray,
    boundaries: Sequence[tuple[int, int]],
    joint_selection: Sequence[int],
    fs: float = CONTROL_FREQUENCY_HZ,
) -> dict[str, np.ndarray]:
    """SPARC and LDLJ of every complete raw cycle of ``qpos[:, joint_selection]``."""
    angles = np.asarray(qpos, dtype=float)[:, list(joint_selection)]
    scores = [
        score for score in segment_smoothness(angles, fs, complete_cycle_boundaries(angles, list(boundaries))) if score
    ]
    return {
        "smoothness_sparc": np.asarray([score.sparc for score in scores]),
        "smoothness_ldlj": np.asarray([score.ldlj for score in scores]),
    }


def _group_index(groups: Sequence[MuscleGroup], channel: str) -> int | None:
    for index, group in enumerate(groups):
        if group.channel == channel:
            return index
    return None


def elbow_cycles(trial: TrialData, groups: Sequence[MuscleGroup]) -> dict[str, np.ndarray] | None:
    """Biceps and triceps cycles ``(cycles, 2, points)`` of the policy and the human, or ``None``."""
    biceps = _group_index(groups, BICEPS_CHANNEL)
    triceps = _group_index(groups, TRICEPS_CHANNEL)
    has_cycles = trial.activation_cycles is not None and trial.emg_cycles is not None
    if biceps is None or triceps is None or not has_cycles or not len(trial.emg_cycles):
        return None
    combined = combine_groups(trial.activation_cycles, groups)
    return {
        "policy": np.asarray(combined, dtype=float)[:, [biceps, triceps], :],
        "human": np.asarray(trial.emg_cycles, dtype=float)[:, [biceps, triceps], :],
    }


def subject_cocontraction(trial_cycles: Mapping[TrialKey, np.ndarray], *, absolute_floor=None) -> dict:
    """Per-cycle CCI of every trial after range normalization within each subject (``key[2]``)."""
    by_subject: dict[str, list[TrialKey]] = {}
    for key in trial_cycles:
        by_subject.setdefault(key[2], []).append(key)
    values = {}
    for keys in by_subject.values():
        scaled = range_normalize([trial_cycles[key] for key in keys], absolute_floor=absolute_floor)
        for key, cycles in zip(keys, scaled, strict=True):
            values[key] = np.asarray([cocontraction_index(c[0], c[1], normalize=False) for c in cycles], dtype=float)
    return values


def trial_cycle_values(
    trial: TrialData,
    groups: Sequence[MuscleGroup],
    joint_selection: Sequence[int],
) -> dict[str, dict[str, np.ndarray]]:
    """Per-cycle smoothness of one trial: ``{"policy": {metric: cycles}, "human": {...}}``.

    Co-contraction needs every trial of a subject and is added by
    :func:`compute_motor_control`.
    """
    values: dict[str, dict[str, np.ndarray]] = {"policy": {}, "human": {}}
    if trial.cycle_boundaries and len(joint_selection):
        values["policy"].update(cycle_smoothness(trial.policy_qpos, trial.cycle_boundaries, joint_selection))
        values["human"].update(cycle_smoothness(trial.reference_qpos, trial.cycle_boundaries, joint_selection))
    return values


def _row(policy, source, metric, channel, unit, unit_id, subject, n_cycles, value) -> dict:
    return {
        "policy_id": policy.id if source == "policy" else "",
        "label": " ".join(policy.label.split()) if source == "policy" else "Human",
        "source": source,
        "metric": metric,
        "channel": channel,
        "unit": unit,
        "unit_id": unit_id,
        "subject": subject,
        "n_cycles": n_cycles,
        "value": float(value),
    }


def compute_motor_control(
    results: Mapping[str, object],
    policies: Sequence,
    groups: Sequence[MuscleGroup],
    joint_selection: Sequence[int],
) -> tuple[list[dict], list[dict]]:
    """Return ``(metric_rows, test_rows)`` for every policy in ``results``.

    ``results`` maps a policy id to an object with a ``trials`` mapping
    ``TrialKey -> TrialData`` (:class:`.models.PolicyAnalysis`). Human values
    come from the first policy that contains the trial, which is identical
    across policies because the workflow requires identical boundaries.
    """
    trial_values: dict[str, dict[TrialKey, dict]] = {
        policy.id: {
            key: trial_cycle_values(trial, groups, joint_selection) for key, trial in results[policy.id].trials.items()
        }
        for policy in policies
    }
    units = sorted({key for per_policy in trial_values.values() for key in per_policy})
    if not units:
        return [], []

    human_cycles: dict[TrialKey, dict[str, np.ndarray]] = {}
    human_elbow: dict[TrialKey, np.ndarray] = {}
    for policy in policies:
        policy_elbow = {}
        for key, trial in results[policy.id].trials.items():
            cycles = elbow_cycles(trial, groups)
            if cycles is not None:
                policy_elbow[key] = cycles["policy"]
                human_elbow.setdefault(key, cycles["human"])
        for key, values in subject_cocontraction(policy_elbow, absolute_floor=ACTIVATION_FLOOR).items():
            trial_values[policy.id][key]["policy"]["cocontraction_index"] = values
        for key, values in trial_values[policy.id].items():
            human_cycles.setdefault(key, values["human"])
    for key, values in subject_cocontraction(human_elbow).items():
        human_cycles[key]["cocontraction_index"] = values

    rows: list[dict] = []
    samples: dict[tuple[str, str, str], MetricSamples] = {}
    for metric, channel in METRICS:
        human = np.full((len(units), 1), np.nan)
        for index, key in enumerate(units):
            cycles = human_cycles.get(key, {}).get(metric)
            if cycles is not None:
                human[index, 0] = _mean_finite(cycles)
                rows.append(
                    _row(
                        policies[0],
                        "human",
                        metric,
                        channel,
                        "trial",
                        "|".join(key),
                        key[2],
                        int(np.isfinite(cycles).sum()),
                        human[index, 0],
                    )
                )
        samples[("human", metric, "")] = MetricSamples(human, tuple(units), (channel,))
        for policy in policies:
            values = np.full((len(units), 1), np.nan)
            for index, key in enumerate(units):
                cycles = trial_values[policy.id].get(key, {}).get("policy", {}).get(metric)
                if cycles is not None:
                    values[index, 0] = _mean_finite(cycles)
                    rows.append(
                        _row(
                            policy,
                            "policy",
                            metric,
                            channel,
                            "trial",
                            "|".join(key),
                            key[2],
                            int(np.isfinite(cycles).sum()),
                            values[index, 0],
                        )
                    )
            samples[(policy.id, metric, "")] = MetricSamples(values, tuple(units), (channel,))

    tests: list[dict] = []
    for policy in policies:
        policy_tests = []
        for metric, channel in METRICS:
            policy_matched, human_matched = _aggregate_matched_trials_by_subject(
                samples[(policy.id, metric, "")], samples[("human", metric, "")]
            )
            for subject, a, b in zip(
                policy_matched.units, policy_matched.values[:, 0], human_matched.values[:, 0], strict=True
            ):
                rows.append(_row(policy, "policy", metric, channel, "subject", subject, subject, 0, a))
                if policy is policies[0]:
                    rows.append(_row(policy, "human", metric, channel, "subject", subject, subject, 0, b))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result = paired_wilcoxon(policy_matched.values[:, 0], human_matched.values[:, 0])
            policy_tests.append(
                {
                    "policy_id": policy.id,
                    "label": " ".join(policy.label.split()),
                    "metric": metric,
                    "channel": channel,
                    "comparison": "policy vs human",
                    "n": result["n"],
                    "n_nonzero": result["n_nonzero"],
                    "median_policy": result["median_a"],
                    "median_human": result["median_b"],
                    "median_diff": result["median_diff"],
                    "W": result["W"],
                    "p": informative_p(result),
                    "p_holm": float("nan"),
                    "effect_size": result["effect_size"],
                    "note": result["note"],
                }
            )
        for test, corrected in zip(policy_tests, holm_correction([t["p"] for t in policy_tests]), strict=True):
            test["p_holm"] = float(corrected)
        tests.extend(policy_tests)
    # Subject rows of an absent metric carry no value and are dropped.
    rows = [row for row in rows if np.isfinite(row["value"])]
    return rows, tests


def _write(path: Path, fields: Sequence[str], rows: Sequence[dict]) -> Path:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _print_summary(rows: Sequence[dict], tests: Sequence[dict]) -> None:
    print("\nMotor control (paired Wilcoxon over subjects, policy vs human, Holm per policy):")
    for test in tests:
        print(
            f"  {test['label']:28s} {test['metric']:20s} n={test['n']:<3d} "
            f"policy={test['median_policy']:8.3f} human={test['median_human']:8.3f} "
            f"p={test['p']:.4f} p_holm={test['p_holm']:.4f}"
        )


def write_motor_control_metrics(
    results: Mapping[str, object],
    policies: Sequence,
    groups: Sequence[MuscleGroup],
    joint_selection: Sequence[int],
    out_dir: Path | str,
) -> tuple[Path, Path] | None:
    """Compute, print, and write the metric and test tables; ``None`` if no value exists."""
    rows, tests = compute_motor_control(results, policies, groups, joint_selection)
    if not rows:
        print("\nMotor control: no kinematics or sEMG cycles available; skipped.")
        return None
    _print_summary(rows, tests)
    out_dir = Path(out_dir)
    return (
        _write(out_dir / METRICS_FILE, METRIC_FIELDS, rows),
        _write(out_dir / TESTS_FILE, TEST_FIELDS, tests),
    )
