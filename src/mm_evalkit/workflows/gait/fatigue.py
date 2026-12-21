"""Muscle fatigue of policy rollouts with the 3CC-r model of MyoSuite.

Why it matters. Sustained effort limits how long a movement can continue. In
HCI ergonomics, fatigue models predict endurance time and the cost of repeated
interaction (Cheema et al., 2020). MuscleMimic policies drive the same muscle
actuators as MyoSuite. The 3CC-r model of the ``myo-sim`` package therefore
applies the fatigue simulation of MyoSuite to the rollout activations.

Computation. Each muscle has three compartments: active (MA), fatigued (MF),
and resting (MR), with MA + MF + MR = 1. A controller drives MA toward the
target load TL. MA turns into MF at the rate F, and MF recovers into MR at the
rate R. The recovery rate is multiplied by r at rest (Xia and Frey Law, 2008;
Frey-Law et al., 2012; Looft et al., 2018). F, R, and r come from the
functional muscle group of each muscle through
:class:`myo_sim.physics.fatigue.CumulativeFatigue` with its default settings
(no sex-specific rows, rest threshold 0.01). Ankle plantarflexors, ankle
dorsiflexors, and knee extensors use the fits of Rakshit et al. (2021).
Hamstrings use the knee fit and hip muscles the general fit of Frey-Law et al.
(2012), because no fits exist for these groups.

The model is the MyoFullBody MuJoCo model of ``musclemimic_models``. The
columns of ``episode_{e}_muscle_activations`` follow
:data:`~mm_evalkit.workflows.gait.channels.muscle_names_myo`. These names select
the actuators, so the 354 exported muscles map one to one to model actuators.

The archive stores no commanded excitation. The target load is therefore the
exported MuJoCo activation state. This state has already passed the activation
dynamics of the model, and the tracker would apply the same dynamics a second
time. The activation and deactivation time constants of the tracker are
therefore set to :data:`PASS_THROUGH_TAU`, so MA follows the exported activation
within one step. With the time constants of the leg muscles in the model (10 and
40 ms), alternating soleus bursts and pauses of 50 ms gave 37.5 % more MF than F
times the time integral of the activation. Every control step of the whole
episode is stepped at the archive ``dt``, from a rested state (MF = 0) per
episode.

Values per episode:

* ``final_mf``, ``mf_rate``, and ``mean_activation`` of every gait muscle in
  ``analysis.channels.muscle_names``. ``mf_rate`` is the final MF per second of
  episode time, so episodes of different lengths are comparable.
* ``mean_final_mf``, ``mf_rate``, and ``mean_activation`` averaged over the 80
  lower-limb muscles (channel ``lower_limb``: the hip, thigh, knee, and ankle
  groups of ``myo-sim``) and over all 354 muscles (channel ``all_muscles``).
  Trunk fascicles are 210 of the 354 columns, so the ``all_muscles`` mean mostly
  reflects the trunk. The lower-limb ``mf_rate`` is the primary value.

Subject-based analyses average the episodes of each subject. Other analyses
average all episodes into one population value.

Interpretation. The fatigue and recovery rates are below 0.02 per second. Over
an episode of seconds, MF stays far below the MR limit and recovery is
negligible, so the final MF of a muscle is F times the time integral of its
activation to first order. In simulated episodes with periodic burst
activations, the final MF of every muscle was within 0.9 % of this value for
episodes of 1 to 3 s. The deviation grew to 2.8 % at 10 s and 7.9 % at 30 s.
``scripts/simulations/fatigue_linearity.py`` reproduces these numbers. For episodes of seconds, the ``mf_rate`` of a muscle
therefore equals F times its mean activation. The lower-limb ``mf_rate`` thus
ranks policies like a mean activation weighted by the fatigue rate of each
muscle group.

Limitations.

* No human comparison is made. Gait120 EMG is normalized to maximal voluntary
  contraction (Boo et al., 2025), but the cohort stores mean profiles per step,
  and 3CC-r integrates the continuous load of a whole episode. Surface EMG also
  maps nonlinearly to muscle activation.
* The fatigue parameters come from isometric contractions of single joints.
  Their transfer to walking is untested.
* The exported activation replaces the commanded excitation.
* The values rank policies and muscles. They are not endurance predictions.

Requires the optional extra ``fatigue`` (``pip install "mm-evalkit[fatigue]"``),
because ``myo-sim`` requires ``mujoco<4``.

References.

* Xia and Frey Law (2008). A theoretical approach for modeling peripheral muscle
  fatigue and recovery. J Biomech. doi:10.1016/j.jbiomech.2008.07.013
* Frey-Law, Looft and Heitsman (2012). A three-compartment muscle fatigue model
  accurately predicts joint-specific maximum endurance times for sustained
  isometric tasks. J Biomech. doi:10.1016/j.jbiomech.2012.04.018
* Looft, Herkert and Frey-Law (2018). Modification of a three-compartment muscle
  fatigue model to predict peak torque decline during intermittent tasks.
  J Biomech. doi:10.1016/j.jbiomech.2018.06.005
* Rakshit, Xiang and Yang (2021). Functional muscle group- and sex-specific
  parameters for a three-compartment controller muscle fatigue model applied to
  isometric contractions. J Biomech. doi:10.1016/j.jbiomech.2021.110695
* Boo et al. (2025). Comprehensive human locomotion and electromyography
  dataset: Gait120. Sci Data. doi:10.1038/s41597-025-05391-0
* Cheema et al. (2020). Predicting mid-air interaction movements and fatigue
  using deep reinforcement learning. CHI 2020. doi:10.1145/3313831.3376701
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from .channels import muscle_names_myo
from .numerics import finite_mean
from .state import GaitAnalysis, PolicyRun

FATIGUE_FILE = "fatigue_metrics.csv"
FIELDS = ("policy_id", "label", "scope", "metric", "channel", "unit_id", "value")
MODEL_NAME = "myofullbody"
INSTALL_HINT = 'Fatigue metrics need the optional extra: pip install "mm-evalkit[fatigue]"'
ALL_MUSCLES = "all_muscles"
LOWER_LIMB = "lower_limb"
LOWER_LIMB_GROUPS = ("Hip", "Thigh", "Knee", "Ankle")
# Activation and deactivation time constant of the tracker, in seconds.
PASS_THROUGH_TAU = 1e-4


def _import_fatigue_model():
    """The 3CC-r class of myo-sim, imported on demand."""
    from myo_sim.physics.fatigue import CumulativeFatigue

    return CumulativeFatigue


def lower_limb_indices() -> tuple[int, ...]:
    """Columns of the muscles in the hip, thigh, knee, and ankle groups of ``myo-sim``."""
    from myo_sim.physics.muscle_groups import MUSCLE_FMG

    return tuple(
        index
        for index, name in enumerate(muscle_names_myo)
        if MUSCLE_FMG.get(name, "").split("-")[0] in LOWER_LIMB_GROUPS
    )


def _load_model():
    """The MyoFullBody MuJoCo model with pass-through activation dynamics for the tracker."""
    import mujoco
    from musclemimic_models import get_xml_path

    model = mujoco.MjModel.from_xml_path(str(get_xml_path(MODEL_NAME)))
    model.actuator_dynprm[:, :2] = PASS_THROUGH_TAU
    return model


def make_tracker():
    """3CC-r tracker of every exported muscle with pass-through activation dynamics."""
    return _import_fatigue_model()(_load_model(), frame_skip=1, muscles=list(muscle_names_myo))


def episode_fatigue(tracker, activations: np.ndarray, dt: float) -> np.ndarray:
    """Final fatigued fraction MF of every muscle after stepping the whole episode.

    The tracker is reset first, so each episode starts rested.
    """
    tracker.reset()
    for target_load in np.asarray(activations, dtype=float):
        tracker.compute_act(target_load, dt=dt)
    return np.array(tracker.MF, dtype=float)


def _row(run: PolicyRun, scope: str, metric: str, channel: str, unit_id, value) -> dict:
    return {
        "policy_id": run.policy.id,
        "label": run.label,
        "scope": scope,
        "metric": metric,
        "channel": channel,
        "unit_id": str(unit_id),
        "value": float(value),
    }


def _episode_metrics(
    analysis: GaitAnalysis, final_mf: np.ndarray, activations: np.ndarray, dt: float, lower_limb: list[int]
) -> dict:
    """Scalar metrics of one episode, keyed by (metric, channel)."""
    duration = len(activations) * dt
    metrics = {}
    for channel, columns in ((LOWER_LIMB, lower_limb), (ALL_MUSCLES, slice(None))):
        mean_mf = float(np.mean(final_mf[columns]))
        metrics[("mean_final_mf", channel)] = mean_mf
        metrics[("mf_rate", channel)] = mean_mf / duration
        metrics[("mean_activation", channel)] = float(np.mean(activations[:, columns]))
    for name, index in zip(analysis.channels.muscle_names, analysis.channels.muscle_indices_myo, strict=True):
        metrics[("final_mf", name)] = float(final_mf[index])
        metrics[("mf_rate", name)] = float(final_mf[index]) / duration
        metrics[("mean_activation", name)] = float(np.mean(activations[:, index]))
    return metrics


def _run_metrics(analysis: GaitAnalysis, run: PolicyRun, tracker, lower_limb: list[int]) -> dict:
    """Episode metrics of the selected episodes, grouped by subject or population."""
    selected = set(analysis.human.subjects) if analysis.subject_based else None
    grouped: dict = {}
    with np.load(run.policy.trajectory_path, allow_pickle=False) as archive:
        dt = float(np.asarray(archive["dt"]).item())
        for record in run.episode_gait_records:
            if record["reason"] != "ok":
                continue
            unit = "population" if selected is None else record["subject_id"]
            if selected is not None and unit not in selected:
                continue
            activations = np.asarray(archive[f"episode_{record['episode']}_muscle_activations"], dtype=float)
            if not len(activations):
                continue
            final_mf = episode_fatigue(tracker, activations, dt)
            grouped.setdefault(unit, []).append(_episode_metrics(analysis, final_mf, activations, dt, lower_limb))
    return grouped


def compute_fatigue_rows(analysis: GaitAnalysis) -> list[dict]:
    """Every fatigue value of the current selection; needs myo-sim and musclemimic-models."""
    tracker = make_tracker()
    lower_limb = list(lower_limb_indices())
    scope = "subject" if analysis.subject_based else "population"
    rows = []
    for run in analysis.policies:
        for unit_id, episodes in _run_metrics(analysis, run, tracker, lower_limb).items():
            for metric, channel in episodes[0]:
                value = finite_mean([episode[(metric, channel)] for episode in episodes])
                rows.append(_row(run, scope, metric, channel, unit_id, value))
    return rows


def _write(path: Path, fields, rows) -> Path:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _print_summary(analysis: GaitAnalysis, rows: list[dict]) -> None:
    print("\n  Muscle fatigue, 3CC-r, lower-limb muscles (mean over units):")
    for run in analysis.policies:
        print(f"    {run.label.replace(chr(10), ' ')}:")
        for metric in ("mf_rate", "mean_final_mf", "mean_activation"):
            values = [
                r["value"]
                for r in rows
                if r["policy_id"] == run.policy.id and r["metric"] == metric and r["channel"] == LOWER_LIMB
            ]
            print(f"      {metric:16s} {finite_mean(values):10.5f}")


def write_fatigue_metrics(analysis: GaitAnalysis) -> Path | None:
    """Compute, print, and write the fatigue metrics; ``None`` if myo-sim is missing."""
    try:
        _import_fatigue_model()
    except ImportError:
        print(f"\n  {INSTALL_HINT}")
        return None
    rows = compute_fatigue_rows(analysis)
    _print_summary(analysis, rows)
    return _write(Path(analysis.plots_dir) / FATIGUE_FILE, FIELDS, rows)
