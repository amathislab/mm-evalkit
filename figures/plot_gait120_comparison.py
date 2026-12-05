"""Gait120 physiological comparison figure for any set of MyoFullBody policies.

One wide figure, right leg only (Gait120 records EMG on the right side):

* a -- every right-leg joint angle (hip flexion/adduction/rotation, knee, ankle,
  subtalar, MTP) against the MyoFullBody-retargeted Gait120 reference;
* b -- the matching joint moments and the vertical GRF against Gait120 inverse
  dynamics and force plates;
* c -- policy muscle excitation, ``clip(muscle_commands, 0, 1)``, against
  MVC-normalized EMG for all eleven Gait120 muscles (thigh and shank columns);
* d -- rollout completion and subject-matched agreement (Pearson r, RMSE,
  muscle RSA and peak-height RMSE) with the Gait120 between-subject reference.

Every waveform column sits under phase-aligned lateral poses rendered by
``render_gait120_sequence.py`` (``--sequence_dir``).

Every signal shares one clock: the simulated right stride matched to the
Gait120 Trial05 force-plate stride, resampled to 0--100 % with its human
counterpart. Phases a policy did not cover are left blank.

Policies whose ids differ only by a ``-seed<N>`` (or ``-seed<N>-r<M>``) suffix
are pooled into one trace: profiles are averaged over seeds with a +/-1 SD
band, and each bar in d is the mean +/- SD over seeds of the subject-averaged
score, with one dot per subject (its mean over seeds, whisker: SD over seeds).
A policy without a seed suffix is its own group of one.

``--action_std_csv`` (optional, from ``extract_action_std.py``) adds each
policy's final learned action std beside every muscle panel.

The analysis takes several minutes, so it is cached next to the output; colours,
labels and line styles are re-read from the policy YAML on every run. Re-run
with ``--refresh`` after changing the rollouts or the data.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import pickle
import re
import sys
import tempfile
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import matplotlib as mpl
import numpy as np

mpl.use("Agg")


def _ensure_mm_evalkit_importable() -> None:
    """Import mm-evalkit whether it is installed or only checked out."""
    if importlib.util.find_spec("mm_evalkit") is not None:
        return
    source = Path(__file__).resolve().parent.parent / "src"
    if not (source / "mm_evalkit").is_dir():
        raise SystemExit(
            "mm-evalkit is not importable.\n"
            "Run this script with `uv run python figures/plot_gait120_comparison.py ...`, or\n"
            "from a checkout of the repository so that ../src/mm_evalkit is found."
        )
    sys.path.insert(0, str(source))


_ensure_mm_evalkit_importable()

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import patheffects  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from mm_evalkit.policies import load_policy_specs  # noqa: E402
from mm_evalkit.workflows.gait import human_data, kinetics_metrics, metrics, references  # noqa: E402
from mm_evalkit.workflows.gait.analysis import FullBodyAnalysis  # noqa: E402
from mm_evalkit.workflows.gait.numerics import finite_mean  # noqa: E402

STEM = "gait120_comparison"

HUMAN_TRACE = "#a9a8a3"  # one line per retained subject, behind the policies
HUMAN_BAR = "#8a8984"
# D bars of a dashed-line policy: a lighter fill inside a dashed outline, like its trace.
DASHED_BAR = "dashed-outline"
GRID = "#d9d8d3"
INK = "#1c1c1a"
INK_MUTED = "#6b6a65"
SURFACE = "#ffffff"

AXIS_LABEL_SIZE = 15
TICK_LABEL_SIZE = 13.5
TITLE_SIZE = 16
LEGEND_SIZE = 14

PHASE = np.linspace(0.0, 100.0, 100)
XLABEL = "Gait cycle [%]"

# A dashed policy is drawn with a tighter dash than matplotlib's default, which
# is too sparse to read at this line width in small panels.
DASH_PATTERN = (0, (5, 1.6))
SOLID_STYLES = {"-", "solid", ""}


def _line_style(spec: str):
    """Map a policy YAML line style onto what the waveform panels draw."""
    return spec if spec in SOLID_STYLES else DASH_PATTERN


def _is_dashed(spec: str) -> bool:
    return spec not in SOLID_STYLES


GRF_CHANNEL = "right"

# Every right-leg joint angle and every Gait120 EMG muscle, grouped quadriceps,
# hamstrings, anterior shank, posterior shank, peroneals.
# (channel, panel title, short bar label)
JOINTS = [
    ("hip_flexion_r", "Hip flexion", "Hip\nflex."),
    ("hip_adduction_r", "Hip adduction", "Hip\nadd."),
    ("hip_rotation_r", "Hip rotation", "Hip\nrot."),
    ("knee_angle_r", "Knee angle", "Knee"),
    ("ankle_angle_r", "Ankle angle", "Ankle"),
    ("subtalar_angle_r", "Subtalar angle", "Sub-\ntalar"),
    ("mtp_angle_r", "MTP angle", "MTP"),
]
# (channel, panel title, short bar label); the figure draws those the cache holds.
MOMENTS = [
    ("hip_flexion_r", "Hip flexion moment", "Hip\nflex."),
    ("hip_adduction_r", "Hip adduction moment", "Hip\nadd."),
    ("hip_rotation_r", "Hip rotation moment", "Hip\nrot."),
    ("knee_angle_r", "Knee moment", "Knee"),
    ("ankle_angle_r", "Ankle moment", "Ankle"),
    ("subtalar_angle_r", "Subtalar moment", "Sub-\ntalar"),
    ("mtp_angle_r", "MTP moment", "MTP"),
]
MUSCLES = [
    ("vaslat_r", "Vastus lateralis", "VL"),
    ("vasmed_r", "Vastus medialis", "VM"),
    ("recfem_r", "Rectus femoris", "RF"),
    ("bflh_r", "Biceps femoris", "BF"),
    ("semiten_r", "Semitendinosus", "ST"),
    ("tibant_r", "Tibialis anterior", "TA"),
    ("gasmed_r", "Gastrocnemius medialis", "GM"),
    ("gaslat_r", "Gastrocnemius lateralis", "GL"),
    ("soleus_r", "Soleus", "SOL"),
    ("perlong_r", "Peroneus longus", "PL"),
    ("perbrev_r", "Peroneus brevis", "PB"),
]

RC_PARAMS = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Inter", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Inter",
    "mathtext.it": "Inter:italic",
    "mathtext.bf": "Inter:bold",
    "font.size": 15,
    "axes.edgecolor": INK_MUTED,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": INK_MUTED,
    "ytick.color": INK_MUTED,
    "axes.linewidth": 0.7,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
}


# --------------------------------------------------------------------------- #
# Analysis
# --------------------------------------------------------------------------- #
# The one analysis recipe of this figure; the cache records it and is refused otherwise.
ANALYSIS = {
    "muscle_signal": "excitation",
    "kinetics_window": "right_stride",
    "extended_channels": True,
    "kinematics_source": "mfb-retargeted",
    "shared_simulated_stride": True,
    "retargeted_reference_cycles": "gait120-force-plate",
}


def extract(
    *,
    dataset_dir: str | Path,
    kinetics_reference_dir: str | Path,
    policy_config_file: str | Path,
    motion_group: str,
    work_dir: Path,
) -> dict:
    """Run the Gait120 workflow once and collect what the figure needs.

    Every gait cycle of every episode is pooled.
    """
    if (work_dir / "Gait120").exists():
        work_dir = Path(tempfile.mkdtemp(prefix=f"{work_dir.name}-", dir=work_dir.parent))
    analysis = FullBodyAnalysis(
        dataset_name="Gait120",
        dataset_dir=dataset_dir,
        policy_config_file=policy_config_file,
        motion_group=motion_group,
        plots_dir=work_dir,
        kinetics_reference_dir=kinetics_reference_dir,
        muscle_signal=ANALYSIS["muscle_signal"],
        kinetics_window=ANALYSIS["kinetics_window"],
        extended_channels=ANALYSIS["extended_channels"],
        kinematics_source=ANALYSIS["kinematics_source"],
        shared_simulated_stride=ANALYSIS["shared_simulated_stride"],
    )
    state = analysis.state
    if state.kinetics is None:
        raise SystemExit("this figure needs the kinetics layer; pass --kinetics_reference_dir")

    human_data.select_gait_subset(state, None)
    metrics.compute_human_to_human_metrics(state)
    references.compute_human_reference_benchmarks(state)
    metrics.compute_human_to_model_metrics_population(state)
    metrics.compute_human_to_model_metrics_per_subject(state)
    kinetics_metrics.compute_kinetics_metrics(state)

    cohort = state.kinetics
    human_muscle = np.asarray(state.human.muscle_data, dtype=float)
    human_peaks = np.nanmax(human_muscle, axis=2)  # (subjects, muscles)
    pairs = np.triu_indices(len(human_peaks), k=1)  # the pair order of the human-to-human lists
    muscle_names = list(state.channels.muscle_names)
    payload = {
        **ANALYSIS,
        "joint_names": list(state.channels.joint_names),
        "muscle_names": list(state.channels.muscle_names),
        "muscle_map": dict(state.muscle_map),
        "subjects": list(state.human.subjects),
        "human_joint": np.asarray(state.human.joint_data),
        "human_muscle": np.asarray(state.human.muscle_data),
        "torque_names": list(cohort.torque_names),
        "grf_names": list(cohort.grf_names),
        "torque_unit": cohort.torque_unit,
        "grf_unit": cohort.grf_unit,
        "human_torque": np.asarray(cohort.torque_data),
        "human_grf": np.asarray(cohort.grf_data),
        "human_metrics": {
            "joint_rmse": dict(state.human_metrics.pairwise_joint_rmse),
            "joint_corr": dict(state.human_metrics.pairwise_joint_corr),
            "muscle_corr": dict(state.human_metrics.pairwise_muscle_corr),
            # Spearman RSA of the muscle x muscle correlation matrices, one per subject pair.
            # The matrix is filled below the diagonal only, so read it transposed.
            "muscle_rsa": {"all_muscles": np.asarray(state.human_metrics.rsa_matrix)[pairs[1], pairs[0]].tolist()},
            # |peak_i - peak_j| of each muscle's mean cycle, one per subject pair.
            "muscle_peak_error": {
                name: np.abs(human_peaks[pairs[0], index] - human_peaks[pairs[1], index]).tolist()
                for index, name in enumerate(muscle_names)
            },
        },
        "kinetics_human_metrics": {
            "torque_rmse": dict(state.kinetics_human_metrics.torque_rmse),
            "torque_corr": dict(state.kinetics_human_metrics.torque_corr),
            "grf_rmse": dict(state.kinetics_human_metrics.grf_rmse),
            "grf_corr": dict(state.kinetics_human_metrics.grf_corr),
        },
        "policies": [],
    }
    for run in state.policies:
        profiles = run.kinetics_profiles
        # Same subject order as the other per-subject lists (subjects_with_rsa_data).
        peak_error = {name: [] for name in muscle_names}
        for subject in run.per_subject.subjects_with_rsa_data:
            policy_muscle = np.asarray(run.profiles.per_subject_muscle[subject], dtype=float)
            position = state.human.subjects.index(int(subject))
            # Peaks are compared over the phases both signals cover.
            paired = np.isfinite(policy_muscle) & np.isfinite(human_muscle[position])
            policy_muscle = np.where(paired, policy_muscle, np.nan)
            human_peak = np.nanmax(np.where(paired, human_muscle[position], np.nan), axis=1)
            policy_peaks = np.nanmax(policy_muscle, axis=1)
            for index, name in enumerate(muscle_names):
                peak_error[name].append(float(abs(policy_peaks[index] - human_peak[index])))
        payload["policies"].append(
            {
                "id": run.policy.id,
                "label": run.label,
                "color": run.policy.color,
                "linestyle": run.policy.linestyle,
                "avg_joint": np.asarray(run.profiles.avg_joint_gaits),
                "avg_muscle": np.asarray(run.profiles.avg_muscle_gaits),
                "avg_torque": np.asarray(profiles.avg_torque),
                "avg_grf": np.asarray(profiles.avg_grf),
                "joint_rmse": dict(run.per_subject.joint_rmse),
                "joint_corr": dict(run.per_subject.joint_corr),
                "muscle_corr": dict(run.per_subject.muscle_corr),
                "muscle_rsa": {"all_muscles": list(run.per_subject.rsa)},
                "muscle_peak_error": peak_error,
                "torque_rmse": dict(run.kinetics_per_subject.torque_rmse),
                "torque_corr": dict(run.kinetics_per_subject.torque_corr),
                "grf_rmse": dict(run.kinetics_per_subject.grf_rmse),
                "grf_corr": dict(run.kinetics_per_subject.grf_corr),
                "n_kinetics_cycles": int(run.kinetics_cycles.torque.shape[0]),
                "n_kinetics_omissions": len(run.kinetics_omissions),
                # Share of episodes that ran to the end of their reference motion.
                "completion_rate": float(
                    np.mean([record["reason"] != "early_termination" for record in run.episode_gait_records])
                ),
            }
        )
    return payload


def apply_policy_style(data: dict, policy_config_file: str | Path) -> None:
    """Refresh label, colour and line style from the policy YAML, in place.

    These are presentation fields, so they are re-read on every run. Without
    this, editing a label or a colour would only take effect after --refresh,
    which re-runs the whole analysis for a change that does not affect it.
    """
    specs = {spec.id: spec for spec in load_policy_specs(policy_config_file)}
    cached = {run["id"] for run in data["policies"]}
    if cached != set(specs):
        raise SystemExit(
            "the cached analysis does not match the policy file "
            f"(cached: {sorted(cached)}, configured: {sorted(specs)}).\n"
            "Re-run with --refresh after adding, removing or renaming a policy."
        )
    for run in data["policies"]:
        spec = specs[run["id"]]
        run["label"] = spec.label
        run["color"] = spec.color
        run["linestyle"] = spec.linestyle


# An optional -r<M> suffix marks repeated rollouts of one training seed; all of a
# group's rollouts are pooled with equal weight.
SEED_ID = re.compile(r"^(?P<base>.+)-seed\d+(?:-r\d+)?$")
# The analysis keys some tables by label, so each seed carries its own " (seed N)" tag.
SEED_LABEL = re.compile(r"\s*\(seed \d+(?:, rollout \d+)?\)$")
PROFILE_KEYS = ("avg_joint", "avg_muscle", "avg_torque", "avg_grf")
SCORE_KEYS = (
    "joint_rmse",
    "joint_corr",
    "muscle_corr",
    "muscle_rsa",
    "muscle_peak_error",
    "torque_rmse",
    "torque_corr",
    "grf_rmse",
    "grf_corr",
)


def average_seeds(data: dict) -> None:
    """Collapse policies whose ids differ only by a ``-seed<N>`` suffix, in place.

    Profiles are the unweighted mean over seeds, with their across-seed SD kept
    under ``sd_*`` for the waveform bands, and every per-subject score is
    the mean of that subject's score across seeds, so the bars keep one value per
    subject. Seeds of one group must share colour, line style and label up to a
    trailing ``(seed N)`` tag, which is dropped. An id without a seed suffix is a
    group of one.
    """
    groups: dict[str, list[dict]] = {}
    for run in data["policies"]:
        match = SEED_ID.fullmatch(run["id"])
        groups.setdefault(match["base"] if match else run["id"], []).append(run)
    collapsed = []
    for base, runs in groups.items():
        first = runs[0]
        label = SEED_LABEL.sub("", first["label"])
        if any(SEED_LABEL.sub("", run["label"]) != label for run in runs):
            raise SystemExit(f"seeds of {base!r} disagree on label")
        for field in ("color", "linestyle"):
            if any(run[field] != first[field] for run in runs):
                raise SystemExit(f"seeds of {base!r} disagree on {field}")
        merged = {
            "id": base,
            "label": label,
            "color": first["color"],
            "linestyle": first["linestyle"],
            "seeds": [run["id"] for run in runs],
            "seed_runs": runs,
            "completion_rate": float(np.mean([run["completion_rate"] for run in runs])),
            "n_kinetics_cycles": sum(run["n_kinetics_cycles"] for run in runs),
            "n_kinetics_omissions": sum(run["n_kinetics_omissions"] for run in runs),
        }
        for key in PROFILE_KEYS:
            stacked = np.stack([np.asarray(run[key], dtype=float) for run in runs])
            merged[key] = np.nanmean(stacked, axis=0)
            merged[key.replace("avg_", "sd_", 1)] = np.nanstd(stacked, axis=0, ddof=1 if len(runs) > 1 else 0)
        for key in (key for key in SCORE_KEYS if key in first):
            merged[key] = {
                channel: np.nanmean(
                    np.stack([np.asarray(run[key][channel], dtype=float) for run in runs]), axis=0
                ).tolist()
                for channel in first[key]
            }
        collapsed.append(merged)
    data["policies"] = collapsed


HUMAN_TRACE_LABEL = "Gait120 subjects (angles: MFB-retargeted)"


# --------------------------------------------------------------------------- #
# Drawing
# --------------------------------------------------------------------------- #
def _finite(values) -> np.ndarray:
    array = np.asarray(values, dtype=float).ravel()
    return array[np.isfinite(array)]


def _style_axis(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=3, width=0.7, pad=2, labelsize=TICK_LABEL_SIZE)


def _seed_sd(run: dict, key: str, index: int):
    """Across-seed SD of one channel, or None when seeds were not averaged."""
    spread = run.get(key.replace("avg_", "sd_", 1))
    return None if spread is None else spread[index]


def _waveform(
    ax,
    human,
    policies,
    *,
    title,
    ylabel,
    xlabel=None,
    line_scale=1.0,
    human_color=HUMAN_TRACE,
    human_width=0.9,
    zero_linestyle="-",
    zero_color=GRID,
) -> None:
    """Every retained subject in grey behind the policy means.

    A policy entry may carry a fourth element, its across-seed SD, drawn as a
    band around the mean; otherwise the policy has no band.
    """
    for subject in np.asarray(human, dtype=float):
        ax.plot(
            PHASE,
            subject,
            color=human_color,
            linewidth=human_width * line_scale,
            alpha=0.75,
            zorder=2,
            solid_capstyle="round",
        )
    for mean, color, linestyle, *spread in policies:
        if spread and spread[0] is not None:
            ax.fill_between(PHASE, mean - spread[0], mean + spread[0], color=color, alpha=0.12, lw=0, zorder=4)
        ax.plot(
            PHASE, mean, color=color, linewidth=2.1 * line_scale, linestyle=linestyle, zorder=6, solid_capstyle="round"
        )
    ax.axhline(0.0, color=zero_color, linewidth=0.7, linestyle=zero_linestyle, zorder=1)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 50, 100])
    ax.set_title(title, fontsize=TITLE_SIZE, pad=4, loc="left")
    ax.set_ylabel(ylabel, fontsize=AXIS_LABEL_SIZE, labelpad=2)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=AXIS_LABEL_SIZE, labelpad=2)
    ax.grid(axis="y", color=GRID, linewidth=0.5, alpha=0.7)
    ax.set_axisbelow(True)
    _style_axis(ax)


def _metric_bars(
    ax, channel_labels, series, *, ylabel, title, seed=0, human=True, human_points=True, point_size=4.0
) -> None:
    """Grouped vertical bars with every underlying observation drawn on top.

    With ``human`` the first series is the Gait120 reference, drawn lighter;
    ``human_points=False`` leaves its observations off, so the dots of a panel
    are the policies' alone. A series may carry a fifth element, one
    ``SubjectSpread`` per channel: its observations are then subjects, each
    drawn with a whisker for its SD over seeds, and the bar shows the
    ``SubjectSpread``'s own mean and SD (over seeds) instead of the subjects'.
    The human bar then carries no error bar and lighter dots.
    """
    rng = np.random.default_rng(seed)
    n_series = len(series)
    bar_width = 0.84 / n_series
    centers = np.arange(len(channel_labels), dtype=float)

    subject_mode = any(len(entry) > 4 and entry[4] is not None for entry in series)
    for position, (_, color, hatch, values, *extra) in enumerate(series):
        is_human = human and position == 0
        spreads = extra[0] if extra and extra[0] is not None else [None] * len(values)
        offsets = centers + (2 * position - (n_series - 1)) * bar_width / 2
        means = np.array(
            [
                s.bar_mean if s is not None else np.mean(v) if len(v) else np.nan
                for v, s in zip(values, spreads, strict=True)
            ]
        )
        sds = np.array(
            [
                s.bar_sd if s is not None else np.std(v) if len(v) else np.nan
                for v, s in zip(values, spreads, strict=True)
            ]
        )
        if subject_mode and is_human:
            sds = None
        ax.bar(
            offsets,
            means,
            width=bar_width * 0.86,  # surface gap between adjacent bars
            yerr=sds,
            color=_tint(color) if hatch == DASHED_BAR else color,
            alpha=0.45 if human and position == 0 else 0.75,  # position 0 is the human reference
            edgecolor=color,
            linewidth=1.6 if hatch == DASHED_BAR else 0.8,
            linestyle=(0, (2.2, 1.3)) if hatch == DASHED_BAR else "-",
            hatch=None if hatch == DASHED_BAR else hatch,
            error_kw={"ecolor": INK_MUTED, "elinewidth": 0.7, "capsize": 1.5},
            zorder=3,
        )
        for offset, points, spread in zip(offsets, values, spreads, strict=True):
            if not len(points) or (human and position == 0 and not human_points):
                continue
            jitter = rng.uniform(-bar_width * 0.22, bar_width * 0.22, size=len(points))
            if spread is not None:
                ax.vlines(
                    offset + jitter,
                    np.asarray(points) - spread.sd,
                    np.asarray(points) + spread.sd,
                    color=color,
                    linewidth=0.6,
                    alpha=0.7,
                    zorder=4.5,
                )
            scale = (0.3 if is_human else 0.45) if subject_mode else 1.0
            ax.scatter(
                offset + jitter,
                points,
                s=point_size * scale,
                color=color,
                alpha=0.5 if subject_mode and is_human else 0.85,
                edgecolor=SURFACE,
                linewidth=0.3,
                zorder=5,
            )

    ax.axhline(0.0, color=INK_MUTED, linewidth=0.7, zorder=4)
    ax.set_xticks(centers, channel_labels, fontsize=TICK_LABEL_SIZE)
    # A one-group panel needs less side room, so its bars still fill the axes.
    pad = 0.50 if len(centers) == 1 else 0.60
    ax.set_xlim(centers[0] - pad, centers[-1] + pad)
    ax.set_ylabel(ylabel, fontsize=AXIS_LABEL_SIZE, labelpad=2)
    if title:
        ax.set_title(title, fontsize=TITLE_SIZE, pad=4, loc="left")
    ax.grid(axis="y", color=GRID, linewidth=0.5, alpha=0.7)
    ax.set_axisbelow(True)
    _style_axis(ax)
    ax.margins(y=0.10)


class SubjectSpread(NamedTuple):
    """Per-subject dots of a seed-averaged bar: each subject's SD over seeds, and the bar's mean/SD over seeds."""

    sd: np.ndarray
    bar_mean: float
    bar_sd: float


def _tint(color, amount: float = 0.55):
    """``color`` mixed toward white, so a hatch drawn in ``color`` reads on it."""
    rgb = np.asarray(mpl.colors.to_rgb(color))
    return tuple(rgb + (1.0 - rgb) * amount)


def _pose_images(sequence_dir: Path, manifest: dict, category: str) -> list[np.ndarray]:
    return [plt.imread(sequence_dir / f"{category}_{phase:03d}.png") for phase in manifest["phases"]]


def _pose_crop(images: list[np.ndarray]) -> tuple[int, int, int]:
    """Shared vertical crop (top, bottom) and widest pose, in pixels."""
    rows = np.flatnonzero(np.any(np.stack([image[..., 3] for image in images]).max(axis=0) > 0.03, axis=1))
    top, bottom = int(rows[0]) - 4, int(rows[-1]) + 4
    columns = np.flatnonzero(np.stack([image[top:bottom, :, 3] for image in images]).max(axis=(0, 1)) > 0.03)
    widest_px = (
        max(np.ptp(np.flatnonzero(image[top:bottom, :, 3].max(axis=0) > 0.03)) for image in images)
        if len(columns)
        else 1
    )
    return top, bottom, int(widest_px)


def _pose_height_in(sequence_dir: Path, manifest: dict, category: str, width_in: float, max_width: float) -> float:
    """Strip height, in inches, at which width rather than height sets the pose scale."""
    top, bottom, widest_px = _pose_crop(_pose_images(sequence_dir, manifest, category))
    return (bottom - top) * max_width / 100.0 * width_in / widest_px


def _pose_strip(fig, ax, sequence_dir: Path, manifest: dict, category: str, *, max_width: float | None = None) -> None:
    """Draw every pose with its hip on its phase tick, all at one pixel scale.

    The strip's x axis is the waveform x axis (0-100) and its y axis is image
    pixels, so a pose is placed by converting its pixel width into phase units
    from the axes' size in inches. One shared vertical crop and one scale keep
    poses comparable; the scale is capped so the widest pose spans at most
    ``max_width`` (default ``MAX_POSE_WIDTH``) phase units, and poses at 0 % and
    100 % overhang the axes.
    """
    images = _pose_images(sequence_dir, manifest, category)
    top, bottom, widest_px = _pose_crop(images)
    height_px = bottom - top
    box = ax.get_position()
    width_in, height_in = box.width * fig.get_figwidth(), box.height * fig.get_figheight()
    inches_per_px = min(height_in / height_px, (max_width or MAX_POSE_WIDTH) / 100.0 * width_in / widest_px)
    units_per_px = inches_per_px * 100.0 / width_in
    # Bottom-aligned, so the feet of every column share one ground line.
    ax.set(xlim=(0, 100), ylim=(0, height_in / inches_per_px))
    ax.axis("off")
    for phase, image, projected in zip(manifest["phases"], images, manifest["projections"][category], strict=True):
        hip_px = projected["hip"][0] * image.shape[1]
        ax.imshow(
            image[top:bottom],
            extent=(phase - hip_px * units_per_px, phase + (image.shape[1] - hip_px) * units_per_px, 0, height_px),
            interpolation="antialiased",
            clip_on=False,
            zorder=3,
        )
    ax.set_aspect("auto")

    def to_data(phase_index: int, name: str) -> tuple[float, float]:
        image, projected = images[phase_index], manifest["projections"][category][phase_index]
        hip_px = projected["hip"][0] * image.shape[1]
        x_px, y_px = projected[name][0] * image.shape[1], (1 - projected[name][1]) * image.shape[0]
        return manifest["phases"][phase_index] + (x_px - hip_px) * units_per_px, bottom - y_px

    return to_data


MAX_POSE_WIDTH = 25.0


def _stance_bar(ax, stance: Sequence[bool | None], *, fontsize: float = 13) -> None:
    """Right-foot stance (dark) and swing (light); unmeasured phases stay blank."""
    state = np.array([-1 if value is None else int(value) for value in stance])
    edges = np.flatnonzero(np.diff(state)) + 1
    for lo, hi in zip(np.r_[0, edges], np.r_[edges, len(state)], strict=True):
        if state[lo] < 0:
            continue
        on = bool(state[lo])
        ax.axvspan(lo, min(hi, 100), color=INK_MUTED if on else GRID, alpha=0.85 if on else 0.55, lw=0, zorder=1)
        if hi - lo >= 14:
            ax.text(
                (lo + min(hi, 100)) / 2,
                0.5,
                "stance" if on else "swing",
                ha="center",
                va="center",
                fontsize=fontsize,
                color=SURFACE if on else INK_MUTED,
                zorder=2,
            )
    ax.set(xlim=(0, 100), ylim=(0, 1))
    ax.axis("off")


def label_joints_column(fig, strip, to_data, labels, *, offset_pt=24.0, fontsize=14.5) -> None:
    """Label the heel-strike pose's joints in one column behind the leg.

    ``labels`` holds (joint, label, dy_pt); the foot joints sit a few
    centimetres apart, so ``dy_pt`` spreads their labels vertically.
    """
    box = strip.get_position()
    (x0, x1), (y0, y1) = strip.get_xlim(), strip.get_ylim()
    x_per_pt = (x1 - x0) / (box.width * fig.get_figwidth() * 72)
    y_per_pt = (y1 - y0) / (box.height * fig.get_figheight() * 72)
    points = {name: to_data(0, name) for name, _, _ in labels}
    anchor = min(x for x, _ in points.values()) - offset_pt * x_per_pt
    for name, label, dy in labels:
        x, y = points[name]
        strip.annotate(
            label,
            (x, y),
            xytext=(anchor, y + dy * y_per_pt),
            textcoords="data",
            ha="right",
            va="center",
            fontsize=fontsize,
            color=INK,
            zorder=6,
            annotation_clip=False,
            arrowprops={"arrowstyle": "-", "lw": 0.7, "color": INK_MUTED, "shrinkA": 1.5, "shrinkB": 0},
        )


# Joint landmarks of the joints strip; dy_pt fans out the three foot joints.
JOINT_POSE_LABELS = [
    ("hip_flexion_r", "Hip", 0),
    ("knee_angle_r", "Knee", 0),
    ("ankle_angle_r", "Ankle", 20),
    ("subtalar_angle_r", "Subtalar", 4),
    ("mtp_angle_r", "MTP", -12),
]


def _muscle_colour_bar(
    fig, ax, manifest: dict, label: str, bounds=(0.80, 1.04, 0.20, 0.05), orientation: str = "horizontal"
) -> None:
    low, high = manifest["muscle_colour_ramp"]
    cmap = mpl.colors.LinearSegmentedColormap.from_list("muscle_colour", [low, high])
    cax = ax.inset_axes(list(bounds))
    cbar = fig.colorbar(
        mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(0, 1), cmap=cmap),
        cax=cax,
        orientation=orientation,
        ticks=[0, 1],
    )
    cbar.outline.set_visible(False)
    cax.tick_params(labelsize=13, length=0, pad=1.5)
    if orientation == "horizontal":
        cax.set_title(label, fontsize=13, color=INK_MUTED, pad=2)
    else:
        cbar.set_label(label, fontsize=13, color=INK_MUTED, labelpad=4)


# Pose labels of the muscle strips: anterior muscles in front of the
# leg (positive offset), the rest behind it, where the next pose leaves room.
POSE_LABEL_SIDES = {
    "vaslat_r": 1,
    "vasmed_r": 1,
    "recfem_r": 1,
    "bflh_r": -1,
    "semiten_r": -1,
    "tibant_r": 1,
    "perlong_r": -1,
    "perbrev_r": -1,
    "gasmed_r": -1,
    "gaslat_r": -1,
    "soleus_r": -1,
}


def label_pose_stacked(fig, strip, to_data, names, *, offset_pt=22.0, gap_pt=15.5, fontsize=14.5) -> None:
    """Label the heel-strike pose, stacking each side's labels so none overlap.

    Each side's labels keep their top-to-bottom order and at least ``gap_pt``
    between baselines, centred on the muscle bellies they point to.
    """
    short = {muscle: label for muscle, _, label in MUSCLES}
    box = strip.get_position()
    (x0, x1), (y0, y1) = strip.get_xlim(), strip.get_ylim()
    x_per_pt = (x1 - x0) / (box.width * fig.get_figwidth() * 72)
    y_per_pt = (y1 - y0) / (box.height * fig.get_figheight() * 72)
    for side in (1, -1):
        points = sorted(
            ((to_data(0, name), name) for name in names if POSE_LABEL_SIDES[name] == side),
            key=lambda item: -item[0][1],
        )
        if not points:
            continue
        ys = [y for (_, y), _ in points]
        placed = [ys[0]]
        for y in ys[1:]:
            placed.append(min(y, placed[-1] - gap_pt * y_per_pt))
        shift = np.mean(ys) - np.mean(placed)
        # Every label sits in one column, clear of the leg on its side.
        anchor = (max if side > 0 else min)(x for (x, _), _ in points) + side * offset_pt * x_per_pt
        for ((x, y), name), label_y in zip(points, placed, strict=True):
            strip.annotate(
                short[name],
                (x, y),
                xytext=(anchor, label_y + shift),
                textcoords="data",
                ha="left" if side > 0 else "right",
                va="center",
                fontsize=fontsize,
                color=INK,
                zorder=6,
                annotation_clip=False,
                path_effects=[patheffects.withStroke(linewidth=3.5, foreground=SURFACE)],
                arrowprops={"arrowstyle": "-", "lw": 0.7, "color": INK_MUTED, "shrinkA": 1.5, "shrinkB": 0},
            )
            strip.plot(x, y, "o", ms=3.4, mfc=INK, mec=SURFACE, mew=0.6, zorder=7, clip_on=False)


def load_action_std(path: Path, runs: list[dict]) -> dict[str, dict[str, tuple[float, float, float]]]:
    """Per policy and actuator, the (mean, min, max) final action std over its distinct checkpoints.

    A seed-averaged policy pools the checkpoints of its member rollouts; repeated
    rollouts of one checkpoint count once.
    """
    by_policy: dict[str, dict[str, dict[str, float]]] = {}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            by_policy.setdefault(row["policy_id"], {}).setdefault(row["checkpoint"], {})[row["actuator"]] = float(
                row["std"]
            )
    table = {}
    for run in runs:
        members = run.get("seeds", [run["id"]])
        missing = [member for member in members if member not in by_policy]
        if missing:
            raise SystemExit(f"--action_std_csv has no rows for policy id(s) {missing}")
        checkpoints = {ckpt: stds for member in members for ckpt, stds in by_policy[member].items()}
        actuators = set.intersection(*(set(stds) for stds in checkpoints.values()))
        table[run["id"]] = {
            name: (
                float(np.mean(values := [stds[name] for stds in checkpoints.values()])),
                float(np.min(values)),
                float(np.max(values)),
            )
            for name in actuators
        }
    return table


ACTION_STD_LIMITS = (0.02, 3.0)  # shared log scale of every std strip


def _action_std_strip(fig, ax, runs: list[dict], table: dict, actuator: str, *, labels: bool, title: bool) -> None:
    """A narrow log-scale strip right of ``ax``: one dot per policy at its final std of ``actuator``."""
    box = ax.get_position()
    width_in, offset_in = 0.38, 0.05
    strip = fig.add_axes([box.x1 + offset_in / fig.get_figwidth(), box.y0, width_in / fig.get_figwidth(), box.height])
    strip.set_yscale("log")
    strip.set_ylim(*ACTION_STD_LIMITS)
    strip.set_xlim(-0.7, len(runs) - 0.3)
    for level in (0.1, 1.0):
        strip.axhline(level, color=GRID, linewidth=0.8, zorder=1)
    for position, run in enumerate(runs):
        mean, low, high = table[run["id"]][actuator]
        strip.vlines(position, low, high, color=run["color"], linewidth=1.3, zorder=2)
        strip.scatter(
            position,
            mean,
            s=17,
            color=SURFACE if _is_dashed(run["linestyle"]) else run["color"],
            edgecolor=run["color"],
            linewidth=1.1,
            zorder=3,
        )
    strip.set_xticks([])
    strip.yaxis.tick_right()
    strip.tick_params(axis="y", which="both", length=0 if not labels else 2.5, labelsize=12, colors=INK_MUTED, pad=1)
    strip.yaxis.set_minor_locator(mpl.ticker.NullLocator())
    strip.set_yticks([0.1, 1.0], ["0.1", "1"] if labels else [])
    for side in ("top", "left", "bottom"):
        strip.spines[side].set_visible(False)
    strip.spines["right"].set_color(GRID)
    strip.spines["right"].set_visible(labels)
    strip.patch.set_alpha(0)
    if title:
        strip.set_title("σ", fontsize=16, color=INK_MUTED, pad=3)  # noqa: RUF001


def render_figure(data: dict, output_dir: Path, sequence_dir: Path) -> Path:
    """Draw the figure and write its PNG, SVG, PDF and metric table.

    Columns: a joint angles, b moments and vertical GRF, c muscles split into a
    thigh and a shank column, each under its own pose strip, and d the
    subject-matched agreement averaged over each layer's channels, plus muscle
    RSA and peak-height error. Each policy trace is drawn only over the phases
    where all of its signals are defined, so every column shows one stride.
    """
    manifest = json.loads((sequence_dir / "sequence.json").read_text())
    if not manifest.get("shared_simulated_stride") or not manifest.get("muscle_groups"):
        raise SystemExit(f"{sequence_dir} was not rendered by the current render_gait120_sequence.py; re-render it.")
    groups = manifest["muscle_groups"]
    names = {muscle: (name, short) for muscle, name, short in MUSCLES}
    signal = data["muscle_signal"]
    phases = manifest["phases"]
    grf_display_unit = "body weight" if data["grf_unit"] == "BW" else data["grf_unit"]
    runs = data["policies"]
    shared_phase = [np.isfinite(np.concatenate([run[key] for key in PROFILE_KEYS])).all(axis=0) for run in runs]
    joints = [joint for joint in JOINTS if joint[0] in data["joint_names"]]
    moments = [moment for moment in MOMENTS if moment[0] in data["torque_names"]]
    # Column B adds the vertical GRF to its moments; C's fewer muscle rows are
    # taller, so every column ends on one baseline.
    n_rows = max(len(joints), len(moments) + 1)
    n_muscle_rows = max(map(len, groups.values()))
    max_pose_width = 34.0  # neighbouring poses may overlap a little

    # Every height is set in inches, then turned into figure fractions, so the
    # strips are exactly as tall as their poses.
    row_in, row_gap_in = 1.30, 0.66  # one waveform panel, and the title/tick gap below it
    header_in, stance_in = 0.78, 0.80  # the stance bar, then room for the first panel title
    legend_in = 2.9  # x labels of the bottom row, then the two legend rows
    d_width = max(1.05, 0.2 * max(len(joints), len(moments) + 1))
    # A, B, C-thigh and C-shank sit exactly one pose step apart, so their four
    # strips read as one evenly spaced sequence of cycles; the gap still clears
    # the next column's y tick labels (units sit in the panel titles, so there
    # is no y label to clear). Each C strip labels its 0 % pose on the left,
    # over its neighbour's 100 % pose, so those labels carry a white halo.
    col_in = 4.6
    step = phases[1] - phases[0]
    gap_in = col_in * step / 100
    # The gap before D holds its tick labels and the last pose's overhang.
    d_in, d_gap_in = 1.5 * 3.85 * d_width, 1.65
    left_in, right_in = 1.15, 0.3
    width = left_in + 4 * col_in + 3 * gap_in + d_gap_in + d_in + right_in
    fig = plt.figure(figsize=(width, 10.0))
    block_in = 4 * col_in + 3 * gap_in
    columns = fig.add_gridspec(
        1,
        2,
        width_ratios=[block_in, d_in],
        wspace=d_gap_in / ((block_in + d_in) / 2),
        left=left_in / width,
        right=1 - right_in / width,
    )
    packed = columns[0].subgridspec(1, 4, wspace=gap_in / col_in)
    slots = (*(packed[index] for index in range(4)), columns[1])  # A, B, C-thigh, C-shank and D
    strip_names = ["joints", "kinetics_gait120", *[f"muscles-{group}_gait120" for group in groups]]
    width_in = slots[0].get_position(fig).width * fig.get_figwidth()
    strip_in = max(_pose_height_in(sequence_dir, manifest, name, width_in, max_pose_width) for name in strip_names)
    waves_in = n_rows * row_in + (n_rows - 1) * row_gap_in
    height = header_in + strip_in + stance_in + waves_in + legend_in
    fig.set_figheight(height)
    top, bottom = 1 - header_in / height, legend_in / height
    columns.update(top=top, bottom=bottom)

    def header(slot, letter, title, subtitle=None):
        box = slot.get_position(fig)
        fig.text(box.x0 - 0.026, 1 - 0.36 / height, letter, fontsize=28, fontweight="bold", ha="left", va="baseline")
        fig.text(box.x0, 1 - 0.36 / height, title, fontsize=23, fontweight="bold", ha="left", va="baseline")
        if subtitle:
            fig.text(box.x0, 1 - 0.64 / height, subtitle, fontsize=17, color=INK_MUTED, ha="left", va="baseline")
        return box

    def waveform(slot, key, names_key, channel, human_key, title, unit=None, *, bottom=False):
        ax = fig.add_subplot(slot)
        index = data[names_key].index(channel)
        policies = [run[key][index] for run in runs]
        spreads = [_seed_sd(run, key, index) for run in runs]
        policies = [np.where(mask, trace, np.nan) for mask, trace in zip(shared_phase, policies, strict=True)]
        spreads = [
            None if spread is None else np.where(mask, spread, np.nan)
            for mask, spread in zip(shared_phase, spreads, strict=True)
        ]
        _waveform(
            ax,
            data[human_key][:, index],
            [
                (trace, run["color"], _line_style(run["linestyle"]), spread)
                for trace, spread, run in zip(policies, spreads, runs, strict=True)
            ],
            title=title,
            ylabel="",
            xlabel=XLABEL if bottom else None,
            line_scale=1.3,
            human_color=HUMAN_TRACE,
            human_width=1.2,
            # Dotted, so the zero reference is not mistaken for a data trace.
            zero_linestyle=(0, (1, 2.5)),
            zero_color=INK_MUTED,
        )
        # The unit rides in the title, so the column needs no y label.
        ax.set_title(f"{title} [{unit}]" if unit else title, loc="left", fontsize=19.5, pad=3)
        ax.xaxis.label.set_fontsize(19.5)
        ax.tick_params(labelsize=17, width=0.9)
        ax.grid(False)
        ticks = sorted({*phases, 100})
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(p) for p in ticks])
        if not bottom:
            ax.tick_params(labelbottom=False)
        return ax

    def column(slot, strip_name, stance, rows):
        """Pose strip, stance bar and ``rows`` waveform panels filling the column."""
        block = slot.subgridspec(3, 1, height_ratios=[strip_in, stance_in, waves_in], hspace=0.0)
        strip = fig.add_subplot(block[0])
        to_data = _pose_strip(fig, strip, sequence_dir, manifest, strip_name, max_width=max_pose_width)
        stance_ax = block[1].subgridspec(3, 1, height_ratios=[0.04, 0.22, 0.54], hspace=0)[1]
        _stance_bar(fig.add_subplot(stance_ax), stance, fontsize=15)
        # One absolute gap between panels, whatever their number.
        panel_in = (waves_in - (rows - 1) * row_gap_in) / rows
        return strip, to_data, block[2].subgridspec(rows, 1, hspace=row_gap_in / panel_in)

    # A: every right-leg joint angle.
    header(slots[0], "a", "Joint kinematics")
    strip, to_data, waves = column(slots[0], "joints", manifest["cycle_stance"], n_rows)
    label_joints_column(fig, strip, to_data, JOINT_POSE_LABELS, fontsize=16.5)
    for row, (channel, title, _) in enumerate(joints):
        waveform(
            waves[row], "avg_joint", "joint_names", channel, "human_joint", title, "deg", bottom=row == len(joints) - 1
        )

    # B: moments and vertical GRF.
    header(slots[1], "b", "Joint moments & GRF")
    _, _, waves = column(slots[1], "kinetics_gait120", manifest["overlays"]["gait120"]["stance"], n_rows)
    for row, (channel, moment, _) in enumerate(moments):
        waveform(
            waves[row],
            "avg_torque",
            "torque_names",
            channel,
            "human_torque",
            moment,
            data["torque_unit"],
        )
    waveform(
        waves[len(moments)],
        "avg_grf",
        "grf_names",
        GRF_CHANNEL,
        "human_grf",
        "Vertical GRF",
        grf_display_unit,
        bottom=True,
    )

    # C: every EMG muscle, one column per group under its own pose strip.
    header(slots[2], "c", f"Muscle {signal} vs EMG")
    for slot, (group, muscles) in zip(slots[2:4], groups.items(), strict=True):
        strip, to_data, waves = column(slot, f"muscles-{group}_gait120", manifest["cycle_stance"], n_muscle_rows)
        # Each group is named on the subtitle line, under the shared C title.
        fig.text(
            slot.get_position(fig).x0,
            1 - 0.64 / height,
            group.capitalize(),
            fontsize=17,
            color=INK_MUTED,
            ha="left",
            va="baseline",
        )
        label_pose_stacked(fig, strip, to_data, muscles, gap_pt=17.0, fontsize=16.5)
        if slot == slots[3]:
            # A short horizontal key on the subtitle line, clear of the poses.
            _muscle_colour_bar(
                fig,
                strip,
                manifest,
                manifest["overlays"]["gait120"]["colour_label"],
                bounds=(0.55, 1 + 0.42 / strip_in, 0.42, 0.10 / strip_in),
            )
        for row, muscle in enumerate(muscles):
            name, short = names[muscle]
            ax = waveform(
                waves[row],
                "avg_muscle",
                "muscle_names",
                muscle,
                "human_muscle",
                f"{short} · {name}",
                bottom=row == len(muscles) - 1,
            )
            if data.get("action_std"):
                # Only the right-hand column has room for the scale's tick labels.
                _action_std_strip(fig, ax, runs, data["action_std"], muscle, labels=slot == slots[3], title=row == 0)

    # D: agreement with Gait120 for every channel drawn in A-C.
    header(slots[4], "d", "Policy comparison")
    human_joint, human_kinetics = data["human_metrics"], data["kinetics_human_metrics"]

    if "completion_rate" not in runs[0] or any("muscle_rsa" not in run for run in runs):
        raise SystemExit(
            "this analysis cache predates the completion, RSA and peak-error metrics; re-run with --refresh"
        )

    def rms(column):
        return float(np.sqrt(finite_mean(np.square(column))))

    def aggregate(source, keys, reduce=finite_mean):
        """Each subject's (or subject pair's) mean over the channels drawn in A-C.

        ``reduce=rms`` turns per-channel absolute errors into an RMSE over channels.
        """
        stacked = np.array([np.asarray(source[k], dtype=float) for k in keys])
        return _finite([reduce(column) for column in stacked.T])

    def per_subject(source, keys, reduce):
        """Each subject's channel aggregate, NaN kept so seeds stay aligned by subject."""
        stacked = np.array([np.asarray(source[k], dtype=float) for k in keys])
        return np.array([reduce(column) for column in stacked.T], dtype=float)

    def observations(run, run_key, keys, reduce=finite_mean):
        """Dots of one policy bar, and their spreads.

        One value per subject (its mean over seeds) with its SD over seeds; the
        bar is the mean +/- SD over seeds of the subject-averaged score.
        """
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            stacked = np.stack([per_subject(seed[run_key], keys, reduce) for seed in run["seed_runs"]])
            mean, sd = np.nanmean(stacked, axis=0), np.nanstd(stacked, axis=0)
            seed_means = np.nanmean(stacked, axis=1)
        kept = np.isfinite(mean)
        return mean[kept], SubjectSpread(np.nan_to_num(sd[kept]), float(np.mean(seed_means)), float(np.std(seed_means)))

    def policy_series(values):
        """Each policy's bar; ``values(run)`` gives its dots and their spreads (or None)."""
        entries = []
        for run in runs:
            points, spread = values(run)
            hatch = DASHED_BAR if _is_dashed(run["linestyle"]) else None
            entries.append((run["label"], run["color"], hatch, [points], [spread]))
        return entries

    def series(human_source, run_key, keys, reduce=finite_mean):
        return [
            ("Gait120 between-subject", HUMAN_BAR, "///", [aggregate(human_source, keys, reduce)]),
            *policy_series(lambda run: observations(run, run_key, keys, reduce)),
        ]

    def bars(slot, labels, values, metric, seed, *, section=None, human=True):
        """One D panel; the metric is named in its title, the layer above the row's first panel."""
        ax = fig.add_subplot(slot)
        # Few dots (one per seed), so each is drawn large enough to read.
        # One dot per seed is drawn large; one per subject (and subject pair) smaller.
        _metric_bars(
            ax,
            labels,
            values,
            ylabel="",
            title="",
            seed=seed,
            human=human,
            human_points=True,
            point_size=12.0,
        )
        ax.tick_params(labelsize=16.5, width=0.9)
        ax.grid(False)
        ax.set_title(metric, loc="left", fontsize=19.5, pad=3)
        if section:
            ax.annotate(
                section,
                xy=(0, 1),
                xycoords="axes fraction",
                xytext=(0, 30),
                textcoords="offset points",
                fontsize=20.5,
                fontweight="bold",
                ha="left",
                va="bottom",
            )
        return ax

    joint_keys = [channel for channel, *_ in joints]
    torque_keys = [channel for channel, *_ in moments]
    muscle_keys = [muscle for muscles in groups.values() for muscle in muscles]
    # (signal, channels, values, unit, metric): drawn below and exported to the CSV.
    panels = {
        "completion": (
            "Rollout",
            ["episodes"],
            policy_series(lambda run: ([100 * seed["completion_rate"] for seed in run.get("seed_runs", [run])], None)),
            "%",
            "motion_completion_rate",
        ),
        "angle_r": ("Joint angles", joint_keys, series(human_joint["joint_corr"], "joint_corr", joint_keys), "", "r"),
        "angle_rmse": (
            "Joint angles",
            joint_keys,
            series(human_joint["joint_rmse"], "joint_rmse", joint_keys),
            "deg",
            "rmse",
        ),
        "torque_r": (
            "Joint moments",
            torque_keys,
            series(human_kinetics["torque_corr"], "torque_corr", torque_keys),
            "",
            "r",
        ),
        "grf_r": (
            "Vertical GRF",
            [GRF_CHANNEL],
            series(human_kinetics["grf_corr"], "grf_corr", [GRF_CHANNEL]),
            "",
            "r",
        ),
        "torque_rmse": (
            "Joint moments",
            torque_keys,
            series(human_kinetics["torque_rmse"], "torque_rmse", torque_keys),
            data["torque_unit"],
            "rmse",
        ),
        "grf_rmse": (
            "Vertical GRF",
            [GRF_CHANNEL],
            series(human_kinetics["grf_rmse"], "grf_rmse", [GRF_CHANNEL]),
            data["grf_unit"],
            "rmse",
        ),
        "muscle_r": (
            f"Muscle {signal} vs EMG",
            muscle_keys,
            series(human_joint["muscle_corr"], "muscle_corr", muscle_keys),
            "",
            "r",
        ),
        "muscle_rsa": (
            f"Muscle {signal} vs EMG",
            ["all_muscles"],
            series(human_joint["muscle_rsa"], "muscle_rsa", ["all_muscles"]),
            "",
            "rsa_spearman",
        ),
        "muscle_peak": (
            f"Muscle {signal} vs EMG",
            muscle_keys,
            # RMSE over muscles of each muscle's peak-height difference.
            series(human_joint["muscle_peak_error"], "muscle_peak_error", muscle_keys, reduce=rms),
            "MVC-norm.",
            "peak_height_rmse",
        ),
    }

    def r_axis(ax):
        # At this type size the default locator thins r to 0 and 1 alone.
        ax.yaxis.set_major_locator(mpl.ticker.MultipleLocator(0.5))

    # Rows: rollout completion with kinematics, vertical GRF, joint moments and EMG.
    # Each bar is the mean over seeds of a seed's subject-mean score, one dot per
    # seed; the Gait120 bar is the between-subject mean +/- SD over subject pairs.
    # The thin first row only clears room for the section labels under the D header.
    rows = slots[4].subgridspec(5, 1, hspace=0.62, height_ratios=[0.05, 1, 1, 1, 1])
    grid = [rows[row].subgridspec(1, 3, wspace=0.38) for row in range(1, 5)]

    ax = bars(grid[0][0], ["Episodes"], panels["completion"][2], "Completion [%]", 0, section="Rollout", human=False)
    ax.set_ylim(90, 101)
    ax.yaxis.set_major_locator(mpl.ticker.FixedLocator([90, 95, 100]))
    r_axis(bars(grid[0][1], ["Angles"], panels["angle_r"][2], "Pearson r", 1, section="Kinematics"))
    bars(grid[0][2], ["Angles"], panels["angle_rmse"][2], "RMSE [deg]", 2)

    r_axis(bars(grid[1][0], ["vGRF"], panels["grf_r"][2], "Pearson r", 3, section="Vertical GRF"))
    bars(grid[1][1], ["vGRF"], panels["grf_rmse"][2], f"RMSE [{grf_display_unit}]", 4)

    r_axis(bars(grid[2][0], ["Moments"], panels["torque_r"][2], "Pearson r", 5, section="Joint moments"))
    bars(grid[2][1], ["Moments"], panels["torque_rmse"][2], f"RMSE [{data['torque_unit']}]", 6)

    r_axis(bars(grid[3][0], ["Muscles"], panels["muscle_r"][2], "Pearson r", 7, section="EMG"))
    r_axis(bars(grid[3][1], ["Muscles"], panels["muscle_rsa"][2], "RSA", 8))
    bars(grid[3][2], ["Muscles"], panels["muscle_peak"][2], "Peak RMSE", 9)

    # Two centred legend rows along the bottom: Gait120 and the keys to the bands
    # and hatched bars on top, then the policies after the label prefix they share.
    labels = [run["label"] for run in runs]
    prefix = labels[0].split(" (")[0] if all(" (" in label for label in labels) else ""
    if prefix and all(label.startswith(f"{prefix} (") for label in labels):
        labels = [label[len(prefix) + 2 :].rstrip(")") for label in labels]
    else:
        prefix = "Policies"
    policy_handles = [
        Line2D([], [], linestyle="none", label=f"{prefix}:"),
        *[
            Line2D([], [], color=r["color"], lw=3.6, linestyle=_line_style(r["linestyle"]), label=label)
            for r, label in zip(runs, labels, strict=True)
        ],
    ]
    seed_counts = {len(run["seeds"]) for run in runs}
    max_seeds = max(seed_counts)
    seed_label = f"{seed_counts.pop()} seeds" if len(seed_counts) == 1 else "seeds"
    handles = [
        Line2D([], [], color=HUMAN_TRACE, lw=2.2, label=HUMAN_TRACE_LABEL),
        # The band key only when some policy pools several seeds.
        *([Patch(facecolor=INK_MUTED, alpha=0.12, lw=0, label=f"±1 SD over {seed_label}")] if max_seeds > 1 else []),
        Patch(facecolor=HUMAN_BAR, alpha=0.45, hatch="///", edgecolor=HUMAN_BAR, label="Gait120 between-subject"),
        *(
            [
                Line2D(
                    [],
                    [],
                    color=INK_MUTED,
                    marker="o",
                    markersize=8,
                    linestyle="none",
                    label="σ: final action std (log; line spans seeds)",  # noqa: RUF001
                )
            ]
            if data.get("action_std")
            else []
        ),
    ]
    legend_style = {
        "loc": "lower center",
        "frameon": False,
        "fontsize": 30,
        "handlelength": 2.6,
        "handletextpad": 0.6,
        "columnspacing": 1.8,
        "borderaxespad": 0,
    }
    fig.legend(handles=handles, bbox_to_anchor=(0.5, 0.98 / height), ncol=len(handles), **legend_style)
    policies = fig.legend(
        handles=policy_handles, bbox_to_anchor=(0.5, 0.15 / height), ncol=len(policy_handles), **legend_style
    )
    policies.get_texts()[0].set_fontweight("bold")

    rows_csv = []
    for group, keys, values_by_entity, unit, metric in panels.values():
        for label, _, _, values, *_ in values_by_entity:
            for sample in values:
                rows_csv.append(
                    {
                        "signal": group,
                        "channel": "mean(" + ",".join(keys) + ")",
                        "metric": metric,
                        "unit": unit,
                        "entity": label,
                        "n": len(sample),
                        "mean": float(np.mean(sample)) if len(sample) else np.nan,
                        "sd": float(np.std(sample)) if len(sample) else np.nan,
                        "values": ";".join(f"{value:.6g}" for value in sample),
                    }
                )
    stem = STEM
    output_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "svg", "pdf"):
        fig.savefig(output_dir / f"{stem}.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    with (output_dir / f"{stem}_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows_csv[0]))
        writer.writeheader()
        writer.writerows(rows_csv)
    return output_dir / f"{stem}.png"


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset_dir", required=True, help="Gait120 joint-angle and EMG release root.")
    parser.add_argument(
        "--kinetics_reference_dir",
        required=True,
        help="Root holding S###/S###_Trial##_Step01_Step02.npz inverse-dynamics references.",
    )
    parser.add_argument("--policy_config_file", required=True, help="YAML listing the rollouts to compare.")
    parser.add_argument("--motion_group", default="GAIT120_TESTING", help="Trial-5 motion set naming each rollout.")
    parser.add_argument("--output_dir", required=True, type=Path, help="Directory for the figure and metric table.")
    parser.add_argument(
        "--sequence_dir",
        required=True,
        type=Path,
        help="Pose strips rendered by render_gait120_sequence.py from this figure's analysis cache.",
    )
    parser.add_argument(
        "--cache",
        type=Path,
        default=None,
        help=f"Analysis cache path (default: <output_dir>/{STEM}_cache.pkl).",
    )
    parser.add_argument(
        "--action_std_csv",
        type=Path,
        help="Optional CSV from figures/extract_action_std.py: marks each policy's final action std beside "
        "every muscle panel (mean over its seeds' checkpoints, line spanning their range).",
    )
    parser.add_argument("--refresh", action="store_true", help="Re-run the analysis even if the cache exists.")
    return parser


def _load_cache(cache: Path) -> dict:
    # Written by this script only; delete it or pass --refresh to rebuild.
    data = pickle.loads(cache.read_bytes())
    for option, expected in ANALYSIS.items():
        if data.get(option) != expected:
            raise SystemExit(
                f"the analysis cache {cache} has {option}={data.get(option)!r}, but this figure needs "
                f"{expected!r}.\nRe-run with --refresh, or pass a different --cache."
            )
    return data


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cache = args.cache or args.output_dir / f"{STEM}_cache.pkl"

    if cache.exists() and not args.refresh:
        print(f"reusing cached analysis: {cache}")
        data = _load_cache(cache)
    else:
        data = extract(
            dataset_dir=args.dataset_dir,
            kinetics_reference_dir=args.kinetics_reference_dir,
            policy_config_file=args.policy_config_file,
            motion_group=args.motion_group,
            work_dir=args.output_dir / "analysis",
        )
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(pickle.dumps(data))
        print(f"cached analysis: {cache}")

    if not (args.sequence_dir / "sequence.json").is_file():
        raise SystemExit(
            f"no pose sequence in {args.sequence_dir}. Render it from the analysis cache, then re-run this command:\n"
            f"  uv run --with mujoco==3.7.0 python figures/render_gait120_sequence.py --blender /path/to/blender "
            f"--rollout <one rollout .npz> "
            f"--analysis_cache {cache} --kinetics_reference_dir {args.kinetics_reference_dir} "
            f"--output_dir {args.sequence_dir}"
        )
    apply_policy_style(data, args.policy_config_file)
    average_seeds(data)
    if args.action_std_csv:
        data["action_std"] = load_action_std(args.action_std_csv, data["policies"])

    subjects = data["subjects"]
    print(f"retained subjects ({len(subjects)}): {', '.join(f'S{s:03d}' for s in subjects)}")
    for run in data["policies"]:
        print(
            f"  {run['id']:<16} {run['label']:<28} "
            f"kinetics cycles {run['n_kinetics_cycles']}, omissions {run['n_kinetics_omissions']}"
        )
    mpl.rcParams.update(RC_PARAMS)
    print(f"wrote {render_figure(data, args.output_dir, args.sequence_dir)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
