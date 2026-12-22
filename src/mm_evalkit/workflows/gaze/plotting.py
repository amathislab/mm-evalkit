"""Offline plots of scored gaze observations and paired policy summaries."""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

_TRIAL = ["participant", "session", "episode", "trial"]
_BIN_S = 0.05


def _summary(cohort: pd.DataFrame) -> Figure:
    policies = sorted(cohort["policy"].unique())
    fig = Figure(figsize=(9, max(3.1, 1.8 + 0.56 * len(policies))), layout="constrained")
    absolute, paired = fig.subplots(1, 2, sharey=True)
    n = cohort["participants"].iloc[0]
    fig.suptitle(f"Gaze error across participants (N={n})" if n > 1 else "Gaze error for one participant")
    paired.axvline(0, color="0.6", lw=1, zorder=0)
    for mode, offset, color, marker, label in (
        ("trial", 0.13, "#0072B2", "o", "Equal trials"),
        ("sample", -0.13, "#C44E00", "s", "Equal samples"),
    ):
        rows = cohort[cohort["weighting"] == mode].set_index("policy").loc[policies]
        y = np.arange(len(rows)) + offset
        absolute.scatter(rows["mae_deg"], y, color=color, marker=marker, label=label)
        paired.scatter(rows["delta_deg"], y, color=color, marker=marker)
        if n > 1:
            paired.hlines(y, rows["lower_deg"], rows["upper_deg"], color=color, lw=1.8)
    absolute.set_yticks(range(len(policies)), policies)
    absolute.set_ylim(-0.5, len(policies) - 0.5)
    absolute.set_xlabel("Mean absolute angular error (°)")
    absolute.set_xlim(left=-0.02 * absolute.get_xlim()[1])
    paired.set_xlabel("Policy minus reference (°)" + (" with 95% CI" if n > 1 else ""))
    fig.legend(loc="outside lower center", ncols=2, frameon=False)
    return fig


def _time_bins(samples: pd.DataFrame) -> pd.DataFrame:
    """Average within trial, then within participant, then across participants."""
    bins = np.floor(samples["elapsed_s"] / _BIN_S + 1e-10).astype(int)
    keys = ["policy", "bin"]
    trials = samples.assign(bin=bins).groupby([*keys, *_TRIAL], observed=True)["error_deg"].mean()
    people = trials.groupby([*keys, "participant"], observed=True).agg(["mean", "size"])
    return (
        people.groupby(keys, observed=True)
        .agg(error_deg=("mean", "mean"), participants=("mean", "size"), trials=("size", "sum"))
        .reset_index()
    )


def _timecourse(samples: pd.DataFrame) -> Figure:
    bins = _time_bins(samples)
    fig = Figure(figsize=(9, max(5, 1 + 0.26 * bins["policy"].nunique())), layout="constrained")
    error, trials, people = fig.subplots(3, 1, sharex=True, height_ratios=[3, 1, 1])
    error.set_title("Mean gaze error in 50 ms bins")
    for policy, group in bins.groupby("policy", observed=True):
        # Points leave empty bins visible when tracking drops out.
        error.scatter((group["bin"] + 0.5) * _BIN_S, group["error_deg"], s=14, label=policy)
    error.set_ylabel("Error (°)")
    error.set_ylim(bottom=-0.02 * error.get_ylim()[1])
    # All policies use the same scored observations.
    support = bins.drop_duplicates("bin")
    for ax, column, label in ((trials, "trials", "Trials"), (people, "participants", "People")):
        ax.bar((support["bin"] + 0.5) * _BIN_S, support[column], width=_BIN_S, color="#597388")
        ax.set_ylabel(label)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=3, integer=True))
    people.set_xlabel("Time from trial onset (s)")
    fig.legend(loc="outside right upper", frameon=False)
    return fig


def _first_trial(samples: pd.DataFrame) -> Figure:
    """Select the first scored trial in participant, session, episode and trial order."""
    _, block = next(iter(samples.groupby(_TRIAL, observed=True, sort=True)))
    block = block.sort_values("elapsed_s")
    observed = block.drop_duplicates("elapsed_s")
    fig = Figure(figsize=(9, max(5, 1.6 + 0.26 * block["policy"].nunique())), layout="constrained")
    axes = fig.subplots(2, 1, sharex=True)
    axes[0].set_title("First scored trial in identifier order")
    for ax, angle, label in zip(
        axes, ("yaw", "pitch"), ("Yaw (°), right positive", "Pitch (°), up positive"), strict=True
    ):
        time = observed["elapsed_s"]
        ax.plot(time, observed[f"target_{angle}_deg"], "k+", ms=6, label="Target", zorder=3)
        ax.plot(time, observed[f"measured_{angle}_deg"], "k.", ms=4, label="Measured", zorder=4)
        for policy, group in block.groupby("policy", observed=True):
            ax.plot(group["elapsed_s"], group[f"predicted_{angle}_deg"], ".", ms=6, label=policy)
        ax.set_ylabel(label)
    axes[-1].set_xlabel("Time from trial onset (s)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside right upper", frameon=False)
    return fig


def plot_gaze(samples: pd.DataFrame, cohort: pd.DataFrame, dest: Path, *, include_trace=False) -> None:
    """Save aggregate figures and optionally the first scored trial."""
    _summary(cohort).savefig(dest / "gaze_summary.png", dpi=160)
    _timecourse(samples).savefig(dest / "gaze_timecourse.png", dpi=160)
    if include_trace:
        _first_trial(samples).savefig(dest / "gaze_first_trial.png", dpi=160)
