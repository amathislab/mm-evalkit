"""Paired angular errors for gaze policies evaluated on common trials."""

import numpy as np
import pandas as pd
from scipy.stats import t

_TRIAL = ["participant", "session", "episode", "trial"]


def _paired_errors(trials: pd.DataFrame, reference: str) -> pd.DataFrame:
    """Align policies by trial identity and retained sample count."""
    keys = [*_TRIAL, "policy"]
    required = [*keys, "samples", "mae_deg"]
    if not trials.columns.is_unique or not set(required).issubset(trials.columns):
        raise ValueError(f"Expected unique columns including {required}")
    if trials.empty or trials[required].isna().any().any() or trials[keys].eq("").any().any():
        raise ValueError("Expected complete trial observations and identifiers")
    if not trials["policy"].eq(reference).any():
        raise ValueError(f"Unknown reference policy {reference!r}")
    if trials.duplicated(keys).any():
        raise ValueError("Duplicate policy observation for a trial")

    counts = trials["samples"]
    if counts.dtype.kind not in "iuf" or not np.isfinite(counts).all() or (counts <= 0).any() or (counts % 1).any():
        raise ValueError("samples must be positive integers")
    errors = trials["mae_deg"]
    if errors.dtype.kind not in "iuf" or not np.isfinite(errors).all() or (errors < 0).any():
        raise ValueError("mae_deg must be finite and nonnegative")

    paired = trials.pivot(index=[*_TRIAL, "samples"], columns="policy", values="mae_deg")
    if paired.isna().any().any():
        raise ValueError("All policies must have identical trials and sample counts")
    return paired.astype(float)


def summarize_gaze(trials: pd.DataFrame, *, reference: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return participant and cohort summaries of mean absolute angular error.

    Compute each trial mean on the same observations across policies before
    calling this function. Each participant contributes equally to the cohort.
    Within participants, weight trials equally or by their retained samples.
    Negative deltas indicate lower error than the reference. The 95% t intervals
    use the paired participant differences. They are undefined for one participant.
    """
    paired = _paired_errors(trials, reference)
    rows = []
    for participant, block in paired.groupby(level="participant", observed=True):
        counts = block.index.get_level_values("samples").to_numpy()
        for weighting, weights in (("trial", None), ("sample", counts)):
            means = np.average(block, axis=0, weights=weights)
            baseline = means[block.columns.get_loc(reference)]
            for policy, mean in zip(block.columns, means, strict=True):
                rows.append(
                    {
                        "participant": participant,
                        "policy": policy,
                        "weighting": weighting,
                        "trials": len(block),
                        "samples": int(counts.sum()),
                        "mae_deg": mean,
                        "delta_deg": mean - baseline,
                    }
                )

    people = pd.DataFrame(rows)
    groups = ["policy", "weighting"]
    cohort = people.groupby(groups).agg(
        participants=("participant", "size"), mae_deg=("mae_deg", "mean"), delta_deg=("delta_deg", "mean")
    )
    deltas = people.pivot(index="participant", columns=groups, values="delta_deg").reindex(columns=cohort.index)
    margin = t.ppf(0.975, len(deltas) - 1) * deltas.sem()
    cohort["lower_deg"] = cohort["delta_deg"] - margin
    cohort["upper_deg"] = cohort["delta_deg"] + margin
    return people, cohort.reset_index()
