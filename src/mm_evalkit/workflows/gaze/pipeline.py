"""Compare external rollouts and analytical controls on identical gaze samples."""

import json
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from ...datasets.gaze import TRIAL
from ...policies import PolicySpec, validate_policy_files
from ...stats.gaze import summarize_gaze
from .analysis import score_gaze
from .controls import Control
from .rollout import Study
from .sensitivity import gaze_sensitivity


def _held_out(people, candidates):
    """Select a precomputed policy using all other participants, with stable ties."""
    pivot = people.loc[people.weighting.eq("trial")].pivot(index="participant", columns="policy", values="mae_deg")
    scores = pivot[sorted(candidates)]
    if len(scores) < 2 or len(candidates) < 2:
        raise ValueError("Held-out policy selection requires two participants and two external policies")
    folds = []
    for participant in scores.index:
        train = scores.drop(index=participant).mean()
        best = train.idxmin()
        folds.append(
            {
                "participant": participant,
                "policy": best,
                "training_mae_deg": train[best],
                "test_mae_deg": scores.loc[participant, best],
            }
        )
    return pd.DataFrame(folds)


def compare_gaze(
    study: Study,
    policies: list[PolicySpec],
    *,
    reference: str = "delayed",
    delay_s: float = 0.152,
    pose_delay_s: float = 0.008,
    warmup_s: float = 0.4,
    clock: str = "arrival",
    shift_s: float = 0,
    conditions=(),
    exclude_initiating=False,
    outcomes=(),
    select_policy=False,
    controls: Sequence[Control] = (),
    translate: bool = False,
    sensitivity_grid: pd.DataFrame | None = None,
) -> dict[str, pd.DataFrame]:
    """Compare on matched frames. Conditions and trial filters never shorten simulation history."""
    validate_policy_files(policies)
    directions = {p.id: study.load_prediction(p.trajectory_path) for p in policies}
    if len(directions) != len(policies):
        raise ValueError("Duplicate policy ID")
    samples, coverage, calibration = score_gaze(
        study,
        directions,
        delay_s=delay_s,
        pose_delay_s=pose_delay_s,
        warmup_s=warmup_s,
        clock=clock,
        shift_s=shift_s,
        conditions=conditions,
        exclude_initiating=exclude_initiating,
        outcomes=outcomes,
        controls=controls,
        translate=translate,
    )
    keys = [*TRIAL, "condition", "task", "policy"]
    trials = samples.groupby(keys, as_index=False).agg(
        samples=("frame", "size"),
        mae_deg=("error_deg", "mean"),
        raw_mae_deg=("raw_error_deg", "mean"),
        median_deg=("error_deg", "median"),
    )
    trials["p95_deg"] = samples.groupby(keys).error_deg.quantile(0.95).to_numpy()
    people, cohort = summarize_gaze(trials, reference=reference)
    tables = {"samples": samples, "coverage": coverage, "trials": trials, "participants": people, "summary": cohort}
    for column in ("event", "condition"):
        groups = samples.groupby([*keys, column] if column not in keys else keys, as_index=False)
        details = groups.agg(samples=("frame", "size"), mae_deg=("error_deg", "mean"))
        summaries = []
        for name, part in details.groupby(column):
            _, summary = summarize_gaze(part, reference=reference)
            summaries.append(
                summary.assign(**{column: name, "samples": int(part.loc[part.policy == reference, "samples"].sum())})
            )
        tables[column] = pd.concat(summaries, ignore_index=True)
    if not calibration.empty:
        tables["calibration"] = calibration
        _, tables["raw_summary"] = summarize_gaze(trials.assign(mae_deg=trials.raw_mae_deg), reference=reference)
    if sensitivity_grid is not None:
        analysis = gaze_sensitivity(samples, sensitivity_grid, reference=reference)
        tables.update({f"sensitivity_{key}": value for key, value in analysis.items()})
    if select_policy:
        tables["held_out"] = _held_out(people, directions)
    return tables


def run_analysis(
    study: Study,
    policies: list[PolicySpec],
    destination: Path,
    *,
    plots: bool = True,
    save_samples: bool = False,
    controls: Sequence[Control] = (),
    translate: bool = False,
    sensitivity_grid: pd.DataFrame | None = None,
    **options,
):
    """Write a new local result directory. Observation traces are opt-in."""
    if destination.exists():
        raise FileExistsError(f"{destination} already exists")
    controls = tuple(controls)
    tables = compare_gaze(
        study, policies, controls=controls, translate=translate, sensitivity_grid=sensitivity_grid, **options
    )
    if sensitivity_grid is not None:
        options["sensitivity_grid"] = sensitivity_grid.to_dict(orient="records")
    if controls:
        options["controls"] = [asdict(control) for control in controls]
    if translate:
        options["translate"] = True
    destination.mkdir(parents=True, exist_ok=False)
    for name, table in tables.items():
        if name != "samples" or save_samples:
            table.to_csv(destination / f"{name}.csv", index=False)
    protocol = {
        "stimulus_id": study.stimulus["stimulus_id"].item(),
        "head_rotation": "head_to_world" in study.stimulus,
        "head_translation": "head_position_world" in study.stimulus,
        "calibrated": bool(len(study.calibration)),
        "policies": [p.id for p in policies],
        "options": options,
    }
    (destination / "protocol.json").write_text(json.dumps(protocol, allow_nan=False, indent=2) + "\n", encoding="utf8")
    if plots:
        from .plotting import plot_gaze

        plot_gaze(tables["samples"], tables["summary"], destination, include_trace=save_samples)
