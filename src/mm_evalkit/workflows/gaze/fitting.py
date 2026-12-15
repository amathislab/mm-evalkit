"""Select parameter settings using practice trials and evaluate disjoint test trials."""

import numpy as np
import pandas as pd

from ...datasets.gaze import SESSION, TRIAL
from ...stats.gaze import _paired_errors

_OUTPUT = {
    "participant",
    "session",
    "method",
    "fit_mae_deg",
    "test_mae_deg",
    "fit_trials",
    "test_trials",
    "test_samples",
}


def _grid_policies(parameters: pd.DataFrame) -> list[str]:
    if not parameters.columns.is_unique or "policy" not in parameters or len(parameters) < 2:
        raise ValueError("Supply at least two grid policies and unique columns")
    if not parameters.policy.is_unique or not all(isinstance(p, str) and p.strip() for p in parameters.policy):
        raise ValueError("Expected unique, nonempty policy IDs")
    values = parameters.drop(columns="policy")
    if values.empty or _OUTPUT.intersection(values.columns):
        raise ValueError("Provide parameter columns distinct from result fields")
    if (
        not all(dtype.kind in "iuf" for dtype in values.dtypes)
        or not np.isfinite(values.to_numpy(dtype=float, na_value=np.nan)).all()
    ):
        raise ValueError("Grid parameters must be finite numbers")
    if values.duplicated().any():
        raise ValueError("Each policy needs a distinct parameter setting")
    return sorted(parameters.policy)


def fit_gaze_parameters(
    trials: pd.DataFrame,
    parameters: pd.DataFrame,
    *,
    split: str = "split",
    fit: str = "practice",
    test: str = "test",
) -> pd.DataFrame:
    """Compare session-specific and leave-one-participant-out grid fits.

    Each policy labels a fixed point in the supplied parameter grid. Fit each
    session on its own practice trials. Also fit a shared setting with every
    session of the test participant excluded. Weight trials equally within a
    participant and participants equally in the shared fit.
    """
    if not all(isinstance(s, str) and s.strip() for s in (fit, test)) or fit == test:
        raise ValueError("Expected distinct nonempty fit and test labels")
    if not trials.columns.is_unique or not {*TRIAL, "policy", split}.issubset(trials.columns):
        raise ValueError("Expected trial identifiers and an explicit split column")
    if trials[TRIAL].isin([np.inf, -np.inf]).any().any():
        raise ValueError("Expected finite trial identifiers")
    if not trials[split].isin([fit, test]).all():
        raise ValueError("Every split value must be a fit or test label")
    if trials.groupby(TRIAL, observed=True)[split].nunique().gt(1).any():
        raise ValueError("Fit and test trials must be disjoint")

    if not trials.groupby(SESSION, observed=True)[split].nunique().eq(2).all():
        raise ValueError("Each participant session must include both fit and test trials")
    if trials["participant"].nunique() < 2:
        raise ValueError("Cross-validation requires at least two participants")

    policies = _grid_policies(parameters)

    def paired(label: str) -> pd.DataFrame:
        block = trials[trials[split].eq(label)]
        if set(block.policy) != set(policies):
            raise ValueError("Grid policies must match the policies in both partitions")
        # idxmin selects the first column on a tie. Fix its order independently of input order.
        return _paired_errors(block, policies[0])[policies]

    practice = paired(fit)
    evaluation = paired(test)
    personal = practice.groupby(level=SESSION, observed=True)
    by_person = practice.groupby(level="participant", observed=True)
    shared = by_person.mean()
    rows = []
    for (participant, session), block in evaluation.groupby(level=SESSION, observed=True):
        local = personal.get_group((participant, session))
        others = shared.drop(index=participant)
        for method, errors, count in [
            ("personalized", local.mean(), len(local)),
            ("held_out", others.mean(), len(practice) - len(by_person.get_group(participant))),
        ]:
            policy = errors.idxmin()
            rows.append(
                {
                    "participant": participant,
                    "session": session,
                    "method": method,
                    "policy": policy,
                    "fit_mae_deg": errors[policy],
                    "test_mae_deg": block[policy].mean(),
                    "fit_trials": count,
                    "test_trials": len(block),
                    "test_samples": block.index.get_level_values("samples").to_numpy().sum(),
                }
            )
    return pd.DataFrame(rows).merge(parameters, on="policy", validate="many_to_one")
