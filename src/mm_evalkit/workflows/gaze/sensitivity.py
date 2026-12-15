"""Check local sensitivity of gaze trajectories on a common set of observed frames."""

import numpy as np
import pandas as pd

from ...datasets.gaze import TRIAL
from .fitting import _grid_policies

_ANGLES = ["predicted_yaw_deg", "predicted_pitch_deg"]


def _directions(angles):
    yaw, pitch = np.deg2rad(angles).T
    return np.column_stack([np.cos(pitch) * np.cos(yaw), np.sin(pitch), np.cos(pitch) * np.sin(yaw)])


def _displacement(center, rays):
    # Logarithmic map at the central direction, in degrees. Avoid angle wrap.
    dot = np.sum(center * rays, axis=1, keepdims=True)
    tangent = rays - dot * center
    sine = np.linalg.norm(tangent, axis=1, keepdims=True)
    if ((sine < 1e-12) & (dot < 0)).any():
        raise ValueError("Antipodal directions have no unique angular displacement")
    angle = np.degrees(np.arctan2(sine, dot))
    return tangent * np.divide(angle, sine, out=np.zeros_like(angle), where=sine > 1e-14)


def _design(parameters, reference):
    policies = _grid_policies(parameters)
    grid = parameters.set_index("policy").astype(float)
    if reference not in policies or (grid <= 0).any().any():
        raise ValueError("Include the reference and use positive parameter values")
    nominal = grid.loc[reference]
    delta = grid.drop(index=reference).div(nominal) - 1
    if not delta.ne(0).sum(axis=1).eq(1).all():
        raise ValueError("Vary exactly one parameter per policy")
    pairs = {}
    for name, col in delta.items():
        varied = col[col.ne(0)].sort_values()
        if len(varied) != 2 or not np.isclose(-varied.iloc[0], varied.iloc[1], rtol=1e-8, atol=0):
            raise ValueError(f"Supply one symmetric pair for {name}")
        pairs[name] = (*varied.index, float(varied.iloc[1]))
    return pairs


def _matched(samples, policies):
    ids = [*TRIAL, "frame"]
    keys = [*ids, "policy"]
    if not samples.columns.is_unique or not {*keys, *_ANGLES}.issubset(samples):
        raise ValueError("Expected frame identifiers and predicted gaze angles")
    data = samples.loc[samples.policy.isin(policies), keys + _ANGLES]
    if data.empty or data[keys].isna().any().any() or data[keys].eq("").any().any() or data.duplicated(keys).any():
        raise ValueError("Supply one prediction per frame and policy")
    if not all(data[col].dtype.kind in "iuf" for col in _ANGLES) or data[_ANGLES].isna().any().any():
        raise ValueError("Expected finite numeric gaze angles")
    if (data.predicted_pitch_deg.abs() > 90).any():
        raise ValueError("Pitch must be within 90 degrees of the horizontal plane")
    df = data.pivot(index=ids, columns="policy", values=_ANGLES)
    if set(data.policy) != set(policies) or not np.isfinite(df.to_numpy(dtype=float)).all():
        raise ValueError("All grid policies need identical frames and finite predictions")
    frames = df.index.to_frame(index=False)
    # Each trial receives the same weight within a participant.
    trials = frames.drop_duplicates(TRIAL).groupby("participant").size()
    counts = frames.groupby(TRIAL)["frame"].transform("size")
    weights = 1 / (len(trials) * frames.participant.map(trials) * counts)

    def rays(policy):
        return _directions(df.xs(policy, level="policy", axis=1)[_ANGLES].to_numpy(dtype=float))

    return rays, np.sqrt(weights.to_numpy())[:, None]


def gaze_sensitivity(
    samples: pd.DataFrame, parameters: pd.DataFrame, *, reference: str, rtol: float = 1e-6
) -> dict[str, pd.DataFrame]:
    """Differentiate predicted directions with respect to fractional parameter changes.

    Use a centered pair per parameter with fixed values for the others. Samples
    come from a single comparison. Extra control policies are ignored.
    The SVD diagnoses the local numerical rank for this stimulus and output.
    """
    if isinstance(rtol, bool) or not isinstance(rtol, (float, int)) or not 0 < rtol < 1:
        raise ValueError("rtol must be between zero and one")
    pairs = _design(parameters, reference)
    rays, scale = _matched(samples, parameters.policy)
    center = rays(reference)
    columns = []
    rows = []
    for name, (low, high, h) in pairs.items():
        minus = scale * _displacement(center, rays(low))
        plus = scale * _displacement(center, rays(high))
        response = (plus - minus) / 2
        derivative = response / h
        columns.append(derivative.ravel())
        magnitude = np.linalg.norm(minus) + np.linalg.norm(plus)
        rows.append(
            {
                "parameter": name,
                "fraction": h,
                "rms_deg": np.hypot(np.linalg.norm(plus), np.linalg.norm(minus)) / np.sqrt(2),
                "sensitivity_deg": np.linalg.norm(derivative),
                "asymmetry": np.linalg.norm(plus + minus) / magnitude if magnitude else np.nan,
            }
        )
    matrix = np.column_stack(columns)
    _, singular, vectors = np.linalg.svd(matrix, full_matrices=matrix.shape[0] < matrix.shape[1])
    singular = np.pad(singular, (0, len(pairs) - len(singular)))
    rank = int(np.count_nonzero(singular > rtol * singular[0]))
    condition = singular[0] / singular[-1] if rank == len(pairs) else np.inf
    modes = np.arange(1, len(pairs) + 1)
    loadings = pd.DataFrame(
        {
            "mode": np.repeat(modes, len(pairs)),
            "parameter": np.tile(list(pairs), len(modes)),
            "coefficient": vectors.ravel(),
        }
    )
    return {
        "parameters": pd.DataFrame(rows),
        "design": pd.DataFrame(
            [
                {
                    "observations": len(center),
                    "rank": rank,
                    "parameters": len(pairs),
                    "rtol": rtol,
                    "condition_number": condition,
                }
            ]
        ),
        "spectrum": pd.DataFrame({"mode": modes, "singular_value": singular}),
        "loadings": loadings,
    }
