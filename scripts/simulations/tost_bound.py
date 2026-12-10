"""False equivalence and power of the TOST bound of the gait motor-control tests.

Reproduces the simulation numbers in the docstring of
:mod:`mm_evalkit.workflows.gait.motor_control`. Each dataset has ``n`` reference
values with population SD 1, drawn from a normal or an exponential distribution.
The policy value of a unit is its reference value plus a shift plus normal noise.

* False equivalence: the shift is the margin of interest, 0.5 population SD, and
  the noise SD is 0.1. Every equivalence claim is false.
* Power: the shift is 0 and the noise SD is 0.5.

The script compares two bounds for one test per policy (``m = 1``, the least
conservative level). The first is half the sample SD with TOST at alpha 0.05. The
second is :func:`~mm_evalkit.workflows.gait.motor_control.equivalence_bound` with
TOST at ``TOST_ALPHA``. Each value is the share of datasets declared equivalent.

Run from the repository root (about 10 minutes with the defaults):

    python scripts/simulations/tost_bound.py
"""

from __future__ import annotations

import argparse
import warnings

import numpy as np

from mm_evalkit.stats.wilcoxon import paired_equivalence
from mm_evalkit.workflows.gait.motor_control import EQUIVALENCE_SD_FRACTION, TOST_ALPHA, equivalence_bound

SCENARIOS = {"false equivalence": (EQUIVALENCE_SD_FRACTION, 0.1), "power": (0.0, 0.5)}
DISTRIBUTIONS = {
    "normal": lambda rng, n: rng.normal(size=n),
    "exponential": lambda rng, n: rng.exponential(size=n),
}


def simulate(n: int, distribution: str, shift: float, noise: float, datasets: int, seed: int) -> tuple[float, float]:
    """Share of datasets declared equivalent with half the sample SD and with ``equivalence_bound``."""
    rng = np.random.default_rng(seed)
    sample_sd = shipped = 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # SciPy warns about ties and the normal approximation
        for _ in range(datasets):
            reference = DISTRIBUTIONS[distribution](rng, n)
            policy = reference + shift + noise * rng.normal(size=n)
            bound = EQUIVALENCE_SD_FRACTION * np.std(reference, ddof=1)
            sample_sd += paired_equivalence(policy, reference, bound)["equivalent"]
            bound = equivalence_bound(reference)
            shipped += paired_equivalence(policy, reference, bound, alpha=TOST_ALPHA)["equivalent"]
    return sample_sd / datasets, shipped / datasets


def main(argv: list[str] | None = None) -> list[dict]:
    parser = argparse.ArgumentParser(description="False equivalence and power of the TOST bound.")
    parser.add_argument("--datasets", type=int, default=1000, help="simulated datasets per cell")
    parser.add_argument("--sizes", type=int, nargs="+", default=[20, 120], help="units per dataset")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    rows = []
    print(f"{'scenario':18s} {'distribution':12s} {'n':>4s} {'half sample SD':>15s} {'equivalence_bound':>18s}")
    for scenario, (shift, noise) in SCENARIOS.items():
        for distribution in DISTRIBUTIONS:
            for n in args.sizes:
                sample_sd, shipped = simulate(n, distribution, shift, noise, args.datasets, args.seed)
                rows.append(
                    {
                        "scenario": scenario,
                        "distribution": distribution,
                        "n": n,
                        "sample_sd": sample_sd,
                        "shipped": shipped,
                    }
                )
                print(f"{scenario:18s} {distribution:12s} {n:4d} {sample_sd:15.3f} {shipped:18.3f}")
    return rows


if __name__ == "__main__":
    main()
