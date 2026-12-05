"""Write each rollout policy's final per-actuator action std to a CSV.

For every policy in a comparison YAML, the rollout archive names the checkpoint
it was exported from (``checkpoint_path``, relative to the repository root) and
its actuator order (``actuator_names``). The checkpoint's learned ``log_std``
is read and written as ``std = exp(log_std)``, one row per policy and actuator;
``plot_gait120_comparison.py --action_std_csv`` draws it beside the muscle panels.

Reading Orbax checkpoints needs ``orbax-checkpoint`` (and JAX), which this
package does not depend on, so uv adds them for this one command:

    uv run --no-project --python 3.11 --with orbax-checkpoint --with jax --with pyyaml \
        python figures/extract_action_std.py \
        --policy_config_file figures/policies.gait120_ppo_init_std.yaml \
        --output results/gait120-comparison/action_std.csv
"""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

import numpy as np
import yaml

os.environ.setdefault("JAX_PLATFORMS", "cpu")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy_config_file", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--repo_root", type=Path, default=Path.cwd(), help="Base of relative checkpoint paths.")
    args = parser.parse_args()

    import orbax.checkpoint as ocp

    checkpointer = ocp.PyTreeCheckpointer()
    policies = yaml.safe_load(args.policy_config_file.read_text())["policies"]
    cache: dict[Path, np.ndarray] = {}
    rows = []
    for policy in policies:
        with np.load(args.repo_root / policy["trajectory_data_path"], allow_pickle=True) as archive:
            checkpoint = Path(str(archive["checkpoint_path"]))
            actuators = [str(name) for name in archive["actuator_names"]]
        source = checkpoint if checkpoint.is_absolute() else args.repo_root / checkpoint
        if source not in cache:
            tree = checkpointer.restore((source / "train_state").resolve())
            cache[source] = np.exp(np.asarray(tree["params"]["log_std"], dtype=float))
        std = cache[source]
        if std.shape != (len(actuators),):
            raise SystemExit(f"{source}: log_std has shape {std.shape}, rollout has {len(actuators)} actuators")
        rows += [
            (policy["id"], str(checkpoint), name, f"{value:.6g}") for name, value in zip(actuators, std, strict=True)
        ]
        print(f"{policy['id']:24s} median std {np.median(std):.3f}  ({checkpoint})")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["policy_id", "checkpoint", "actuator", "std"])
        writer.writerows(rows)
    print(f"wrote {args.output} ({len(cache)} checkpoints)")


if __name__ == "__main__":
    main()
