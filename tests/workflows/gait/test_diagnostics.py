"""Per-subject gait-count audit table."""

from dataclasses import replace

import matplotlib

matplotlib.use("Agg")

from mm_evalkit.workflows.gait import diagnostics

from .conftest import make_analysis, make_cohort, make_run


def test_gait_count_table_keeps_policies_that_share_a_label(tmp_path):
    """Labels are presentation text and may repeat; the policy id is the table key."""
    runs = []
    for policy_id in ("ppo-seed-0", "ppo-seed-1"):
        run = make_run("PPO")
        run.policy = replace(run.policy, id=policy_id)
        run.episode_gait_records = [
            {"subject_id": 51, "n_gaits": 2, "gait_indexes": [(0, 100), (100, 200)], "reference_length": 220}
        ]
        runs.append(run)
    analysis = make_analysis(policies=runs, cohort=make_cohort([51]), plots_dir=tmp_path)

    diagnostics.build_and_save_gait_count_table(analysis)

    table = analysis.gait_count_table
    assert list(table.columns.get_level_values("policy").unique()) == ["ppo-seed-0", "ppo-seed-1"]
    assert table[("ppo-seed-1", "total")].tolist() == [2]
