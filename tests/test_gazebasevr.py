"""Synthetic GazeBaseVR examples. The participant code is outside the released cohort."""

import numpy as np
import pandas as pd
import pytest

from mm_evalkit.datasets.gaze import GAZE, QUAT, TARGET, normalize_gaze
from mm_evalkit.datasets.gazebasevr import read_gazebasevr


@pytest.fixture
def samples():
    return pd.DataFrame(
        {
            "n": [0, 4.25, 8, 12],
            "x": [0, 0, 30, 30],
            "y": [0, 0, -45, -45],
            "lx": 1,
            "ly": 0,
            "rx": -1,
            "ry": 0,
            "xT": [0, 30, 30, 0],
            "yT": [0, -45, -45, 0],
            "zT": 2,
        }
    )


def test_cyclopean_ray_and_target_depth(tmp_path, samples):
    path = tmp_path / "S_2999_S1_5_RAN.csv"
    samples.to_csv(path, index=False)
    rows = read_gazebasevr(path)
    assert rows.trial.tolist() == [0, 1, 1, 2]
    assert rows.participant.eq("999").all()
    assert rows.session.eq("R2_S1_5_RAN").all()
    assert rows.condition.eq("RAN").all() and rows.task.eq("step").all()
    assert rows.valid.all() and rows.role.eq("test").all()
    assert set(QUAT).isdisjoint(rows)
    np.testing.assert_allclose(rows.time_s, [0, 0.00425, 0.008, 0.012])
    np.testing.assert_array_equal(rows.time_s, rows.sample_time_s)
    np.testing.assert_allclose(rows[GAZE].iloc[2], [np.sqrt(3 / 8), -np.sqrt(3 / 8), 0.5])
    np.testing.assert_allclose(rows[TARGET].iloc[2], [2, -2, np.sqrt(8 / 3)])
    np.testing.assert_allclose(rows[TARGET].iloc[0], [2, 0, 0])


def test_continuous_pursuit_and_binocular_validity(tmp_path, samples):
    path = tmp_path / "S_2999_S1_2_PUR.csv"
    samples.loc[1, "ly"] = np.nan
    samples.loc[2, "rx"] = np.nan
    samples.loc[3, "x"] = np.nan
    samples.to_csv(path, index=False)
    pursuit = read_gazebasevr(path)
    assert pursuit.task.eq("pursuit").all() and pursuit.condition.eq("PUR").all()
    assert pursuit.trial.eq(0).all()
    assert pursuit.valid.tolist() == [True, False, False, False]
    other = tmp_path / "S_2999_S1_5_RAN.csv"
    samples.to_csv(other, index=False)
    merged = normalize_gaze(pd.concat([pursuit, read_gazebasevr(other)], ignore_index=True))
    assert len(merged) == 8 and merged.session.nunique() == 2
    assert merged.valid.sum() == 2


@pytest.mark.parametrize(("field", "value"), [("n", 0), ("xT", 90), ("yT", np.nan), ("zT", -1)])
def test_rejects_invalid_clock_or_target(tmp_path, samples, field, value):
    path = tmp_path / "S_2999_S2_5_RAN.csv"
    samples.loc[1, field] = value
    samples.to_csv(path, index=False)
    with pytest.raises(ValueError, match=r"timestamps|target"):
        read_gazebasevr(path)


def test_requires_unambiguous_task_name(tmp_path):
    with pytest.raises(ValueError, match="filename"):
        read_gazebasevr(tmp_path / "S_2999_S1_2_RAN.csv")
