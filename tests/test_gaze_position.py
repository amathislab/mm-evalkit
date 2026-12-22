"""Synthetic metric translation and per-episode origin removal."""

import numpy as np
import pandas as pd
import pytest

from mm_evalkit.datasets.gaze import GAZE, QUAT, TARGET, read_openxr_gaze
from mm_evalkit.workflows.gaze import Study

POS = ["head_position_x", "head_position_y", "head_position_z"]


def _rows():
    rows = pd.DataFrame(
        {
            "participant": ["a"] * 4 + ["b"] * 2,
            "session": "s",
            "trial": "0",
            "valid": [1, 0, 1, 1, 1, 1],
            "time_s": [1, 1.1, 1.6, 1.7, 1, 1.1],
        }
    )
    rows[QUAT] = [0.0, 0.0, 0.0, 1.0]
    rows[GAZE] = [1.0, 0.0, 0.0]
    rows[TARGET] = [2.0, 0.0, 0.0]
    rows[POS] = [[10.0, 20, 30], [11.0, 22, 33], [40.0, 50, 60], [41.0, 50, 60], [70.0, 80, 90], [70.0, 80, 91]]
    return rows


def test_remove_each_origin_and_keep_invalid_gaze_frames(tmp_path):
    rows = _rows()
    study = Study.prepare(rows)
    path = tmp_path / "input.npz"
    study.export(path)
    with np.load(path, allow_pickle=False) as data:
        assert data.files == ["episode", "time_s", "target_head", "head_to_world", "head_position_world", "stimulus_id"]
        np.testing.assert_array_equal(data["episode"], [0, 0, 1, 1, 2, 2])
        assert data["head_position_world"].dtype == np.dtype("<f8")
        np.testing.assert_array_equal(
            data["head_position_world"], [[0, 0, 0], [1, 2, 3], [0, 0, 0], [1, 0, 0], [0, 0, 0], [0, 0, 1]]
        )


def test_translation_is_bound_to_the_stimulus_but_world_origins_are_omitted():
    rows = _rows()
    original = Study.prepare(rows).stimulus["stimulus_id"].item()
    rows.loc[rows.participant.eq("b"), POS] += 1000
    assert Study.prepare(rows).stimulus["stimulus_id"].item() == original
    rows.loc[1, POS[0]] += 1
    assert Study.prepare(rows).stimulus["stimulus_id"].item() != original
    no_positions = Study.prepare(rows.drop(columns=POS)).stimulus
    assert "head_position_world" not in no_positions
    assert no_positions["stimulus_id"].item() != original


@pytest.mark.parametrize("drop", [POS[:1], QUAT, QUAT[:1]])
def test_reject_partial_position_or_missing_orientation(drop):
    with pytest.raises(ValueError, match=r"positions|quaternions"):
        Study.prepare(_rows().drop(columns=drop))


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_cannot_drop_a_position_on_an_invalid_gaze_frame(value):
    rows = _rows()
    rows.loc[1, POS[0]] = value
    with pytest.raises(ValueError, match="positions"):
        Study.prepare(rows)


def test_reject_position_displacement_overflow():
    rows = _rows()
    rows.loc[0, POS[0]] = -1e308
    rows.loc[1, POS[0]] = 1e308
    with pytest.raises(ValueError, match="Relative world positions"):
        Study.prepare(rows)


def test_calibration_and_excluded_episodes_cannot_supply_the_origin():
    rows = _rows()
    rows["episode"] = [0, 1, 2, 2, 2, 2]
    rows["role"] = ["calibration", "exclude", "test", "test", "test", "test"]
    rows.loc[0, "task"] = "fixation"
    rows.loc[1:, "task"] = "step"
    study = Study.prepare(rows)
    np.testing.assert_array_equal(study.stimulus["head_position_world"], [[0, 0, 0], [1, 0, 0], [0, 0, 0], [0, 0, 1]])


def test_openxr_transforms_world_position_in_the_same_basis_as_head_orientation(tmp_path):
    rows = _rows().iloc[:2].copy()
    rows[TARGET] = [0, 0, -1]
    rows[GAZE] = [0, 0, -1]
    rows["gaze_time_ns"] = [10, 100000010]
    path = tmp_path / "view.csv"
    rows.to_csv(path, index=False)
    study = Study.prepare(read_openxr_gaze(path))
    np.testing.assert_array_equal(study.stimulus["head_position_world"], [[0, 0, 0], [-3, 2, 1]])
