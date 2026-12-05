import pytest

from mm_evalkit.workflows.gait.motion_identity import subject_from_trajectory, trial_from_trajectory

MOTIONS = ("GAIT120/S001/Trial01", "GAIT120/S002/Trial02", "GAIT120/S003/Trial03")


def test_a_trajectory_id_resolves_its_subject_and_trial():
    assert subject_from_trajectory(1, MOTIONS) == 2
    assert trial_from_trajectory(2, MOTIONS) == 3


@pytest.mark.parametrize("trajectory_id", [-1, 3, None])
def test_an_id_outside_the_motion_list_is_rejected(trajectory_id):
    with pytest.raises(ValueError, match="outside the supplied motion list"):
        subject_from_trajectory(trajectory_id, MOTIONS)
