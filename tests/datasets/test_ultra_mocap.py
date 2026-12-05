import pytest

from mm_evalkit.datasets.ultra_mocap import validate_emg_roots


def test_an_empty_emg_root_does_not_resolve_to_the_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    with pytest.raises(ValueError, match="given as an argument is empty"):
        validate_emg_roots([""])
