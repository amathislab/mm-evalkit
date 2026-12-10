"""The simulation scripts behind documented numbers run with small settings."""

import importlib.util
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts" / "simulations"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_tost_bound_simulation_runs():
    rows = _load("tost_bound").main(["--datasets", "2", "--sizes", "20"])
    assert len(rows) == 4
    assert all(0.0 <= row[key] <= 1.0 for row in rows for key in ("sample_sd", "shipped"))


def test_the_fatigue_simulation_runs():
    pytest.importorskip("myo_sim")
    results = _load("fatigue_linearity").main(["--episodes", "1", "--lengths", "1"])
    assert results["linearity"][1.0] < 0.02
    assert results["model time constants"] > 0.2 > 0.02 > abs(results["stage (pass-through)"])
