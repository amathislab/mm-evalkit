"""Final fatigue of the 3CC-r stage against the time integral of the activation.

Reproduces the simulation numbers in the docstring of
:mod:`mm_evalkit.workflows.gait.fatigue`. Needs the optional extra ``fatigue``.

* Linearity. Each muscle gets a periodic excitation with a 1.1 s cycle: one or two
  Gaussian bursts with peaks from 0.1 to 0.6, a tonic level up to 0.1, and
  autocorrelated noise. The excitation passes through the muscle activation
  dynamics of the MyoFullBody model: Euler steps at the model timestep of
  :func:`mujoco.mju_muscleDynamics`, which a vectorized copy reproduces. The
  activation then drives the tracker of the stage
  (:func:`~mm_evalkit.workflows.gait.fatigue.make_tracker`) at the control step.
  The script reports, per episode length, the largest relative deviation of the
  final MF of any muscle from F times the time integral of its activation.
* Second filter. Alternating soleus bursts (0.6) and pauses of 50 ms for 3 s drive
  the stage tracker and a tracker with the time constants of the model. The
  script reports both final MF values relative to F times the activation integral.

Run from the repository root:

    python scripts/simulations/fatigue_linearity.py
"""

from __future__ import annotations

import argparse

import mujoco
import numpy as np
from musclemimic_models import get_xml_path
from myo_sim.physics.fatigue import CumulativeFatigue

from mm_evalkit.workflows.gait import fatigue
from mm_evalkit.workflows.gait.channels import muscle_names_myo

CYCLE_S = 1.1
NAMES = list(muscle_names_myo)


def model_dynamics() -> tuple[mujoco.MjModel, np.ndarray]:
    """The unmodified model and the ``(tau_act, tau_deact, smoothing)`` rows of the exported muscles."""
    model = mujoco.MjModel.from_xml_path(str(get_xml_path(fatigue.MODEL_NAME)))
    ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name) for name in NAMES]
    return model, np.asarray(model.actuator_dynprm)[ids, :3].copy()


def activation_rate(ctrl: np.ndarray, act: np.ndarray, prm: np.ndarray) -> np.ndarray:
    """:func:`mujoco.mju_muscleDynamics` of every muscle at once, for a smoothing width of 0."""
    ctrl, act = np.clip(ctrl, 0.0, 1.0), np.clip(act, 0.0, 1.0)
    scale = 0.5 + 1.5 * act
    tau = np.where(ctrl - act > 0, prm[:, 0] * scale, prm[:, 1] / scale)
    return (ctrl - act) / tau


def check_activation_rate(prm: np.ndarray, rng: np.random.Generator) -> None:
    if prm[:, 2].any():
        raise ValueError("The vectorized activation dynamics assume a smoothing width of 0.")
    ctrl, act = rng.uniform(size=(2, len(prm)))
    expected = [mujoco.mju_muscleDynamics(c, a, p) for c, a, p in zip(ctrl, act, prm, strict=True)]
    if not np.allclose(activation_rate(ctrl, act, prm), expected):
        raise AssertionError("The vectorized activation dynamics differ from mju_muscleDynamics.")


def mujoco_activation(excitation: np.ndarray, prm: np.ndarray, dt: float, timestep: float) -> np.ndarray:
    """Activation after every control step, integrated with Euler steps as MuJoCo does."""
    act = np.zeros(excitation.shape[1])
    out = np.empty_like(excitation)
    for k, ctrl in enumerate(excitation):
        for _ in range(round(dt / timestep)):
            act = act + timestep * activation_rate(ctrl, act, prm)
        out[k] = act
    return out


def excitation(rng: np.random.Generator, frames: int, dt: float) -> np.ndarray:
    """Periodic bursts, a tonic level, and AR(1) noise per muscle, clipped to [0, 1]."""
    n = len(NAMES)
    phase = (np.arange(frames)[:, None] * dt / CYCLE_S + rng.uniform()) % 1.0
    u = np.tile(rng.uniform(0.0, 0.1, n), (frames, 1))
    for burst in range(2):
        present = (burst == 0) | (rng.uniform(size=n) < 0.5)
        center, width, peak = rng.uniform(size=n), rng.uniform(0.04, 0.1, n), rng.uniform(0.1, 0.6, n)
        distance = (phase - center + 0.5) % 1.0 - 0.5
        u += present * peak * np.exp(-0.5 * (distance / width) ** 2)
    noise = np.zeros(n)
    for k in range(frames):
        noise = 0.7 * noise + 0.05 * rng.normal(size=n)
        u[k] += noise
    return np.clip(u, 0.0, 1.0)


def relative_deviation(tracker, activation: np.ndarray, dt: float) -> np.ndarray:
    """``final MF / (F * activation integral) - 1`` of every muscle with a nonzero integral."""
    final = fatigue.episode_fatigue(tracker, activation, dt)
    predicted = tracker.F * activation.sum(axis=0) * dt
    valid = predicted > 1e-9
    return final[valid] / predicted[valid] - 1.0


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description="Final 3CC-r fatigue against the activation integral.")
    parser.add_argument("--episodes", type=int, default=12, help="simulated episodes per length")
    parser.add_argument("--lengths", type=float, nargs="+", default=[1.0, 3.0, 10.0, 30.0], help="seconds")
    parser.add_argument("--dt", type=float, default=0.01, help="control step of the rollouts in seconds")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    rng = np.random.default_rng(args.seed)
    model, prm = model_dynamics()
    check_activation_rate(prm, rng)
    tracker = fatigue.make_tracker()

    results: dict = {"linearity": {}}
    print("Largest |final MF / (F * activation integral) - 1| over muscles and episodes:")
    for length in args.lengths:
        frames = round(length / args.dt)
        worst = 0.0
        for _ in range(args.episodes):
            activation = mujoco_activation(excitation(rng, frames, args.dt), prm, args.dt, model.opt.timestep)
            worst = max(worst, float(np.abs(relative_deviation(tracker, activation, args.dt)).max()))
        results["linearity"][length] = worst
        print(f"  {length:5.1f} s: {100 * worst:.2f} %")

    soleus = NAMES.index("soleus_r")
    frames, burst = round(3.0 / args.dt), round(0.05 / args.dt)
    square = 0.6 * ((np.arange(frames) // burst) % 2 == 0)
    activation = np.repeat(square[:, None], len(NAMES), axis=1)
    print("Soleus, 50 ms bursts and pauses for 3 s, final MF / (F * activation integral) - 1:")
    trackers = {"stage (pass-through)": tracker, "model time constants": CumulativeFatigue(model, muscles=NAMES)}
    for label, each in trackers.items():
        value = float(relative_deviation(each, activation, args.dt)[soleus])
        results[label] = value
        print(f"  {label}: {100 * value:+.1f} %")
    return results


if __name__ == "__main__":
    main()
