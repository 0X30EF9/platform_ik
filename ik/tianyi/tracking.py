"""Continuous two-arm trajectory, independent MuJoCo tracking and optional replay."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .refine import TORSO, URDF, _original, solve
from .sim import DEMO, SIDES, Simulation
from .tianxing_ik import TianxingArmIK

HZ = 50
DURATION = 6
BODY = np.array([0.10, 0.15, -0.18, 0.16])


def reference(t):
    # Synthetic joint path for generating Cartesian goals only. The vendor
    # solver receives just a target matrix and the preceding accepted seed.
    phi = 2 * np.pi * t / DURATION
    reach = .5 * (1 - np.cos(phi))
    lateral = reach * np.sin(phi)
    return DEMO + np.array([
        -.38*reach, -.33*reach, .21*lateral, .25*reach, -.16*lateral, .22*reach, .22*lateral,
        -.35*reach, .29*reach, .18*lateral, .19*reach, -.23*lateral, .18*reach, .24*lateral,
    ])


def run(refined=True, on_frame=None):
    sim = Simulation()
    sim.reset(DEMO, BODY)
    nstep = int(round(1 / (sim.dt * HZ)))
    assert np.isclose(nstep * HZ * sim.dt, 1.0)
    arms = [TianxingArmIK(side, URDF) for side in SIDES]
    body = dict(zip(TORSO, BODY))
    previous = DEMO.copy()
    metrics = {k: [] for k in ("ik_mm", "tracking_mm", "tracking_mrad", "command_step_rad")}
    holds = 0
    for i in range(1, HZ * DURATION + 1):
        goals = [a.forward(x, body) for a, x in zip(arms, np.split(reference(i / HZ), 2))]
        inverse = solve if refined else _original
        pair = [inverse(a, seed, BODY, target)
                for a, seed, target in zip(arms, np.split(previous, 2), goals)]
        # Hold both on a one-sided failure or an abrupt branch change.
        command = None if any(q is None for q in pair) else np.concatenate(pair)
        if (command is None or not np.isfinite(command).all()
                or np.max(np.abs(command - previous)) > .15):
            command = previous
            holds += 1
        metrics["command_step_rad"].append(float(np.max(np.abs(command - previous))))
        sim.step(command, steps=nstep)
        errors = []
        for arm, q, goal in zip(arms, np.split(command, 2), goals):
            pose = sim.pose(arm.side)
            fk = arm.forward(q, body)
            rotation = Rotation.from_matrix(goal[:3, :3].T @ pose[:3, :3])
            errors.append([1000 * np.linalg.norm(goal[:3, 3] - fk[:3, 3]),
                           1000 * np.linalg.norm(goal[:3, 3] - pose[:3, 3]),
                           1000 * rotation.magnitude()])
        for name, value in zip(("ik_mm", "tracking_mm", "tracking_mrad"), np.max(errors, axis=0)):
            metrics[name].append(float(value))
        previous = command
        if on_frame is not None and i % 4 == 0:
            on_frame(sim)
    return {"frames": i, "pair_holds": holds, "simulation_s": round(sim.data.time, 5),
            **{k: {"mean": float(np.mean(v)), "p95": float(np.percentile(v, 95)),
                   "max": max(v)} for k, v in metrics.items()}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("evidence/tracking.json"))
    p.add_argument("--render", type=Path, help="Optional animated WebP of simulated tracking")
    args = p.parse_args()
    frames = []
    renderer = None

    def render(sim):
        nonlocal renderer
        import mujoco
        from PIL import Image
        if renderer is None:
            renderer = mujoco.Renderer(sim.model, height=540, width=720)
        renderer.update_scene(sim.data, camera="overview")
        frames.append(Image.fromarray(renderer.render().copy()))

    original = run(False)
    try:
        refined = run(True, render if args.render else None)
    finally:
        if renderer is not None:
            renderer.close()
    if frames:
        args.render.parent.mkdir(parents=True, exist_ok=True)
        frames[0].save(args.render, format="WEBP", save_all=True, append_images=frames[1:],
                       duration=80, loop=0, quality=86)
    report = {"scope": "Synthetic trajectory, 50 Hz held command, 2 ms simulation. "
                       "Worse arm per frame including holds. No contacts, payload or hardware.",
              "torso_rad": BODY.tolist(), "original": original, "refined": refined}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
