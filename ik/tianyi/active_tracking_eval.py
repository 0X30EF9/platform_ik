"""Paired, guarded TY2 tracking comparison. Run python -B -m ik.tianyi.active_tracking_eval."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from .collision import CollisionChecker
from .sim import ARMS, DEMO
from .tianxing_ik import VERSION
from .tracking import BODY, DURATION, HZ, mixed, reference, run, stop_start


def right_shoulder(t):
    """Only the goal generator sees these angles. The IK receives two TCP poses."""
    q = DEMO.copy()
    roll = .055 * (1 - np.cos(2 * np.pi * t / DURATION))
    q[7:] = [0., roll, 0., -1.2, 0., .2, 0.]
    return q


def _profile(samples, initial, checker):
    """Read-only, post-run diagnostics for the right-shoulder comparison."""
    times, positions, speeds, accelerations, nominal, ctrl = map(np.array, zip(*samples))
    steps = len(times) // (DURATION * HZ)
    gaps = np.array([checker.check(q, BODY).arm_torso.distance_m for q in positions])
    frame_q = np.vstack((initial, nominal[::steps]))
    frame_ctrl = np.vstack((initial, ctrl[steps - 1::steps]))
    nominal_velocity = np.diff(frame_q, axis=0) * HZ
    nominal_acceleration = np.diff(nominal_velocity, axis=0, prepend=np.zeros((1, 14))) * HZ

    def peak(data):
        sample, axis = np.unravel_index(np.abs(data).argmax(), data.shape)
        frame = sample // steps + 1
        first, last = max(0, frame - 3), min(len(frame_q), frame + 3)
        return {
            "axis": ARMS[axis], "value": float(data[sample, axis]),
            "time_s": round(float(times[sample]), 6), "frame": int(frame),
            "step_in_frame": int(sample % steps + 1),
            "first_trace_frame": int(first),
            "nominal_trace_rad": frame_q[first:last, axis].tolist(),
            "control_trace_rad": frame_ctrl[first:last, axis].tolist(),
        }

    return {
        "post_step_arm_torso_min_mm": float(1000 * gaps.min()),
        "post_steps_at_or_below_20mm": int(np.count_nonzero(gaps <= .020)),
        "max_measured_return_delta_rad": float(np.max(np.abs(positions[-1] - initial))),
        "max_nominal_return_delta_rad": float(np.max(np.abs(frame_q[-1] - initial))),
        "max_nominal_speed_rad_s": float(np.abs(nominal_velocity).max()),
        "max_nominal_accel_rad_s2": float(np.abs(nominal_acceleration).max()),
        "peak_speed_rad_s": peak(speeds),
        "peak_accel_rad_s2": peak(accelerations),
    }


def shoulder_comparison(checker):
    initial = right_shoulder(0.)
    closest = checker.check(right_shoulder(DURATION / 2), BODY).arm_torso
    result = {
        "initial_rad": initial.tolist(),
        "motion": "Left TCP stationary. Right shoulder roll in the FK generator follows "
                  "a raised cosine from 0 to 0.11 rad and back. Only the current TCP goals "
                  "are supplied. The midpoint FK generator angles are not commanded.",
        "generator_midpoint_pair": closest.geometries,
        "generator_midpoint_clearance_mm": 1000 * closest.distance_m,
        "audit": "Unguarded reference uses independent refined IK with compensation and "
                 "NO clearance gating, for comparison only. Every method gets a post-run "
                 "arm-torso check of the 3000 simulated poses. Peak values are signed at "
                 "maximum absolute magnitude. Traces show nominal IK and frame-end actuator "
                 "control for the peak axis. Frames and steps start at 1, initial pose at 0. "
                 "Nominal rates use finite differences at 50 Hz starting from rest.",
    }
    for key in ("unguarded_reference", "passive", "active"):
        samples = []
        trial = run(initial=initial, trajectory=right_shoulder,
                    checker=None if key == "unguarded_reference" else checker,
                    active=key == "active", on_substep=lambda *args: samples.append(args))
        trial["post_run"] = _profile(samples, initial, checker)
        result[key] = trial
    return result


def compare(path, checker):
    initial = path(0.)
    passive = run(initial=initial, trajectory=path, checker=checker)
    active = run(initial=initial, trajectory=path, active=True, checker=checker)
    return {
        "initial_rad": initial.tolist(),
        "unchanged_tracking_and_guard": passive == {
            k: v for k, v in active.items() if k != "active"
        },
        "passive": passive,
        "active": active,
    }


def benchmark():
    checker = CollisionChecker()
    return {
        "scope": "Synthetic TY2 base_footprint to both TCPs. Each run starts at rest, "
                 "with no transfer to the initial pose. Ideal encoders and gravity compensation. "
                 "Uncalibrated capsules, no contact dynamics, payload, or hardware validation.",
        "model": checker.version, "urdf_sha256": checker.urdf_sha256,
        "versions": {"solver": VERSION, "mujoco": mujoco.__version__, "numpy": np.__version__},
        "torso_rad": BODY.tolist(), "duration_s": DURATION, "command_hz": HZ,
        "physics_step_s": .002, "guard_clearance_mm": 20.,
        "methods": "Passive uses independent refined arm solves. Active uses paired IK and "
                   "a causal reference posture from the same goals and initial state. Both "
                   "use the same compensation and review nominal, commanded and held segments "
                   "from measured angles plus every simulated substep. Any failed hold or "
                   "unverified physical segment aborts the run.",
        "metrics": "All errors include held frames and take the worse arm. IK uses the last "
                   "accepted nominal pair. Tracking is frame-end TCP error. Substep tracking "
                   "uses linear translation and shortest-arc orientation between goals. "
                   "Guard minima are sampled capsule distances. Adjustments count only accepted "
                   "proposals. Reasons count all solver outcomes. Speed, acceleration and "
                   "effort use the maximum absolute axis value or fraction of its URDF limit.",
        "clear_paths": {path.__name__: compare(path, checker)
                        for path in (reference, mixed, stop_start)},
        "right_shoulder": shoulder_comparison(checker),
        "right_shoulder_repeat": {
            "scope": "Three 6 s cycles with no state reset or extra settling. Each cycle end "
                     "reports maximum axis displacement relative to the original initial pose.",
            "active": run(initial=right_shoulder(0.), trajectory=right_shoulder,
                          active=True, checker=checker, cycles=3),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("evidence/active_tracking.json"))
    args = parser.parse_args()
    report = benchmark()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
    for method in ("passive", "active"):
        result = report["right_shoulder"][method]
        print(method, "holds", result["pair_holds"], "substep P95 mm",
              result["substep_tracking_mm"]["p95"], "arm-torso sampled minimum mm",
              result["guard"]["sampled_arm_torso_min_mm"])


if __name__ == "__main__":
    main()
