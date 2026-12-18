"""Offline 50 Hz TY2 two-arm tracking, MuJoCo measurements and optional replay."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .refine import TORSO, URDF, _original, solve, solve_pose
from .sim import DEMO, KP, KV, SIDES, Simulation
from .tianxing_ik import VERSION, TianxingArmIK

HZ = 50
DURATION = 6
BODY = np.array([0.10, 0.15, -0.18, 0.16])

# Controller settings for this synthetic plant, not hardware limits.
MAX_SPEED = 1.0  # rad/s
MAX_ACCEL = 4.0  # rad/s², finite difference of the 50 Hz command
MAX_LEAD = .02  # rad
MAX_FEEDBACK = .002  # rad
WINDOW = 6
# Fit a quadratic through current and previous IK solutions. Estimate its
# value at k and displacement since k-1, avoiding a raw noisy derivative.
_FIT = np.array([[1., 0., 0.], [0., 1., -1.]]) @ np.linalg.pinv(
    np.vander(-np.arange(WINDOW), 3, increasing=True)
)


def reference(t):
    # Synthetic joint paths are used only for generating Cartesian goals.
    phi = 2 * np.pi * t / DURATION
    reach = .5 * (1 - np.cos(phi))
    lateral = reach * np.sin(phi)
    return DEMO + np.array([
        -.38*reach, -.33*reach, .21*lateral, .25*reach, -.16*lateral, .22*reach, .22*lateral,
        -.35*reach, .29*reach, .18*lateral, .19*reach, -.23*lateral, .18*reach, .24*lateral,
    ])


def mixed(t):
    phi = 2 * np.pi * t / DURATION
    a = .5 * (1 - np.cos(phi))
    b = .5 * (1 - np.cos(2 * phi))
    c = a * np.sin(3 * phi)
    return DEMO + np.array([
        .15*b, -.15*a, -.18*c, -.18*a, -.2*b, .19*c, -.19*b,
        -.21*c, .15*b, .25*a, .24*b, .23*c, -.25*b, .30*a,
    ])


def stop_start(t):
    # Half-second initial and final holds, one second at the turnaround.
    x = np.clip((t - .5) / 2, 0., 1.) - np.clip((t - 3.5) / 2, 0., 1.)
    return DEMO + (.5 - .5 * np.cos(x * np.pi)) * np.array([
        -.45, .28, -.25, .18, -.14, .1, -.27,
        .30, .16, -.36, .28, -.25, .20, .17,
    ])


def near_stop_case():
    """Both forearm yaw joints begin 14 mrad from opposite stops."""
    start = DEMO.copy()
    limits = Simulation().model.jnt_range.copy()
    start[4], start[11] = limits[4, 0] + .014, limits[11, 1] - .014
    delta = np.array([.09, .06, -.06, .09, .009, .10, -.12,
                      .09, -.06, .06, .09, -.009, .10, .12])

    def motion(t):
        return start + (.5 - .5 * np.cos(2 * np.pi * t / 2.)) * delta

    return {
        "scope": "Three cycles starting 0.014 rad from opposite elbow yaw stops. "
                 "No simulated transfer into this initial state.",
        "initial_rad": start.tolist(),
        "before_margin": run(initial=start, trajectory=motion, compensated=False, pose_only=True),
        "refined": run(initial=start, trajectory=motion, compensated=False),
        "compensated": run(initial=start, trajectory=motion),
    }


def jitter(t):
    # Alternating small perturbation around a stationary target at 25 Hz.
    return DEMO + (-1) ** round(t * HZ) * 1e-4 * np.array([
        2, -1.5, 2, -1, 1, 2, 1.5, -2, 1.5, 2, 1, -2, -1.5, -1.5,
    ])


class PairTracker:
    """Commit a complete nominal IK pair and shaped PD input atomically.

    The nominal seed is independent of the actuator command. Only the current
    IK pair, its history and pre-step encoder positions enter the compensator.
    An optional checker reviews joint-linear segments from the measurement,
    which need not coincide with the subsequent MuJoCo dynamics.
    """

    def __init__(self, initial, limits, dt, compensated=True, *, checker=None, torso4=BODY):
        self.lo, self.hi = limits.T
        self.nominal = initial.copy()
        self.command = initial.copy()
        self.request = initial.copy()
        self.compensated = compensated
        # For steady velocity the PD position lead is Kv/Kp. A sample for
        # the end of this frame drives steps starting at -T, ..., -dt.
        self.lead_s = np.tile(np.array(KV) / KP, 2) - (1 / HZ + dt) / 2
        self.history = np.tile(initial, (WINDOW, 1))
        self.filtered = initial.copy()
        self.integral = np.zeros_like(initial)
        self.step = np.zeros_like(initial)
        self.limited = 0
        self.feedback_limited = 0
        self.lead_limited = 0
        self.holds = 0
        self.checker = checker
        self.torso4 = None if torso4 is None else np.asarray(torso4, dtype=float).copy()
        self.guard = dict(checks=0, nominal_rejections=0, command_rejections=0,
                          hold_reviews=0, reasons={})

    def _review(self, measured, target, stage):
        from .guard import review_segment

        decision = review_segment(self.checker, measured, target, self.torso4)
        self.guard["checks"] += decision.checks
        if stage == "hold":
            self.guard["hold_reviews"] += 1
            if not decision.accepted:
                raise RuntimeError(f"Cannot safely hold previous command: {decision.reason}")
        elif not decision.accepted:
            self.guard[stage + "_rejections"] += 1
            reasons = self.guard["reasons"]
            reasons[decision.reason] = reasons.get(decision.reason, 0) + 1
        return decision.accepted

    def observe_physics(self, before, after):
        """Audit the realised 2 ms simulation step, including overshoot."""
        from .guard import review_segment

        result = review_segment(self.checker, before, after, self.torso4)
        if not result.accepted:
            raise RuntimeError(f"Physics substep failed clearance review: {result.reason}")
        self.guard["physics_segments"] = self.guard.get("physics_segments", 0) + 1
        for group in ("arm_arm", "arm_torso"):
            key = "sampled_" + group + "_min_mm"
            self.guard[key] = min(self.guard.get(key, np.inf),
                                  1000 * getattr(result.sampled_minima, group).distance_m)

    def _hold(self, measured):
        if self.checker is not None:
            self._review(measured, self.command, "hold")
        else:
            # Retain the baseline fault recovery for unguarded comparisons.
            self.history[:] = self.nominal
            self.filtered = self.nominal
            self.integral.fill(0)
            self.request = self.command
        self.holds += 1
        # The held command actually moved zero this frame. A fault hold takes
        # priority over the normal acceleration limit.
        self.step.fill(0)
        return self.command

    def update(self, pair, measured):
        """Hold both previous commands on rejection. Abort on an unverified guarded hold."""
        try:
            measured = np.asarray(measured, dtype=float)
            values = np.asarray(pair, dtype=float)
        except (ValueError, TypeError, OverflowError):
            values = None
        if (values is None or values.shape != (2, 7) or not np.isfinite(values).all()
                or np.any(values.ravel() < self.lo) or np.any(values.ravel() > self.hi)
                or np.max(np.abs(values.ravel() - self.nominal)) > .15
                or measured.shape != (14,) or not np.isfinite(measured).all()):
            return self._hold(measured)
        nominal = values.ravel().copy()
        if self.checker is not None and not self._review(measured, nominal, "nominal"):
            return self._hold(measured)
        if not self.compensated:
            self.nominal = self.command = nominal
            return self.command

        # Stage the complete candidate before updating any controller history.
        history = np.empty_like(self.history)
        history[1:] = self.history[:-1]
        history[0] = nominal
        filtered, displacement = _FIT @ history
        raw_lead = self.lead_s * HZ * displacement
        lead = np.clip(raw_lead, -MAX_LEAD, MAX_LEAD)
        error = self.filtered - measured
        proposed = self.integral + .5 * error
        integral = np.clip(proposed, -MAX_FEEDBACK, MAX_FEEDBACK)
        feedback = np.clip(.5 * error + integral, -MAX_FEEDBACK, MAX_FEEDBACK)
        offset = filtered - nominal + lead + feedback
        wanted = nominal + np.clip(offset, -MAX_LEAD, MAX_LEAD)
        vmax, change = MAX_SPEED / HZ, MAX_ACCEL / HZ**2

        # Follow the requested velocity. After limiting, allow only enough
        # extra speed to brake before the residual position error changes sign.
        def brake(distance):
            # n decreasing steps v, v-a, ..., v-(n-1)a must sum to distance.
            n = np.maximum(1., np.ceil(np.sqrt(.25 + 2 * distance / change) - .5))
            return distance / n + (n - 1) * change / 2

        residual = self.request - self.command
        follow = wanted - self.request + np.sign(residual) * brake(np.abs(residual))
        step = np.clip(follow, self.step - change, self.step + change)
        speed_lo = np.maximum(-vmax, -brake(self.command - self.lo))
        speed_hi = np.minimum(vmax, brake(self.hi - self.command))
        command = np.clip(self.command + np.clip(step, speed_lo, speed_hi), self.lo, self.hi)
        if self.checker is not None and not self._review(measured, command, "command"):
            return self._hold(measured)
        self.nominal = nominal
        self.history = history
        self.filtered = filtered
        self.request = wanted
        self.feedback_limited += int(np.any(proposed != integral)
                                     or np.any(.5 * error + integral != feedback))
        self.lead_limited += int(np.any(raw_lead != lead) or np.any(np.abs(offset) > MAX_LEAD))
        limited = np.abs(command - wanted) > 1e-12
        self.limited += int(limited.any())
        self.integral = np.where(limited, 0., integral)
        self.step = command - self.command
        self.command = command
        return command


def _physics_frame(sim, command, steps, previous, goals, velocity_limits, metrics, tracker,
                   on_substep):
    """Score all 2 ms samples against the segment between adjacent TCP goals."""
    fraction = np.arange(1, steps + 1) / steps
    start = previous[:, :3, :3]
    delta = Rotation.from_matrix(start.transpose(0, 2, 1) @ goals[:, :3, :3]).as_rotvec()
    expected_rot = start @ Rotation.from_rotvec(
        (fraction[:, None, None] * delta).reshape(-1, 3)
    ).as_matrix().reshape(steps, 2, 3, 3)
    expected_pos = previous[:, :3, 3] + fraction[:, None, None] * (
        goals[:, :3, 3] - previous[:, :3, 3])
    actual = np.empty((steps, 2, 4, 4))
    for j in range(steps):
        if tracker.checker is not None:
            before = sim.data.qpos.copy()
        sim.step(command)
        if tracker.checker is not None:
            tracker.observe_physics(before, sim.data.qpos)
        if on_substep is not None:
            # Diagnostic observers get isolated snapshots, never mutable controller state.
            on_substep(sim.data.time, sim.data.qpos.copy(), sim.data.qvel.copy(),
                       sim.data.qacc.copy(), tracker.nominal.copy(), sim.data.ctrl.copy())
        actual[j] = [sim.pose(side) for side in SIDES]
        low, high = sim.model.jnt_range.T
        metrics["measured_margin"].append(min(np.min(sim.data.qpos - low), np.min(high - sim.data.qpos)))
        speed = np.abs(sim.data.qvel)
        metrics["joint_speed_rad_s"].append(np.max(speed))
        metrics["speed_fraction"].append(np.max(speed / velocity_limits))
        metrics["joint_accel_rad_s2"].append(np.max(np.abs(sim.data.qacc)))
        metrics["effort_fraction"].append(np.max(
            np.abs(sim.data.qfrc_actuator) / sim.model.jnt_actfrcrange[:, 1]))
    distance = 1000 * np.linalg.norm(expected_pos - actual[:, :, :3, 3], axis=-1)
    rotation = expected_rot.swapaxes(-1, -2) @ actual[:, :, :3, :3]
    angle = 1000 * Rotation.from_matrix(rotation.reshape(-1, 3, 3)).magnitude().reshape(steps, 2)
    for key, error in (("tracking_mm", distance), ("tracking_mrad", angle)):
        worst = np.max(error, axis=1)
        metrics[key].append(worst[-1])
        metrics["substep_" + key].extend(worst)


def _stats(values):
    return dict(mean=float(np.mean(values)), p95=float(np.percentile(values, 95)),
                max=float(np.max(values)))


def run(refined=True, on_frame=None, *, compensated=None, trajectory=reference,
        plant_kp_scale=1., initial=DEMO, pose_only=False, checker=None, active=False,
        on_substep=None, cycles=1):
    """Run 6 s cycles from rest, without resetting physics or IK between cycles.

    Active IK always uses the independent path guard. An optional diagnostic
    callback receives post-step time, q, velocity, acceleration, nominal IK
    and actuator control. All arrays supplied to that callback are copies.
    """
    if type(cycles) is not int or cycles < 1:
        raise ValueError("cycles must be a positive integer")
    if active:
        from .avoidance import ActiveTrajectory

        if not refined or pose_only:
            raise ValueError("Active tracking requires the refined paired solver")
        active_ik = ActiveTrajectory(checker=checker)
        checker = active_ik.checker
        if checker is None:
            raise ValueError("Active tracking requires a clearance checker")
        decisions = dict(adjusted_frames=0, failures=0, reasons={}, cycle_ends=[])
        nominal_steps, nominal_angles = [], []
        nominal_margin = command_margin = np.inf
    sim = Simulation()
    if plant_kp_scale != 1.:
        if not np.isfinite(plant_kp_scale) or plant_kp_scale <= 0:
            raise ValueError("Expected a finite positive stiffness multiplier")
        # Sensitivity only. Scale both Kp*u and -Kp*q. Leave -Kv*v and
        # the controller coefficients untouched. Each run owns its model.
        sim.model.actuator_gainprm[:, 0] *= plant_kp_scale
        sim.model.actuator_biasprm[:, 1] *= plant_kp_scale
    sim.reset(initial, BODY)
    nstep = int(round(1 / (sim.dt * HZ)))
    assert np.isclose(nstep * HZ * sim.dt, 1.0)
    arms = [TianxingArmIK(side, URDF) for side in SIDES]
    velocity_limits = np.concatenate([a.model.velocityLimit[a.arm_v_indices] for a in arms])
    body = dict(zip(TORSO, BODY))
    tracker = PairTracker(initial, sim.model.jnt_range, sim.dt,
                          refined if compensated is None else compensated,
                          checker=checker, torso4=BODY)
    metrics = {k: [] for k in (
        "ik_mm", "tracking_mm", "tracking_mrad", "substep_tracking_mm",
        "substep_tracking_mrad", "command_step_rad", "command_speed_rad_s",
        "command_accel_rad_s2", "joint_speed_rad_s", "joint_accel_rad_s2",
        "speed_fraction", "effort_fraction",
    )}
    metrics["measured_margin"] = []
    inverse = solve_pose if pose_only else (solve if refined else _original)
    previous_goals = np.array([sim.pose(side) for side in SIDES])
    previous, last_step = initial.copy(), np.zeros_like(initial)
    frames_per_cycle = HZ * DURATION
    for i in range(1, frames_per_cycle * cycles + 1):
        t = ((i - 1) % frames_per_cycle + 1) / HZ
        goals = np.array([a.forward(x, body) for a, x in zip(
            arms, np.split(trajectory(t), 2))])
        if active:
            # Offer only the current goal and pre-step state. A proposed
            # adjustment is counted only after both guard stages accept it.
            before, holds = tracker.nominal, tracker.holds
            try:
                result = active_ik.solve_pair(before.copy(), BODY.copy(), goals.copy(),
                                              measured=sim.data.qpos.copy())
                reason, adjusted = result.reason, result.adjusted
                if result.q is None:
                    pair = None
                elif np.shape(result.q) != (14,) or not np.isfinite(result.q).all():
                    pair, reason = None, "invalid_pair"
                else:
                    pair = np.split(result.q, 2)
            except (ValueError, TypeError, RuntimeError, ArithmeticError, np.linalg.LinAlgError):
                pair, reason, adjusted = None, "solver_error", False
            decisions["reasons"][reason] = decisions["reasons"].get(reason, 0) + 1
            decisions["failures"] += int(pair is None)
        else:
            try:
                pair = [inverse(a, seed, BODY, target) for a, seed, target in zip(
                    arms, np.split(tracker.nominal.copy(), 2), goals)]
            except (ValueError, FloatingPointError, OverflowError, np.linalg.LinAlgError):
                pair = None
        command = tracker.update(pair, sim.data.qpos)
        if active:
            decisions["adjusted_frames"] += int(adjusted and tracker.holds == holds)
            nominal_steps.append(np.max(np.abs(tracker.nominal - before)))
            nominal_margin = min(nominal_margin, np.min(tracker.nominal - tracker.lo),
                                 np.min(tracker.hi - tracker.nominal))
            command_margin = min(command_margin, np.min(command - tracker.lo),
                                 np.min(tracker.hi - command))
            nominal_angles.append(1000 * max(
                Rotation.from_matrix(goal[:3, :3].T @ arm.forward(q, body)[:3, :3]).magnitude()
                for arm, q, goal in zip(arms, np.split(tracker.nominal, 2), goals)))
        step = command - previous
        metrics["command_step_rad"].append(np.max(np.abs(step)))
        metrics["command_speed_rad_s"].append(HZ * np.max(np.abs(step)))
        metrics["command_accel_rad_s2"].append(HZ**2 * np.max(np.abs(step - last_step)))
        metrics["ik_mm"].append(1000 * max(
            np.linalg.norm(goal[:3, 3] - arm.forward(q, body)[:3, 3])
            for arm, q, goal in zip(arms, np.split(tracker.nominal, 2), goals)))
        _physics_frame(sim, command, nstep, previous_goals, goals, velocity_limits, metrics,
                       tracker, on_substep)
        previous, last_step, previous_goals = command, step, goals
        if active and i % frames_per_cycle == 0:
            decisions["cycle_ends"].append({
                "time_s": round(sim.data.time, 5),
                "nominal_delta_rad": float(np.max(np.abs(tracker.nominal - initial))),
                "measured_delta_rad": float(np.max(np.abs(sim.data.qpos - initial))),
            })
        if on_frame is not None and i % 4 == 0:
            on_frame(sim)
    if active:
        decisions.update(nominal_step_rad=_stats(nominal_steps), ik_mrad=_stats(nominal_angles),
                         max_return_axis_delta_rad=float(np.max(np.abs(tracker.nominal - initial))),
                         min_nominal_margin_rad=float(nominal_margin),
                         min_command_margin_rad=float(command_margin))
    margin = np.asarray(metrics.pop("measured_margin"))
    return {"frames": i, "pair_holds": tracker.holds, "limited_frames": tracker.limited,
            **({"guard": tracker.guard} if checker is not None else {}),
            **({"active": decisions} if active else {}),
            "min_measured_margin_rad": float(margin.min()),
            "physics_steps_below_0.05_rad": int(np.count_nonzero(margin < .05)),
            "feedback_limited_frames": tracker.feedback_limited,
            "lead_limited_frames": tracker.lead_limited,
            "simulation_s": round(sim.data.time, 5),
            "final_tracking_mm": float(metrics["tracking_mm"][-1]),
            "final_speed_rad_s": float(metrics["joint_speed_rad_s"][-1]),
            **{k: _stats(v) for k, v in metrics.items()}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("evidence/tracking.json"))
    p.add_argument("--render", type=Path, help="Optional animated WebP of simulated tracking")
    args = p.parse_args()
    frames = []
    renderer = None

    def render(sim):
        nonlocal renderer
        from PIL import Image
        if renderer is None:
            renderer = mujoco.Renderer(sim.model, height=540, width=720)
        renderer.update_scene(sim.data, camera="overview")
        frames.append(Image.fromarray(renderer.render().copy()))

    def compare(path, callback=None):
        return {"original": run(False, trajectory=path),
                "refined": run(compensated=False, trajectory=path),
                "compensated": run(on_frame=callback, trajectory=path)}

    try:
        default = compare(reference, render if args.render else None)
    finally:
        if renderer is not None:
            renderer.close()
    if frames:
        args.render.parent.mkdir(parents=True, exist_ok=True)
        frames[0].save(args.render, format="WEBP", save_all=True, append_images=frames[1:],
                       duration=80, loop=0, quality=86)
    report = {
        "scope": "TY2, base_footprint to left/right TCP. Synthetic 6 s paths, 50 Hz held "
                 "commands, 2 ms MuJoCo steps. Ideal encoders, no contact, payload or hardware.",
        "original_version": VERSION, "mujoco": mujoco.__version__,
        "torso_rad": BODY.tolist(), "initial_rad": DEMO.tolist(),
        "paths": "Top level follows the original reference. Mixed uses asymmetric harmonics. "
                 "Stop_start has 0.5 s at rest at both ends and a 1 s pause at the turn. "
                 "Jitter alternates 0.1 to 0.2 mrad joint perturbations at 25 Hz.",
        "methods": "Original IK, current refined IK alone, current refined IK plus causal "
                   "velocity feedforward and bounded PI. All use the previous nominal IK seed.",
        "measurement": "Worse arm including holds. ik_mm scores nominal IK. tracking scores "
                       "the simulated TCP at each frame end. substep_tracking scores every "
                       "physics step against linear position and shortest-arc orientation "
                       "interpolation. Command differences use 50 Hz. Joint speed, acceleration "
                       "and effort use post-step samples at 500 Hz. Fractions are max over "
                       "axes of absolute speed or effort divided by that joint's URDF limit.",
        "control": "Each supplied endpoint is held for 20 ms, with no next endpoint in the "
                   "controller. A trailing six-frame quadratic fit supplies velocity. "
                   "PI uses the previous filtered target and pre-step encoder reading. "
                   "limited_frames counts position, speed or acceleration limiting of "
                   "commands. Fault holds override the command acceleration limit.",
        "limits": dict(command_rad_s=MAX_SPEED, command_rad_s2=MAX_ACCEL,
                       lead_rad=MAX_LEAD, feedback_rad=MAX_FEEDBACK),
        **default, "mixed": compare(mixed), "stop_start": compare(stop_start),
        "jitter": compare(jitter),
        "near_stop": near_stop_case(),
        "lower_stiffness": {
            "scope": "Reference path, only plant Kp scaled by 0.85. Kv and controller unchanged.",
            "refined": run(compensated=False, plant_kp_scale=.85),
            "compensated": run(plant_kp_scale=.85),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
