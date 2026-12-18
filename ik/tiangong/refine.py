"""Offline Tiangong 2 Pro pose IK. Run with python -B -m ik.tiangong.refine.

Input vectors are [body yaw, left 7, right 7] in radians. Each target is a
pair of base-to-TCP transforms in metres. No ROS, transport, mesh or .so.
"""

import argparse
import importlib.util
import json
import time
from collections import Counter
from hashlib import sha256
from pathlib import Path

import casadi
import numpy as np
import pinocchio as pin

ROOT = Path.cwd()
PACKAGE = Path(__file__).resolve().parent
SOURCE = PACKAGE / "tiangong_ik.py"
URDF = PACKAGE / "tienkung2_pro/urdf/tiangong2.0_pro.urdf"
SOURCE_HASH = "bc459ca00166e5be219206a553c16f639bd03cb49494fb14bf8ae81f3b398433"
AXES = (
    "shoulder_pitch",
    "shoulder_roll",
    "shoulder_yaw",
    "elbow_pitch",
    "elbow_yaw",
    "wrist_pitch",
    "wrist_roll",
)
JOINTS = ("body_yaw_joint",) + tuple(
    f"{axis}_{side}_joint" for side in ("l", "r") for axis in AXES
)
TCP = ("left_tcp_link", "right_tcp_link")
# run_ik_config.json teleop step budget, applied to all 15 axes here.
MAX_STEP = 0.06
# Public TCP tolerances in OfficialTiangong2ProIK._solve_pose.
POS_TOL = 0.001
ROT_TOL = 0.01


def _vendor_solver():
    # Only the inspected numerical source is loaded. Do not mutate pinocchio
    # globally or import any package initializers from the teleoperation tree.
    if sha256(SOURCE.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != SOURCE_HASH:
        raise ValueError("Unexpected Tiangong solver source revision")
    spec = importlib.util.spec_from_file_location("tiangong_ik_offline", SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    class Meshless:
        @staticmethod
        def BuildFromURDF(path, mesh_path):
            return pin.RobotWrapper(
                model=pin.buildModelFromUrdf(path),
                visual_model=pin.GeometryModel(),
                collision_model=pin.GeometryModel(),
            )

    class Kinematics:
        RobotWrapper = Meshless

        def __getattr__(self, name):
            return getattr(pin, name)

    module.pin = Kinematics()
    return module.TiangongArmIK(
        urdf_path=str(URDF), mesh_path=str(URDF.parent), jit=False, so_path=None
    )


class FullFK:
    """Independent full URDF FK for scoring and final acceptance."""

    def __init__(self):
        m = self.model = pin.buildModelFromUrdf(str(URDF))
        self.data = m.createData()
        self.indices = [m.joints[m.getJointId(name)].idx_q for name in JOINTS]
        self.frames = [m.getFrameId(name) for name in TCP]
        self.low = m.lowerPositionLimit[self.indices]
        self.high = m.upperPositionLimit[self.indices]

    def within_limits(self, q):
        return (
            q.shape == (len(JOINTS),)
            and np.isfinite(q).all()
            and (self.low <= q).all()
            and (q <= self.high).all()
        )

    def poses(self, q):
        full = np.zeros(self.model.nq)
        full[self.indices] = q
        pin.framesForwardKinematics(self.model, self.data, full)
        return np.stack([self.data.oMf[i].homogeneous for i in self.frames])

    def errors(self, q, target):
        actual = self.poses(q)
        pos = np.linalg.norm(actual[:, :3, 3] - target[:, :3, 3], axis=1)
        rot = [
            np.linalg.norm(pin.log3(a[:3, :3].T @ t[:3, :3]))
            for a, t in zip(actual, target)
        ]
        return float(np.max(pos)), float(np.max(rot))


def _rigid_pair(t):
    if t.shape != (2, 4, 4) or not np.isfinite(t).all():
        return False
    r = t[:, :3, :3]
    return (
        np.allclose(t[:, 3], [0, 0, 0, 1], atol=1e-8, rtol=0)
        and np.allclose(r.transpose(0, 2, 1) @ r, np.eye(3), atol=1e-6, rtol=0)
        and (np.linalg.det(r) > 0).all()
    )


class TiangongIK:
    def __init__(self):
        self.vendor = _vendor_solver()
        self.ipopt = self.vendor.ik_solver_func.find_function("solver")
        self.ipopt_status = "not_run"
        self.ipopt_success = False
        self.fk = FullFK()
        m = self.model = self.vendor.reduced_robot.model
        if m.nq != m.nv or tuple(m.names)[1:] != JOINTS or m.nq != len(JOINTS):
            raise ValueError("Unexpected Tiangong reduced joint order")
        self.data = m.createData()
        self.frames = [m.getFrameId(name) for name in TCP]
        offsets = []
        for wrist, tcp in zip(
            (self.vendor.L_hand_id, self.vendor.R_hand_id), self.frames
        ):
            a, b = m.frames[wrist], m.frames[tcp]
            if a.parentJoint != b.parentJoint:
                raise ValueError("TCP and solver frame must share a wrist joint")
            offsets.append((a.placement.inverse() * b.placement).homogeneous.copy())
        self.wrist_to_tcp = np.stack(offsets)
        self.tcp_to_wrist = np.linalg.inv(self.wrist_to_tcp)

    def _ipopt_status(self):
        # The vendor embeds IPOPT inside an SX Function. In CasADi 3.7.2 the
        # nested call uses slot 1, not slot 0. Read only the final outer
        # iteration and fail closed if this layout changes.
        try:
            stats = self.ipopt.stats(1)
        except RuntimeError:
            return "unavailable", False
        return stats.get("return_status", "unavailable"), bool(
            stats.get("success", False)
        )

    def _refine(self, q, seed, target):
        # Project every trial into the intersection of the URDF and per-frame
        # bounds. LOCAL_WORLD_ALIGNED gives TCP velocity in base coordinates.
        low = np.maximum(self.fk.low, seed - MAX_STEP)
        high = np.minimum(self.fk.high, seed + MAX_STEP)
        q = np.clip(q, low, high)
        m, data = self.model, self.data
        weight = np.tile([1.0, 1.0, 1.0, 0.22, 0.22, 0.22], 2)

        def residual(x):
            pin.framesForwardKinematics(m, data, x)
            rows = []
            for i, t in zip(self.frames, target):
                pose = data.oMf[i]
                rows.extend(
                    (t[:3, 3] - pose.translation, pin.log3(t[:3, :3] @ pose.rotation.T))
                )
            return np.concatenate(rows) * weight

        e = residual(q)
        for _ in range(4):
            if e @ e < 1e-14:
                break
            pin.computeJointJacobians(m, data, q)
            jac = (
                np.vstack(
                    [
                        pin.getFrameJacobian(m, data, i, pin.LOCAL_WORLD_ALIGNED)
                        for i in self.frames
                    ]
                )
                * weight[:, None]
            )
            dq = jac.T @ np.linalg.solve(jac @ jac.T + 0.003**2 * np.eye(12), e)
            for scale in (1.0, 0.5, 0.25):
                trial = np.clip(q + scale * dq, low, high)
                err = residual(trial)
                if err @ err < e @ e:
                    q, e = trial, err
                    break
            else:
                break
        return q

    def solve(self, seed, target, *, refine=True):
        """Return (q, reason), or (None, reason) to hold the previous state.

        refine=False exposes the finite, URDF-clipped numerical baseline for
        evaluation, including unconverged candidates and large steps.
        """
        self.ipopt_status = "not_run"
        self.ipopt_success = False
        try:
            seed, target = (
                np.asarray(seed, dtype=float),
                np.asarray(target, dtype=float),
            )
        except (TypeError, ValueError, OverflowError):
            return None, "invalid_input"
        if not self.fk.within_limits(seed) or not _rigid_pair(target):
            return None, "invalid_input"
        left, right = target @ self.tcp_to_wrist
        try:
            # Mirror teleop_ik_ubtech_casadi.py::_solve_pose. Each call
            # explicitly seeds the numerical solver from the last output.
            q = self.vendor.solve_ik(
                left_wrist=left,
                right_wrist=right,
                q_init=seed.copy(),
                max_iters=2,
                pos_threshold=5e-4,
                ori_threshold=2e-3,
            )
            if self.vendor.last_return_status == "exception":
                return None, "solver_exception"
            self.ipopt_status, self.ipopt_success = self._ipopt_status()
            if refine and not self.ipopt_success:
                return None, "ipopt_failure"
            q = np.asarray(q, dtype=float)
            if q.shape != seed.shape or not np.isfinite(q).all():
                return None, "invalid_solution"
            if not refine:
                return np.clip(q, self.fk.low, self.fk.high), "candidate"
            if (q < self.fk.low - 1e-6).any() or (q > self.fk.high + 1e-6).any():
                return None, "joint_limit"
            q = self._refine(q, seed, target)
            if not self.fk.within_limits(q):
                return None, "invalid_solution"
            if np.max(np.abs(q - seed)) > MAX_STEP + 1e-12:
                return None, "jump"
            pos, rot = self.fk.errors(q, target)
            if not (pos < POS_TOL and rot < ROT_TOL):
                return None, "tcp_residual"
            return q, "ok"
        except (
            RuntimeError,
            ArithmeticError,
            ValueError,
            TypeError,
            np.linalg.LinAlgError,
        ):
            return None, "solver_exception"
        finally:
            # Never leave a failed iterate as the implicit vendor warm start.
            self.vendor.init_data = seed.copy()


# The initial state represents feedback. Ground-truth joint trajectories
# generate TCP targets offline and are never supplied as seeds to the IK.
HOME = np.array(
    [
        0.07,
        -0.35,
        0.43,
        0.19,
        -1.1,
        0.23,
        0.15,
        -0.14,
        -0.41,
        -0.36,
        -0.22,
        -0.97,
        -0.11,
        0.20,
        0.18,
    ]
)


def scenarios(fk):
    rng = np.random.default_rng(7231)
    near = HOME.copy()
    near[7], near[14] = fk.high[7] - 0.015, fk.low[14] + 0.015
    for name, seed in (
        ("tracking", HOME),
        ("straight_start", np.zeros(15)),
        ("wrist_limits", near),
    ):
        amp = rng.uniform(0.12, 0.38, 15) * rng.choice([-1, 1], 15)
        phase = rng.uniform(0.0, 2 * np.pi, 15)
        targets = []
        for t in np.arange(1, 161) * (2 * np.pi / 160):
            delta = amp * (np.sin(phase + t) - np.sin(phase)) + 0.08 * np.sin(2 * t)
            goal = np.clip(seed + delta, fk.low, fk.high)
            targets.append(fk.poses(goal))
        yield name, seed, targets

    jumps, unreachable = [], []
    for i in range(12):
        goal = HOME.copy()
        goal[1], goal[8] = (-1.4, -0.95) if i % 2 else (0.47, 0.38)
        goal[0] += rng.uniform(-0.4, 0.4)
        jumps.append(fk.poses(goal))
        far = fk.poses(HOME)
        far[i % 2, i % 3, 3] += 3.0
        unreachable.append(far)
    yield "reachable_jumps", HOME, jumps
    yield "unreachable", HOME, unreachable


def _summary(values):
    return dict(
        zip(("median", "p95", "max"), np.percentile(values, (50, 95, 100)).tolist())
    )


def evaluate(ik, fk, start, targets, refine):
    q = start.copy()
    reasons = Counter()
    statuses = Counter()
    failed_ipopt = []
    samples = []
    holds = violations = jumps = matches = compliant = verified = 0
    for index, target in enumerate(targets, 1):
        tic = time.perf_counter_ns()
        candidate, reason = ik.solve(q, target, refine=refine)
        ms = (time.perf_counter_ns() - tic) / 1e6
        reasons[reason] += 1
        statuses[ik.ipopt_status] += 1
        if not ik.ipopt_success:
            failed_ipopt.append(index)
        if candidate is None:
            holds += 1
            candidate = q
        step = float(np.max(np.abs(candidate - q)))
        q = candidate
        pos, rot = fk.errors(q, target)
        in_range = fk.within_limits(q)
        small = step <= MAX_STEP + 1e-12
        accurate = pos < POS_TOL and rot < ROT_TOL
        matches += int(accurate)
        passed = accurate and small and in_range and reason in ("ok", "candidate")
        compliant += int(passed)
        verified += int(passed and ik.ipopt_success)
        violations += int(not in_range)
        jumps += int(not small)
        samples.append((pos * 1000, rot, step, ms))
    pos, rot, step, ms = np.asarray(samples).T
    return {
        "frames": len(samples),
        "holds": holds,
        "reasons": dict(reasons),
        "final_ipopt_status": dict(statuses),
        "failed_ipopt_steps_one_based": failed_ipopt,
        "tcp_pass": matches,
        "tcp_and_bounds_pass": compliant,
        "tcp_bounds_and_ipopt_pass": verified,
        "joint_limit_violations": violations,
        "step_violations": jumps,
        "position_mm": _summary(pos),
        "orientation_rad": _summary(rot),
        "max_joint_step_rad": _summary(step),
        "solve_ms": _summary(ms),
        "solve_hz": float(1000 / ms.mean()),
    }


def benchmark():
    ik, fk = TiangongIK(), FullFK()
    result = {
        "robot": "Tiangong 2 Pro",
        "scenario": "synthetic full URDF FK, both TCPs",
        "numerical_solver": "TiangongArmIK, jit=False, so_path=None",
        "source_sha256_lf": SOURCE_HASH,
        "urdf_sha256": sha256(URDF.read_bytes()).hexdigest(),
        "pinocchio": pin.__version__,
        "casadi": casadi.__version__,
        "numpy": np.__version__,
        "joint_order": JOINTS,
        "wrist_to_tcp": ik.wrist_to_tcp.tolist(),
        "max_step_rad": MAX_STEP,
        "position_tol_m": POS_TOL,
        "orientation_tol_rad": ROT_TOL,
        "scoring": "Worse arm each frame, including holds. Each method reuses its last output.",
        "timing": "Warm solver only including validation, excludes external scoring and setup.",
        "cases": {},
    }
    for name, start, targets in scenarios(fk):
        methods = {}
        for label, refine in (("original", False), ("refined", True)):
            ik.solve(start, targets[0], refine=refine)
            methods[label] = evaluate(ik, fk, start, targets, refine)
        result["cases"][name] = methods
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "evidence/tiangong.json")
    args = parser.parse_args()
    report = benchmark()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(args.output)
