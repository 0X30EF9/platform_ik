"""Offline single-start Pink differential IK on the TY2 pose requests.

Install requirements-pink.txt in the simulation environment and run
python -B -m ik.tianyi.compare_pink. Iterations are numerical steps only.
"""

import argparse
import hashlib
import json
import platform
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pink
import pinocchio as pin
import scipy
from pink.exceptions import NoSolutionFound
from pink.limits import ConfigurationLimit, VelocityLimit

from . import refine as ref
from .tianxing_ik import TianxingArmIK

# Match compare_mink's single-start budget and objective without requiring MuJoCo.
SIDES = ("left", "right")
MAX_STEPS = 32
DT = .02
STEP_LIMIT = .30
POSTURE_COST = 1e-4
LM_DAMPING = .1
DAMPING = 1e-5
BUFFER = 1e-8
PRIMAL_TOL = 1e-10


class PinkArm:
    """Reduced seven-joint model with the torso locked at zero."""

    def __init__(self, arm):
        self.arm = arm
        self.tcp = f"{arm.side}_tcp_link"
        locked = [i for i in range(1, arm.model.njoints)
                  if arm.model.names[i] not in arm.q_joint_names]
        model = pin.buildReducedModel(arm.model, locked, arm.neutral)
        if (list(model.names)[1:] != arm.q_joint_names or model.nq != 7 or model.nv != 7
                or not model.existFrame(self.tcp) or not model.existFrame("base_footprint")
                or not np.array_equal(model.lowerPositionLimit, arm.lower)
                or not np.array_equal(model.upperPositionLimit, arm.upper)):
            raise ValueError("Reduced arm disagrees with the TY2 URDF")

        # Leave space for QP roundoff. Keep the supplied seed and full model intact.
        model.lowerPositionLimit = arm.lower + BUFFER
        model.upperPositionLimit = arm.upper - BUFFER
        self.config = pink.Configuration(model, model.createData(), arm.mid)
        self.frame = pink.FrameTask(
            self.tcp, position_cost=1., orientation_cost=ref.POS_TOL / ref.ROT_TOL,
            lm_damping=LM_DAMPING,
        )
        self.posture = pink.PostureTask(cost=POSTURE_COST)
        self.limits = [
            ConfigurationLimit(model, config_limit_gain=1.),
            VelocityLimit(model, velocity_limit=np.full(model.nv, STEP_LIMIT / DT)),
        ]

    def reset(self, seed, torso, target):
        """Transport base_footprint TCP to the zero-torso model using only seed FK."""
        self.config.update(seed)
        zero = self.config.get_transform_frame_to_world(self.tcp)
        measured = self.arm.forward(seed, dict(zip(ref.TORSO, torso)))
        equivalent = zero.homogeneous @ np.linalg.inv(measured) @ target
        self.frame.set_target(pin.SE3(equivalent[:3, :3], equivalent[:3, 3]))
        self.posture.set_target(seed)

    def solve(self, seed, torso, target):
        """Return the best iterate and attempted QP count, including failed QPs."""
        self.reset(seed, torso, target)
        best, score = None, np.inf
        for steps in range(1, MAX_STEPS + 1):
            try:
                velocity = pink.solve_ik(
                    self.config, [self.frame, self.posture], DT, solver="daqp",
                    damping=DAMPING, limits=self.limits, safety_break=True,
                    primal_tol=PRIMAL_TOL,
                )
            except NoSolutionFound:
                break
            self.config.integrate_inplace(velocity, DT)
            err = self.frame.compute_error(self.config)
            value = max(np.linalg.norm(err[:3]) / ref.POS_TOL,
                        np.linalg.norm(err[3:]) / ref.ROT_TOL)
            if value < score:
                best, score = self.config.q.copy(), value
            if score <= .001 or DT * np.max(np.abs(velocity)) < 1e-10:
                break
        return best, steps


def _summary(rows):
    stats = ref._summary(rows)
    return {**stats, "failed": len(rows) - stats["accepted"],
            "qp_steps": ref._stats([r["steps"] for r in rows])}


def benchmark(rng_seed=ref.RNG_SEED):
    """Reuse refine's paired requests and independent full-chain FK scoring."""
    rng = np.random.default_rng(rng_seed)
    digest = hashlib.sha256()
    rows = []
    for side in SIDES:
        arm = TianxingArmIK(side, ref.URDF)
        solver = PinkArm(arm)
        solver.solve(arm.mid, np.zeros(4), ref._fk(arm, arm.mid + .02, np.zeros(4))[0])
        for kind, idx, seed, torso, target in ref._samples(arm, rng):
            case = f"{side}/{kind}/{idx:02}"
            digest.update(case.encode())
            for values in (seed, torso, target):
                digest.update(values.astype("<f8").tobytes())
            dp, dr = ref._error(ref._fk(arm, seed, torso)[0], target)
            small = dp <= ref.SMALL_POS and dr <= ref.SMALL_ROT
            start = time.perf_counter_ns()
            q, steps = solver.solve(seed, torso, target)
            ms = (time.perf_counter_ns() - start) / 1e6
            row = dict(case=case, kind=kind, side=side, small=small,
                       accepted=False, ms=ms, steps=steps)
            if q is not None and ref._in_limits(q, arm.lower, arm.upper):
                dp, dr = ref._error(ref._fk(arm, q, torso)[0], target)
                row.update(accepted=dp <= ref.POS_TOL and dr <= ref.ROT_TOL,
                           dp_mm=1000 * dp, dr_rad=dr, step=float(np.max(np.abs(q - seed))),
                           margin=float(np.minimum(q - arm.lower, arm.upper - q).min()))
            rows.append(row)

    files = (ref.URDF, Path(__file__), Path(ref.__file__), ref.URDF.with_name("tianxing_ik.py"))
    return {
        "robot": "Tianyi TY2",
        "scope": "Single-arm pose IK from base_footprint to TCP. No collision or dynamics.",
        "upstream": f"https://github.com/pink-kinematics/pink/blob/v{pink.__version__}/pink/solve_ik.py",
        "versions": dict(python=platform.python_version(), numpy=np.__version__,
                         scipy=scipy.__version__, pinocchio=pin.__version__,
                         pink=version("pin-pink"), qpsolvers=version("qpsolvers"), daqp=version("daqp")),
        "sha256_lf": {p.name: hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                      for p in files},
        "rng_seed": rng_seed, "requests_sha256": digest.hexdigest(),
        "inputs": "Identical refine._samples stream. Goal angles withheld.",
        "settings": {
            "model": "Seven active joints. Seed FK transports TCP targets to zero torso.",
            "backend": "daqp", "primal_tol": PRIMAL_TOL,
            "position_cost": 1., "orientation_cost": ref.POS_TOL / ref.ROT_TOL,
            "posture_cost": POSTURE_COST, "posture_target": "original seed",
            "lm_damping": LM_DAMPING, "damping": DAMPING,
            "limit_gain": 1., "numerical_inset_rad": BUFFER,
            "integration_dt_s": DT, "joint_step_cap_rad": STEP_LIMIT,
            "max_qp_steps_per_start": MAX_STEPS,
            "velocity": "Uniform numerical step cap replaces URDF velocity limits for pose iteration.",
            "stopping": "Best normalized frame error. Stop at 0.001 of tolerances or step under 1e-10 rad.",
        },
        "evaluation": {
            "verification": "Independent URDF FK with the original torso and arm limits.",
            "acceptance": {"position_m": ref.POS_TOL, "angle_rad": ref.ROT_TOL, "within_limits": True},
            "small_step": {"max_position_m": ref.SMALL_POS, "max_angle_rad": ref.SMALL_ROT},
            "jump_if_max_axis_change_above_rad": ref.SMALL_JOINT,
            "statistics": "Errors, jumps and clearance use accepted poses.",
            "timing": "Separate warmed run including frame conversion and all QPs, even failures. External scoring excluded.",
        },
        "methods": {
            "single": {
                "min_margin_rad": 0., "multistart": False,
                "all": _summary(rows),
                "by_side": {s: _summary([r for r in rows if r["side"] == s]) for s in SIDES},
                "by_group": {g: _summary([r for r in rows if r["kind"] == g]) for g in ref.CASES},
                "failures": [r["case"] for r in rows if not r["accepted"]],
                "small_jump_cases": [r["case"] for r in rows if r["accepted"] and r["small"]
                                     and r["step"] > ref.SMALL_JOINT + 1e-12],
            }
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=ref.RNG_SEED)
    parser.add_argument("--output", type=Path, default=ref.ROOT / "evidence/pink.json")
    args = parser.parse_args()
    report = benchmark(args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report["methods"]["single"]["all"], indent=2))
