"""Offline TY2 benchmark with Mink differential IK, iterated to a TCP pose.

Install requirements-compare.txt in the simulation environment and run
python -B -m ik.tianyi.compare_mink. No physics stepping or robot interfaces.
"""

import argparse
import hashlib
import json
import platform
import time
from importlib.metadata import version
from pathlib import Path

import mink
import mujoco
import numpy as np
import pinocchio
import scipy

from . import refine as ref
from .sim import ARMS, SIDES, Simulation
from .tianxing_ik import TianxingArmIK

MAX_STEPS = 32
DT = .02
STEP_LIMIT = .30
POSTURE_COST = 1e-4
LM_DAMPING = .1
DAMPING = 1e-5
MARGIN = .05
# Leave enough space for solver roundoff without clipping returned angles.
BUFFER = 1e-8
PRIMAL_TOL = 1e-10
MODES = {
    "single": (0., False),
    "multi": (0., True),
    "single_margin": (MARGIN, False),
    "multi_margin": (MARGIN, True),
}


class MinkArm:
    """One active arm. Freeze the other seven DOFs at zero in every QP."""

    def __init__(self, arm, margin=0.):
        self.sim = Simulation()
        model = self.sim.model
        offset = 7 * SIDES.index(arm.side)
        self.active = slice(offset, offset + 7)
        self.fixed = [i for i in range(model.nv) if not offset <= i < offset + 7]
        if (ARMS[self.active] != tuple(arm.q_joint_names)
                or not np.array_equal(model.jnt_range[self.active].T, [arm.lower, arm.upper])):
            raise ValueError("Arm order or limits disagree with the TY2 URDF")
        self.config = mink.Configuration(model)
        # Equal cost for a 1 mm translation and a 5 mrad rotation.
        self.frame = mink.FrameTask(
            f"{arm.side}_tcp_link", "body", position_cost=1.,
            orientation_cost=ref.POS_TOL / ref.ROT_TOL, lm_damping=LM_DAMPING,
        )
        self.posture = mink.PostureTask(model, cost=POSTURE_COST)
        self.constraints = [mink.DofFreezingTask(model, self.fixed)]
        # The product DT * velocity is a numerical step bound. No simulated
        # control period or robot speed is inferred from these QP iterations.
        self.limits = [
            mink.ConfigurationLimit(model, gain=1., min_distance_from_limits=margin + BUFFER),
            mink.VelocityLimit(model, {j: STEP_LIMIT / DT for j in arm.q_joint_names}),
        ]

    def solve(self, seed, torso, target, restarts=()):
        """Return the best local candidate, number of QPs and starts tried."""
        q14 = np.zeros(14)
        q14[self.active] = seed
        self.sim.reset(q14, torso)
        self.frame.set_target(mink.SE3.from_matrix(target))
        self.posture.set_target(q14.copy())  # Keep the original seed through restarts.
        best, score, steps = None, np.inf, 0
        for attempt, start in enumerate((seed, *restarts), 1):
            q14[self.active] = start
            self.config.update(q14)
            for _ in range(MAX_STEPS):
                steps += 1
                try:
                    velocity = mink.solve_ik(
                        self.config, [self.frame, self.posture], DT, "daqp",
                        damping=DAMPING, limits=self.limits, constraints=self.constraints,
                        safety_break=True, primal_tol=PRIMAL_TOL,
                    )
                except mink.NoSolutionFound:
                    break
                self.config.integrate_inplace(velocity, DT)
                if np.max(np.abs(self.config.q[self.fixed])) > 1e-10:
                    raise RuntimeError("Inactive arm moved")
                err = self.frame.compute_error(self.config)
                value = max(np.linalg.norm(err[:3]) / ref.POS_TOL,
                            np.linalg.norm(err[3:]) / ref.ROT_TOL)
                if value < score:
                    best, score = self.config.q[self.active].copy(), value
                if score <= .001 or DT * np.max(np.abs(velocity)) < 1e-10:
                    break
            if score <= 1.:
                break
        return best, steps, attempt


def _summary(rows):
    return {
        **ref._summary(rows),
        "qp_steps": ref._stats([r["steps"] for r in rows]),
        "starts": ref._stats([r["starts"] for r in rows]),
        "restarted": sum(r["starts"] > 1 for r in rows),
    }


def benchmark(rng_seed=ref.RNG_SEED):
    """Use exactly the request order, seed, input digest and scoring of refine."""
    rng = np.random.default_rng(rng_seed)
    digest = hashlib.sha256()
    results = {name: [] for name in MODES}
    extra = {}
    for side in SIDES:
        arm = TianxingArmIK(side, ref.URDF)
        extra[side] = len(arm._extra_seeds)
        solvers = {m: MinkArm(arm, m) for m in (0., MARGIN)}
        for solver in solvers.values():
            solver.solve(arm.mid, np.zeros(4), ref._fk(arm, arm.mid + .02, np.zeros(4))[0])
        for n, (kind, idx, seed, torso, target) in enumerate(ref._samples(arm, rng)):
            case = f"{side}/{kind}/{idx:02}"
            digest.update(case.encode())
            for values in (seed, torso, target):
                digest.update(values.astype("<f8").tobytes())
            dp, dr = ref._error(ref._fk(arm, seed, torso)[0], target)
            small = dp <= ref.SMALL_POS and dr <= ref.SMALL_ROT
            names = list(MODES)
            k = n % len(names)
            for name in names[k:] + names[:k]:
                margin, multi = MODES[name]
                solver = solvers[margin]
                restarts = arm._extra_seeds if multi else ()
                start = time.perf_counter_ns()
                q, steps, starts = solver.solve(seed, torso, target, restarts)
                ms = (time.perf_counter_ns() - start) / 1e6
                row = dict(case=case, kind=kind, side=side, small=small,
                           accepted=False, ms=ms, steps=steps, starts=starts)
                if q is not None and ref._in_limits(q, arm.lower, arm.upper):
                    dp, dr = ref._error(ref._fk(arm, q, torso)[0], target)
                    clearance = float(np.minimum(q - arm.lower, arm.upper - q).min())
                    if clearance < margin:
                        raise RuntimeError(f"QP margin violation in {name} on {case}")
                    row.update(accepted=dp <= ref.POS_TOL and dr <= ref.ROT_TOL,
                               dp_mm=1000 * dp, dr_rad=dr, margin=clearance,
                               step=float(np.max(np.abs(q - seed))))
                results[name].append(row)
    files = [ref.URDF, Path(__file__)]
    files.extend(ref.URDF.with_name(n) for n in ("sim.py", "studio.xml", "tianxing_ik.py"))
    return {
        "robot": "Tianyi TY2",
        "scope": "Single-arm pose IK from base_footprint to TCP. Fixed torso. No collisions or dynamics.",
        "upstream": "https://github.com/kevinzakka/mink/blob/v1.1.0/examples/arm_panda.py",
        "versions": dict(python=platform.python_version(), numpy=np.__version__,
                         scipy=scipy.__version__, pinocchio=pinocchio.__version__,
                         mujoco=mujoco.__version__, mink=version("mink"),
                         qpsolvers=version("qpsolvers"), daqp=version("daqp")),
        "sha256_lf": {p.name: hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                      for p in files},
        "rng_seed": rng_seed, "development_rng_seed": 420617,
        "requests_sha256": digest.hexdigest(),
        "n_per_side_per_group": ref.N_PER_GROUP,
        "inputs": "Generated with refine._samples. Compare request digests across runs. Goal angles withheld.",
        "settings": {
            "adaptation": "TY2-specific weights, limits, stopping rules and optional restarts. No TY2 IK fallback.",
            "backend": "daqp", "primal_tol": PRIMAL_TOL,
            "position_cost": 1., "orientation_cost": ref.POS_TOL / ref.ROT_TOL,
            "posture_cost": POSTURE_COST, "posture_target": "original seed",
            "lm_damping": LM_DAMPING, "damping": DAMPING,
            "inactive_arm": "DofFreezingTask equality at zero",
            "limit_gain": 1., "numerical_inset_rad": BUFFER,
            "integration_dt_s": DT, "joint_step_cap_rad": STEP_LIMIT,
            "max_qp_steps_per_start": MAX_STEPS,
            "extra_starts_available": extra,
            "restarts": "Multi uses TY2's fixed _extra_seeds only after failure, including on small requests.",
            "stopping": "Best normalized Mink frame error per start. Stop at 0.001 of tolerances "
                        "or step under 1e-10 rad. First start within tolerance wins.",
        },
        "evaluation": {
            "verification": "Independent URDF FK. Same thresholds and aggregation as refine._summary.",
            "acceptance": {"position_m": ref.POS_TOL, "angle_rad": ref.ROT_TOL, "within_limits": True},
            "small_step": {"max_position_m": ref.SMALL_POS, "max_angle_rad": ref.SMALL_ROT},
            "jump_if_max_axis_change_above_rad": ref.SMALL_JOINT,
            "statistics": "Errors, jumps and clearance use accepted poses. Hard margin can make goals infeasible.",
            "timing": "Separate run from tianyi.json. Warmed models, rotating order. Includes reset "
                      "and all QPs, even failures. Excludes independent scoring.",
        },
        "methods": {
            name: {
                "min_margin_rad": MODES[name][0], "multistart": MODES[name][1],
                "max_qp_steps_per_target": MAX_STEPS * (1 + (max(extra.values()) if MODES[name][1] else 0)),
                "all": _summary(rows),
                "by_side": {s: _summary([r for r in rows if r["side"] == s]) for s in SIDES},
                "by_group": {g: _summary([r for r in rows if r["kind"] == g]) for g in ref.CASES},
                "failures": [r["case"] for r in rows if not r["accepted"]],
                "small_jump_cases": [r["case"] for r in rows if r["accepted"] and r["small"]
                                     and r["step"] > ref.SMALL_JOINT + 1e-12],
            } for name, rows in results.items()
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=ref.RNG_SEED)
    parser.add_argument("--output", type=Path, default=ref.ROOT / "evidence/mink.json")
    args = parser.parse_args()
    report = benchmark(args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v["all"] for k, v in report["methods"].items()}, indent=2))
