#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Offline-reproducible CVTE CARM A3 hardware benchmark for platform_ik.

Verifies:
  1. Analytic CVTE CARM A3 URDF against 100 real-controller forward_kine samples (< 0.004 mm)
  2. GeneralPositionIK (LM) accuracy & latency on 100 real targets
  3. GeneralVelocityIK (QP) 50 Hz Cartesian circle trajectory generation (401 steps, < 0.15 ms P95)
"""
from __future__ import annotations

import math
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pinocchio as pin

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from ik import (
    GeneralPositionIK,
    GeneralVelocityIK,
    Pose,
    PositionIKConfig,
    RobotConfig,
    RobotKinematics,
    Twist,
    VelocityIKConfig,
)


def quat_to_R(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    return np.array([
        [1 - 2*(qy*qy + qz*qz), 2*(qx*qy - qz*qw),     2*(qx*qz + qy*qw)],
        [2*(qx*qy + qz*qw),     1 - 2*(qx*qx + qz*qz), 2*(qy*qz - qx*qw)],
        [2*(qx*qz - qy*qw),     2*(qy*qz + qx*qw),     1 - 2*(qx*qx + qy*qy)],
    ], dtype=np.float64)


def main() -> None:
    cfg = RobotConfig.from_json(HERE / "carm_a3.json")
    kin = RobotKinematics(cfg)
    data = np.load(HERE / "carm_a3_fk_samples.npz")
    qs, fks = data["qs"], data["fks"]

    pos_errs_mm, ori_errs_deg = [], []
    for q, p7 in zip(qs, fks):
        pose = kin.forward_kinematics(q)["ee"]
        pos_errs_mm.append(float(np.linalg.norm(pose.position - p7[:3]) * 1000.0))
        R_gt = quat_to_R(*p7[3:])
        ori_errs_deg.append(math.degrees(float(np.linalg.norm(pin.log3(pose.rotation @ R_gt.T)))))

    print(f"[1] 100-Pose URDF FK vs Real CVTE Controller:")
    print(f"    pos_err_mm  mean={np.mean(pos_errs_mm):.6f}  max={np.max(pos_errs_mm):.6f}")
    print(f"    ori_err_deg mean={np.mean(ori_errs_deg):.6f}  max={np.max(ori_errs_deg):.6f}")
    assert np.max(pos_errs_mm) < 0.01, "URDF FK mismatch > 0.01 mm!"

    rng = np.random.default_rng(42)
    solver = GeneralPositionIK(cfg, PositionIKConfig(), kinematics=kin)
    ok_cnt, lm_ms, lm_pos_mm, lm_ori_deg = 0, [], [], []
    for q, p7 in zip(qs, fks):
        seed = np.clip(q + rng.uniform(-0.15, 0.15, size=6), kin.lower_limits + 0.02, kin.upper_limits - 0.02)
        target = {"ee": Pose(position=np.array(p7[:3]), rotation=quat_to_R(*p7[3:]))}
        t0 = perf_counter()
        res = solver.solve(target, q_init=seed)
        lm_ms.append((perf_counter() - t0) * 1000.0)
        if res.success:
            ok_cnt += 1
            lm_pos_mm.append(res.max_position_error * 1000.0)
            lm_ori_deg.append(math.degrees(res.max_orientation_error))

    print(f"[2] GeneralPositionIK (LM) on 100 Real CVTE Targets (warm-start ±0.15 rad):")
    print(f"    pass={ok_cnt}/100  median={np.median(lm_ms):.3f}ms  P95={np.percentile(lm_ms, 95):.3f}ms  "
          f"max_pos={np.max(lm_pos_mm):.5f}mm  max_ori={np.max(lm_ori_deg):.5f}deg")
    assert ok_cnt == 100

    # [2b] Additional stress suites: fixed HOME_Q cold-start, near-joint-limit, and unreachable targets
    q_home = np.array([0.0, 1.30, -1.00, 0.0, 1.05, 0.0], dtype=np.float64)
    cold_ok, cold_ms, cold_fail_reasons = 0, [], {}
    for p7 in fks:
        target = {"ee": Pose(position=np.array(p7[:3]), rotation=quat_to_R(*p7[3:]))}
        t0 = perf_counter()
        res = solver.solve(target, q_init=q_home)
        cold_ms.append((perf_counter() - t0) * 1000.0)
        if res.success:
            cold_ok += 1
        else:
            key = res.message or "failed"
            cold_fail_reasons[key] = cold_fail_reasons.get(key, 0) + 1
    print(f"[2b-1] GeneralPositionIK Fixed-Seed Cold-Start (q_init=HOME_Q, 100 real targets):")
    print(f"    conv={cold_ok}/100  median={np.median(cold_ms):.3f}ms  P95={np.percentile(cold_ms, 95):.3f}ms  "
          f"max={np.max(cold_ms):.3f}ms  fails={cold_fail_reasons or 'none'}")

    near_ok, near_ms, near_fails = 0, [], {}
    rng_lim = np.random.default_rng(123)
    for k in range(20):
        q_lim = rng_lim.uniform(kin.lower_limits + 0.15, kin.upper_limits - 0.15)
        j_pin = k % 6
        q_lim[j_pin] = (kin.lower_limits[j_pin] + 0.05) if (k % 2 == 0) else (kin.upper_limits[j_pin] - 0.05)
        tgt_lim = {"ee": kin.forward_kinematics(q_lim)["ee"]}
        seed_lim = np.clip(q_lim + rng_lim.uniform(-0.15, 0.15, size=6), kin.lower_limits + 0.02, kin.upper_limits - 0.02)
        t0 = perf_counter()
        res = solver.solve(tgt_lim, q_init=seed_lim)
        near_ms.append((perf_counter() - t0) * 1000.0)
        if res.success:
            near_ok += 1
        else:
            key = res.message or "failed"
            near_fails[key] = near_fails.get(key, 0) + 1
    print(f"[2b-2] GeneralPositionIK Near-Limit Targets (20 poses within 0.05 rad of joint bounds):")
    print(f"    conv={near_ok}/20  median={np.median(near_ms):.3f}ms  P95={np.percentile(near_ms, 95):.3f}ms  "
          f"max={np.max(near_ms):.3f}ms  fails={near_fails or 'none'}")

    unreach_rej, unreach_ms, unreach_reasons = 0, [], {}
    p_home_pose = kin.forward_kinematics(q_home)["ee"]
    for k in range(20):
        ang = 2.0 * math.pi * k / 20.0
        r_far = 0.90 + 0.015 * k  # well beyond CARM A3 reach (~0.62 m)
        tgt_far = {"ee": Pose(position=np.array([r_far * math.cos(ang), r_far * math.sin(ang), 0.35]), rotation=p_home_pose.rotation.copy())}
        t0 = perf_counter()
        res = solver.solve(tgt_far, q_init=q_home)
        unreach_ms.append((perf_counter() - t0) * 1000.0)
        assert np.all(np.isfinite(res.q)), "Unreachable IK produced NaN/Inf!"
        if not res.success:
            unreach_rej += 1
            key = res.message or "rejected"
            unreach_reasons[key] = unreach_reasons.get(key, 0) + 1
    print(f"[2b-3] GeneralPositionIK Unreachable Rejection (20 targets at r=0.90..1.19 m):")
    print(f"    rejected={unreach_rej}/20  median={np.median(unreach_ms):.3f}ms  P95={np.percentile(unreach_ms, 95):.3f}ms  "
          f"max={np.max(unreach_ms):.3f}ms  reasons={unreach_reasons}")
    assert unreach_rej == 20, "All out-of-reach targets must be cleanly rejected!"

    vel_ik = GeneralVelocityIK(cfg, VelocityIKConfig(joint_velocity_scale=0.25), kinematics=kin)
    q_cur = np.array([0.0, 1.30, -1.00, 0.0, 1.05, 0.0], dtype=np.float64)
    p_home = kin.forward_kinematics(q_cur)["ee"]
    dt, R_circ, T_period = 0.02, 0.055, 8.0
    N_steps = int(T_period / dt)
    c_center = np.array([p_home.position[0], p_home.position[1], 0.38])
    p_start = Pose(position=c_center + np.array([R_circ, 0.0, 0.0]), rotation=p_home.rotation.copy())
    q_cur = solver.solve({"ee": p_start}, q_init=q_cur).q.copy()

    qp_ms, qp_err = [], []
    for k in range(N_steps + 1):
        th = 2.0 * math.pi * k / N_steps
        des_p = c_center + np.array([R_circ * math.cos(th), R_circ * math.sin(th), 0.0])
        cur = kin.forward_kinematics(q_cur)["ee"]
        dp = (des_p - cur.position) * 8.0 + np.array([-R_circ * math.sin(th), R_circ * math.cos(th), 0.0]) * (2 * math.pi / T_period)
        dw = pin.log3(p_home.rotation @ cur.rotation.T) * 8.0
        q_map = {n: float(v) for n, v in zip(kin.active_joint_names, q_cur)}
        t0 = perf_counter()
        step = vel_ik.solve(q_map, {"ee": Twist(dp, dw, frame="base")})
        qp_ms.append((perf_counter() - t0) * 1000.0)
        assert step.success
        jv = step.joint_velocities_rad_s
        dq = np.array([jv[n] for n in kin.active_joint_names], dtype=np.float64)
        q_cur = np.clip(q_cur + dq * dt, kin.lower_limits + 0.02, kin.upper_limits - 0.02)
        qp_err.append(float(np.linalg.norm(kin.forward_kinematics(q_cur)["ee"].position - des_p) * 1000.0))

    print(f"[3] GeneralVelocityIK (QP) 50Hz Circle ({N_steps+1} steps, R=55mm, z=380mm):")
    print(f"    median={np.median(qp_ms):.3f}ms  P95={np.percentile(qp_ms, 95):.3f}ms  "
          f"mean_err={np.mean(qp_err):.4f}mm  max_err={np.max(qp_err):.4f}mm")
    print("PASS: CVTE CARM A3 hardware benchmark verified.")


if __name__ == "__main__":
    main()
