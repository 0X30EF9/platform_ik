"""Regression tests covering P0/P1 correctness fixes and P2 solver optimizations."""

from __future__ import annotations

import http.client
import json
import math
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

import numpy as np
import pinocchio as pin
from scipy.optimize import lsq_linear

from benchmarks.multi_robot_bench import build_robot_config, get_archetype_specs, write_archetype_urdf
from ik import (
    ArmCalibration,
    Box,
    CalibrationProfile,
    CameraModel,
    CollisionBody,
    CollisionModel,
    GeneralPositionIK,
    GeneralVelocityIK,
    KinematicCalibrator,
    MarkerObservation,
    NaturalMotionPlanner,
    Pose,
    PositionIKConfig,
    RobotControlSpec,
    RobotKinematics,
    Twist,
    UniversalIKController,
    VelocityIKConfig,
    infer_profile_from_urdf,
)
from ik.collision import _box_box_signed_distance
from ik.kinematics import base_yaw_residual_and_jac
from ik.webui.server import create_server


class ReviewRegressionTests(unittest.TestCase):
    """End-to-end regression suite for mathematical, safety, WebUI, and perf fixes."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory(prefix="platform_ik_review_reg_")
        cls.tmp_dir = Path(cls._tmp.name)
        cls.specs = get_archetype_specs()
        cls.urdf6 = write_archetype_urdf("cobot_6dof", cls.tmp_dir)
        cls.urdf7 = write_archetype_urdf("redundant_7dof", cls.tmp_dir)
        cls.urdf8 = write_archetype_urdf("mobile_prismatic_8dof", cls.tmp_dir)
        cls.urdf15 = write_archetype_urdf("humanoid_waist_15dof", cls.tmp_dir)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def test_p0_1_solve_calibrated_respects_command_joint_limits(self) -> None:
        cfg = build_robot_config(self.specs["redundant_7dof"], self.urdf7, task_mode="pose")
        kin = RobotKinematics(cfg)
        pik = GeneralPositionIK(cfg, PositionIKConfig(), kinematics=kin)
        b_off = np.array([0.0, 0.0, 0.0, -0.048, 0.0, 0.0, 0.0])
        cal = CalibrationProfile(
            robot_name="redundant_7dof",
            config_fingerprint=kin.config_fingerprint(),
            arms={
                "ee": ArmCalibration(
                    "ee",
                    tuple(kin.active_joint_names),
                    tuple(b_off),
                    (0.0, 0.0, 0.0),
                    (0.0, 0.0, 0.0),
                )
            },
        )
        # Target that would require q_cmd[3] > upper_limit if bounds were not shifted.
        q_act_oob = kin.nominal_q.copy()
        q_act_oob[3] = kin.upper_limits[3] - 0.005
        tgt_oob = {"ee": kin.forward_kinematics(q_act_oob)["ee"]}
        res_oob = pik.solve_calibrated(tgt_oob, cal, q_init=kin.nominal_q)
        self.assertTrue(np.all(res_oob.q >= kin.lower_limits - 1e-9))
        self.assertTrue(np.all(res_oob.q <= kin.upper_limits + 1e-9))
        self.assertGreaterEqual(res_oob.min_limit_margin, -1e-9)

        # Target strictly feasible in shifted command space must succeed and match physical FK.
        q_cmd_ok = kin.nominal_q.copy()
        q_cmd_ok[3] = kin.upper_limits[3] - 0.15
        tgt_ok = cal.forward_physical_kinematics(q_cmd_ok, kin)
        res_ok = pik.solve_calibrated(tgt_ok, cal, q_init=kin.nominal_q)
        self.assertTrue(res_ok.success, res_ok.message)
        self.assertTrue(np.all(res_ok.q >= kin.lower_limits - 1e-9))
        self.assertTrue(np.all(res_ok.q <= kin.upper_limits + 1e-9))
        phys_pose = cal.forward_physical_kinematics(res_ok.q, kin)["ee"]
        self.assertLess(float(np.linalg.norm(phys_pose.position - tgt_ok["ee"].position)), 1e-4)

    def test_p0_2_position_yaw_downward_tool_jacobian_and_tool_frame_velocity(self) -> None:
        # Downward tool (Rx(pi)) vs upright target must yield exact signed yaw error.
        r_down = Pose.from_rpy(math.pi, 0.0, 0.4, degrees=False).rotation
        r_up = Pose.from_rpy(0.0, 0.0, 1.2, degrees=False).rotation
        yaw_err, _ = base_yaw_residual_and_jac(r_down, r_up)
        self.assertAlmostEqual(yaw_err, 0.8, places=12)

        # Analytical Jacobian under non-zero roll/pitch tilt matches central finite differences.
        r_c = Pose.from_rpy(0.45, -0.35, 0.2, degrees=False).rotation
        r_t = Pose.from_rpy(-0.2, 0.3, 0.9, degrees=False).rotation
        _, j_an = base_yaw_residual_and_jac(r_c, r_t, np.eye(3))
        assert j_an is not None
        eps = 1e-7
        j_fd = np.zeros(3)
        for k in range(3):
            w = np.zeros(3)
            w[k] = eps
            ep = base_yaw_residual_and_jac(pin.exp3(w) @ r_c, r_t)[0]
            em = base_yaw_residual_and_jac(pin.exp3(-w) @ r_c, r_t)[0]
            j_fd[k] = -(ep - em) / (2.0 * eps)
        np.testing.assert_allclose(j_an.ravel(), j_fd, atol=1e-8)

        # VelocityIK position_yaw with frame="tool" must constrain base-Z yaw, not tool-Z spin.
        cfg = build_robot_config(self.specs["cobot_6dof"], self.urdf6, task_mode="position_yaw")
        kin = RobotKinematics(cfg)
        vik = GeneralVelocityIK(cfg, VelocityIKConfig(), kinematics=kin)
        r_nom = kin.forward_kinematics(kin.nominal_q)["ee"].rotation
        w_tool = r_nom.T @ np.array([0.0, 0.0, 1.0])
        res = vik.solve(kin.q_to_dict(kin.nominal_q), {"ee": Twist((0.0, 0.0, 0.0), tuple(w_tool), frame="tool")})
        self.assertTrue(res.success, res.message)
        dq = np.array([res.joint_velocities_rad_s[n] for n in kin.active_joint_names])
        _, jac_b = kin.pose_and_jacobian_in_base(kin.nominal_q, "ee")
        tw_b = jac_b @ dq
        self.assertAlmostEqual(float(tw_b[5]), res.scale * 1.0, places=5)

    def test_p0_3_waist_coupled_dual_arm_joint_calibration(self) -> None:
        cfg = build_robot_config(self.specs["humanoid_waist_15dof"], self.urdf15, task_mode="pose")
        kin = RobotKinematics(cfg)
        k_mat = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]])
        t_cam_base = np.eye(4)
        t_cam_base[:3, 3] = np.array([0.0, 0.0, 1.4])
        t_cam_base[:3, :3] = Pose.from_rpy(math.pi, 0.0, 0.0).rotation
        cam = CameraModel(k_mat, t_cam_base, (640, 480))
        rng = np.random.default_rng(11)
        pts_local = np.array(
            [[-0.03, 0.03, 0.0], [0.03, 0.03, 0.0], [0.03, -0.03, 0.0], [-0.03, -0.03, 0.0]],
            dtype=float,
        )
        obs: list[MarkerObservation] = []
        for _ in range(18):
            q_m = kin.nominal_q + rng.uniform(-0.25, 0.25, size=kin.nq)
            q_true = q_m.copy()
            q_true[kin.joint_q_indices["waist_yaw"]] += 0.015
            q_true[kin.joint_q_indices["left_j1"]] += 0.010
            q_true[kin.joint_q_indices["right_j1"]] -= 0.012
            poses = kin.forward_kinematics(q_true)
            for ee_name in ("left", "right"):
                t_b_e = np.eye(4)
                t_b_e[:3, :3] = poses[ee_name].rotation
                t_b_e[:3, 3] = poses[ee_name].position
                t_c_m = t_cam_base @ t_b_e
                p_cam = (t_c_m[:3, :3] @ pts_local.T).T + t_c_m[:3, 3]
                uv = (k_mat[:2, :2] @ (p_cam[:, :2] / p_cam[:, 2:3]).T).T + k_mat[:2, 2]
                obs.append(
                    MarkerObservation(
                        ee_name=ee_name,
                        q_measured=q_m,
                        local_points=pts_local,
                        observed_pixels=uv,
                    )
                )
        res = KinematicCalibrator(kin, cam).fit(obs, robot_name="humanoid15")
        self.assertTrue(res.accepted, res.rejection_reasons)
        offsets = res.profile.joint_offset_vector(kin)
        self.assertAlmostEqual(float(offsets[kin.joint_q_indices["waist_yaw"]]), 0.015, delta=2e-3)
        self.assertAlmostEqual(
            float(res.profile.arms["left"].joint_offsets[0]),
            float(res.profile.arms["right"].joint_offsets[0]),
            places=12,
        )

    def test_p0_4_and_p0_5_calibrated_velocity_lever_arm_and_task_nullspace_repulsion(self) -> None:
        cfg = build_robot_config(self.specs["cobot_6dof"], self.urdf6, task_mode="pose")
        kin = RobotKinematics(cfg)
        cal = CalibrationProfile(
            robot_name="cobot_6dof",
            config_fingerprint=kin.config_fingerprint(),
            arms={
                "ee": ArmCalibration(
                    "ee",
                    tuple(kin.active_joint_names),
                    (0.0,) * 6,
                    (0.0, 0.0, 0.15),
                    (0.0, 0.0, 0.5),
                )
            },
        )
        ctrl = UniversalIKController(
            cfg,
            calibration=cal,
            kinematics=kin,
            control_spec=RobotControlSpec(default_max_acceleration_rad_s2=1000.0),
        )
        ctrl.reset(kin.nominal_q)
        cmd_rot = ctrl.step_velocity(
            twists={"ee": Twist((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), frame="base")},
            dt=0.001,
            check_collision=False,
        )
        self.assertTrue(cmd_rot.success)
        p0 = cal.forward_physical_kinematics(kin.nominal_q, kin)["ee"].position
        p1 = cal.forward_physical_kinematics(cmd_rot.q, kin)["ee"].position
        self.assertLess(float(np.linalg.norm((p1 - p0) / 0.001)), 5e-4)

        ctrl.reset(kin.nominal_q)
        cmd_lin = ctrl.step_velocity(
            twists={"ee": Twist((0.10, 0.0, 0.0), (0.0, 0.0, 0.0), frame="tool")},
            dt=0.001,
            check_collision=False,
        )
        self.assertTrue(cmd_lin.success)
        r_phys0 = cal.forward_physical_kinematics(kin.nominal_q, kin)["ee"].rotation
        v_tool = r_phys0.T @ ((cal.forward_physical_kinematics(cmd_lin.q, kin)["ee"].position - p0) / 0.001)
        self.assertAlmostEqual(float(v_tool[1]), 0.0, delta=5e-4)
        self.assertAlmostEqual(float(v_tool[2]), 0.0, delta=5e-4)
        self.assertGreater(float(v_tool[0]), 0.01)

        # P0-5: 6-DOF position_only has 3 redundant DOFs and must yield non-zero nullspace repulsion.
        cfg_pos = build_robot_config(self.specs["cobot_6dof"], self.urdf6, task_mode="position_only")
        ctrl_pos = UniversalIKController(cfg_pos)
        dq_null = ctrl_pos._project_repulsion_nullspace(kin.nominal_q, ("ee",), np.ones(6))
        self.assertGreater(float(np.linalg.norm(dq_null)), 0.5)
        _, jac = ctrl_pos.kinematics.pose_and_jacobian_in_base(kin.nominal_q, "ee")
        self.assertLess(float(np.linalg.norm(jac[:3] @ dq_null)), 1e-10)

    def test_p1_1_and_p1_3_continuous_multi_leg_and_full_turn_wrap(self) -> None:
        cfg = build_robot_config(self.specs["cobot_6dof"], self.urdf6, task_mode="pose")
        kin = RobotKinematics(cfg)
        pik = GeneralPositionIK(cfg, PositionIKConfig(wrap_full_turn_joints=True), kinematics=kin)
        cm = CollisionModel.from_kinematics(kin, urdf_path=self.urdf6)
        planner = NaturalMotionPlanner(pik, collision_model=cm)

        # P1-3: Full-turn joint unwrapping chooses nearest equivalent branch inside [-2pi, 2pi].
        q_ref = kin.nominal_q.copy()
        q_shifted = q_ref.copy()
        q_shifted[0] += math.tau
        unwrapped = planner._unwrap_toward(q_shifted, q_ref)
        self.assertAlmostEqual(float(unwrapped[0]), float(q_ref[0]), places=9)
        self.assertLess(float(np.linalg.norm(planner._joint_delta(q_shifted, q_ref))), 1e-9)

        # P1-1: Continuous blending across intermediate waypoints vs explicit stop_at_waypoints.
        q_a = kin.nominal_q.copy()
        q_b = q_a + np.array([0.2, 0.0, 0.0, 0.0, 0.0, 0.0])
        q_c = q_a + np.array([0.4, 0.0, 0.0, 0.0, 0.0, 0.0])
        wps = [kin.forward_kinematics(q_b), kin.forward_kinematics(q_c)]
        plan_blend = planner.plan_motion(q_a, wps, dt=0.02)
        self.assertTrue(plan_blend.success)
        interior_speeds = [float(np.linalg.norm(p.qd)) for p in plan_blend.points[5:-5]]
        self.assertGreater(min(interior_speeds), 0.1)

        plan_stop = planner.plan_motion(q_a, wps, dt=0.02, stop_at_waypoints=True)
        self.assertTrue(plan_stop.success)
        interior_stop = [float(np.linalg.norm(p.qd)) for p in plan_stop.points[5:-5]]
        self.assertLess(min(interior_stop), 1e-6)

    def test_p1_2_box_box_penetrating_edge_edge_witness_continuity(self) -> None:
        # Crossed OBBs penetrating on an edge-edge SAT axis (box B tilted 45 deg in XY and XZ).
        c_a = np.array([0.0, 0.0, 0.0])
        he_a = np.array([0.2, 0.05, 0.05])
        r_a = np.eye(3)
        c_b = np.array([0.0, 0.0, 0.09])
        he_b = np.array([0.05, 0.2, 0.05])
        r_b1 = Pose.from_rpy(0.25, 0.25, 0.0).rotation
        r_b2 = Pose.from_rpy(0.25 + 1e-10, 0.25 - 1e-10, 0.0).rotation
        d1, pa1, pb1, n1 = _box_box_signed_distance(c_a, he_a, r_a, c_b, he_b, r_b1)
        d2, pa2, pb2, n2 = _box_box_signed_distance(c_a, he_a, r_a, c_b, he_b, r_b2)
        self.assertLess(d1, 0.0)
        self.assertLess(float(np.linalg.norm(pa1 - pa2)), 1e-5)
        self.assertLess(float(np.linalg.norm(pb1 - pb2)), 1e-5)
        self.assertLess(float(np.linalg.norm(n1 - n2)), 1e-5)

    def test_p1_4_and_p1_5_webui_json_inference_and_csrf_guards(self) -> None:
        server = create_server(host="127.0.0.1", port=0, robot="cobot_6dof", quiet=True)
        port = int(server.server_address[1])
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            # P1-5: Cross-origin POST rejected with 403.
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request(
                "POST",
                "/api/fk",
                body=b"{}",
                headers={"Content-Type": "application/json", "Origin": "https://evil.example"},
            )
            resp = conn.getresponse()
            resp.read()
            self.assertEqual(resp.status, 403)
            conn.close()

            # P1-5: text/plain simple CORS POST rejected with 415.
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request(
                "POST",
                "/api/fk",
                body=b"{}",
                headers={"Content-Type": "text/plain"},
            )
            resp = conn.getresponse()
            resp.read()
            self.assertEqual(resp.status, 415)
            conn.close()

            # P1-4: Loading RobotConfig JSON infers cobot_6dof morphology instead of generic custom.
            carm_json = Path(__file__).resolve().parents[1] / "examples" / "carm_a3" / "carm_a3.json"
            if carm_json.is_file():
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
                payload = json.dumps({"path": str(carm_json)}).encode("utf-8")
                conn.request(
                    "POST",
                    "/api/load",
                    body=payload,
                    headers={"Content-Type": "application/json"},
                )
                resp = conn.getresponse()
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(resp.status, 200)
                self.assertNotEqual(data["robot"]["morphology"], "custom")
                conn.close()
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_p2_analytic_manipulability_active_set_qp_and_warm_start_fast_path(self) -> None:
        # 1. Analytical manipulability gradient vs central FD on 7-DOF and 8-DOF mixed chain.
        for name, urdf in (("redundant_7dof", self.urdf7), ("mobile_prismatic_8dof", self.urdf8)):
            cfg = build_robot_config(self.specs[name], urdf, task_mode="pose")
            kin = RobotKinematics(cfg)
            vik = GeneralVelocityIK(cfg, VelocityIKConfig(manipulability_gain=0.05), kinematics=kin)
            q = kin.nominal_q.copy()
            data = kin.get_data()
            pin.computeJointJacobians(kin.model, data, q)
            pin.updateFramePlacements(kin.model, data)
            g_j = list(kin.active_joint_names)
            q_i = np.arange(kin.nq, dtype=int)
            specs = vik._resolve_task_specs(("ee",), None, None)
            tw = {"ee": Twist((0.05, 0.0, 0.0), (0.0, 0.0, 0.0))}
            j_base, _ = vik._build_ee_task_rows(
                kin.model, data, kin.base_frame_id, kin.ee_frame_ids["ee"], q_i,
                base_is_moving=False, base_is_identity_rot=kin._base_is_identity_rot,
                twist=tw["ee"], lin=np.array([0.05, 0.0, 0.0]), ang=np.zeros(3), spec=specs["ee"],
            )
            js = np.where(kin.prismatic_mask, 0.25, 1.0) if kin.is_mixed_chain else None
            g_an = vik._manipulability_gradient(
                kin.model, data, q, g_j, q_i, q_i, kin.base_frame_id, False,
                kin._base_is_identity_rot, kin.ee_frame_ids, ("ee",), tw,
                {"ee": np.array([0.05, 0.0, 0.0])}, {"ee": np.zeros(3)}, specs, j_base, js,
            )
            g_fd = np.zeros(kin.nq)
            h = 1e-6
            eye6 = 1e-12 * np.eye(6)
            for k in range(kin.nq):
                qp = q.copy()
                qm = q.copy()
                qp[k] += h
                qm[k] -= h
                _, jp = kin.pose_and_jacobian_in_base(qp, "ee")
                _, jm = kin.pose_and_jacobian_in_base(qm, "ee")
                jp[3:] *= vik.velocity_config.angular_weight_m
                jm[3:] *= vik.velocity_config.angular_weight_m
                if js is not None:
                    jp = jp * js[None, :]
                    jm = jm * js[None, :]
                g_fd[k] = 0.5 * (
                    np.linalg.slogdet(jp @ jp.T + eye6)[1] - np.linalg.slogdet(jm @ jm.T + eye6)[1]
                ) / (2.0 * h)
            if js is not None:
                g_fd *= js * js
            np.testing.assert_allclose(g_an, g_fd, atol=1e-6)

        # 2. Active-set box-QP matches scipy lsq_linear to high precision when hitting limits.
        cfg7 = build_robot_config(self.specs["redundant_7dof"], self.urdf7, task_mode="pose")
        kin7 = RobotKinematics(cfg7)
        vik7 = GeneralVelocityIK(cfg7, VelocityIKConfig(limit_mode="qp", manipulability_gain=0.05), kinematics=kin7)
        q_near = kin7.nominal_q.copy()
        q_near[3] = kin7.upper_limits[3] - 0.002
        tw_hit = {"ee": Twist((0.05, 0.02, -0.01), (0.0, 0.0, 0.0))}
        res_fast = vik7.solve(kin7.q_to_dict(q_near), tw_hit)
        with patch("ik.velocity_ik.lsq_linear", side_effect=lsq_linear):
            res_ref = vik7.solve(kin7.q_to_dict(q_near), tw_hit)
        self.assertTrue(res_fast.success and res_ref.success)
        self.assertAlmostEqual(res_fast.scale, res_ref.scale, places=6)
        v_fast = np.array([res_fast.joint_velocities_rad_s[n] for n in kin7.active_joint_names])
        v_ref = np.array([res_ref.joint_velocities_rad_s[n] for n in kin7.active_joint_names])
        np.testing.assert_allclose(v_fast, v_ref, atol=1e-6)

        # 3. NaturalMotionPlanner warm-start fast path evaluates 1 candidate on small safe steps.
        pik7 = GeneralPositionIK(cfg7, PositionIKConfig(), kinematics=kin7)
        cm7 = CollisionModel.from_kinematics(kin7, urdf_path=self.urdf7)
        nmp7 = NaturalMotionPlanner(pik7, collision_model=cm7)
        q_step = kin7.nominal_q + np.array([0.04, 0.02, -0.02, 0.02, 0.01, -0.01, 0.01])
        res_nat = nmp7.solve_natural_ik(kin7.forward_kinematics(q_step), q_init=kin7.nominal_q)
        self.assertTrue(res_nat.success)
        self.assertEqual(res_nat.candidates_evaluated, 1)


if __name__ == "__main__":
    unittest.main()
