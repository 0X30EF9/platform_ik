import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pinocchio as pin
from scipy.optimize import lsq_linear

from ik import (
    EndEffectorConfig,
    GeneralPositionIK,
    GeneralVelocityIK,
    LineTrackingConfig,
    Pose,
    RobotConfig,
    Twist,
    VelocityIKConfig,
)

if __package__:
    from .test_generic_position import _dual_slide_config
else:
    from test_generic_position import _dual_slide_config


def _redundant_arm():
    return RobotConfig.from_json(Path(__file__).parent / "fixtures" / "redundant_arm.json")


def _write_synthetic_6dof_arm_urdf(path: Path) -> None:
    """Create a generic 6-DOF industrial arm URDF with arbitrary joint/link names."""
    urdf = """<?xml version="1.0"?>
<robot name="generic_6dof">
  <link name="base_link"/>
  <link name="l1"/><link name="l2"/><link name="l3"/>
  <link name="l4"/><link name="l5"/><link name="l6"/>
  <link name="tool0"/>
  <link name="unused_sensor_link"/>
  <joint name="j1" type="revolute">
    <parent link="base_link"/><child link="l1"/>
    <origin xyz="0 0 0.15" rpy="0 0 0"/><axis xyz="0 0 1"/>
    <limit lower="-3.14" upper="3.14" effort="50" velocity="3.0"/>
  </joint>
  <joint name="j2" type="revolute">
    <parent link="l1"/><child link="l2"/>
    <origin xyz="0 0 0.10" rpy="0 0 0"/><axis xyz="0 1 0"/>
    <limit lower="-2.5" upper="2.5" effort="50" velocity="3.0"/>
  </joint>
  <joint name="j3" type="revolute">
    <parent link="l2"/><child link="l3"/>
    <origin xyz="0 0 0.35" rpy="0 0 0"/><axis xyz="0 1 0"/>
    <limit lower="-2.5" upper="2.5" effort="50" velocity="3.0"/>
  </joint>
  <joint name="j4" type="revolute">
    <parent link="l3"/><child link="l4"/>
    <origin xyz="0.30 0 0" rpy="0 0 0"/><axis xyz="1 0 0"/>
    <limit lower="-3.14" upper="3.14" effort="20" velocity="4.0"/>
  </joint>
  <joint name="j5" type="revolute">
    <parent link="l4"/><child link="l5"/>
    <origin xyz="0.08 0 0" rpy="0 0 0"/><axis xyz="0 1 0"/>
    <limit lower="-2.2" upper="2.2" effort="20" velocity="4.0"/>
  </joint>
  <joint name="j6" type="revolute">
    <parent link="l5"/><child link="l6"/>
    <origin xyz="0.06 0 0" rpy="0 0 0"/><axis xyz="1 0 0"/>
    <limit lower="-3.14" upper="3.14" effort="20" velocity="5.0"/>
  </joint>
  <joint name="flange_to_tool0" type="fixed">
    <parent link="l6"/><child link="tool0"/>
    <origin xyz="0.05 0 0" rpy="0 0 0"/>
  </joint>
  <joint name="unused_pan_joint" type="revolute">
    <parent link="base_link"/><child link="unused_sensor_link"/>
    <origin xyz="0 0.2 0.2" rpy="0 0 0"/><axis xyz="0 0 1"/>
    <limit lower="-1.0" upper="1.0" effort="5" velocity="1.0"/>
  </joint>
</robot>
"""
    path.write_text(urdf, encoding="utf-8")


def _write_waist_coupled_dual_arm_urdf(path: Path) -> None:
    """Create a humanoid torso with a shared waist joint driving two 6-DOF arms."""
    parts = [
        '<?xml version="1.0"?><robot name="waist_dual_arm">',
        '<link name="base_link"/><link name="torso_link"/>',
        '<joint name="waist_yaw" type="revolute">'
        '<parent link="base_link"/><child link="torso_link"/>'
        '<origin xyz="0 0 0.2" rpy="0 0 0"/><axis xyz="0 0 1"/>'
        '<limit lower="-1.2" upper="1.2" effort="80" velocity="2.0"/></joint>',
    ]
    for side, y_sign in (("left", 1.0), ("right", -1.0)):
        parent = "torso_link"
        specs = [
            (f"{side}_j1", (0.0, y_sign * 0.2, 0.25), "0 1 0"),
            (f"{side}_j2", (0.0, y_sign * 0.05, 0.0), "1 0 0"),
            (f"{side}_j3", (0.0, 0.0, -0.25), "0 0 1"),
            (f"{side}_j4", (0.0, 0.0, -0.05), "0 1 0"),
            (f"{side}_j5", (0.25, 0.0, 0.0), "1 0 0"),
            (f"{side}_j6", (0.08, 0.0, 0.0), "0 1 0"),
        ]
        for jname, xyz, axis in specs:
            child = f"{jname}_link"
            parts.append(
                f'<link name="{child}"/><joint name="{jname}" type="revolute">'
                f'<parent link="{parent}"/><child link="{child}"/>'
                f'<origin xyz="{xyz[0]} {xyz[1]} {xyz[2]}" rpy="0 0 0"/><axis xyz="{axis}"/>'
                '<limit lower="-2.6" upper="2.6" effort="30" velocity="3.0"/></joint>'
            )
            parent = child
        parts.append(
            f'<link name="{side}_tcp"/><joint name="{side}_tcp_fixed" type="fixed">'
            f'<parent link="{parent}"/><child link="{side}_tcp"/>'
            '<origin xyz="0.06 0 0" rpy="0 0 0"/></joint>'
        )
    parts.append("</robot>")
    path.write_text("".join(parts), encoding="utf-8")


class GeneralIKTests(unittest.TestCase):
    def test_arbitrary_6dof_arm_auto_discovery_json_config_and_tool_offset(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            urdf_path = tmp_dir / "arm6.urdf"
            _write_synthetic_6dof_arm_urdf(urdf_path)

            cfg_json = tmp_dir / "robot.json"
            cfg_json.write_text(
                json.dumps(
                    {
                        "urdf_path": "arm6.urdf",
                        "base_frame": "base_link",
                        "end_effectors": [
                            {
                                "name": "ee",
                                "frame_name": "tool0",
                                "tool_offset": {
                                    "pos": [0.04, 0.0, -0.02],
                                    "quat": [0.0, 0.0, 0.0, 1.0],
                                },
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            cfg = RobotConfig.from_json(cfg_json)
            pos_ik = GeneralPositionIK(cfg)
            vel_ik = GeneralVelocityIK(cfg, kinematics=pos_ik.kinematics)

            # Auto-discovery locks unused_pan_joint and keeps exactly j1..j6.
            self.assertEqual(pos_ik.active_joint_names, ("j1", "j2", "j3", "j4", "j5", "j6"))

            q_true = np.array([0.4, -0.5, 0.9, 0.3, -0.4, 0.6])
            target = pos_ik.forward_kinematics(q_true)["ee"]
            res = pos_ik.solve({"ee": target}, q_init=np.zeros(6))
            self.assertTrue(res.success, res.message)
            self.assertLess(res.max_position_error, 1e-4)
            self.assertLess(res.max_orientation_error, 1e-4)

            # Velocity IK on the exact same arbitrary 6-DOF robot
            positions = pos_ik.kinematics.q_to_dict(q_true)
            twist = Twist((0.02, -0.01, 0.015), (0.0, 0.05, -0.03), frame="base")
            vres = vel_ik.solve(positions, {"ee": twist})
            self.assertTrue(vres.success, vres.message)
            self.assertAlmostEqual(vres.scale, 1.0)
            self.assertEqual(set(vres.joint_velocities_rad_s), set(pos_ik.active_joint_names))

    def test_waist_coupled_dual_arm_detected_and_solved_jointly(self):
        with tempfile.TemporaryDirectory() as tmp:
            urdf_path = Path(tmp) / "waist_dual.urdf"
            _write_waist_coupled_dual_arm_urdf(urdf_path)

            cfg = RobotConfig(
                urdf_path=urdf_path,
                base_frame="base_link",
                end_effectors=(
                    EndEffectorConfig(name="left", frame_name="left_tcp"),
                    EndEffectorConfig(name="right", frame_name="right_tcp"),
                ),
            )
            pos_ik = GeneralPositionIK(cfg)
            # Because both arms share waist_yaw, RobotKinematics must couple them in one group.
            self.assertEqual(pos_ik.kinematics.ee_groups, (("left", "right"),))
            self.assertEqual(pos_ik.nq, 13)

            q_true = np.array(
                [0.25, -0.4, 0.3, 0.2, -0.8, 0.1, 0.2, -0.35, -0.3, -0.2, -0.75, -0.1, 0.15]
            )
            targets = pos_ik.forward_kinematics(q_true)
            res = pos_ik.solve(targets, q_init=np.zeros(13))
            self.assertTrue(res.success, res.message)
            self.assertLess(res.max_position_error, 1e-4)
            self.assertLess(res.max_orientation_error, 1e-4)

            vel_ik = GeneralVelocityIK(cfg, kinematics=pos_ik.kinematics)
            positions = pos_ik.kinematics.q_to_dict(q_true)
            vres = vel_ik.solve(
                positions,
                {
                    "left": Twist((0.02, 0.01, -0.01)),
                    "right": Twist((0.01, -0.02, 0.015), frame="tool"),
                },
            )
            self.assertTrue(vres.success, vres.message)
            self.assertAlmostEqual(vres.scale, 1.0)
            self.assertIn("waist_yaw", vres.joint_velocities_rad_s)

    def test_coupled_zero_twist_holds_one_tcp(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dual.urdf"
            _write_waist_coupled_dual_arm_urdf(path)
            cfg = RobotConfig(
                path, (EndEffectorConfig("left", "left_tcp"), EndEffectorConfig("right", "right_tcp"))
            )
            q = np.array([0.25, -0.4, 0.3, 0.2, -0.8, 0.1, 0.2, -0.35, -0.3, -0.2, -0.75, -0.1, 0.15])
            for mode in ("qp", "scale"):
                with self.subTest(mode=mode):
                    solver = GeneralVelocityIK(cfg, VelocityIKConfig(limit_mode=mode))
                    kin = solver.kinematics
                    twists = {"left": Twist((0.02, 0.01, -0.01)), "right": Twist()}
                    result = solver.solve(kin.q_to_dict(q), twists)
                    self.assertTrue(result.success, result.message)
                    self.assertEqual(result.scale, 1.0)
                    dq = kin.q_from_dict(result.joint_velocities_rad_s)
                    for name, twist in twists.items():
                        _, jac = kin.pose_and_jacobian_in_base(q, name, v_indices=np.arange(kin.nv))
                        np.testing.assert_allclose(jac @ dq, twist.linear_m_s + twist.angular_rad_s, atol=1e-6)

    def test_scale_posture_uses_true_velocity_and_only_remaining_headroom(self):
        cfg = _redundant_arm()
        limits = VelocityIKConfig(limit_mode="scale", joint_velocity_scale=0.1)
        solver = GeneralVelocityIK(cfg, limits)
        kin = solver.kinematics
        q = np.array([-0.55, 0.30, 0.25, -1.10, -0.30, 0.20, 0.0])
        positions = kin.q_to_dict(q)
        _, jac = kin.pose_and_jacobian_in_base(q, "left")
        drift = (np.eye(kin.nv) - np.linalg.pinv(jac) @ jac) @ (kin.nominal_q - q)
        self.assertGreater(np.linalg.norm(drift), 0.1)
        cap = limits.joint_velocity_scale * kin.velocity_limits
        for speed in (0.005, 0.1):
            command = {"left": Twist((speed, 0.0, 0.0))}
            primary = solver.solve(positions, command)
            self.assertTrue(primary.success, primary.message)
            self.assertEqual(primary.scale, 1.0)
            dq_primary = kin.q_from_dict(primary.joint_velocities_rad_s)
            for gain in (1.0, 200.0):
                with self.subTest(speed=speed, gain=gain):
                    posture = GeneralVelocityIK(cfg, replace(limits, posture_gain=gain), kinematics=kin)
                    result = posture.solve(positions, command)
                    self.assertTrue(result.success, result.message)
                    self.assertEqual(result.scale, primary.scale)
                    dq = kin.q_from_dict(result.joint_velocities_rad_s)
                    self.assertTrue(np.all(np.abs(dq) <= cap + 1e-12))
                    np.testing.assert_allclose(jac @ (dq - dq_primary), 0.0, atol=1e-7)
                    if gain == 1.0:
                        np.testing.assert_allclose(dq - dq_primary, drift, atol=1e-7)
                    else:
                        self.assertAlmostEqual(float(np.max(np.abs(dq) / cap)), 1.0)

    def test_full_model_matches_reduced_offset_and_locked_parent_tcp(self):
        cfg = _redundant_arm()
        active = tuple(f"joint_{i}" for i in range(1, 7))
        offset = Pose.from_rpy(15, -20, 35, x=0.04, y=-0.03, z=0.05)
        q = np.array([-0.55, 0.30, 0.25, -1.10, -0.30, 0.20])
        for ee in (
            EndEffectorConfig("ee", "tcp", tool_offset=offset, active_joints=active),
            EndEffectorConfig("ee", "custom", "joint_7", offset, active),
        ):
            with self.subTest(frame=ee.frame_name):
                robot = replace(cfg, end_effectors=(ee,), locked_joint_positions={"joint_7": 0.35})
                reduced = GeneralVelocityIK(robot)
                kin = reduced.kinematics
                nframes = kin.full_model.nframes
                full = GeneralVelocityIK(robot, kinematics=kin, require_all_full_model_joints=True)
                self.assertEqual(kin.full_model.nframes, nframes)
                positions = dict(kin.q_to_dict(q), joint_7=0.35)
                pose, jac = kin.pose_and_jacobian_in_base(q, "ee")
                actual = full._tcp_in_base(positions, "ee")
                np.testing.assert_allclose(actual.homogeneous, pose.homogeneous, atol=1e-12)
                model = full._full_model
                jac_full = pin.computeFrameJacobian(
                    model, model.createData(), np.append(q, 0.35),
                    full._full_ee_ids["ee"], pin.LOCAL_WORLD_ALIGNED,
                )
                np.testing.assert_allclose(jac_full[:, :6], jac, atol=1e-12)

    def test_moving_base_velocity_in_base_and_tool_axes(self):
        active = tuple(f"joint_{i}" for i in range(1, 8))
        ee = EndEffectorConfig("left", "tcp", active_joints=active)
        cfg = replace(_redundant_arm(), base_frame="link_1", end_effectors=(ee,))
        q = np.array([-0.55, 0.30, 0.25, -1.10, -0.30, 0.20, 0.0])
        for full in (False, True):
            solver = GeneralVelocityIK(cfg, require_all_full_model_joints=full)
            kin = solver.kinematics
            pose, jac = kin.pose_and_jacobian_in_base(q, "left")
            desired = jac[:, 2] * 0.05
            for frame in ("base", "tool"):
                with self.subTest(full=full, frame=frame):
                    rot = pose.rotation.T if frame == "tool" else np.eye(3)
                    twist = Twist(tuple(rot @ desired[:3]), tuple(rot @ desired[3:]), frame)
                    result = solver.solve(kin.q_to_dict(q), {"left": twist})
                    self.assertTrue(result.success, result.message)
                    self.assertEqual(result.scale, 1.0)
                    dq = kin.q_from_dict(result.joint_velocities_rad_s)
                    self.assertAlmostEqual(dq[0], 0.0, places=10)
                    np.testing.assert_allclose(jac @ dq, desired, atol=1e-6)

    def test_qp_near_singularity_damps_task_and_projects_posture(self):
        limits = VelocityIKConfig(limit_mode="qp", angular_weight_m=1.0, posture_gain=0.2)
        solver = GeneralVelocityIK(_redundant_arm(), limits)
        kin = solver.kinematics
        q = np.array([-0.55, 0.30, 0.25, -0.01, -0.30, 0.01, -0.30])
        _, jac = kin.pose_and_jacobian_in_base(q, "left")
        u, s, vt = np.linalg.svd(jac)
        self.assertLess(s[-1], limits.singularity_threshold)
        # Along the strongest singular direction, the damped QP has a closed-form solution.
        target = 0.02 * u[:, 0]
        twist = Twist(tuple(target[:3]), tuple(target[3:]))
        result = solver.solve(kin.q_to_dict(q), {"left": twist})
        self.assertTrue(result.success, result.message)
        self.assertEqual(result.scale, 1.0)
        ratio = s[-1] / limits.singularity_threshold
        lam_sq = s[0] ** 2 * (limits.max_damping**2 * (1 - ratio**2) + limits.min_damping**2 * ratio**2)
        primary = vt[0] * (0.02 * s[0] / (s[0] ** 2 + lam_sq))
        null = vt[-1] * (vt[-1] @ (kin.nominal_q - q)) * limits.posture_gain
        np.testing.assert_allclose(kin.q_from_dict(result.joint_velocities_rad_s), primary + null, atol=1e-9)

    def test_qp_combined_scale_checks_both_groups_before_accepting(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _dual_slide_config(Path(tmp) / "dual.urdf")
            solver = GeneralVelocityIK(cfg, VelocityIKConfig(limit_mode="qp", joint_velocity_scale=0.1))
            kin = solver.kinematics
            # With one slide blocked, the other can supply only 0.1 of the requested 0.2 m/s.
            positions = dict(kin.q_to_dict(kin.nominal_q), left_0_slide=1.0)
            twists = {"left": Twist((0.2, 0.0, 0.0)), "right": Twist((0.0, 0.1, 0.0))}

            def bounded_solve(a, b, **kwargs):
                result = lsq_linear(a, b, **kwargs)
                if corrupt_right and a.shape[1] == kin.nv + 1:
                    result.x[kin.ee_v_indices["right"]] = 0.0
                return result

            for corrupt_right in (False, True):
                with self.subTest(corrupt_right=corrupt_right):
                    with patch("ik.velocity_ik.lsq_linear", side_effect=bounded_solve) as solve:
                        result = solver.solve(positions, twists)
                    # Only an invalid combined solution should trigger fixed-scale retries.
                    widths = [call.args[0].shape[1] for call in solve.call_args_list]
                    self.assertEqual(widths[:2], [4, 9])
                    self.assertEqual(widths.count(9), 1)
                    self.assertEqual(len(widths) > 2, corrupt_right)
                    self.assertTrue(result.success, result.message)
                    self.assertAlmostEqual(result.scale, 0.5, delta=0.011 if corrupt_right else 1e-6)
                    dq = result.joint_velocities_rad_s
                    self.assertLessEqual(dq["left_0_slide"], 0.0)
                    self.assertLessEqual(max(map(abs, dq.values())), 0.1 + 1e-12)
                    self.assertAlmostEqual(dq["left_1_slide"], 0.1, places=6)
                    self.assertAlmostEqual(dq["right_2_slide"], result.scale * 0.1, delta=1e-3)

    def test_qp_velocity_ik_avoids_limit_lockup_using_redundant_dof(self):
        cfg = _redundant_arm()
        qp_solver = GeneralVelocityIK(
            cfg,
            VelocityIKConfig(joint_velocity_scale=0.1, horizon_s=0.1, limit_mode="qp"),
        )
        scale_solver = GeneralVelocityIK(
            cfg,
            VelocityIKConfig(joint_velocity_scale=0.1, horizon_s=0.1, limit_mode="scale"),
        )

        # Pin joint_7 to its exact upper limit so distance == 0.
        positions = qp_solver.kinematics.q_to_dict(qp_solver.kinematics.nominal_q)
        positions.update(
            joint_1=-0.55,
            joint_2=0.30,
            joint_3=0.25,
            joint_4=-1.10,
            joint_5=-0.30,
            joint_6=0.20,
        )
        l7_idx = qp_solver.kinematics.joint_q_indices["joint_7"]
        upper_l7 = float(qp_solver.kinematics.upper_limits[l7_idx])
        positions["joint_7"] = upper_l7

        # Construct a twist produced purely by moving joint_7 upward (into its blocked limit).
        dt = 1e-5
        q0 = qp_solver.kinematics.q_from_dict(positions)
        q_minus = q0.copy()
        q_minus[l7_idx] -= dt * 0.2
        q_plus = q0.copy()
        q_plus[l7_idx] += dt * 0.2
        p_m = qp_solver.kinematics.forward_kinematics(q_minus)["left"]
        p_p = qp_solver.kinematics.forward_kinematics(q_plus)["left"]
        lin = (p_p.position - p_m.position) / (2 * dt)
        ang = pin.log3(p_p.rotation @ p_m.rotation.T) / (2 * dt)
        twist = Twist(tuple(lin), tuple(ang), frame="base")

        # Naive proportional scaling collapses to scale=0 (locked up!),
        # whereas bounded QP utilizes the other 6 redundant joints to keep moving at full speed!
        res_scale = scale_solver.solve(positions, {"left": twist})
        res_qp = qp_solver.solve(positions, {"left": twist})

        self.assertTrue(res_scale.success)
        self.assertAlmostEqual(res_scale.scale, 0.0, places=9)

        self.assertTrue(res_qp.success, res_qp.message)
        self.assertAlmostEqual(res_qp.scale, 1.0, places=4)
        self.assertLessEqual(res_qp.joint_velocities_rad_s["joint_7"], 1e-9)

        # Verify finite-difference TCP twist of QP output matches requested twist.
        dq = np.array([res_qp.joint_velocities_rad_s.get(n, 0.0) for n in qp_solver.kinematics.active_joint_names])
        p_a = qp_solver.kinematics.forward_kinematics(q0 - dt * dq)["left"]
        p_b = qp_solver.kinematics.forward_kinematics(q0 + dt * dq)["left"]
        lin_ach = (p_b.position - p_a.position) / (2 * dt)
        ang_ach = pin.log3(p_b.rotation @ p_a.rotation.T) / (2 * dt)
        np.testing.assert_allclose(lin_ach, lin, rtol=0.03, atol=2e-4)
        np.testing.assert_allclose(ang_ach, ang, rtol=0.03, atol=2e-4)

    def test_limit_tolerance_clamps_small_encoder_noise_and_rejects_large_violation(self):
        cfg = _redundant_arm()
        solver = GeneralVelocityIK(cfg, VelocityIKConfig(limit_tolerance=1e-3))

        positions = solver.kinematics.q_to_dict(solver.kinematics.nominal_q)
        l7_idx = solver.kinematics.joint_q_indices["joint_7"]
        upper_l7 = float(solver.kinematics.upper_limits[l7_idx])

        # Small encoder noise (+5e-4 rad) should clamp cleanly.
        positions["joint_7"] = upper_l7 + 5e-4
        res = solver.solve(positions, {"left": Twist((0.0, 0.0, 0.02))})
        self.assertTrue(res.success, res.message)

        # Large out-of-bounds value (+0.05 rad) must still raise ValueError.
        positions["joint_7"] = upper_l7 + 0.05
        with self.assertRaises(ValueError):
            solver.solve(positions, {"left": Twist((0.0, 0.0, 0.02))})

    def test_line_hold_when_stopped_corrects_drift(self):
        cfg = _redundant_arm()
        solver = GeneralVelocityIK(
            cfg,
            VelocityIKConfig(),
            LineTrackingConfig(hold_when_stopped=True),
        )
        positions = solver.kinematics.q_to_dict(solver.kinematics.nominal_q)
        line = solver.start_line(positions, "left", (1.0, 0.0, 0.0), frame="base")

        perturbed = dict(positions)
        perturbed["joint_1"] += 0.02
        hold_twist = solver.line_twist(perturbed, line, speed_m_s=0.0)
        self.assertGreater(float(np.linalg.norm(hold_twist.linear_m_s)), 1e-4)
        self.assertGreater(float(np.linalg.norm(hold_twist.angular_rad_s)), 1e-4)

    def test_nullspace_diversity_and_validator_recovery_on_redundant_arm(self):
        cfg = _redundant_arm()
        solver = GeneralPositionIK(cfg)

        q_ref = solver.kinematics.nominal_q.copy()
        l_idx = solver.kinematics.ee_q_indices["left"]
        q_ref[l_idx] = np.array([-0.45, 0.25, 0.15, -1.25, 0.20, 0.10, 0.0])
        target = solver.forward_kinematics(q_ref, ee_names=("left",))["left"]

        # Diversity mode must return multiple distinct high-precision candidates across the 1-DOF nullspace.
        div_res = solver.solve({"left": target}, q_init=q_ref, diversity=True, max_candidates=8)
        self.assertTrue(div_res.success, div_res.message)
        self.assertGreaterEqual(len(div_res.candidates), 3)
        for cand in div_res.candidates:
            self.assertLess(cand.max_position_error, 1e-4)
            self.assertLess(cand.max_orientation_error, 1e-4)

        # Simulate an external collision checker rejecting the primary solution's shoulder roll region:
        # solve(..., validator=...) must automatically escalate to nullspace sampling and recover.
        primary_q = solver.solve({"left": target}, q_init=q_ref).q
        roll_idx = solver.kinematics.joint_q_indices["joint_2"]
        rejected_roll = float(primary_q[roll_idx])
        seen: list[float] = []

        def collision_validator(q_vec: np.ndarray) -> bool:
            val = float(q_vec[roll_idx])
            seen.append(val)
            return abs(val - rejected_roll) >= 0.15

        rec_res = solver.solve({"left": target}, q_init=q_ref, validator=collision_validator)
        self.assertTrue(rec_res.success, rec_res.message)
        self.assertGreaterEqual(len(seen), 2)
        self.assertGreaterEqual(abs(float(rec_res.q[roll_idx]) - rejected_roll), 0.15)
        self.assertLess(rec_res.max_position_error, 1e-4)
        self.assertLess(rec_res.max_orientation_error, 1e-4)

        # Impossible validator must fail explicitly rather than silently returning an invalid solution.
        fail_res = solver.solve({"left": target}, q_init=q_ref, validator=lambda _q: False)
        self.assertFalse(fail_res.success)
        self.assertIn("validator", fail_res.message)

    def test_velocity_ik_partial_task_masks_accel_limits_and_manipulability(self):
        cfg = _redundant_arm()
        # 1. Partial task masks (position_only & axis_free)
        vel_pos = GeneralVelocityIK(
            cfg, VelocityIKConfig(joint_velocity_scale=0.3, limit_mode="qp")
        )
        kin = vel_pos.kinematics
        q = np.array([-0.55, 0.30, 0.25, -1.10, -0.30, 0.20, 0.0])
        positions = kin.q_to_dict(q)
        pose, jac = kin.pose_and_jacobian_in_base(q, "left")

        # position_only tracks linear velocity regardless of angular twist
        tw = Twist((0.03, -0.02, 0.01), (1.0, -1.0, 1.0), frame="base")
        r_pos = vel_pos.solve(positions, {"left": tw}, task_mode="position_only")
        self.assertTrue(r_pos.success, r_pos.message)
        dq_pos = kin.q_from_dict(r_pos.joint_velocities_rad_s)
        np.testing.assert_allclose((jac @ dq_pos)[:3], tw.linear_m_s, atol=1e-5)

        # axis_free tracks linear + tool-XY angular twist while ignoring tool-Z spin
        tw_af = Twist((0.02, 0.01, -0.01), (0.04, -0.03, 5.0), frame="tool")
        r_af = vel_pos.solve(positions, {"left": tw_af}, task_mode="axis_free")
        self.assertTrue(r_af.success, r_af.message)
        dq_af = kin.q_from_dict(r_af.joint_velocities_rad_s)
        lin_tool = pose.rotation.T @ (jac[:3] @ dq_af)
        ang_tool = pose.rotation.T @ (jac[3:] @ dq_af)
        np.testing.assert_allclose(lin_tool, tw_af.linear_m_s, atol=1e-5)
        np.testing.assert_allclose(ang_tool[:2], tw_af.angular_rad_s[:2], atol=1e-5)

        # 2. Acceleration limits (ramp up + sudden zero-twist deceleration)
        a_max = 1.0
        dt = 0.02
        vel_acc = GeneralVelocityIK(
            cfg, VelocityIKConfig(joint_velocity_scale=0.5, max_joint_acc=a_max, dt=dt, limit_mode="qp")
        )
        prev = {name: 0.0 for name in kin.active_joint_names}
        cmd_twist = {"left": Twist((0.15, 0.0, 0.0), (0.0, 0.0, 0.0))}
        for _ in range(5):
            r_step = vel_acc.solve(positions, cmd_twist, prev_dq=prev, dt=dt)
            self.assertTrue(r_step.success, r_step.message)
            for jn, v in r_step.joint_velocities_rad_s.items():
                self.assertLessEqual(abs(v - prev[jn]) / dt, a_max + 1e-7)
            prev = r_step.joint_velocities_rad_s

        # Sudden zero-twist stop must also respect deceleration limit
        r_stop = vel_acc.solve(positions, {"left": Twist()}, prev_dq=prev, dt=dt)
        self.assertTrue(r_stop.success, r_stop.message)
        for jn, v in r_stop.joint_velocities_rad_s.items():
            self.assertLessEqual(abs(v - prev[jn]) / dt, a_max + 1e-7)

        # Reversal when 0 lies outside [v_low, v_high] must never return negative scale or violate accel limits
        prev_fast = {name: 0.05 for name in kin.active_joint_names}
        for mode in ("qp", "scale"):
            with self.subTest(mode=mode):
                vel_rev = GeneralVelocityIK(
                    cfg,
                    VelocityIKConfig(
                        joint_velocity_scale=0.5, max_joint_acc=1.0, dt=0.01, limit_mode=mode
                    ),
                    kinematics=kin,
                )
                r_rev = vel_rev.solve(
                    positions, {"left": Twist((-0.02, 0.0, 0.0))}, prev_dq=prev_fast, dt=0.01
                )
                self.assertGreaterEqual(r_rev.scale, 0.0)
                self.assertLessEqual(r_rev.scale, 1.0)
                for jn, v in r_rev.joint_velocities_rad_s.items():
                    self.assertLessEqual(abs(v - prev_fast[jn]) / 0.01, 1.0 + 1e-7)
                if not r_rev.success:
                    self.assertEqual(r_rev.scale, 0.0)
                else:
                    dq_rev = kin.q_from_dict(r_rev.joint_velocities_rad_s)
                    self.assertTrue(
                        vel_rev._twist_error_ok(
                            np.vstack((jac[:3], vel_rev.velocity_config.angular_weight_m * jac[3:])),
                            dq_rev,
                            r_rev.scale * np.array([-0.02, 0.0, 0.0, 0.0, 0.0, 0.0]),
                        )
                    )

        # 3. Nullspace manipulability gradient increases manipulability without perturbing twist
        vel_base = GeneralVelocityIK(
            cfg, VelocityIKConfig(joint_velocity_scale=0.4, limit_mode="scale", manipulability_gain=0.0)
        )
        vel_manip = GeneralVelocityIK(
            cfg, VelocityIKConfig(joint_velocity_scale=0.4, limit_mode="scale", manipulability_gain=0.2),
            kinematics=kin,
        )
        tw_small = {"left": Twist((0.01, 0.0, 0.0))}
        r0 = vel_base.solve(positions, tw_small)
        r1 = vel_manip.solve(positions, tw_small)
        self.assertTrue(r0.success and r1.success)
        dq0 = kin.q_from_dict(r0.joint_velocities_rad_s)
        dq1 = kin.q_from_dict(r1.joint_velocities_rad_s)
        np.testing.assert_allclose(jac @ (dq1 - dq0), 0.0, atol=1e-6)
        w0 = float(np.linalg.slogdet(jac @ jac.T)[1])
        _, jac_next = kin.pose_and_jacobian_in_base(q + 0.02 * (dq1 - dq0), "left")
        w1 = float(np.linalg.slogdet(jac_next @ jac_next.T)[1])
        self.assertGreater(w1, w0)


if __name__ == "__main__":
    unittest.main()
