"""Unit tests for multi-control-mode adapters, joint mapping, safety guard, and robot profiles."""

from __future__ import annotations

import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pinocchio as pin

from ik import (
    ArmCalibration,
    CalibrationProfile,
    ControlCommand,
    ControlMode,
    EndEffectorConfig,
    JointChannelSpec,
    JointMapping,
    Pose,
    PositionIKConfig,
    RobotConfig,
    RobotControlSpec,
    RobotKinematics,
    RobotProfile,
    SafetyGuard,
    TASK_MODES,
    TrajectoryPoint,
    Twist,
    UniversalIKController,
    VelocityIKConfig,
    infer_profile_from_urdf,
    make_6dof_cobot_profile,
    make_7dof_redundant_profile,
    make_dual_arm_profile,
    make_mobile_manipulator_profile,
)


def _redundant_arm_config() -> RobotConfig:
    return RobotConfig.from_json(Path(__file__).parent / "fixtures" / "redundant_arm.json")


def _write_scara_4dof_urdf(path: Path) -> None:
    urdf = """<?xml version="1.0"?>
<robot name="scara_4dof">
  <link name="base_link"/>
  <link name="l1"/><link name="l2"/><link name="l3"/><link name="tcp"/>
  <joint name="j1" type="revolute">
    <parent link="base_link"/><child link="l1"/>
    <origin xyz="0 0 0.25"/><axis xyz="0 0 1"/>
    <limit lower="-2.6" upper="2.6" effort="40" velocity="3.0"/>
  </joint>
  <joint name="j2" type="revolute">
    <parent link="l1"/><child link="l2"/>
    <origin xyz="0.30 0 0"/><axis xyz="0 0 1"/>
    <limit lower="-2.6" upper="2.6" effort="40" velocity="3.0"/>
  </joint>
  <joint name="j3_z" type="prismatic">
    <parent link="l2"/><child link="l3"/>
    <origin xyz="0.25 0 0"/><axis xyz="0 0 1"/>
    <limit lower="-0.20" upper="0.20" effort="30" velocity="0.8"/>
  </joint>
  <joint name="j4_yaw" type="revolute">
    <parent link="l3"/><child link="tcp"/>
    <origin xyz="0 0 -0.05"/><axis xyz="0 0 1"/>
    <limit lower="-3.14" upper="3.14" effort="15" velocity="4.0"/>
  </joint>
</robot>
"""
    path.write_text(urdf, encoding="utf-8")


def _write_arm_5dof_urdf(path: Path) -> None:
    urdf = """<?xml version="1.0"?>
<robot name="arm_5dof">
  <link name="base_link"/>
  <link name="l1"/><link name="l2"/><link name="l3"/><link name="l4"/><link name="l5"/><link name="tcp"/>
  <joint name="j1" type="revolute">
    <parent link="base_link"/><child link="l1"/>
    <origin xyz="0 0 0.15"/><axis xyz="0 0 1"/>
    <limit lower="-3.0" upper="3.0" effort="40" velocity="3.0"/>
  </joint>
  <joint name="j2" type="revolute">
    <parent link="l1"/><child link="l2"/>
    <origin xyz="0 0 0.10"/><axis xyz="0 1 0"/>
    <limit lower="-2.2" upper="2.2" effort="40" velocity="3.0"/>
  </joint>
  <joint name="j3" type="revolute">
    <parent link="l2"/><child link="l3"/>
    <origin xyz="0 0 0.30"/><axis xyz="0 1 0"/>
    <limit lower="-2.4" upper="2.4" effort="30" velocity="3.0"/>
  </joint>
  <joint name="j4" type="revolute">
    <parent link="l3"/><child link="l4"/>
    <origin xyz="0.25 0 0"/><axis xyz="0 1 0"/>
    <limit lower="-2.4" upper="2.4" effort="20" velocity="3.5"/>
  </joint>
  <joint name="j5" type="revolute">
    <parent link="l4"/><child link="l5"/>
    <origin xyz="0.08 0 0"/><axis xyz="1 0 0"/>
    <limit lower="-2.8" upper="2.8" effort="15" velocity="4.0"/>
  </joint>
  <joint name="flange" type="fixed">
    <parent link="l5"/><child link="tcp"/>
    <origin xyz="0 0 -0.06"/>
  </joint>
</robot>
"""
    path.write_text(urdf, encoding="utf-8")


def _write_cobot_6dof_urdf(path: Path, *, continuous_wrist: bool = False) -> None:
    j6_type = "continuous" if continuous_wrist else "revolute"
    j6_limit = (
        '<limit effort="20" velocity="5.0"/>'
        if continuous_wrist
        else '<limit lower="-3.14159" upper="3.14159" effort="20" velocity="5.0"/>'
    )
    urdf = f"""<?xml version="1.0"?>
<robot name="cobot_6dof">
  <link name="base_link"/>
  <link name="l1"/><link name="l2"/><link name="l3"/>
  <link name="l4"/><link name="l5"/><link name="l6"/><link name="tool0"/>
  <joint name="j1" type="revolute">
    <parent link="base_link"/><child link="l1"/>
    <origin xyz="0 0 0.15"/><axis xyz="0 0 1"/>
    <limit lower="-3.14159" upper="3.14159" effort="50" velocity="3.0"/>
  </joint>
  <joint name="j2" type="revolute">
    <parent link="l1"/><child link="l2"/>
    <origin xyz="0 0.10 0"/><axis xyz="0 1 0"/>
    <limit lower="-2.5" upper="2.5" effort="50" velocity="3.0"/>
  </joint>
  <joint name="j3" type="revolute">
    <parent link="l2"/><child link="l3"/>
    <origin xyz="0 0 0.35"/><axis xyz="0 1 0"/>
    <limit lower="-2.5" upper="2.5" effort="50" velocity="3.0"/>
  </joint>
  <joint name="j4" type="revolute">
    <parent link="l3"/><child link="l4"/>
    <origin xyz="0.30 0 0"/><axis xyz="1 0 0"/>
    <limit lower="-3.14159" upper="3.14159" effort="20" velocity="4.0"/>
  </joint>
  <joint name="j5" type="revolute">
    <parent link="l4"/><child link="l5"/>
    <origin xyz="0.08 0 0"/><axis xyz="0 1 0"/>
    <limit lower="-2.2" upper="2.2" effort="20" velocity="4.0"/>
  </joint>
  <joint name="j6" type="{j6_type}">
    <parent link="l5"/><child link="l6"/>
    <origin xyz="0.06 0 0"/><axis xyz="1 0 0"/>
    {j6_limit}
  </joint>
  <joint name="tool_fixed" type="fixed">
    <parent link="l6"/><child link="tool0"/>
    <origin xyz="0.05 0 0"/>
  </joint>
</robot>
"""
    path.write_text(urdf, encoding="utf-8")


def _write_mobile_prismatic_8dof_urdf(path: Path) -> None:
    urdf = """<?xml version="1.0"?>
<robot name="mobile_prismatic_8dof">
  <link name="base_link"/>
  <link name="rail_x_link"/><link name="lift_z_link"/>
  <link name="l1"/><link name="l2"/><link name="l3"/>
  <link name="l4"/><link name="l5"/><link name="l6"/><link name="tcp"/>
  <joint name="base_x" type="prismatic">
    <parent link="base_link"/><child link="rail_x_link"/>
    <origin xyz="0 0 0.1"/><axis xyz="1 0 0"/>
    <limit lower="-1.5" upper="1.5" effort="200" velocity="1.0"/>
  </joint>
  <joint name="base_z" type="prismatic">
    <parent link="rail_x_link"/><child link="lift_z_link"/>
    <origin xyz="0 0 0.2"/><axis xyz="0 0 1"/>
    <limit lower="0.0" upper="0.8" effort="200" velocity="0.6"/>
  </joint>
  <joint name="arm_j1" type="revolute">
    <parent link="lift_z_link"/><child link="l1"/>
    <origin xyz="0 0 0.12"/><axis xyz="0 0 1"/>
    <limit lower="-3.0" upper="3.0" effort="40" velocity="3.0"/>
  </joint>
  <joint name="arm_j2" type="revolute">
    <parent link="l1"/><child link="l2"/>
    <origin xyz="0 0.08 0"/><axis xyz="0 1 0"/>
    <limit lower="-2.4" upper="2.4" effort="40" velocity="3.0"/>
  </joint>
  <joint name="arm_j3" type="revolute">
    <parent link="l2"/><child link="l3"/>
    <origin xyz="0 0 0.32"/><axis xyz="0 1 0"/>
    <limit lower="-2.4" upper="2.4" effort="30" velocity="3.0"/>
  </joint>
  <joint name="arm_j4" type="revolute">
    <parent link="l3"/><child link="l4"/>
    <origin xyz="0.28 0 0"/><axis xyz="1 0 0"/>
    <limit lower="-3.0" upper="3.0" effort="20" velocity="4.0"/>
  </joint>
  <joint name="arm_j5" type="revolute">
    <parent link="l4"/><child link="l5"/>
    <origin xyz="0.08 0 0"/><axis xyz="0 1 0"/>
    <limit lower="-2.2" upper="2.2" effort="20" velocity="4.0"/>
  </joint>
  <joint name="arm_j6" type="revolute">
    <parent link="l5"/><child link="l6"/>
    <origin xyz="0.06 0 0"/><axis xyz="1 0 0"/>
    <limit lower="-3.0" upper="3.0" effort="20" velocity="5.0"/>
  </joint>
  <joint name="tcp_fixed" type="fixed">
    <parent link="l6"/><child link="tcp"/>
    <origin xyz="0.05 0 0"/>
  </joint>
</robot>
"""
    path.write_text(urdf, encoding="utf-8")


def _write_dual_arm_urdf(path: Path, *, with_waist: bool) -> None:
    parts = ['<?xml version="1.0"?><robot name="dual_arm_test">', '<link name="base_link"/>']
    torso_link = "base_link"
    if with_waist:
        torso_link = "torso_link"
        parts.append(
            '<link name="torso_link"/>'
            '<joint name="waist_yaw" type="revolute">'
            '<parent link="base_link"/><child link="torso_link"/>'
            '<origin xyz="0 0 0.2"/><axis xyz="0 0 1"/>'
            '<limit lower="-1.2" upper="1.2" effort="80" velocity="2.0"/></joint>'
        )
    for side, y_sign in (("left", 1.0), ("right", -1.0)):
        parent = torso_link
        specs = [
            (f"{side}_j1", (0.0, y_sign * 0.20, 0.25), "0 1 0"),
            (f"{side}_j2", (0.0, y_sign * 0.05, 0.0), "1 0 0"),
            (f"{side}_j3", (0.0, 0.0, -0.22), "0 0 1"),
            (f"{side}_j4", (0.0, 0.0, -0.05), "0 1 0"),
            (f"{side}_j5", (0.22, 0.0, 0.0), "1 0 0"),
            (f"{side}_j6", (0.08, 0.0, 0.0), "0 1 0"),
        ]
        for jname, xyz, axis in specs:
            child = f"{jname}_link"
            parts.append(
                f'<link name="{child}"/><joint name="{jname}" type="revolute">'
                f'<parent link="{parent}"/><child link="{child}"/>'
                f'<origin xyz="{xyz[0]} {xyz[1]} {xyz[2]}"/><axis xyz="{axis}"/>'
                '<limit lower="-2.6" upper="2.6" effort="30" velocity="3.0"/></joint>'
            )
            parent = child
        parts.append(
            f'<link name="{side}_tcp"/><joint name="{side}_tcp_fixed" type="fixed">'
            f'<parent link="{parent}"/><child link="{side}_tcp"/>'
            '<origin xyz="0.06 0 0"/></joint>'
        )
    parts.append("</robot>")
    path.write_text("".join(parts), encoding="utf-8")


class JointMappingTests(unittest.TestCase):
    def test_mixed_units_sign_offset_reorder_and_motor_id_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            urdf = Path(td) / "mobile.urdf"
            _write_mobile_prismatic_8dof_urdf(urdf)
            cfg = RobotConfig(
                urdf_path=urdf,
                end_effectors=(EndEffectorConfig(name="ee", frame_name="tcp"),),
            )
            kin = RobotKinematics(cfg)
            active = kin.active_joint_names
            reversed_order = tuple(reversed(active))

            spec = RobotControlSpec(
                angle_unit="deg",
                linear_unit="mm",
                joint_order=reversed_order,
                driver_names={jn: f"drv_{jn}" for jn in active},
                motor_ids={jn: 100 + i for i, jn in enumerate(active)},
                joint_signs={"base_x": -1.0, "arm_j2": -1.0, "arm_j5": -1.0},
                joint_offsets={"base_x": 0.15, "base_z": -0.05, "arm_j1": 0.1, "arm_j2": -0.2},
                joint_groups={"base": ("base_x", "base_z"), "arm": active[2:]},
            )
            mapping = JointMapping(kin, spec)

            q_urdf = {
                "base_x": 0.25,
                "base_z": 0.40,
                "arm_j1": 0.30,
                "arm_j2": -0.45,
                "arm_j3": 0.50,
                "arm_j4": -0.20,
                "arm_j5": 0.35,
                "arm_j6": -0.60,
            }
            drv_pos = mapping.urdf_to_driver_positions(q_urdf)
            ordered, by_name, by_motor, groups = mapping.format_driver_payload(drv_pos)

            # Prismatic joint base_x: mm * (sign * q + offset) = 1000 * (-1 * 0.25 + 0.15) = -100.0 mm
            self.assertAlmostEqual(by_name["drv_base_x"], -100.0, places=9)
            # Prismatic joint base_z: 1000 * (1 * 0.40 - 0.05) = 350.0 mm
            self.assertAlmostEqual(by_name["drv_base_z"], 350.0, places=9)
            # Revolute joint arm_j2: deg * (-1 * (-0.45) - 0.2) = deg * 0.25
            self.assertAlmostEqual(by_name["drv_arm_j2"], math.degrees(0.25), places=9)
            self.assertEqual(set(groups.keys()), {"base", "arm"})
            self.assertEqual(set(groups["base"].keys()), {"drv_base_x", "drv_base_z"})

            # Round-trip from ordered sequence, by_name dict, and motor_id dict.
            for payload in (ordered, by_name, by_motor):
                back = mapping.driver_to_urdf_positions(payload)
                for jn, val in q_urdf.items():
                    self.assertAlmostEqual(back[jn], val, places=10)

            # Velocities/deltas must apply sign + unit scale WITHOUT zero_offset.
            dq_urdf = {jn: 0.05 * (i + 1) for i, jn in enumerate(active)}
            drv_dq = mapping.urdf_to_driver_deltas(dq_urdf)
            _, dq_by_name, _, _ = mapping.format_driver_payload(drv_dq)
            self.assertAlmostEqual(dq_by_name["drv_base_x"], -0.05 * 1000.0, places=9)
            self.assertAlmostEqual(dq_by_name["drv_arm_j2"], -math.degrees(dq_urdf["arm_j2"]), places=9)
            dq_back = mapping.driver_to_urdf_deltas(drv_dq)
            for jn, val in dq_urdf.items():
                self.assertAlmostEqual(dq_back[jn], val, places=10)

    def test_invalid_mapping_specs_raise(self) -> None:
        cfg = _redundant_arm_config()
        kin = RobotKinematics(cfg)
        with self.assertRaises(ValueError):
            RobotControlSpec(joint_signs={"joint_1": 2.0})
        with self.assertRaises(ValueError):
            RobotControlSpec(angle_unit="turns")
        with self.assertRaises(ValueError):
            JointMapping(kin, RobotControlSpec(joint_order=("joint_1", "joint_2")))
        with self.assertRaises(ValueError):
            JointMapping(kin, RobotControlSpec(motor_ids={"nonexistent_joint": 1}))


class SafetyGuardTests(unittest.TestCase):
    def test_velocity_accel_jerk_step_and_braking_limits(self) -> None:
        cfg = _redundant_arm_config()
        kin = RobotKinematics(cfg)
        dt = 0.02
        spec = RobotControlSpec(
            control_dt=dt,
            position_limits={"joint_1": (-1.0, 1.0)},
            max_joint_velocities={"joint_1": 1.0},
            max_joint_accelerations={"joint_1": 5.0},
            max_joint_jerks={"joint_1": 50.0},
            max_step_rad=0.015,
        )
        guard = SafetyGuard(kin, spec)
        q0 = kin.nominal_q.copy()
        q0[0] = 0.90
        guard.reset(q0)

        # Repeatedly command past upper limit (+2.0 rad); guard must obey every limit and never overshoot 1.0.
        q_target = q0.copy()
        q_target[0] = 2.0
        prev_v = 0.0
        prev_a = 0.0
        saw_clamp = False
        for _ in range(120):
            q_next, v_act, dq, clamped, reasons = guard.apply_position_target(q_target, dt)
            saw_clamp = saw_clamp or clamped
            self.assertTrue(np.isfinite(q_next).all())
            self.assertTrue(np.isfinite(v_act).all())
            self.assertLessEqual(q_next[0], 1.0 + 1e-12)
            self.assertGreaterEqual(q_next[0], -1.0 - 1e-12)
            self.assertLessEqual(abs(dq[0]), 0.015 + 1e-12)
            self.assertLessEqual(abs(v_act[0]), 1.0 + 1e-12)
            acc = (v_act[0] - prev_v) / dt
            self.assertLessEqual(abs(acc), 5.0 + 1e-9)
            if abs(q_next[0] - 1.0) > 1e-6:
                jerk = (acc - prev_a) / dt
                self.assertLessEqual(abs(jerk), 50.0 + 1e-6)
            prev_v = v_act[0]
            prev_a = acc

        self.assertTrue(saw_clamp)
        self.assertAlmostEqual(guard.q[0], 1.0, places=3)

    def test_continuous_joint_shortest_arc_across_seam(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            urdf = Path(td) / "cobot_cont.urdf"
            _write_cobot_6dof_urdf(urdf, continuous_wrist=True)
            cfg = RobotConfig(
                urdf_path=urdf,
                end_effectors=(EndEffectorConfig(name="ee", frame_name="tool0"),),
            )
            kin = RobotKinematics(cfg)
            guard = SafetyGuard(
                kin,
                RobotControlSpec(
                    control_dt=0.05,
                    max_step_rad=0.2,
                    default_max_velocity_rad_s=5.0,
                    default_max_acceleration_rad_s2=50.0,
                ),
            )
            q_start = kin.nominal_q.copy()
            q_start[-1] = 3.10
            guard.reset(q_start)

            q_des = q_start.copy()
            q_des[-1] = -3.10  # Only +0.083185 rad across +pi seam!
            q_next, _, dq, clamped, _ = guard.apply_position_target(q_des, 0.05)
            self.assertFalse(clamped)
            self.assertAlmostEqual(dq[-1], math.remainder(-3.10 - 3.10, math.tau), places=9)
            self.assertGreater(q_next[-1], 3.10)

    def test_nan_rejection(self) -> None:
        cfg = _redundant_arm_config()
        kin = RobotKinematics(cfg)
        guard = SafetyGuard(kin, RobotControlSpec())
        bad = kin.nominal_q.copy()
        bad[0] = float("nan")
        with self.assertRaises(ValueError):
            guard.apply_position_target(bad, 0.02)
        with self.assertRaises(ValueError):
            guard.apply_velocity_target(bad, 0.02)


class UniversalIKControllerTests(unittest.TestCase):
    def test_position_velocity_delta_and_trajectory_modes(self) -> None:
        cfg = _redundant_arm_config()
        kin = RobotKinematics(cfg)
        spec = RobotControlSpec(
            control_dt=0.02,
            angle_unit="deg",
            motor_ids={jn: i + 1 for i, jn in enumerate(kin.active_joint_names)},
            joint_signs={"joint_2": -1.0},
            joint_offsets={"joint_1": 0.05},
            max_step_rad=0.06,
            default_max_velocity_rad_s=2.0,
            default_max_acceleration_rad_s2=10.0,
        )
        ctrl = UniversalIKController(
            cfg,
            velocity_config=VelocityIKConfig(joint_velocity_scale=0.5, horizon_s=0.1, limit_mode="qp"),
            control_spec=spec,
            kinematics=kin,
        )
        q_start = kin.nominal_q.copy()
        ctrl.reset(q_start)

        q_goal = q_start.copy()
        q_goal[0] += 0.18
        q_goal[2] -= 0.14
        q_goal[4] += 0.12
        goal_pose = kin.forward_kinematics(q_goal)["left"]

        # 1) Position mode: multi-tick bounded tracking to goal.
        for _ in range(40):
            cmd = ctrl.step(mode=ControlMode.POSITION, targets={"left": goal_pose})
            self.assertIsInstance(cmd, ControlCommand)
            self.assertEqual(cmd.mode, ControlMode.POSITION)
            self.assertTrue(cmd.success)
            self.assertTrue(np.isfinite(cmd.q).all())
            self.assertLessEqual(float(np.max(np.abs(cmd.dq))), 0.06 + 1e-12)
            self.assertEqual(set(cmd.driver_by_motor_id.keys()), set(range(1, 8)))
        reached = kin.forward_kinematics(cmd.q)["left"]
        self.assertLess(float(np.linalg.norm(reached.position - goal_pose.position)), 2e-3)

        # Unreachable target returns safe failed command (no NaN/Inf).
        far_pose = Pose(position=np.array([5.0, 5.0, 5.0]), rotation=np.eye(3))
        fail_cmd = ctrl.step(mode="position", targets={"left": far_pose})
        self.assertFalse(fail_cmd.success)
        self.assertTrue(np.isfinite(fail_cmd.q).all())
        self.assertTrue(np.isfinite(fail_cmd.qd).all())

        # 2) Velocity mode: direct Cartesian twist + pose-error servoing.
        ctrl.reset(q_start)
        vel_cmd = ctrl.step(
            mode=ControlMode.VELOCITY,
            twists={"left": Twist(linear_m_s=(0.05, 0.0, 0.0), angular_rad_s=(0.0, 0.0, 0.0), frame="base")},
        )
        self.assertTrue(vel_cmd.success)
        self.assertEqual(vel_cmd.mode, ControlMode.VELOCITY)
        self.assertGreater(float(np.linalg.norm(vel_cmd.qd)), 1e-4)

        # Pose-error servoing loop moves closer to goal_pose.
        ctrl.reset(q_start)
        init_err = float(np.linalg.norm(kin.forward_kinematics(q_start)["left"].position - goal_pose.position))
        for _ in range(30):
            s_cmd = ctrl.step(mode="velocity", targets={"left": goal_pose})
            self.assertTrue(s_cmd.success)
        final_err = float(np.linalg.norm(kin.forward_kinematics(ctrl.state_q)["left"].position - goal_pose.position))
        self.assertLess(final_err, init_err * 0.25)

        # 3) Delta-position mode: streaming incremental dq.
        ctrl.reset(q_start)
        for _ in range(35):
            d_cmd = ctrl.step(mode=ControlMode.DELTA_POSITION, targets={"left": goal_pose})
            self.assertTrue(d_cmd.success)
            self.assertEqual(d_cmd.mode, ControlMode.DELTA_POSITION)
            self.assertLessEqual(float(np.max(np.abs(d_cmd.dq))), 0.06 + 1e-12)
            # Driver values for delta mode must NOT include zero_offset.
            expected_drv_j1 = math.degrees(d_cmd.joint_deltas["joint_1"])
            self.assertAlmostEqual(d_cmd.driver_by_name["joint_1"], expected_drv_j1, places=9)
        reached_delta = kin.forward_kinematics(ctrl.state_q)["left"]
        self.assertLess(float(np.linalg.norm(reached_delta.position - goal_pose.position)), 2e-3)

        # 4) Trajectory mode: both quintic and trapezoidal profiles satisfy dynamics & endpoint accuracy.
        q_mid = q_start.copy()
        q_mid[1] -= 0.12
        q_mid[3] += 0.10
        wp1 = {"left": kin.forward_kinematics(q_mid)["left"]}
        wp2 = {"left": goal_pose}

        for traj_prof in ("quintic", "trapezoidal"):
            ctrl.reset(q_start)
            t_cmd = ctrl.step(
                mode=ControlMode.TRAJECTORY,
                waypoints=[wp1, wp2],
                trajectory_profile=traj_prof,
            )
            self.assertTrue(t_cmd.success, msg=f"{traj_prof}: {t_cmd.message}")
            self.assertGreater(len(t_cmd.trajectory), 5)
            self.assertIsInstance(t_cmd.trajectory[0], TrajectoryPoint)

            eff_v_lim = np.minimum(ctrl.safety.max_velocities, ctrl.safety.max_steps / spec.control_dt)
            eff_a_lim = ctrl.safety.max_accelerations
            for idx, pt in enumerate(t_cmd.trajectory):
                self.assertTrue(np.all(pt.q >= ctrl.safety.lower_limits - 1e-9))
                self.assertTrue(np.all(pt.q <= ctrl.safety.upper_limits + 1e-9))
                self.assertTrue(np.all(np.abs(pt.qd) <= eff_v_lim + 1e-6))
                self.assertTrue(np.all(np.abs(pt.qdd) <= eff_a_lim + 1e-5))
                if idx > 0:
                    prev = t_cmd.trajectory[idx - 1]
                    dt_seg = pt.time_s - prev.time_s
                    self.assertAlmostEqual(dt_seg, spec.control_dt, places=9)
                    fd_v = (pt.q - prev.q) / dt_seg
                    self.assertTrue(np.all(np.abs(fd_v) <= eff_v_lim + 1e-5))
                    if traj_prof == "quintic":
                        fd_a = (pt.qd - prev.qd) / dt_seg
                        self.assertTrue(np.all(np.abs(fd_a) <= eff_a_lim + 1e-4))

            end_pose = kin.forward_kinematics(t_cmd.trajectory[-1].q)["left"]
            self.assertLess(float(np.linalg.norm(end_pose.position - goal_pose.position)), 1e-3)

    def test_calibration_profile_integration_across_modes(self) -> None:
        cfg = _redundant_arm_config()
        kin = RobotKinematics(cfg)
        arm_cal = ArmCalibration(
            ee_name="left",
            joint_names=kin.active_joint_names,
            joint_offsets=np.array([0.012, -0.010, 0.008, -0.014, 0.009, -0.007, 0.0]),
            tool_translation=np.array([0.010, -0.008, 0.006]),
            tool_rotvec=np.array([0.02, -0.015, 0.018]),
            fixed_joint_indices=(6,),
        )
        cal = CalibrationProfile(
            robot_name="redundant_7dof",
            config_fingerprint=kin.config_fingerprint(),
            arms={"left": arm_cal},
        )
        ctrl = UniversalIKController(
            cfg,
            control_spec=RobotControlSpec(control_dt=0.02, default_max_velocity_rad_s=5.0, default_max_acceleration_rad_s2=50.0),
            calibration=cal,
            kinematics=kin,
        )
        q_start = kin.nominal_q.copy()
        ctrl.reset(q_start)

        q_phys_target = q_start.copy()
        q_phys_target[0] += 0.12
        q_phys_target[3] -= 0.10
        desired_phys = cal.forward_physical_kinematics(q_phys_target, kin)["left"]

        # Position mode converges to exact physical TCP pose.
        for _ in range(15):
            cmd = ctrl.step_position({"left": desired_phys})
            self.assertTrue(cmd.success)
        actual_phys = cal.forward_physical_kinematics(cmd.q, kin)["left"]
        self.assertLess(float(np.linalg.norm(actual_phys.position - desired_phys.position)), 5e-4)
        rot_err = float(np.linalg.norm(pin.log3(desired_phys.rotation @ actual_phys.rotation.T)))
        self.assertLess(rot_err, 5e-4)

        # Trajectory mode also lands at the exact physical TCP pose.
        ctrl.reset(q_start)
        traj_cmd = ctrl.plan_trajectory([{"left": desired_phys}])
        self.assertTrue(traj_cmd.success)
        traj_phys = cal.forward_physical_kinematics(traj_cmd.trajectory[-1].q, kin)["left"]
        self.assertLess(float(np.linalg.norm(traj_phys.position - desired_phys.position)), 5e-4)

        # Velocity servoing moves physical TCP toward desired_phys.
        ctrl.reset(q_start)
        d0 = float(np.linalg.norm(cal.forward_physical_kinematics(q_start, kin)["left"].position - desired_phys.position))
        for _ in range(25):
            v_cmd = ctrl.step_velocity(targets={"left": desired_phys})
            self.assertTrue(v_cmd.success)
        d1 = float(np.linalg.norm(cal.forward_physical_kinematics(ctrl.state_q, kin)["left"].position - desired_phys.position))
        self.assertLess(d1, d0 * 0.35)

    def test_waist_coupled_dual_arm_group_split_payloads(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            urdf = Path(td) / "waist_dual.urdf"
            _write_dual_arm_urdf(urdf, with_waist=True)
            profile = make_dual_arm_profile(urdf, left_ee_frame="left_tcp", right_ee_frame="right_tcp")
            self.assertEqual(profile.morphology, "dual_arm_waist_coupled")
            self.assertEqual(set(profile.control_spec.joint_groups.keys()), {"torso", "left", "right"})
            self.assertEqual(profile.control_spec.joint_groups["torso"], ("waist_yaw",))

            ctrl = profile.create_controller()
            q_goal = ctrl.kinematics.nominal_q.copy()
            q_goal[ctrl.kinematics.joint_q_indices["waist_yaw"]] = 0.20
            q_goal[ctrl.kinematics.joint_q_indices["left_j1"]] = 0.25
            q_goal[ctrl.kinematics.joint_q_indices["right_j1"]] = -0.25
            targets = ctrl.kinematics.forward_kinematics(q_goal)

            cmd = ctrl.step(mode="position", targets=targets)
            self.assertTrue(cmd.success)
            self.assertEqual(set(cmd.driver_groups.keys()), {"torso", "left", "right"})
            self.assertEqual(set(cmd.driver_groups["torso"].keys()), {"waist_yaw"})
            self.assertEqual(len(cmd.driver_groups["left"]), 6)
            self.assertEqual(len(cmd.driver_groups["right"]), 6)
            self.assertEqual(set(cmd.urdf_groups.keys()), {"torso", "left", "right"})

            traj_cmd = ctrl.step(mode="trajectory", waypoints=[targets])
            self.assertTrue(traj_cmd.success)
            self.assertEqual(set(traj_cmd.trajectory[-1].driver_groups.keys()), {"torso", "left", "right"})

    def test_underactuated_and_mixed_chain_all_control_modes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            scara_urdf = tmp / "scara.urdf"
            arm5_urdf = tmp / "arm5.urdf"
            mobile_urdf = tmp / "mobile.urdf"
            _write_scara_4dof_urdf(scara_urdf)
            _write_arm_5dof_urdf(arm5_urdf)
            _write_mobile_prismatic_8dof_urdf(mobile_urdf)

            # 4-DoF SCARA (position_yaw) across all 4 control modes.
            p_scara = infer_profile_from_urdf(scara_urdf)
            c_scara = p_scara.create_controller()
            ee_s = c_scara.robot_config.end_effectors[0].name
            q_s0 = np.array([0.4, -0.5, 0.0, 0.2], dtype=float)
            c_scara.reset(q_s0)
            q_s1 = np.array([0.55, -0.35, 0.06, 0.45], dtype=float)
            t_scara = c_scara.kinematics.forward_kinematics(q_s1)
            for mode in (ControlMode.POSITION, ControlMode.VELOCITY, ControlMode.DELTA_POSITION):
                c_scara.reset(q_s0)
                cmd = c_scara.step(mode=mode, targets=t_scara)
                self.assertTrue(cmd.success, msg=f"SCARA {mode}: {cmd.message}")
            c_scara.reset(q_s0)
            traj_s = c_scara.step(mode=ControlMode.TRAJECTORY, waypoints=[t_scara])
            self.assertTrue(traj_s.success, msg=traj_s.message)
            reached_s = c_scara.kinematics.forward_kinematics(traj_s.trajectory[-1].q)[ee_s]
            self.assertLess(float(np.linalg.norm(reached_s.position - t_scara[ee_s].position)), 1e-3)

            # 5-DoF arm (axis_free) must be invariant to arbitrary spin around tool-Z.
            p_arm5 = infer_profile_from_urdf(arm5_urdf)
            c_arm5 = p_arm5.create_controller()
            ee_5 = c_arm5.robot_config.end_effectors[0].name
            q_50 = np.array([0.2, 0.4, -0.6, 0.3, 0.1], dtype=float)
            c_arm5.reset(q_50)
            q_51 = np.array([0.35, 0.35, -0.5, 0.25, -0.1], dtype=float)
            base_pose = c_arm5.kinematics.forward_kinematics(q_51)[ee_5]
            r_spin = np.array([[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]], dtype=float)
            spun_pose = Pose(position=base_pose.position, rotation=base_pose.rotation @ r_spin)

            # Velocity servoing twist for spun_pose vs base_pose must be identical,
            # both without and with custom task_weights alongside task_mode="axis_free".
            tw_base = c_arm5._pose_error_twists({ee_5: base_pose}, q_50, None)[ee_5]
            tw_spun = c_arm5._pose_error_twists({ee_5: spun_pose}, q_50, None)[ee_5]
            np.testing.assert_allclose(tw_base.linear_m_s, tw_spun.linear_m_s, atol=1e-12)
            np.testing.assert_allclose(tw_base.angular_rad_s, tw_spun.angular_rad_s, atol=1e-12)

            w5 = (1.0, 1.0, 1.0, 0.5, 0.5, 0.0)
            tw_base_w = c_arm5._pose_error_twists(
                {ee_5: base_pose}, q_50, None, task_mode_override="axis_free", task_weights_override=w5
            )[ee_5]
            tw_spun_w = c_arm5._pose_error_twists(
                {ee_5: spun_pose}, q_50, None, task_mode_override="axis_free", task_weights_override=w5
            )[ee_5]
            np.testing.assert_allclose(tw_base_w.linear_m_s, tw_spun_w.linear_m_s, atol=1e-12)
            np.testing.assert_allclose(tw_base_w.angular_rad_s, tw_spun_w.angular_rad_s, atol=1e-12)
            np.testing.assert_allclose(tw_base_w.angular_rad_s, tw_base.angular_rad_s, atol=1e-12)

            v_cmd = c_arm5.step(mode="velocity", targets={ee_5: spun_pose}, task_mode="axis_free", task_weights=w5)
            self.assertTrue(v_cmd.success, msg=v_cmd.message)
            p_cmd = c_arm5.step(mode="position", targets={ee_5: spun_pose})
            self.assertTrue(p_cmd.success, msg=p_cmd.message)

            # 8-DoF mobile prismatic + revolute: separate max_step_m and max_step_rad.
            mob_spec = RobotControlSpec(
                control_dt=0.02,
                angle_unit="deg",
                linear_unit="mm",
                max_step_m=0.01,
                max_step_rad=0.05,
                joint_groups={"base": ("base_x", "base_z"), "arm": ("arm_j1", "arm_j2", "arm_j3", "arm_j4", "arm_j5", "arm_j6")},
            )
            p_mob = make_mobile_manipulator_profile(mobile_urdf, ee_frame="tcp", ee_name="arm", control_spec=mob_spec)
            c_mob = p_mob.create_controller()
            q_m0 = np.array([0.0, 0.2, 0.1, 0.3, -0.5, 0.2, 0.4, -0.2], dtype=float)
            c_mob.reset(q_m0)
            q_m1 = q_m0 + np.array([0.25, 0.15, 0.3, -0.2, 0.15, -0.1, 0.1, 0.15], dtype=float)
            m_cmd = c_mob.step(mode="position", targets=c_mob.kinematics.forward_kinematics(q_m1))
            self.assertTrue(m_cmd.success)
            self.assertLessEqual(abs(m_cmd.joint_deltas["base_x"]), 0.01 + 1e-12)
            self.assertLessEqual(abs(m_cmd.joint_deltas["base_z"]), 0.01 + 1e-12)
            self.assertLessEqual(abs(m_cmd.joint_deltas["arm_j1"]), 0.05 + 1e-12)

    def test_delta_from_twists_driver_feedback_and_calibration_mismatch(self) -> None:
        self.assertIn("axis_free", TASK_MODES)
        self.assertIn("position_yaw", TASK_MODES)
        ch = JointChannelSpec(urdf_name="j1", driver_name="m1", motor_id=7, sign=-1.0, zero_offset=0.1, is_revolute=True, unit="deg")
        self.assertAlmostEqual(ch.unit_scale, 180.0 / math.pi, places=9)

        cfg = _redundant_arm_config()
        kin = RobotKinematics(cfg)
        spec = RobotControlSpec(
            control_dt=0.02,
            angle_unit="deg",
            motor_ids={jn: 10 + i for i, jn in enumerate(kin.active_joint_names)},
            joint_signs={"joint_3": -1.0},
            joint_offsets={"joint_1": 0.04},
        )
        ctrl = UniversalIKController(
            cfg,
            velocity_config=VelocityIKConfig(
                joint_velocity_scale=0.5,
                horizon_s=0.1,
                max_joint_acc=8.0,
                dt=0.02,
                limit_mode="qp",
            ),
            control_spec=spec,
            kinematics=kin,
        )
        drv_init = ctrl.to_driver_positions(kin.nominal_q)
        ctrl.reset(drv_init, from_driver=True)
        np.testing.assert_allclose(ctrl.state_q, kin.nominal_q, atol=1e-10)

        # Delta-position from Cartesian twist with driver-unit measured state feedback.
        drv_by_motor = {10 + i: drv_init[i] for i in range(kin.nq)}
        d_cmd = ctrl.step(
            mode="delta_position",
            twists={"left": Twist(linear_m_s=(0.04, 0.0, 0.0), frame="base")},
            q_measured_driver=drv_by_motor,
        )
        self.assertTrue(d_cmd.success)
        self.assertEqual(d_cmd.mode, ControlMode.DELTA_POSITION)
        self.assertGreater(float(np.linalg.norm(d_cmd.dq)), 1e-5)

        # Calibration fingerprint mismatch must raise ValueError.
        bad_cal = CalibrationProfile(
            robot_name="wrong_robot",
            config_fingerprint="0000000000000000",
            arms={
                "left": ArmCalibration(
                    ee_name="left",
                    joint_names=kin.active_joint_names,
                    joint_offsets=np.zeros(kin.nq),
                    tool_translation=np.zeros(3),
                    tool_rotvec=np.zeros(3),
                )
            },
        )
        with self.assertRaises(ValueError):
            UniversalIKController(cfg, calibration=bad_cal, kinematics=kin)


class RobotProfileTests(unittest.TestCase):
    def test_infer_profile_across_morphologies(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            scara_urdf = tmp / "scara.urdf"
            arm5_urdf = tmp / "arm5.urdf"
            cobot6_urdf = tmp / "cobot6.urdf"
            mobile_urdf = tmp / "mobile.urdf"
            dual_ind_urdf = tmp / "dual_ind.urdf"
            dual_waist_urdf = tmp / "dual_waist.urdf"

            _write_scara_4dof_urdf(scara_urdf)
            _write_arm_5dof_urdf(arm5_urdf)
            _write_cobot_6dof_urdf(cobot6_urdf)
            _write_mobile_prismatic_8dof_urdf(mobile_urdf)
            _write_dual_arm_urdf(dual_ind_urdf, with_waist=False)
            _write_dual_arm_urdf(dual_waist_urdf, with_waist=True)

            p_scara = infer_profile_from_urdf(scara_urdf)
            self.assertEqual(p_scara.morphology, "scara_4dof")
            self.assertEqual(p_scara.task_mode, "position_yaw")

            p_arm5 = infer_profile_from_urdf(arm5_urdf)
            self.assertEqual(p_arm5.morphology, "arm_5dof")
            self.assertEqual(p_arm5.task_mode, "axis_free")

            p_cobot = infer_profile_from_urdf(cobot6_urdf)
            self.assertEqual(p_cobot.morphology, "cobot_6dof")
            self.assertEqual(p_cobot.task_mode, "pose")

            p_red7 = infer_profile_from_urdf(Path(__file__).parent / "fixtures" / "redundant_arm.urdf")
            self.assertEqual(p_red7.morphology, "redundant_7dof")
            self.assertEqual(p_red7.task_mode, "pose")

            p_mob = infer_profile_from_urdf(mobile_urdf)
            self.assertEqual(p_mob.morphology, "mobile_manipulator")
            self.assertEqual(set(p_mob.control_spec.joint_groups.keys()), {"base", "arm"})

            p_dual_ind = infer_profile_from_urdf(dual_ind_urdf)
            self.assertEqual(p_dual_ind.morphology, "dual_arm_independent")
            self.assertNotIn("torso", p_dual_ind.control_spec.joint_groups)

            p_dual_waist = infer_profile_from_urdf(dual_waist_urdf)
            self.assertEqual(p_dual_waist.morphology, "dual_arm_waist_coupled")
            self.assertIn("torso", p_dual_waist.control_spec.joint_groups)

    def test_preset_builders_and_json_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cobot_urdf = tmp / "cobot.urdf"
            mobile_urdf = tmp / "mobile.urdf"
            _write_cobot_6dof_urdf(cobot_urdf)
            _write_mobile_prismatic_8dof_urdf(mobile_urdf)

            custom_spec = RobotControlSpec(
                default_mode=ControlMode.DELTA_POSITION,
                control_dt=0.01,
                angle_unit="deg",
                motor_ids={"j1": 1, "j2": 2, "j3": 3, "j4": 4, "j5": 5, "j6": 6},
                joint_signs={"j3": -1.0},
                joint_offsets={"j1": 0.12},
                max_step_rad=0.08,
            )
            p6 = make_6dof_cobot_profile(
                cobot_urdf,
                name="my_xarm6",
                ee_frame="tool0",
                ee_name="arm",
                tool_offset=Pose(np.array([0.0, 0.0, 0.05]), np.eye(3)),
                control_spec=custom_spec,
            )
            json_path = tmp / "profiles" / "my_xarm6.json"
            p6.save_json(json_path)
            loaded = RobotProfile.from_json(json_path)

            self.assertEqual(loaded.name, "my_xarm6")
            self.assertEqual(loaded.morphology, "cobot_6dof")
            self.assertEqual(loaded.control_spec.default_mode, ControlMode.DELTA_POSITION)
            self.assertEqual(loaded.control_spec.angle_unit, "deg")
            self.assertEqual(loaded.control_spec.motor_ids, custom_spec.motor_ids)
            self.assertEqual(loaded.control_spec.joint_signs, {"j3": -1.0})
            self.assertAlmostEqual(loaded.control_spec.joint_offsets["j1"], 0.12)
            self.assertTrue(loaded.position_config.wrap_full_turn_joints)

            ctrl = loaded.create_controller()
            q_t = ctrl.kinematics.nominal_q.copy()
            q_t[0] += 0.15
            q_t[2] -= 0.10
            target = ctrl.kinematics.forward_kinematics(q_t)
            cmd = ctrl.step(targets=target)
            self.assertTrue(cmd.success)
            self.assertEqual(cmd.mode, ControlMode.DELTA_POSITION)

            p7 = make_7dof_redundant_profile(
                Path(__file__).parent / "fixtures" / "redundant_arm.urdf",
                ee_frame="tcp",
                ee_name="arm",
            )
            self.assertEqual(p7.morphology, "redundant_7dof")
            self.assertGreater(p7.velocity_config.posture_gain, 0.0)

            pm = make_mobile_manipulator_profile(mobile_urdf, ee_frame="tcp", ee_name="arm")
            self.assertEqual(pm.morphology, "mobile_manipulator")
            self.assertEqual(pm.control_spec.joint_groups["base"], ("base_x", "base_z"))
            pm_ctrl = pm.create_controller()
            q_m = pm_ctrl.kinematics.nominal_q.copy()
            q_m[0] += 0.25
            q_m[1] += 0.15
            q_m[3] += 0.20
            m_cmd = pm_ctrl.step(mode="position", targets=pm_ctrl.kinematics.forward_kinematics(q_m))
            self.assertTrue(m_cmd.success)


if __name__ == "__main__":
    unittest.main()
