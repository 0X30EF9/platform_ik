import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pinocchio as pin

from ik import (
    EndEffectorConfig,
    GeneralPositionIK,
    GeneralVelocityIK,
    LineTrackingConfig,
    Pose,
    RobotConfig,
    Twist,
    VelocityIKConfig,
    leju_dual_arm_config,
)


URDF_DIR = Path(__file__).resolve().parents[1] / "ik" / "urdf"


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

    def test_qp_velocity_ik_avoids_limit_lockup_using_redundant_dof(self):
        cfg = leju_dual_arm_config(URDF_DIR / "biped_s45.urdf", use_urdf_tcp=True)
        qp_solver = GeneralVelocityIK(
            cfg,
            VelocityIKConfig(joint_velocity_scale=0.1, horizon_s=0.1, limit_mode="qp"),
        )
        scale_solver = GeneralVelocityIK(
            cfg,
            VelocityIKConfig(joint_velocity_scale=0.1, horizon_s=0.1, limit_mode="scale"),
        )

        # Pin zarm_l7_joint to its exact upper limit so distance == 0.
        positions = qp_solver.kinematics.q_to_dict(qp_solver.kinematics.nominal_q)
        positions.update(
            zarm_l1_joint=-0.55,
            zarm_l2_joint=0.30,
            zarm_l3_joint=0.25,
            zarm_l4_joint=-1.10,
            zarm_l5_joint=-0.30,
            zarm_l6_joint=0.20,
        )
        l7_idx = qp_solver.kinematics.joint_q_indices["zarm_l7_joint"]
        upper_l7 = float(qp_solver.kinematics.upper_limits[l7_idx])
        positions["zarm_l7_joint"] = upper_l7

        # Construct a twist produced purely by moving zarm_l7_joint upward (into its blocked limit).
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
        self.assertLessEqual(res_qp.joint_velocities_rad_s["zarm_l7_joint"], 1e-9)

        # Verify finite-difference TCP twist of QP output matches requested twist.
        dq = np.array([res_qp.joint_velocities_rad_s.get(n, 0.0) for n in qp_solver.kinematics.active_joint_names])
        p_a = qp_solver.kinematics.forward_kinematics(q0 - dt * dq)["left"]
        p_b = qp_solver.kinematics.forward_kinematics(q0 + dt * dq)["left"]
        lin_ach = (p_b.position - p_a.position) / (2 * dt)
        ang_ach = pin.log3(p_b.rotation @ p_a.rotation.T) / (2 * dt)
        np.testing.assert_allclose(lin_ach, lin, rtol=0.03, atol=2e-4)
        np.testing.assert_allclose(ang_ach, ang, rtol=0.03, atol=2e-4)

    def test_limit_tolerance_clamps_small_encoder_noise_and_rejects_large_violation(self):
        cfg = leju_dual_arm_config(URDF_DIR / "biped_s45.urdf", use_urdf_tcp=True)
        solver = GeneralVelocityIK(cfg, VelocityIKConfig(limit_tolerance=1e-3))

        positions = solver.kinematics.q_to_dict(solver.kinematics.nominal_q)
        l7_idx = solver.kinematics.joint_q_indices["zarm_l7_joint"]
        upper_l7 = float(solver.kinematics.upper_limits[l7_idx])

        # Small encoder noise (+5e-4 rad) should clamp cleanly.
        positions["zarm_l7_joint"] = upper_l7 + 5e-4
        res = solver.solve(positions, {"left": Twist((0.0, 0.0, 0.02))})
        self.assertTrue(res.success, res.message)

        # Large out-of-bounds value (+0.05 rad) must still raise ValueError.
        positions["zarm_l7_joint"] = upper_l7 + 0.05
        with self.assertRaises(ValueError):
            solver.solve(positions, {"left": Twist((0.0, 0.0, 0.02))})

    def test_line_hold_when_stopped_corrects_drift(self):
        cfg = leju_dual_arm_config(URDF_DIR / "biped_s45.urdf", use_urdf_tcp=True)
        solver = GeneralVelocityIK(
            cfg,
            VelocityIKConfig(),
            LineTrackingConfig(hold_when_stopped=True),
        )
        positions = solver.kinematics.q_to_dict(solver.kinematics.nominal_q)
        line = solver.start_line(positions, "left", (1.0, 0.0, 0.0), frame="base")

        perturbed = dict(positions)
        perturbed["zarm_l1_joint"] += 0.02
        hold_twist = solver.line_twist(perturbed, line, speed_m_s=0.0)
        self.assertGreater(float(np.linalg.norm(hold_twist.linear_m_s)), 1e-4)
        self.assertGreater(float(np.linalg.norm(hold_twist.angular_rad_s)), 1e-4)

    def test_nullspace_diversity_and_validator_recovery_on_redundant_arm(self):
        cfg = leju_dual_arm_config(URDF_DIR / "biped_s45.urdf", use_urdf_tcp=True)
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
        roll_idx = solver.kinematics.joint_q_indices["zarm_l2_joint"]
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


if __name__ == "__main__":
    unittest.main()
