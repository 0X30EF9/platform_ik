import tempfile
import unittest
from pathlib import Path

import numpy as np
import pinocchio as pin

from ik.leju_lb_velocity_ik import LJArmVelocityIK, Twist


URDF_DIR = Path(__file__).resolve().parents[1] / "ik" / "urdf"
TCP = {"left": "zarm_l7_end_effector", "right": "zarm_r7_end_effector"}
ARM_JOINTS = {
    side: tuple(f"zarm_{side[0]}{index}_joint" for index in range(1, 8))
    for side in TCP
}


class Kinematics:
    """Independent URDF forward kinematics used to check output velocities."""

    def __init__(self, revision):
        self.path = URDF_DIR / f"biped_{revision}.urdf"
        self.model = pin.buildModelFromUrdf(str(self.path))
        self.data = self.model.createData()
        self.ids = {
            self.model.names[index]: self.model.joints[index]
            for index in range(1, self.model.njoints)
            if self.model.joints[index].nq
        }

    def seed(self):
        positions = {name: 0.0 for name in self.ids}
        for side, values in (
            ("left", (-0.60, 0.32, 0.29, -1.10, -0.35, 0.28, -0.30)),
            ("right", (-0.55, -0.35, -0.22, -1.15, 0.33, -0.29, 0.32)),
        ):
            positions.update(zip(ARM_JOINTS[side], values))
        positions.update(leg_l4_joint=0.12, leg_r4_joint=0.18, zhead_1_joint=0.22)
        return positions

    def pose(self, positions, side):
        q = pin.neutral(self.model)
        for name, value in positions.items():
            q[self.ids[name].idx_q] = value
        pin.framesForwardKinematics(self.model, self.data, q)
        base = self.data.oMf[self.model.getFrameId("base_link")]
        tool = self.data.oMf[self.model.getFrameId(TCP[side])]
        pose = base.inverse() * tool
        return pose.translation.copy(), pose.rotation.copy()

    def derivative(self, positions, velocities, side, frame):
        dt = 1e-5
        before = {
            name: value - dt * velocities.get(name, 0.0)
            for name, value in positions.items()
        }
        after = {
            name: value + dt * velocities.get(name, 0.0)
            for name, value in positions.items()
        }
        p_before, r_before = self.pose(before, side)
        p_after, r_after = self.pose(after, side)
        linear = (p_after - p_before) / (2 * dt)
        angular = pin.log3(r_after @ r_before.T) / (2 * dt)
        if frame == "tool":
            _, rotation = self.pose(positions, side)
            linear, angular = rotation.T @ linear, rotation.T @ angular
        return linear, angular


class VelocityIKTests(unittest.TestCase):
    def setUp(self):
        self.kinematics = Kinematics("s45")
        self.positions = self.kinematics.seed()
        self.solver = LJArmVelocityIK()

    def check_twist(self, kinematics, positions, result, side, twist):
        linear, angular = kinematics.derivative(
            positions, result.joint_velocities_rad_s, side, twist.frame
        )
        np.testing.assert_allclose(
            linear, result.scale * np.asarray(twist.linear_m_s), rtol=0.03, atol=2e-4
        )
        np.testing.assert_allclose(
            angular, result.scale * np.asarray(twist.angular_rad_s), rtol=0.03, atol=2e-4
        )

    def test_s45_and_s43_follow_base_and_tool_twists_at_the_tcp(self):
        for revision in ("s45", "s43"):
            kinematics = Kinematics(revision)
            solver = LJArmVelocityIK(kinematics.path)
            positions = kinematics.seed()
            self.assertEqual(set(solver.required_joint_names), set(positions))
            for side, frame in (("left", "base"), ("right", "tool")):
                with self.subTest(revision=revision, side=side, frame=frame):
                    target = Twist((0.021, -0.014, 0.017), (0.04, 0.07, -0.03), frame)
                    result = solver.solve_velocity(positions, **{side: target})
                    self.assertTrue(result.success, result.message)
                    self.assertAlmostEqual(result.scale, 1.0)
                    self.assertEqual(set(result.joint_velocities_rad_s), set(ARM_JOINTS[side]))
                    self.check_twist(kinematics, positions, result, side, target)

    def test_both_arms_share_one_velocity_limit_scale(self):
        velocity_scale = 0.002
        solver = LJArmVelocityIK(self.kinematics.path, joint_velocity_scale=velocity_scale)
        left = Twist((0.23, -0.14, 0.17), (0.20, 0.18, 0.16))
        right = Twist((0.004, 0.003, -0.002), frame="tool")
        right_only = solver.solve_velocity(self.positions, right=right)
        self.assertTrue(right_only.success, right_only.message)
        self.assertAlmostEqual(right_only.scale, 1.0)

        together = solver.solve_velocity(self.positions, left=left, right=right)
        self.assertTrue(together.success, together.message)
        self.assertGreater(together.scale, 0.0)
        self.assertLess(together.scale, 0.95)
        both_arms = ARM_JOINTS["left"] + ARM_JOINTS["right"]
        self.assertEqual(set(together.joint_velocities_rad_s), set(both_arms))
        for name, speed in together.joint_velocities_rad_s.items():
            index = self.kinematics.ids[name].idx_v
            upper = self.kinematics.model.velocityLimit[index] * velocity_scale
            self.assertLessEqual(abs(speed), upper + 1e-10)
        self.check_twist(self.kinematics, self.positions, together, "left", left)
        self.check_twist(self.kinematics, self.positions, together, "right", right)
        np.testing.assert_allclose(
            [together.joint_velocities_rad_s[name] for name in ARM_JOINTS["right"]],
            [together.scale * right_only.joint_velocities_rad_s[name] for name in ARM_JOINTS["right"]],
            rtol=5e-3, atol=1e-7,
        )

    def test_position_limit_slows_one_twist_without_changing_direction(self):
        name = ARM_JOINTS["left"][-1]
        index = self.kinematics.ids[name].idx_q
        limit = float(self.kinematics.model.upperPositionLimit[index])
        positions = {**self.positions, name: limit - 1e-4}
        linear, angular = self.kinematics.derivative(positions, {name: 0.25}, "left", "base")
        target = Twist(tuple(linear), tuple(angular))
        result = self.solver.solve_velocity(positions, left=target)
        self.assertTrue(result.success, result.message)
        self.assertGreater(result.scale, 0.0)
        self.assertLess(result.scale, 0.95)
        self.assertAlmostEqual(positions[name] + 0.1 * result.joint_velocities_rad_s[name], limit, places=8)
        self.check_twist(self.kinematics, positions, result, "left", target)

    def test_line_from_tool_axis_holds_position_direction_and_orientation(self):
        origin, orientation = self.kinematics.pose(self.positions, "left")
        direction = orientation[:, 1]
        line = self.solver.start_line(self.positions, "left", (0.0, 2.0, 0.0), frame="tool")
        initial = self.solver.line_twist(self.positions, line, 0.03)
        initial_linear = np.asarray(initial.linear_m_s)
        if initial.frame == "tool":
            initial_linear = orientation @ initial_linear
        np.testing.assert_allclose(initial_linear, 0.03 * direction, atol=1e-10)
        np.testing.assert_allclose(initial.angular_rad_s, (0.0, 0.0, 0.0), atol=1e-10)

        perturbed = {**self.positions, "zarm_l1_joint": self.positions["zarm_l1_joint"] + 0.015}
        position, rotation = self.kinematics.pose(perturbed, "left")
        displacement = position - origin
        cross_track = displacement - direction * (direction @ displacement)
        corrected = self.solver.line_twist(perturbed, line, 0.03)
        linear, angular = np.asarray(corrected.linear_m_s), np.asarray(corrected.angular_rad_s)
        if corrected.frame == "tool":
            linear, angular = rotation @ linear, rotation @ angular
        self.assertGreater(np.linalg.norm(cross_track), 1e-4)
        self.assertGreater(linear @ direction, 0.0)
        self.assertLess(linear @ cross_track, 0.0)
        self.assertGreater(angular @ pin.log3(orientation @ rotation.T), 0.0)

        positions = self.positions.copy()
        for _ in range(40):
            twist = self.solver.line_twist(positions, line, 0.03)
            result = self.solver.solve_velocity(positions, left=twist)
            self.assertTrue(result.success, result.message)
            for name, speed in result.joint_velocities_rad_s.items():
                positions[name] += 0.01 * speed
        position, rotation = self.kinematics.pose(positions, "left")
        delta = position - origin
        self.assertGreater(delta @ direction, 0.011)
        self.assertLess(np.linalg.norm(delta - direction * (delta @ direction)), 1e-4)
        self.assertLess(np.linalg.norm(pin.log3(rotation @ orientation.T)), 1e-3)

    def test_singular_model_returns_zero_for_an_unreachable_twist(self):
        # Each joint rotates about the same axis and TCP, so linear motion is impossible.
        elements = ['<robot name="singular_arms"><link name="base_link"/>']
        for side, joints in ARM_JOINTS.items():
            parent = "base_link"
            for name in joints:
                child = name.replace("_joint", "_link")
                elements.append(
                    f'<link name="{child}"/><joint name="{name}" type="revolute">'
                    f'<parent link="{parent}"/><child link="{child}"/><axis xyz="0 0 1"/>'
                    '<limit lower="-2" upper="2" effort="1" velocity="1"/></joint>'
                )
                parent = child
            elements.append(
                f'<link name="{TCP[side]}"/><joint name="{TCP[side]}_joint" type="fixed">'
                f'<parent link="{parent}"/><child link="{TCP[side]}"/></joint>'
            )
        elements.append("</robot>")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "singular.urdf"
            path.write_text("".join(elements), encoding="utf-8")
            solver = LJArmVelocityIK(path)
            positions = dict.fromkeys(solver.required_joint_names, 0.0)
            zero = solver.solve_velocity(positions, left=Twist())
            self.assertTrue(zero.success, zero.message)
            self.assertEqual(zero.joint_velocities_rad_s, dict.fromkeys(ARM_JOINTS["left"], 0.0))
            unreachable = solver.solve_velocity(
                positions, left=Twist((0.03, 0.0, 0.0)), right=Twist(angular_rad_s=(0.0, 0.0, 0.1))
            )
            self.assertFalse(unreachable.success)
            self.assertEqual(
                unreachable.joint_velocities_rad_s,
                dict.fromkeys(ARM_JOINTS["left"] + ARM_JOINTS["right"], 0.0),
            )

    def test_rejects_missing_joint_and_nonfinite_twist(self):
        incomplete = self.positions.copy()
        del incomplete["zarm_l4_joint"]
        with self.assertRaises(ValueError):
            self.solver.solve_velocity(incomplete, left=Twist())
        with self.assertRaises(ValueError):
            self.solver.solve_velocity(self.positions, left=Twist((float("nan"), 0.0, 0.0)))


if __name__ == "__main__":
    unittest.main()
