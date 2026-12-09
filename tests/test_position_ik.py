import time
import unittest
from pathlib import Path

import numpy as np
import pinocchio as pin

from ik import (
    GeneralPositionIK,
    Pose,
    PositionIKConfig,
    leju_dual_arm_config,
)
from ik.adapters.kuavo_ros import KuavoROSController
from ik.leju_lb_ik import LJArmIK, euler_to_homomat, euler_to_quaternion


URDF_DIR = Path(__file__).resolve().parents[1] / "ik" / "urdf"


class PositionIKTests(unittest.TestCase):
    def setUp(self):
        self.cfg = leju_dual_arm_config(URDF_DIR / "biped_s45.urdf", use_urdf_tcp=True)
        self.solver = GeneralPositionIK(self.cfg)

    def test_converges_on_random_reachable_fk_targets_and_fast(self):
        rng = np.random.default_rng(2026)
        kin = self.solver.kinematics
        low = kin.lower_limits
        high = kin.upper_limits

        times_ms = []
        for _ in range(15):
            q_true = low + rng.uniform(0.18, 0.82, size=kin.nq) * (high - low)
            targets = self.solver.forward_kinematics(q_true)
            q_seed = np.clip(q_true + rng.uniform(-0.35, 0.35, size=kin.nq), low, high)

            t0 = time.perf_counter()
            res = self.solver.solve(targets, q_init=q_seed)
            times_ms.append((time.perf_counter() - t0) * 1000.0)

            self.assertTrue(res.success, res.message)
            self.assertLess(res.max_position_error, 1e-4)
            self.assertLess(res.max_orientation_error, 1e-4)
            self.assertTrue(np.all(res.q >= low - 1e-9))
            self.assertTrue(np.all(res.q <= high + 1e-9))

            # Independent FK verification
            fk = self.solver.forward_kinematics(res.q)
            for side in ("left", "right"):
                pos_err = float(np.linalg.norm(fk[side].position - targets[side].position))
                ori_err = float(np.linalg.norm(pin.log3(targets[side].rotation @ fk[side].rotation.T)))
                self.assertLess(pos_err, 1e-4)
                self.assertLess(ori_err, 1e-4)

        avg_ms = float(np.mean(times_ms))
        self.assertLess(avg_ms, 20.0, f"expected fast LM solve, got avg {avg_ms:.2f} ms")

    def test_supports_s43_s45_and_s48_dexterous_hand_auto_lock(self):
        for rev in ("s43", "s45", "s48"):
            with self.subTest(revision=rev):
                cfg = leju_dual_arm_config(URDF_DIR / f"biped_{rev}.urdf", use_urdf_tcp=True)
                solver = GeneralPositionIK(cfg)
                # Even on biped_s48 (which has 20+ dexterous hand revolute joints),
                # whitelist reduction keeps exactly the 14 dual-arm DOFs.
                self.assertEqual(solver.nq, 14)
                self.assertEqual(solver.kinematics.ee_groups, (("left",), ("right",)))

                q_target = solver.kinematics.nominal_q.copy()
                q_target[0] -= 0.25
                q_target[7] -= 0.20
                targets = solver.forward_kinematics(q_target)
                res = solver.solve(targets)
                self.assertTrue(res.success, res.message)
                self.assertLess(res.max_position_error, 1e-4)
                self.assertLess(res.max_orientation_error, 1e-4)

    def test_accepts_matrix_se3_and_unnormalized_quaternion(self):
        q_true = self.solver.kinematics.nominal_q.copy()
        q_true[0] -= 0.3
        q_true[3] -= 0.25
        q_true[7] -= 0.25
        q_true[10] -= 0.2
        fk = self.solver.forward_kinematics(q_true)

        # Intentionally pass a scaled (unnormalized) quaternion to test auto-normalization.
        unnorm_quat = fk["right"].to_quat() * 2.5
        res = self.solver.solve(
            {
                "left": fk["left"].to_matrix(),
                "right": {"pos": fk["right"].position, "quat": unnorm_quat},
            }
        )
        self.assertTrue(res.success, res.message)
        self.assertLess(res.max_position_error, 1e-4)
        self.assertLess(res.max_orientation_error, 1e-4)

        with self.assertRaises(ValueError):
            Pose.from_pos_quat([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0])

    def test_handles_180_degree_initial_orientation_error_without_singularity(self):
        # Construct a physically reachable pair whose TCP orientations are ~180 deg apart
        # by flipping forearm yaw (zarm_l5_joint) from -90 deg to +90 deg.
        q_init = self.solver.kinematics.nominal_q.copy()
        q_init[4] = -np.pi / 2 + 1e-4
        q_goal = q_init.copy()
        q_goal[4] = np.pi / 2 - 1e-4

        fk_init = self.solver.forward_kinematics(q_init)["left"]
        fk_goal = self.solver.forward_kinematics(q_goal)["left"]
        init_angle = float(np.linalg.norm(pin.log3(fk_goal.rotation @ fk_init.rotation.T)))
        self.assertGreater(init_angle, np.radians(179.0))

        res = self.solver.solve({"left": fk_goal}, q_init=q_init, max_restarts=0)
        self.assertTrue(res.success, res.message)
        self.assertTrue(np.isfinite(res.q).all())
        self.assertLess(res.position_errors["left"], 1e-4)
        self.assertLess(res.orientation_errors["left"], 1e-4)

    def test_unreachable_left_reports_failure_without_corrupting_right(self):
        q_true = self.solver.kinematics.nominal_q.copy()
        fk = self.solver.forward_kinematics(q_true)
        impossible_left = Pose(np.array([3.0, 3.0, 3.0]), fk["left"].rotation)

        res = self.solver.solve({"left": impossible_left, "right": fk["right"]})
        self.assertFalse(res.success)
        self.assertGreater(res.position_errors["left"], 1.0)
        self.assertLess(res.position_errors["right"], 1e-4)
        self.assertLess(res.orientation_errors["right"], 1e-4)

    def test_max_step_rad_limits_single_step_joint_jump(self):
        q_init = self.solver.kinematics.nominal_q.copy()
        q_far = q_init.copy()
        q_far[0] -= 0.6
        q_far[3] -= 0.4
        targets = self.solver.forward_kinematics(q_far)

        res = self.solver.solve({"left": targets["left"]}, q_init=q_init, max_step_rad=0.15)
        self.assertLessEqual(float(np.max(np.abs(res.q - q_init))), 0.15 + 1e-9)

    def test_backward_compatible_ljarm_ik_and_ros_safety_guard(self):
        arm = LJArmIK(use_urdf_tcp=True)
        left_mat = euler_to_homomat(0, -90, 0, x=0.30, y=0.25, z=0.20)
        right_mat = euler_to_homomat(0, -90, 0, x=0.30, y=-0.25, z=0.20)
        q_sol = arm.solve_ik(left_mat, right_mat)
        self.assertIsNotNone(arm.last_result)
        self.assertTrue(arm.last_result.success, arm.last_result.message)
        self.assertEqual(arm.get_arm_q(q_sol, "l").shape, (7,))
        self.assertEqual(arm.get_arm_q(q_sol, "r").shape, (7,))

        # Quaternion helper round-trip
        quat = euler_to_quaternion(15.0, -30.0, 45.0, degrees=True)
        mat = euler_to_homomat(15.0, -30.0, 45.0, degrees=True)
        np.testing.assert_allclose(arm.quat_to_rot_np(quat), mat[:3, :3], atol=1e-10)

        # KuavoROSController can be constructed offline (no roslibpy required) and
        # refuses to publish when last_result failed.
        ctrl = KuavoROSController(connect=False)
        ctrl.client = object()
        ctrl._publisher = object()
        ctrl.solve_ik(
            Pose(np.array([5.0, 5.0, 5.0]), np.eye(3)),
            right_mat,
        )
        self.assertFalse(ctrl.last_result.success)
        with self.assertRaises(RuntimeError):
            ctrl.publish_arm_joints(np.zeros(7), np.zeros(7))


if __name__ == "__main__":
    unittest.main()
