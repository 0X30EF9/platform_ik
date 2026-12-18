from pathlib import Path
import unittest

import numpy as np
import pinocchio as pin

from ik import GeneralPositionIK, Pose, RobotConfig


class GenericPositionTests(unittest.TestCase):
    def setUp(self):
        config = RobotConfig.from_json(Path(__file__).parent / "fixtures" / "redundant_arm.json")
        self.solver = GeneralPositionIK(config)

    def test_reachable_fk_pairs(self):
        rng = np.random.default_rng(2026)
        kin = self.solver.kinematics
        low, high = kin.lower_limits, kin.upper_limits
        for _ in range(20):
            q = rng.uniform(0.6 * low, 0.6 * high)
            pose = self.solver.forward_kinematics(q)["left"]
            result = self.solver.solve({"left": pose.to_matrix()}, q_init=q + rng.uniform(-.1, .1, 7))
            self.assertTrue(result.success, result.message)
            self.assertTrue(np.all(result.q <= high) and np.all(result.q >= low))
            actual = self.solver.forward_kinematics(result.q)["left"]
            self.assertLess(np.linalg.norm(actual.position - pose.position), 1e-4)
            self.assertLess(np.linalg.norm(pin.log3(actual.rotation @ pose.rotation.T)), 1e-4)

    def test_orientation_reversal(self):
        q = self.solver.kinematics.nominal_q.copy()
        q[-1] = np.pi / 2
        pose = self.solver.forward_kinematics(q)["left"]
        q[-1] *= -1
        result = self.solver.solve({"left": {"pos": pose.position, "quat": 2 * pose.to_quat()}}, q_init=q)
        self.assertTrue(result.success, result.message)
        self.assertLess(result.max_orientation_error, 1e-4)

    def test_unreachable_and_malformed(self):
        self.assertFalse(self.solver.solve({"left": Pose.from_rpy(0, 0, 0, x=10, y=0, z=0)}).success)
        with self.assertRaises(ValueError):
            Pose.from_pos_quat([0, 0, 0], [0, 0, 0, 0])
