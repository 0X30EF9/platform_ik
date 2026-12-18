"""Verify the two original teleop modes using local symbolic IK and synthetic IDs."""

import unittest

import numpy as np

from ik.tiangong.refine import HOME, FullFK, TiangongIK
from ik.tiangong.teleop_ik_types import TeleopIKConfig, TeleopIKInput
from ik.tiangong.teleop_ik_ubtech_casadi import ARM_JOINT_NAMES, OfficialTiangong2ProIK


class TeleopAdapterTests(unittest.TestCase):
    def test_waist_is_separate_and_pose_baseline_matches_adapter(self):
        fk = FullFK()
        for mode in ("pose", "position_only"):
            config = TeleopIKConfig(list(ARM_JOINT_NAMES), list(range(14)), task_mode=mode,
                                    enable_local_log=False, home_q=HOME[1:].copy())
            adapter = OfficialTiangong2ProIK(config)
            task = fk.poses(HOME)
            result = adapter.solve(TeleopIKInput(0., "both", *task, HOME[1:].copy(),
                                                 current_waist_position=HOME[0]))
            self.assertTrue(result.converged, result.reason)
            self.assertEqual(result.command.positions.shape, (14,))
            output = np.r_[result.command.waist_position, result.command.positions]
            self.assertTrue(fk.within_limits(output))
            self.assertLess(fk.errors(output, task)[0], 0.001)
            if mode == "pose":
                q, status = TiangongIK().solve(HOME, task, refine=False)
                self.assertEqual(status, "candidate")
                np.testing.assert_allclose(output, q, atol=1e-9, rtol=0)
