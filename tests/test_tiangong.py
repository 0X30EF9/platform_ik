"""Offline regression tests for Tiangong 2 Pro pose IK and TCP conventions."""

import io
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pinocchio as pin

from ik.tiangong.mocap_eval import WINDOW, read_wrists, wrist_targets
from ik.tiangong.refine import HOME, MAX_STEP, FullFK, TiangongIK, evaluate, scenarios


class TiangongTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ik = TiangongIK()
        cls.fk = FullFK()
        cls.targets = {
            name: (start, targets) for name, start, targets in scenarios(cls.fk)
        }

    def test_vendor_frames_and_pose_settings(self):
        ik, fk = self.ik, self.fk
        self.assertFalse(ik.vendor.useJit)
        self.assertEqual(ik.model.nq, 15)
        self.assertEqual(fk.model.nq, 54)
        expected = np.eye(4)
        expected[2, 3] = -0.0848
        for offset in ik.wrist_to_tcp:
            np.testing.assert_allclose(offset, expected, atol=1e-12)
        target = self.targets["tracking"][1][0]
        with patch.object(ik.vendor, "solve_ik", wraps=ik.vendor.solve_ik) as solve:
            q, reason = ik.solve(HOME, target, refine=False)
            self.assertEqual(reason, "candidate")
            self.assertTrue(fk.within_limits(q))
            kw = solve.call_args.kwargs
        self.assertEqual(
            (kw["max_iters"], kw["pos_threshold"], kw["ori_threshold"]), (2, 5e-4, 2e-3)
        )
        np.testing.assert_array_equal(kw["q_init"], HOME)
        for side, t in zip(("left", "right"), target):
            np.testing.assert_allclose(kw[side + "_wrist"] @ expected, t, atol=1e-12)

    def test_full_model_tcp_matches_reduced_model_at_nonzero_waist(self):
        ik, fk = self.ik, self.fk
        rng = np.random.default_rng(714)
        for _ in range(10):
            q = rng.uniform(fk.low, fk.high)
            pin.framesForwardKinematics(ik.model, ik.data, q)
            for t, frame in zip(fk.poses(q), ik.frames):
                np.testing.assert_allclose(
                    t, ik.data.oMf[frame].homogeneous, atol=1e-12
                )

    def test_smooth_tracking_uses_previous_result_and_reduces_error(self):
        for name in ("tracking", "straight_start", "wrist_limits"):
            with self.subTest(name=name):
                start, targets = self.targets[name]
                raw, tuned = [
                    evaluate(self.ik, self.fk, start, targets[:15], refine)
                    for refine in (False, True)
                ]
                self.assertEqual(tuned["tcp_and_bounds_pass"], 15)
                self.assertEqual(tuned["holds"], 0)
                for metric in ("position_mm", "orientation_rad"):
                    self.assertLess(tuned[metric]["p95"], raw[metric]["p95"])

    def test_large_jump_and_unreachable_rejected_without_poisoning_next_frame(self):
        for name in ("reachable_jumps", "unreachable"):
            with self.subTest(name=name):
                seed, targets = self.targets[name]
                before = seed.copy()
                q, reason = self.ik.solve(seed, targets[0])
                self.assertIsNone(q)
                self.assertEqual(reason, "tcp_residual")
                np.testing.assert_array_equal(seed, before)
                np.testing.assert_array_equal(self.ik.vendor.init_data, before)
                next_target = self.targets["tracking"][1][0]
                q, reason = self.ik.solve(seed, next_target)
                self.assertEqual(reason, "ok")
                self.assertLessEqual(np.max(np.abs(q - seed)), MAX_STEP + 1e-12)

    def test_invalid_requests_never_reach_vendor(self):
        target = self.fk.poses(HOME)
        bad = []
        for index, value in (((0, 1, 3), np.nan), ((1, 3, 1), 0.01), ((1, 2, 0), 2.0)):
            t = target.copy()
            t[index] = value
            bad.append(t)
        reflected = target.copy()
        reflected[0, :3, 1] *= -1
        with patch.object(self.ik.vendor, "solve_ik") as solve:
            for t in [target[0], reflected, *bad]:
                self.assertEqual(self.ik.solve(HOME, t), (None, "invalid_input"))
            for q in (HOME[:-1], HOME + 10, np.full(15, np.inf)):
                self.assertEqual(self.ik.solve(q, target), (None, "invalid_input"))
            solve.assert_not_called()

    def test_solver_failure_is_rejected_even_if_fallback_seed_matches(self):
        target = self.fk.poses(HOME)
        vendor = self.ik.vendor
        with (
            patch.object(vendor, "last_return_status", "exception"),
            patch.object(vendor, "solve_ik", return_value=HOME),
        ):
            self.assertEqual(self.ik.solve(HOME, target), (None, "solver_exception"))
        with (
            patch.object(vendor, "last_return_status", "residual_converged"),
            patch.object(
                self.ik, "_ipopt_status", return_value=("Solve_Succeeded", True)
            ),
        ):
            for q in (HOME[:-1], np.full(15, np.nan), HOME + 10):
                with patch.object(vendor, "solve_ik", return_value=q):
                    self.assertIsNone(self.ik.solve(HOME, target)[0])

    def test_inner_failure_even_with_good_outer_pose(self):
        target = self.targets["tracking"][1][0]
        with patch.object(
            self.ik, "_ipopt_status", return_value=("Invalid_Number_Detected", False)
        ):
            q, _ = self.ik.solve(HOME, target, refine=False)
            self.assertIsNotNone(q)
            self.assertEqual(self.ik.vendor.last_return_status, "residual_converged")
            self.assertEqual(self.ik.solve(HOME, target), (None, "ipopt_failure"))

    def test_mocap_scales_world_rotation_and_translation_about_wrist(self):
        ik = self.ik
        tcp = self.fk.poses(HOME)
        pos = np.ones((2, 2, 3))
        pos[1, 0, 1] += 0.1
        rot = np.tile(pin.exp3(np.array([0.2, 0.4, 0.5])), (2, 2, 1, 1))
        axis = np.array([0.0, -0.35, 0.0])
        rot[1, 0] = pin.exp3(axis) @ rot[0, 0]
        (target,) = wrist_targets(ik, tcp, pos, rot, 0.35, 0.25)
        expected = tcp @ ik.tcp_to_wrist
        expected[0, 1, 3] += 0.035
        expected[0, :3, :3] = pin.exp3(0.25 * axis) @ expected[0, :3, :3]
        np.testing.assert_allclose(target, expected @ ik.wrist_to_tcp, atol=1e-12)

    def test_csv_uses_hand_wxyz_and_legacy_milliseconds(self):
        header = ["systemTimestampUs"]
        for side in ("left", "right"):
            header.extend(f"pos_{side}_wrist_{a}" for a in "XYZ")
            header.extend(f"quat_{side}_hand_{a}" for a in "WXYZ")
        csv = (
            ",".join(header)
            + "\n"
            + "".join(
                f"{10000 + i * 10},1,2,3,2,0,0,2,4,5,6,1,0,0,0\n"
                for i in range(WINDOW + 1)
            )
        )
        with patch.object(Path, "open", return_value=io.StringIO(csv)):
            times, pos, rot = read_wrists(Path("fixture.csv"))
        self.assertAlmostEqual(times[-1], WINDOW * 0.01)
        np.testing.assert_array_equal(pos[0], [[1, 2, 3], [4, 5, 6]])
        np.testing.assert_allclose(rot[0, 0, :, 0], [0.0, 1.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(rot[0, 1], np.eye(3), atol=1e-12)

    def test_failed_trials_are_scored_as_holds(self):
        start, targets = self.targets["unreachable"]
        result = evaluate(self.ik, self.fk, start, targets[:2], True)
        self.assertEqual(result["holds"], 2)
        self.assertEqual(result["tcp_and_bounds_pass"], 0)
        self.assertAlmostEqual(result["position_mm"]["median"], 3000)
        self.assertEqual(result["max_joint_step_rad"]["max"], 0.0)
