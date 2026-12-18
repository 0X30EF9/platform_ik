import unittest
from unittest.mock import patch

import numpy as np

from ik.tianyi.sim import DEMO, Simulation
from ik.tianyi.tracking import (
    BODY, HZ, MAX_ACCEL, MAX_SPEED, PairTracker, jitter, mixed, reference, run, stop_start,
)


class TrackingTests(unittest.TestCase):
    def test_held_and_compensated_dynamic_tracking(self):
        for path in (reference, mixed, stop_start):
            with self.subTest(path=path.__name__):
                baseline = run(compensated=False, trajectory=path)
                result = run(trajectory=path)
                self.assertEqual(result["ik_mm"], baseline["ik_mm"])
                self.assertLess(result["ik_mm"]["max"], .01)
                self.assertEqual(result["pair_holds"], 0)
                self.assertEqual(result["limited_frames"], 0)
                self.assertEqual(result["lead_limited_frames"], 0)
                self.assertEqual(result["feedback_limited_frames"], 0)
                self.assertEqual(result["frames"], 300)
                self.assertEqual(result["simulation_s"], 6.)
                for metric in ("tracking_mm", "tracking_mrad", "substep_tracking_mm",
                               "substep_tracking_mrad"):
                    self.assertLess(result[metric]["p95"], .1 * baseline[metric]["p95"])
                self.assertLess(result["substep_tracking_mm"]["max"], .25)
                self.assertLess(result["command_speed_rad_s"]["max"], MAX_SPEED)
                self.assertLess(result["command_accel_rad_s2"]["max"], MAX_ACCEL)
                self.assertLess(result["speed_fraction"]["max"], 1.)
                self.assertLess(result["effort_fraction"]["max"], 1.)
                for metric in ("joint_speed_rad_s", "joint_accel_rad_s2"):
                    self.assertLess(result[metric]["max"], 1.05 * baseline[metric]["max"])
                if path is reference:
                    self.assertAlmostEqual(baseline["tracking_mm"]["p95"], 2.8472, delta=.02)
                    self.assertLess(result["command_step_rad"]["max"], .01)
                    self.assertLess(result["tracking_mm"]["p95"], .01)
                if path is stop_start:
                    self.assertLess(result["final_speed_rad_s"], 1e-5)
                    self.assertLess(result["final_tracking_mm"], .001)

    def test_both_arms_near_opposing_stops(self):
        from ik.tianyi.tracking import near_stop_case

        results = near_stop_case()
        baseline = results["before_margin"]
        compensated = results["compensated"]
        self.assertEqual(compensated["pair_holds"], 0)
        self.assertGreater(compensated["min_measured_margin_rad"], .008)
        self.assertLess(compensated["physics_steps_below_0.05_rad"],
                        baseline["physics_steps_below_0.05_rad"])
        self.assertLess(compensated["substep_tracking_mm"]["p95"], .09)
        self.assertLessEqual(compensated["command_speed_rad_s"]["max"], MAX_SPEED)
        self.assertLessEqual(compensated["command_accel_rad_s2"]["max"], MAX_ACCEL)

    def test_lower_plant_stiffness_with_nominal_controller(self):
        baseline = run(compensated=False, plant_kp_scale=.85)
        result = run(plant_kp_scale=.85)
        self.assertGreater(baseline["tracking_mm"]["p95"], 3.4)
        self.assertLess(result["tracking_mm"]["p95"], .1)
        self.assertLess(result["substep_tracking_mm"]["p95"], .15)
        self.assertEqual(result["pair_holds"], 0)
        self.assertEqual(result["limited_frames"], 0)

    def test_suppress_jitter_instead_of_chasing_every_perturbation(self):
        baseline = run(trajectory=jitter, compensated=False)
        result = run(trajectory=jitter)
        for key in ("command_step_rad", "command_accel_rad_s2", "joint_speed_rad_s"):
            self.assertLess(result[key]["p95"], .5 * baseline[key]["p95"])
        self.assertLess(result["tracking_mm"]["max"], .15)
        self.assertEqual(result["pair_holds"], 0)

    def test_one_bad_arm_holds_both(self):
        with patch("ik.tianyi.tracking.solve",
                   side_effect=lambda a, s, b, t: None if a.side == "left" else s + .01):
            metrics = run()
        self.assertEqual(metrics["pair_holds"], 300)
        self.assertEqual(metrics["command_step_rad"]["max"], 0.)
        self.assertGreater(metrics["tracking_mm"]["max"], 100.)

    def test_fault_while_moving_holds_actual_command_and_resets_history(self):
        sim = Simulation()
        tracker = PairTracker(DEMO, sim.model.jnt_range, sim.dt)
        nominal = DEMO + .0005
        command = tracker.update(np.split(nominal, 2), DEMO).copy()
        self.assertGreater(np.max(np.abs(nominal - command)), 1e-5)
        bad = [None, np.ones(6), np.full(7, np.nan), nominal[:7] + .16]
        for arm in bad:
            held = tracker.update([arm, nominal[7:] + .01], DEMO)
            np.testing.assert_array_equal(held, command)
            np.testing.assert_array_equal(tracker.nominal, nominal)
        held = tracker.update(np.split(nominal, 2), np.full(14, np.nan))
        np.testing.assert_array_equal(held, command)
        self.assertEqual(tracker.holds, len(bad) + 1)
        resumed = tracker.update(np.split(nominal, 2), nominal)
        np.testing.assert_allclose(resumed, nominal, atol=1e-12, rtol=0)

    def test_step_limiter_brakes_and_settles_within_joint_bounds(self):
        sim = Simulation()
        sim.reset(DEMO, BODY)
        bounds = sim.model.jnt_range.copy()
        bounds[1, 1] = DEMO[1] + .1
        tracker = PairTracker(DEMO, bounds, sim.dt)
        target = DEMO.copy()
        target[:2] += .1
        commands = [DEMO, DEMO]
        for _ in range(80):
            command = tracker.update(np.split(target, 2), sim.data.qpos)
            self.assertTrue(np.all((command >= bounds[:, 0]) & (command <= bounds[:, 1])))
            commands.append(command)
            sim.step(command, steps=10)
        self.assertGreater(tracker.limited, 0)
        self.assertEqual(tracker.holds, 0)
        self.assertLessEqual(np.max(np.abs(np.diff(commands, axis=0))) * HZ, MAX_SPEED + 1e-9)
        accel = np.diff(commands, n=2, axis=0) * HZ**2
        self.assertLessEqual(np.max(np.abs(accel)), MAX_ACCEL + 1e-9)
        self.assertLess(np.max(np.array(commands)[:, 0] - target[0]), .003)
        np.testing.assert_allclose(command, target, atol=1e-6, rtol=0)
        np.testing.assert_allclose(sim.data.qpos, target, atol=1e-6, rtol=0)
        outside = target.copy()
        outside[1] += 1e-4
        held = tracker.update(np.split(outside, 2), sim.data.qpos)
        np.testing.assert_array_equal(held, command)
        self.assertEqual(tracker.holds, 1)

    def test_overspeed_request_limits_and_recovers_without_windup(self):
        sim = Simulation()
        sim.reset(DEMO, BODY)
        tracker = PairTracker(DEMO, sim.model.jnt_range, sim.dt)
        commands = [DEMO, DEMO]
        for i in range(100):
            target = DEMO.copy()
            target[0] += .03 * min(i, 20)  # 1.5 rad/s, then stationary
            command = tracker.update(np.split(target, 2), sim.data.qpos)
            commands.append(command)
            sim.step(command, steps=10)
        self.assertEqual(tracker.holds, 0)
        self.assertGreater(tracker.lead_limited, 0)
        self.assertGreater(tracker.feedback_limited, 0)
        self.assertAlmostEqual(np.max(np.abs(np.diff(commands, axis=0))) * HZ, MAX_SPEED)
        self.assertAlmostEqual(np.max(np.abs(np.diff(commands, n=2, axis=0))) * HZ**2, MAX_ACCEL)
        np.testing.assert_allclose(sim.data.qpos, target, atol=1e-6, rtol=0)
        np.testing.assert_allclose(tracker.integral, 0, atol=1e-6, rtol=0)
