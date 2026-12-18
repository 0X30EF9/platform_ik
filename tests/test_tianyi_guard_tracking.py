"""Synthetic TY2 dual-arm paths. No hardware inputs or command transport."""
import unittest
from unittest.mock import patch

import numpy as np

from ik.tianyi.collision import CollisionChecker
from ik.tianyi.guard import review_segment
from ik.tianyi.sim import Simulation
from ik.tianyi.tracking import BODY, PairTracker, mixed, reference, run, stop_start


def _inward(elbow):
    left = np.array([-1.57, 0., -1.57, elbow, 0., 0., 0.])
    return np.concatenate((left, left * [1, -1, -1, 1, -1, 1, -1]))


class GuardTrackingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.checker = CollisionChecker()
        cls.sim = Simulation()

    def tracker(self, start, compensated=True):
        return PairTracker(start, self.sim.model.jnt_range, self.sim.dt, compensated,
                           checker=self.checker, torso4=BODY)

    def test_clear_paths_preserve_every_baseline_metric(self):
        for path in (reference, mixed, stop_start):
            with self.subTest(path=path.__name__):
                baseline = run(trajectory=path)
                guarded = run(trajectory=path, checker=self.checker)
                review = guarded.pop("guard")
                self.assertEqual(guarded, baseline)
                self.assertEqual(review["reasons"], {})
                self.assertEqual(review["hold_reviews"], 0)
                self.assertEqual(review["physics_segments"], 3000)
                for group in ("arm_arm", "arm_torso"):
                    self.assertGreater(review["sampled_" + group + "_min_mm"], 20.)
                self.assertGreaterEqual(review["checks"], 2 * guarded["frames"])

    def test_both_arms_hold_for_full_overlapping_target_run(self):
        result = run(initial=_inward(-.32), trajectory=lambda _: _inward(-.46),
                     checker=self.checker)
        review = result["guard"]
        self.assertEqual(review["reasons"], {"arm_arm_overlap": 300})
        self.assertEqual(review["nominal_rejections"], 300)
        self.assertEqual(review["hold_reviews"], 300)
        self.assertEqual(result["pair_holds"], 300)
        self.assertEqual(result["command_step_rad"]["max"], 0.)

    def test_nominal_rejection_keeps_previous_pair_and_accepted_history(self):
        for compensated in (True, False):
            with self.subTest(compensated=compensated):
                start = _inward(-.32)
                tracker = self.tracker(start, compensated)
                previous = tracker.update(np.split(_inward(-.321), 2), start).copy()
                history = tracker.history.copy()
                held = tracker.update(np.split(_inward(-.46), 2), start)
                np.testing.assert_array_equal(held, previous)
                np.testing.assert_array_equal(tracker.nominal, _inward(-.321))
                np.testing.assert_array_equal(tracker.history, history)
                np.testing.assert_array_equal(tracker.step, np.zeros(14))
                self.assertEqual(tracker.guard["nominal_rejections"], 1)
                self.assertEqual(tracker.guard["hold_reviews"], 1)

    def test_feedback_can_push_a_clear_nominal_inside_the_margin(self):
        # A lagging encoder increases the inward PD command while both nominal
        # palms are still just over 20 mm apart. Include a separate left-arm move.
        start, measured, nominal = _inward(-.383), _inward(-.380), _inward(-.384)
        nominal[0] += .0003
        pair = np.split(nominal, 2)
        baseline = PairTracker(start, self.sim.model.jnt_range, self.sim.dt)
        unguarded = baseline.update(pair, measured)
        self.assertTrue(review_segment(self.checker, measured, nominal, BODY).accepted)
        self.assertEqual(review_segment(self.checker, measured, unguarded, BODY).reason,
                         "arm_arm_margin")
        tracker = self.tracker(start)
        saved = {key: getattr(tracker, key).copy() for key in
                 ("command", "nominal", "history", "filtered", "integral", "step", "request")}
        with patch("ik.tianyi.guard.review_segment", wraps=review_segment) as review:
            np.testing.assert_array_equal(tracker.update(pair, measured), start)
        self.assertEqual(review.call_count, 3)
        for call, expected in zip(review.call_args_list, (nominal, unguarded, start)):
            checker, origin, endpoint, torso = call.args
            self.assertIs(checker, self.checker)
            np.testing.assert_array_equal(origin, measured)
            np.testing.assert_array_equal(endpoint, expected)
            np.testing.assert_array_equal(torso, BODY)
        for key, value in saved.items():
            np.testing.assert_array_equal(getattr(tracker, key), value, err_msg=key)
        self.assertEqual((tracker.limited, tracker.feedback_limited, tracker.lead_limited),
                         (0, 0, 0))
        self.assertEqual(tracker.guard["command_rejections"], 1)
        self.assertEqual(tracker.guard["hold_reviews"], 1)
        self.assertEqual(tracker.guard["reasons"], {"arm_arm_margin": 1})
        # The rejected move cannot bias a subsequent valid command.
        good = np.split(_inward(-.382), 2)
        np.testing.assert_array_equal(tracker.update(good, start),
                                      self.tracker(start).update(good, start))

    def test_fault_rechecks_prior_command_and_invalid_measurements_stop(self):
        start = _inward(-.32)
        tracker = self.tracker(start)
        np.testing.assert_array_equal(tracker.update(None, start), start)
        self.assertEqual(tracker.guard["hold_reviews"], 1)
        for bad in (_inward(-.46), np.full(14, np.nan), np.zeros(13)):
            with self.assertRaisesRegex(RuntimeError, "hold previous"):
                tracker.update(None, bad)
        self.assertEqual(tracker.holds, 1)
        # A valid measurement alone cannot clear an unsafe previous target.
        with self.assertRaisesRegex(RuntimeError, "arm_arm_overlap"):
            self.tracker(_inward(-.46)).update(None, start)

    def test_physics_overshoot_aborts_at_first_anomalous_sample(self):
        def overshoot(sim, command):
            sim.data.qpos[:] = _inward(-.46)

        with patch.object(Simulation, "step", autospec=True, side_effect=overshoot) as step:
            with self.assertRaisesRegex(RuntimeError, "Physics substep.*arm_arm_overlap"):
                run(checker=self.checker)
            self.assertEqual(step.call_count, 1)

    def test_unsafe_hold_stops_before_the_first_physics_step(self):
        with patch.object(Simulation, "step") as step:
            with self.assertRaisesRegex(RuntimeError, "arm_arm_overlap"):
                run(initial=_inward(-.46), trajectory=lambda _: _inward(-.46),
                    checker=self.checker)
            step.assert_not_called()
