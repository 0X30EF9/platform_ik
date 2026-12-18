"""Active corrections must preserve the task and pass a separate segment review."""
from unittest import TestCase

import numpy as np

from ik.tianyi import refine
from ik.tianyi.avoidance import ActiveIK, ActiveTrajectory, _clearance_target
from ik.tianyi.guard import review_segment
from ik.tianyi.shadow import Shadow, summarize
from ik.tianyi.sim import DEMO
from ik.tianyi.tracking import BODY


def shoulder(roll):
    q = DEMO.copy()
    q[7:] = [0., roll, 0., -1.2, 0., .2, 0.]
    return q


class AvoidanceTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.solver = ActiveIK()
        cls.checker = cls.solver.checker
        cls.arms = tuple(cls.solver.arms.values())

    def goals(self, q):
        return np.array([a.forward(x, dict(zip(refine.TORSO, BODY)))
                         for a, x in zip(self.arms, np.split(q, 2))])

    def baseline(self, q, goals):
        return np.concatenate([refine.solve(arm, x, BODY, g)
                               for arm, x, g in zip(self.arms, np.split(q, 2), goals)])

    def verify_correction(self, start, goals, original, result):
        self.assertEqual(result.reason, "clear")
        self.assertTrue(result.adjusted)
        self.assertTrue(review_segment(self.checker, start, result.q, BODY).accepted)
        for a, x, before, after, goal in zip(self.arms, np.split(start, 2), np.split(original, 2),
                                             np.split(result.q, 2), goals):
            old = refine._error(refine._fk(a, before, BODY)[0], goal)
            new = refine._error(refine._fk(a, after, BODY)[0], goal)
            self.assertLessEqual(new[0], max(1e-9, old[0]))
            self.assertLessEqual(new[1], max(1e-9, old[1]))
            self.assertGreaterEqual(a._limit_margin(after) + 1e-12, a._limit_margin(before))
            self.assertLessEqual(np.max(np.abs(after - x)), max(.020, np.max(np.abs(before - x))))

    def test_torso_correction_keeps_stationary_left_arm_and_input(self):
        start, goals = shoulder(.052), self.goals(shoulder(.057))
        base = self.baseline(start, goals)
        self.assertLess(self.checker.check(base).arm_torso.distance_m, .020)
        result = self.solver.solve_pair(start, BODY, goals)
        self.verify_correction(start, goals, base, result)
        self.assertGreater(self.checker.check(result.q).arm_torso.distance_m, .0205)
        np.testing.assert_array_equal(result.q[:7], start[:7])
        np.testing.assert_array_equal(start, shoulder(.052))
        self.assertGreater(self.arms[1]._limit_margin(result.q[7:]),
                           self.arms[1]._limit_margin(base[7:]))

    def test_opposite_palm_near_elbow_uses_full_pair(self):
        # Synthetic, reproducible approach of the right palm to the left elbow.
        start = np.array([-1.3776016, .1653544, -1.5981349, -1.4914183, -.060794,
                          -.1453674, -.0598245, -1.6542099, -.0804745, 1.4618838,
                          -1.6644648, .0031496, .0013604, -.1592032])
        end = start.copy()
        end[[0, 7]] += [-.0016, .0016]
        goals = self.goals(end)
        base = self.baseline(start, goals)
        self.assertLess(self.checker.check(base).arm_arm.distance_m, .020)
        result = self.solver.solve_pair(start, BODY, goals)
        self.verify_correction(start, goals, base, result)
        self.assertGreater(self.checker.check(result.q).arm_arm.distance_m, .020)

    def test_rejects_warning_start_invalid_arm_and_missing_goals(self):
        goals = self.goals(shoulder(.05))
        for q in (shoulder(.08), np.zeros(7), np.full(14, np.nan), np.full(14, 12.)):
            self.assertIsNone(self.solver.solve_pair(q, BODY, goals).q)
            self.assertIsNone(self.solver.solve_pair(DEMO, BODY, goals, measured=q).q)
        self.assertIsNone(self.solver.solve_arm("left", shoulder(.08), BODY, goals[0]).q)
        self.assertIsNone(self.solver.solve_pair(DEMO, BODY, goals[0]).q)
        invalid = self.goals(DEMO)
        invalid[1, 0, 0] = 99.
        self.assertIsNone(self.solver.solve_pair(DEMO, BODY, invalid).q)
        self.assertIsNone(self.solver.solve_pair(DEMO, [0, 0, 0], goals).q)

    def test_reject_impossible_goal_without_moving_one_arm(self):
        result = self.solver.solve_pair(shoulder(0.), BODY, self.goals(shoulder(.127)))
        self.assertIsNone(result.q)
        self.assertEqual(result.reason, "arm_torso_margin")

    def test_at_rest_and_far_from_warning_remain_unchanged(self):
        for solver in (ActiveIK(), ActiveTrajectory()):
            near = shoulder(.052)
            held = solver.solve_pair(near, BODY, self.goals(near))
            self.assertFalse(held.adjusted)
            np.testing.assert_array_equal(held.q, near)
            goals = self.goals(DEMO + .005)
            far = solver.solve_pair(DEMO, BODY, goals)
            np.testing.assert_array_equal(far.q, self.baseline(DEMO, goals))

    def test_reset_and_external_reseed_never_reuse_an_old_posture(self):
        track = ActiveTrajectory()
        q = shoulder(.052)
        result = track.solve_pair(q, BODY, self.goals(shoulder(.057)))
        self.assertTrue(result.adjusted)
        rest = track.solve_pair(result.q, BODY, self.goals(result.q))
        np.testing.assert_array_equal(rest.q, result.q)
        track.reset()
        np.testing.assert_array_equal(track.solve_pair(q, BODY, self.goals(q)).q, q)
        track.solve_pair(q, BODY, self.goals(shoulder(.057)))
        np.testing.assert_array_equal(track.solve_pair(DEMO, BODY, self.goals(DEMO)).q, DEMO)

    def test_soft_target_is_monotone_and_never_increases_at_more_than_unit_slope(self):
        d = np.linspace(.010, .032, 441)
        targets = np.array([_clearance_target(v) for v in d])
        self.assertTrue(np.all(targets >= d))
        self.assertTrue(np.all(np.diff(targets) >= 0))
        self.assertLessEqual(np.max(np.diff(targets)), d[1] - d[0] + 1e-12)

    def test_shadow_performs_independent_rescore_without_returning_angles(self):
        row = Shadow(active=True).observe(shoulder(.052), shoulder(.057))
        self.assertEqual(row["refined"]["reason"], "arm_torso_margin")
        self.assertEqual(row["active"]["reason"], "clear")
        self.assertTrue(row["active"]["adjusted"])
        self.assertNotIn("q", row["active"])
        report = summarize([row])
        self.assertEqual(report["active"]["rescued_refined_rejections"], 1)
        self.assertNotIn("active", Shadow().observe(DEMO, DEMO))
