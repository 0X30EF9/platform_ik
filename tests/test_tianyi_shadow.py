"""Shadow observer regression tests. Only synthetic motor envelopes are used."""
import json
import unittest
from unittest.mock import patch

import numpy as np

from ik.tianyi.bag_feedback import JOINT_IDS
from ik.tianyi.shadow import SOLVERS, Shadow, Stream, align, summarize


def envelope(ns, *, command=False, offset=0.):
    items = [{"name": key, "pos": offset if key == 11 else 0., "error": 0}
             for key in reversed(JOINT_IDS)]
    return {"op": "publish", "topic": "/arm/cmd_ctrl" if command else "/arm/status",
            "msg": {"header": {"stamp": {"sec": 1, "nanosec": ns}},
                    ("cmds" if command else "status"): items}}


class ShadowTests(unittest.TestCase):
    def test_alignment_no_lookahead_no_extrapolation(self):
        ix, stale = align([0., .001, .003, .019, .020, .021], [.001, .020])
        np.testing.assert_array_equal(ix, [-1, 0, 0, -1, 1, -1])
        self.assertEqual(stale, 1)
        for bad in ([], [1., 1.], [5., 4.], [np.nan]):
            with self.assertRaises(ValueError):
                align(bad, [.001])

    def test_latest_prior_target_even_when_newer_reference_already_arrived(self):
        mirror = Stream()
        for ns, angle in ((1, .0001), (100, .002)):
            self.assertIsNone(mirror.accept(json.dumps(envelope(ns, command=True, offset=angle)),
                                            1_000_000_101))
        row = mirror.accept(json.dumps(envelope(90)), 1_000_000_110)
        self.assertTrue(row["paired"])
        self.assertEqual(row["joint_error_rad"], .0001)
        self.assertAlmostEqual(row["reference_age_ms"], 89e-6)
        other = mirror.accept(json.dumps(envelope(101)), 1_000_000_120)
        self.assertEqual(other["joint_error_rad"], .002)
        for key in SOLVERS:
            self.assertEqual(row[key]["reason"], "clear")
            self.assertIn("adjacent_delta_rad", other[key])
        report = summarize([row, other])
        self.assertEqual(report["both_accepted"], 2)
        self.assertNotIn("positions", json.dumps(report, allow_nan=False))

    def test_status_only_stale_or_future_reference_has_no_ik_claim(self):
        stream = Stream()
        stream.accept(json.dumps(envelope(500, command=True)), 1_000_000_600)
        for ns in 400, 11_000_000:
            row = stream.accept(json.dumps(envelope(ns)), 1_000_000_610 + ns)
            self.assertFalse(row["paired"])
            self.assertNotIn("refined", row)
            self.assertGreater(row["arm_torso_mm"], 20.)
        self.assertEqual(summarize([row])["paired_frames"], 0)

    def test_faults_clear_references_and_reject_corrupt_or_unexpected_data(self):
        stream = Stream()
        stream.accept(json.dumps(envelope(1, command=True)), 1_000_000_100)
        for key, value in (("error", 4), ("pos", 10.), ("name", 11), ("name", True),
                           ("pos", np.nan), ("pos", None)):
            msg = envelope(100)
            msg["msg"]["status"][0][key] = value
            with self.assertRaises(ValueError):
                stream.accept(json.dumps(msg), 1_000_000_120)
        for msg in (dict(envelope(200), topic="/unexpected"), dict(envelope(200), op="other"),
                    {}, {"msg": None}):
            with self.assertRaises(ValueError):
                stream.accept(json.dumps(msg), 1_000_000_220)
        self.assertFalse(stream.accept(json.dumps(envelope(201)), 1_000_000_220)["paired"])
        for stamp, now in ((201, 1_000_000_221), (250, 1_000_000_240), (300, 1_200_000_300)):
            with self.assertRaises(ValueError):
                stream.accept(json.dumps(envelope(stamp)), now)

    def test_pair_atomic_failure_and_unsafe_seed_are_never_cleared(self):
        observer = Shadow()
        zero = np.zeros(14)
        with patch.dict(SOLVERS, refined=lambda a, q, t, g: q if a.side == "left" else None):
            row = observer.observe(zero, zero)
        self.assertEqual(row["refined"], {"reason": "unsolved"})
        self.assertEqual(summarize([row])["both_accepted"], 0)
        left = np.array([-1.57, 0., -1.57, -.46, 0., 0., 0.])
        contact = np.r_[left, left * [1, -1, -1, 1, -1, 1, -1]]
        row = observer.observe(contact, contact)
        self.assertEqual(summarize([row])["arm_arm"]["overlap_frames"], 1)
        for key in SOLVERS:
            self.assertEqual(row[key]["reason"], "arm_arm_overlap")
            self.assertLess(row[key]["sampled_min_mm"], 0.)
            self.assertEqual(row[key]["at_fraction"], 0.)
            self.assertTrue(all(name.endswith("/palm") for name in row[key]["nearest_pair"]))
