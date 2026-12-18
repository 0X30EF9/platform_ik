"""Single-arm command replay on synthetic input. No recorded poses are required."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from ik.tianyi import command_replay as replay
from ik.tianyi.tianxing_ik import TianxingArmIK


def _row(ns, value=0., left=False):
    sec, nsec = divmod(ns, 10**9)
    first = 11 if left else 21
    # Deliberately place joint 1 last to catch accidental use of message order.
    return {"stamp": {"sec": 1234567890 + sec, "nanosec": nsec},
            "positions": [[first + i, value if i == 0 else 0.] for i in reversed(range(7))]}


class CommandReplayTests(unittest.TestCase):
    def evaluate(self, *rows):
        data = "\n".join(map(json.dumps, rows)).encode()
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "private.jsonl"
            path.write_bytes(data)
            report = replay.benchmark(path)
            self.assertEqual(path.read_bytes(), data)
        self.assertEqual(report["input_sha256"], sha256(data).hexdigest())
        self.assertEqual(report["arm_arm"], "unavailable")
        encoded = json.dumps(report, allow_nan=False)
        for hidden in ("private.jsonl", "1234567890", '"positions"', '"stamp"'):
            self.assertNotIn(hidden, encoded)
        return report

    def test_only_adjacent_same_arm_increasing_within_100ms_and_in_bounds(self):
        rows = [
            _row(0), _row(100_000_000, .01), _row(200_000_001, .02),
            _row(200_000_002, left=True), _row(200_000_002, .01, left=True),
            _row(200_000_003, 9., left=True), _row(200_000_004, .02, left=True),
            _row(200_000_005, .02, left=True),
        ]
        result = self.evaluate(*rows)
        self.assertEqual(result["inputs"]["frames"], 8)
        self.assertEqual(result["inputs"]["out_of_limits"], 1)
        self.assertEqual(result["inputs"]["excluded_adjacent_pairs"],
                         dict(arm_switch=1, nonpositive_dt=1, gap_over_100ms=1, out_of_limits=2))
        self.assertEqual(result["all"]["pairs"], 2)
        self.assertEqual(result["changed_only"]["pairs"], 1)
        for side in ("left", "right"):
            self.assertEqual(result["by_side"][side]["pairs"], 1)
        for method in ("original", "refined"):
            self.assertEqual(result["all"][method]["accepted"], 2)
            self.assertEqual(result["all"][method]["out_of_limits"], 0)

    def test_solver_always_receives_previous_input_after_a_failure(self):
        with patch.object(replay.ik, "solve", return_value=None) as solve:
            result = self.evaluate(_row(0), _row(1, .01), _row(2, .02))
        self.assertEqual(result["all"]["refined"]["no_solution"], 2)
        self.assertEqual(result["all"]["original"]["accepted"], 2)
        self.assertEqual(solve.call_count, 2)
        for i, call in enumerate(solve.call_args_list):
            arm, seed, torso, goal = call.args
            np.testing.assert_array_equal(seed, [i * .01, 0., 0., 0., 0., 0., 0.])
            commanded = seed.copy()
            commanded[0] += .01
            expected = replay.ik._fk(arm, commanded, torso)[0]
            np.testing.assert_allclose(expected, goal, atol=1e-12)

    def test_independent_verification_excludes_limit_and_pose_errors(self):
        overlap = np.array([0., 0., 1.57, -1.5, 0., 1., 0.])
        with patch.object(replay.ik, "solve", side_effect=[np.full(7, 9.), overlap]):
            result = self.evaluate(_row(0), _row(1, .01), _row(2, .02))
        score = result["all"]["refined"]
        self.assertEqual(score["out_of_limits"], 1)
        self.assertEqual(score["fk_rejected"], 1)
        self.assertEqual(score["accepted"], 0)
        self.assertLess(score["arm_torso_min_mm"], 0.)
        self.assertEqual(score["warning_seed_above_20_mm"], 1)
        self.assertEqual(sum(score["nearest_at_or_below_20_mm"].values()), 1)

    def test_clearance_contains_only_active_arm_and_upper_torso(self):
        for side, sign in (("left", 1), ("right", -1)):
            group = replay._ArmTorso(TianxingArmIK(side))
            self.assertEqual(len(group.group.links), 36)
            for link, torso in group.group.links:
                self.assertTrue(link.endswith(f"_{side[0]}_link") or link == f"{side}_tcp_link")
                self.assertEqual(torso, "waist_yaw_link")
            q = np.array([0., 0., -1.57 * sign, -1.5, 0., 1., 0.])
            self.assertLess(group.measure(q)["clearance"], 0.)

    def test_existing_warning_retained_in_both_solver_scores(self):
        rows = [_row(0), _row(1)]
        for row in rows:
            row["positions"] = [[i, q] for i, q in enumerate([0., 0., 1.57, -1.5, 0., 1., 0.], 21)]
        result = self.evaluate(*rows)
        for method in ("original", "refined"):
            score = result["all"][method]
            self.assertEqual(score["accepted"], 1)
            self.assertEqual(score["warning_seed_at_or_below_20_mm"], 1)
            self.assertEqual(score["warning_seed_above_20_mm"], 0)
            self.assertEqual(score["entered_20_mm_vs_target"], 0)
            self.assertEqual(score["nearest_at_or_below_20_mm"],
                             result["all"]["recorded_seeds"]["nearest_at_or_below_20_mm"])

    def test_local_probe_preserves_raw_warning_without_changing_solver(self):
        rows = [_row(0), _row(20_000_000)]
        for row, roll in zip(rows, (.052, .057)):
            q = [0., roll, 0., -1., 0., .2, 0.]
            row["positions"] = list(enumerate(q, 21))
        result = self.evaluate(*rows)
        self.assertEqual(result["all"]["refined"]["warning_seed_above_20_mm"], 1)
        probe = result["new_warning_probe"]
        self.assertEqual(probe["attempted"], 1)
        self.assertEqual(probe["found"], 1)
        self.assertGreater(probe["min_endpoint_mm"], 20.5)
        self.assertGreater(probe["min_sampled_mm"], 20.)
        self.assertLessEqual(probe["max_step_rad"], .020)
        self.assertLessEqual(probe["max_position_mm"], .001)

    def test_reject_malformed_inputs(self):
        for name in (21, 11, 28):
            row = _row(0)
            row["positions"][0][0] = name
            with self.assertRaisesRegex(ValueError, "line 1"):
                self.evaluate(row)
        for value in (float("nan"), float("inf"), True, "0"):
            with self.assertRaisesRegex(ValueError, "line 1"):
                self.evaluate(_row(0, value))
        with self.assertRaisesRegex(ValueError, "Empty"):
            self.evaluate()
