"""Synthetic single-arm replay, including rejected and unstartable requests."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from ik.tianyi.active_replay import benchmark


def _row(ns, pitch=0., *, roll=0., side="right"):
    sec, nsec = divmod(ns, 10**9)
    ids = 11 if side == "left" else 21
    return {"stamp": {"sec": 1234567890 + sec, "nanosec": nsec},
            "positions": list(enumerate([pitch, roll, 0., 0., 0., 0., 0.], ids))}


class _Reject:
    def __init__(self):
        self.calls = []

    def solve_arm(self, side, seed, torso, target):
        self.calls.append((side, seed.copy()))
        return SimpleNamespace(q=None, reason="synthetic_rejection", adjusted=False)


class ActiveReplayTests(unittest.TestCase):
    def evaluate(self, *rows, factory=None):
        content = "\n".join(map(json.dumps, rows)).encode()
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "private.jsonl"
            source.write_bytes(content)
            result = benchmark(source, solver_factory=factory)
            self.assertEqual(source.read_bytes(), content)
        self.assertEqual(result["input_sha256"], sha256(content).hexdigest())
        data = json.dumps(result, allow_nan=False)
        for field in ("private.jsonl", "1234567890", '"positions"', '"stamp"'):
            self.assertNotIn(field, data)
        return result

    def test_missing_solutions_are_held_and_scored_without_feeding_back_targets(self):
        workers = []

        def make():
            workers.append(_Reject())
            return workers[-1]

        result = self.evaluate(_row(0), _row(10, .01), _row(20, .02), factory=make)
        fixed, rolling = workers
        self.assertEqual([seed[0] for _, seed in fixed.calls], [0., .01])
        self.assertEqual([seed[0] for _, seed in rolling.calls], [0., 0.])
        summary = result["continuous"]["active"]
        self.assertEqual(summary["accepted"], 0)
        self.assertEqual(summary["holds"], 2)
        self.assertEqual(summary["longest_hold_frames"], 2)
        self.assertEqual(summary["including_holds"]["outside_fk_tolerance"], 2)
        self.assertAlmostEqual(summary["including_holds"]["rotation_rad"]["max"], .02)
        self.assertEqual(summary["including_holds"]["step_rad"]["max"], 0.)
        self.assertIsNone(summary["accepted_only"]["position_mm"])
        self.assertEqual(result["continuous"]["refined"]["accepted"], 2)

    def test_after_hold_actual_step_uses_last_accepted_pose(self):
        class Recover:
            def __init__(self):
                self.answers = iter((.01, None, .04))

            def solve_arm(self, side, seed, torso, target):
                angle = next(self.answers)
                q = None if angle is None else np.array([angle] + [0.] * 6)
                return SimpleNamespace(q=q, reason="synthetic", adjusted=False)

        result = self.evaluate(_row(0), _row(1, .01), _row(2, .02), _row(3, .04), factory=Recover)
        fixed = result["reset"]["clear_seed"]["active"]
        rolling = result["continuous"]["active"]
        self.assertEqual(rolling["accepted"], 2)
        self.assertEqual(rolling["holds"], 1)
        self.assertAlmostEqual(fixed["including_holds"]["step_rad"]["max"], .02)
        self.assertAlmostEqual(rolling["including_holds"]["step_rad"]["max"], .03)
        self.assertAlmostEqual(rolling["holds_only"]["rotation_rad"]["max"], .01)
        self.assertEqual(rolling["last_step_per_nonempty_segment"]["outside_fk_tolerance"], 0)

    def test_restarts_at_switch_gap_and_clock_reset_without_counting_crossings(self):
        result = self.evaluate(
            _row(0), _row(100_000_000, .01), _row(200_000_001), _row(200_000_002, .02),
            _row(200_000_003, side="left"), _row(200_000_004, .01, side="left"),
            _row(0, side="left"), _row(1, .02, side="left"), factory=_Reject)
        c = result["continuous"]
        self.assertEqual(c["segments_by_side"], {"right": 2, "left": 2})
        self.assertEqual(c["pairs"], 4)
        self.assertEqual(c["active"]["segments_with_holds"], 4)
        self.assertEqual(c["active"]["longest_hold_frames"], 1)
        self.assertEqual(c["active"]["last_step_per_nonempty_segment"]["frames"], 4)

    def test_warned_start_blocks_whole_segment_even_if_later_commands_clear(self):
        result = self.evaluate(_row(0, roll=.10), _row(10), _row(20), _row(200_000_000),
                               _row(210_000_000, .01))
        reset = result["reset"]
        self.assertEqual(reset["pairs"], 3)
        self.assertEqual(reset["warned_seed"]["active"]["blocked_seed"], 1)
        self.assertEqual(reset["warned_seed"]["active"]["returned_despite_blocked_seed"], 0)
        self.assertEqual(reset["clear_seed"]["active"]["accepted"], 2)
        c = result["continuous"]
        self.assertEqual(c["blocked_segments"], 1)
        self.assertEqual(c["skipped_pairs"], 2)
        self.assertEqual(c["pairs"], 1)
        self.assertEqual(c["active"]["accepted"], 1)
        self.assertEqual(c["refined"]["accepted"], 1)

    def test_invalid_active_return_is_counted_and_never_applied(self):
        class Unsafe:
            def solve_arm(self, side, seed, torso, target):
                seed[1] = .10
                return SimpleNamespace(q=seed, reason="unverified", adjusted=True)

        result = self.evaluate(_row(0), _row(1, roll=.10), _row(2), factory=Unsafe)
        entries = result["reset"]["new_warning_subset"]
        self.assertEqual(entries["pairs"], 1)
        self.assertEqual(entries["refined"]["including_holds"]["warnings"], 1)
        self.assertEqual(entries["active"]["candidate_warnings"], 1)
        self.assertEqual(entries["active"]["holds"], 1)
        self.assertEqual(entries["paired"]["warnings_resolved"], 0)
        self.assertEqual(result["reset"]["warned_seed"]["active"]["returned_despite_blocked_seed"], 1)
        chained = result["continuous"]["active"]
        self.assertEqual(chained["holds"], 2)
        self.assertEqual(chained["including_holds"]["warnings"], 0)
        self.assertEqual(chained["including_holds"]["step_rad"]["max"], 0.)

    def test_invalid_commands_never_clipped(self):
        with self.assertRaisesRegex(ValueError, "limits"):
            self.evaluate(_row(0), _row(1, pitch=9.), factory=_Reject)
        with self.assertRaisesRegex(ValueError, "Empty"):
            self.evaluate(factory=_Reject)
