"""Only synthetic CDR messages are used here."""

from contextlib import closing
import json
from pathlib import Path
import sqlite3
import struct
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from ik.tianyi.bag_feedback import bag_diagnostics, read_commands, read_feedback


IDS = (11, 12, 13, 14, 15, 16, 17, 21, 22, 23, 24, 25, 26, 27)
INTERLEAVED = (11, 21, 12, 22, 13, 23, 14, 24, 15, 25, 16, 26, 17, 27)
EPOCH = 1_700_000_000_999_999_999


def sample(ns, *, command=False, ids=IDS, delta=0., error=0, kp=10.):
    """Construct test bytes independently, including nonzero CDR alignment padding."""
    sec, subsec = divmod(EPOCH + ns, 10**9)
    frame = b"\0" if command else b"arm\0"
    data = b"\0\1\0\0" + struct.pack("<iII", sec, subsec, len(frame))
    data += frame.ljust(4, b"\xab") + struct.pack("<I", len(ids))
    for joint in ids:
        data += struct.pack("<H", joint) + b"\xab\xcd"
        q = joint / 64 + delta
        if command:
            data += struct.pack("<5f", kp, 2., -q, 0., 0.)
        else:
            data += struct.pack("<4fI", q, 2., 3., 4., error if joint == 14 else 0)
    return 7 if command else 9, data


class BagFeedbackTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "bag #1.db3"
        with closing(sqlite3.connect(self.path)) as db:
            db.executescript("""
                CREATE TABLE topics (id INTEGER PRIMARY KEY, name TEXT, type TEXT,
                                     serialization_format TEXT);
                INSERT INTO topics VALUES (9, '/arm/status', 'bodyctrl_msgs/msg/MotorStatusMsg', 'cdr');
                INSERT INTO topics VALUES (7, '/arm/cmd_ctrl', 'bodyctrl_msgs/msg/CmdMotorCtrl', 'cdr');
                CREATE TABLE messages (id INTEGER PRIMARY KEY, topic_id INTEGER,
                                       timestamp INTEGER, data BLOB);
            """)

    def populate(self, *samples):
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("DELETE FROM messages")
            db.executemany("INSERT INTO messages(topic_id, timestamp, data) VALUES (?, ?, ?)",
                           ((topic, EPOCH + 123_000_000 + i, blob)
                            for i, (topic, blob) in enumerate(samples)))
            db.commit()

    def test_closed_bag_arrival_and_source_replay_agree(self):
        from ik.tianyi.shadow import replay

        # The second command arrives before status, but has a later Header.
        # Set all joints near neutral to keep this independent of joint limits.
        def near_zero(ns, command=False):
            topic, raw = sample(ns, command=command)
            data = bytearray(raw)
            for idx in range(14):
                struct.pack_into("<f", data, 24 + 24 * idx + (12 if command else 4), .0001)
            return topic, data

        self.populate(near_zero(0, True), near_zero(2_000_000, True), near_zero(1_000_000))
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("UPDATE messages SET timestamp = ? + id", (EPOCH + 3_000_000,))
            db.commit()
        original = self.path.read_bytes()
        result = replay(self.path)
        self.assertEqual(original, self.path.read_bytes())
        mirror = result["arrival_order_audit"]
        self.assertEqual(mirror["newer_target_already_received"], 1)
        self.assertEqual(mirror["both_accepted"], 1)
        self.assertEqual(mirror["paired_tcp_mm"], result["paired_tcp_mm"])

    def test_joint_order_header_time_and_read_only(self):
        self.populate(sample(0, ids=IDS[::-1]), sample(1, command=True, ids=INTERLEAVED),
                      sample(10_000_000, delta=.25), sample(11_000_000, command=True))
        original = self.path.read_bytes()
        ts, measured = read_feedback(self.path)
        tc, targets = read_commands(str(self.path))
        np.testing.assert_array_equal(ts, [0., .01])
        np.testing.assert_array_equal(tc, [1e-9, .011])
        expected = np.array(IDS) / 64
        np.testing.assert_array_equal(measured, [expected, expected + .25])
        np.testing.assert_array_equal(targets, [-expected, -expected])
        report = bag_diagnostics(self.path)
        json.dumps(report, allow_nan=False)
        self.assertEqual(report["status"]["gaps_over_5ms"], 1)
        self.assertEqual(report["status"]["max_joint_range_rad"], .25)
        self.assertEqual(report["status"]["arrival_minus_header_max_ms"], 123.)
        self.assertTrue(report["commands"]["all_fields_constant"])
        self.assertTrue(report["commands"]["all_kp_positive"])
        self.assertEqual(report["overlap"]["commands_in_feedback_window"], 1)
        self.assertEqual(report["overlap"]["feedback_in_command_window"], 1)
        self.assertEqual(self.path.read_bytes(), original)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_faults_counted_in_diagnostics_rejected_for_feedback(self):
        self.populate(sample(0, error=1 << 31), sample(1, command=True, kp=0.))
        with self.assertRaisesRegex(ValueError, "motor error"):
            read_feedback(self.path)
        report = bag_diagnostics(self.path)
        self.assertEqual(report["status"]["nonzero_error_count"], 1)
        self.assertEqual(report["status"]["nonzero_error_frames"], 1)
        self.assertFalse(report["commands"]["all_kp_positive"])
        self.assertIsNone(report["status"]["mean_hz"])
        self.assertEqual(report["overlap"]["duration_s"], 0.)
        json.dumps(report, allow_nan=False)

    def test_reject_invalid_cdr_and_motor_data(self):
        topic, blob = sample(0)
        for i, bad in enumerate([
            (topic, blob[:-1]), (topic, blob + b"\0"),
            (topic, b"\0\0" + blob[2:]),
            (topic, blob[:8] + struct.pack("<I", 10**9) + blob[12:]),
            (topic, blob[:16] + b"bad!" + blob[20:]),
            (topic, blob[:20] + struct.pack("<I", 13) + blob[24:]),
            sample(0, ids=IDS[:-1] + (11,)), sample(0, ids=IDS[:-1] + (99,)),
            sample(0, delta=float("nan")),
        ]):
            with self.subTest(i=i), self.assertRaisesRegex(ValueError, "/arm/status message"):
                self.populate(bad)
                read_feedback(self.path)
        self.populate(sample(0), sample(2, command=True, kp=float("inf")))
        with self.assertRaisesRegex(ValueError, "non-finite"):
            read_commands(self.path)

    def test_no_sorting_or_guessing_missing_times_and_topics(self):
        for second in (100, 99):
            self.populate(sample(100), sample(second))
            with self.assertRaisesRegex(ValueError, "increase strictly"):
                read_feedback(self.path)
        self.populate(sample(0))
        with self.assertRaisesRegex(ValueError, "empty"):
            read_commands(self.path)
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("UPDATE topics SET type = 'bodyctrl_msgs/msg/MotorStatusMsg1' WHERE id = 9")
            db.commit()
        with self.assertRaisesRegex(ValueError, "type"):
            read_feedback(self.path)
        missing = self.path.with_name("missing.db3")
        with self.assertRaises(FileNotFoundError):
            read_feedback(missing)
        self.assertFalse(missing.exists())
