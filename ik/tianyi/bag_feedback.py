"""Read TY2 joint samples from a closed SQLite rosbag. No ROS runtime or I/O to a robot.

Only the TY2 little-endian CDR profile with a complete pair of arms is accepted.
Times are relative to the first /arm/status Header.stamp. Never substitute the
recorder's arrival time, which can compress a queue of samples at startup.
"""

from contextlib import closing
from heapq import merge
import math
from pathlib import Path
import sqlite3
from struct import Struct

import numpy as np


JOINT_IDS = (*range(11, 18), *range(21, 28))
_STATUS = "/arm/status"
_COMMAND = "/arm/cmd_ctrl"
_TYPES = {_STATUS: "bodyctrl_msgs/msg/MotorStatusMsg", _COMMAND: "bodyctrl_msgs/msg/CmdMotorCtrl"}
_HEADER = Struct("<4siII4sI")  # CDR, sec, nanosec, frame_id length, string + padding, count
# bodyctrl_msgs profile, uint16 name followed by alignment to float32.
# https://docs.ubtrobot.com/walker-tienkung/en/docs/V2.0.5.x/sdk/8/7/
_MOTOR = {
    _STATUS: Struct("<H2xffffI"),   # pos, speed, current, temperature, error
    _COMMAND: Struct("<H2xfffff"),  # kp, kd, pos, spd, tor
}
_NS = 1_000_000_000


def _decode(blob, topic):
    motor = _MOTOR[topic]
    if not isinstance(blob, bytes) or len(blob) != _HEADER.size + motor.size * len(JOINT_IDS):
        raise ValueError("unexpected CDR size")
    cdr, sec, ns, length, frame, count = _HEADER.unpack_from(blob)
    if cdr != b"\x00\x01\x00\x00" or count != len(JOINT_IDS):
        raise ValueError("expected little-endian CDR and 14 joints")
    if not 1 <= length <= len(frame) or frame[:length] not in (b"arm\0", b"\0"):
        raise ValueError("unexpected Header.frame_id")
    if sec < 0 or ns >= _NS or (sec == 0 and ns == 0):
        raise ValueError("invalid Header.stamp")
    by_id = {}
    for name, *fields in motor.iter_unpack(blob[_HEADER.size:]):
        if name not in JOINT_IDS or name in by_id:
            raise ValueError("unknown or duplicate joint ID")
        if not all(map(math.isfinite, fields)):
            raise ValueError("non-finite motor value")
        by_id[name] = fields
    return sec * _NS + ns, [by_id[j] for j in JOINT_IDS]


def _samples(db, topic):
    records = db.execute(
        "SELECT id, type, serialization_format FROM topics WHERE name = ?", (topic,)
    ).fetchall()
    if len(records) != 1 or records[0][1:] != (_TYPES[topic], "cdr"):
        raise ValueError(f"expected one {topic} topic of type {_TYPES[topic]} in cdr format")
    # Keep recording order so that a clock reset or duplicate cannot be hidden.
    rows = db.execute("SELECT id, timestamp, data FROM messages WHERE topic_id = ? ORDER BY id",
                      (records[0][0],))
    previous = None
    for row_id, arrival, data in rows:
        try:
            stamp, motors = _decode(data, topic)
            if not isinstance(arrival, int) or arrival < 0:
                raise ValueError("invalid recorder timestamp")
            if previous is not None and stamp <= previous:
                raise ValueError("Header.stamp must increase strictly")
        except ValueError as error:
            raise ValueError(f"{topic} message {row_id}: {error}") from error
        previous = stamp
        yield stamp, arrival, motors
    if previous is None:
        raise ValueError(f"empty {topic} topic")


def _open_bag(path):
    source = Path(path).resolve(strict=True)
    if any(Path(str(source) + suffix).exists() for suffix in ("-wal", "-journal")):
        raise ValueError("expected a closed and checkpointed SQLite bag")
    uri = source.as_uri() + "?mode=ro&immutable=1"
    return closing(sqlite3.connect(uri, uri=True))


def _arrays(db, topic):
    return tuple(np.asarray(column) for column in zip(*_samples(db, topic)))


def read_feedback(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Return source seconds (N,) and measured radians (N, 14) in JOINT_IDS order."""
    with _open_bag(path) as db:
        stamps, _, status = _arrays(db, _STATUS)
    if np.any(status[:, :, 4]):
        raise ValueError("nonzero motor error in /arm/status")
    # Subtract epoch timestamps as integers to preserve nanosecond differences.
    return (stamps - stamps[0]) / _NS, status[:, :, 0].copy()


def read_commands(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Return recorded target radians on the same time base and axes as read_feedback."""
    with _open_bag(path) as db:
        origin = next(_samples(db, _STATUS))[0]
        stamps, _, cmds = _arrays(db, _COMMAND)
    return (stamps - origin) / _NS, cmds[:, :, 2].copy()


def received_samples(path):
    """Reconstruct the two recorder queues, preserving arrival and source times."""
    def events(db, topic):
        prev = -1
        for stamp, arrival, motors in _samples(db, topic):
            if arrival <= prev:
                raise ValueError("Cannot reconstruct a non-increasing recorder queue")
            prev = arrival
            q = np.asarray(motors)
            if topic == _STATUS and q[:, 4].any():
                raise ValueError("Motor fault in recorded stream")
            yield arrival, topic, stamp, q[:, 0 if topic == _STATUS else 2]

    with _open_bag(path) as db:
        # On equal arrival stamps put status first, never assume a command
        # already arrived when timestamps alone cannot determine the order.
        yield from merge(events(db, _STATUS), events(db, _COMMAND), key=lambda row: row[0])


def _summary(stamps, arrival, positions):
    dt_ms = np.diff(stamps) / 1e6
    offset_ms = (arrival - stamps) / 1e6
    return {
        "frames": len(stamps),
        "duration_s": float((stamps[-1] - stamps[0]) / _NS),
        "mean_hz": float(1000 / np.mean(dt_ms)) if dt_ms.size else None,
        "median_interval_ms": float(np.median(dt_ms)) if dt_ms.size else None,
        "max_interval_ms": float(np.max(dt_ms)) if dt_ms.size else None,
        "gaps_over_5ms": int(np.count_nonzero(dt_ms > 5)),
        "arrival_minus_header_median_ms": float(np.median(offset_ms)),
        "arrival_minus_header_max_ms": float(np.max(offset_ms)),
        "max_joint_range_rad": float(np.ptp(positions, axis=0).max()),
        "max_joint_step_rad": float(np.max(np.abs(np.diff(positions, axis=0)), initial=0.)),
    }


def bag_diagnostics(path: str | Path) -> dict:
    """Summaries only. Recorded positive gains cannot establish hardware enablement."""
    with _open_bag(path) as db:
        ts, arrivals, status = _arrays(db, _STATUS)
        tc, received, cmds = _arrays(db, _COMMAND)
    errors = status[:, :, 4] != 0
    kp, kd = cmds[:, :, 0], cmds[:, :, 1]
    return {
        "status": {
            **_summary(ts, arrivals, status[:, :, 0]),
            "nonzero_error_frames": int(np.count_nonzero(np.any(errors, axis=1))),
            "nonzero_error_count": int(np.count_nonzero(errors)),
        },
        "commands": {
            **_summary(tc, received, cmds[:, :, 2]),
            "all_fields_constant": bool(np.all(cmds == cmds[0])),
            "all_kp_positive": bool(np.all(kp > 0)),
            "kp_min": float(kp.min()), "kp_max": float(kp.max()),
            "kd_min": float(kd.min()), "kd_max": float(kd.max()),
            "nonzero_spd_count": int(np.count_nonzero(cmds[:, :, 3])),
            "nonzero_tor_count": int(np.count_nonzero(cmds[:, :, 4])),
        },
        "overlap": {
            "duration_s": float(max(0, min(ts[-1], tc[-1]) - max(ts[0], tc[0])) / _NS),
            "command_start_from_feedback_s": float((tc[0] - ts[0]) / _NS),
            "command_end_minus_feedback_end_s": float((tc[-1] - ts[-1]) / _NS),
            "commands_in_feedback_window": int(np.count_nonzero((ts[0] <= tc) & (tc <= ts[-1]))),
            "feedback_in_command_window": int(np.count_nonzero((tc[0] <= ts) & (ts <= tc[-1]))),
        },
    }
