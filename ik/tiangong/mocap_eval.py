"""Replay only wrist pose deltas from a recorded CSV through offline IK."""

import argparse
import csv
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pinocchio as pin

from .refine import (
    HOME,
    MAX_STEP,
    POS_TOL,
    ROOT,
    ROT_TOL,
    FullFK,
    TiangongIK,
    evaluate,
)

WINDOW = 256


def read_wrists(path):
    """Use wrist XYZ and hand WXYZ as in uncalibrated replay_anatomical_wrist_pose."""
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        times, samples = [], []
        for row in reader:
            times.append(float(row["systemTimestampUs"]))
            samples.append(
                [
                    [float(row[f"pos_{side}_wrist_{a}"]) for a in "XYZ"]
                    + [float(row[f"quat_{side}_hand_{a}"]) for a in "WXYZ"]
                    for side in ("left", "right")
                ]
            )
    times = np.array(times)
    samples = np.array(samples)
    if (
        len(times) <= WINDOW
        or not np.isfinite(times).all()
        or not (np.diff(times) > 0).all()
        or not np.isfinite(samples).all()
    ):
        raise ValueError(
            "Need an ordered, finite wrist recording longer than the window"
        )
    # mocap_csv_format.timestamp_us_from_csv treats legacy timestamps as ms.
    seconds = (times - times[0]) / (1e6 if times[0] >= 1e14 else 1e3)
    quats = samples[:, :, 3:]
    norms = np.linalg.norm(quats, axis=2, keepdims=True)
    if (norms < 1e-8).any() or not np.isfinite(norms).all():
        raise ValueError("Invalid wrist quaternion")
    rotations = np.array(
        [[pin.Quaternion(*q).matrix() for q in pair] for pair in quats / norms]
    )
    return seconds, samples[:, :, :3], rotations


def wrist_targets(ik, home_tcp, positions, rotations, pos_gain, rot_gain):
    """Scale the relative motion in world coordinates before applying the TCP offset."""
    home_wrist = home_tcp @ ik.tcp_to_wrist
    targets = []
    for pos, rot in zip(positions[1:], rotations[1:]):
        wrist = home_wrist.copy()
        wrist[:, :3, 3] += pos_gain * (pos - positions[0])
        for i in range(2):
            delta = rot[i] @ rotations[0, i].T
            wrist[i, :3, :3] = (
                pin.exp3(rot_gain * pin.log3(delta)) @ home_wrist[i, :3, :3]
            )
        targets.append(wrist @ ik.wrist_to_tcp)
    return targets


def benchmark(path):
    time_s, pos, rot = read_wrists(path)
    travel = np.linalg.norm(np.diff(pos, axis=0), axis=2).sum(axis=1)
    # Select by input motion only. The first sample anchors each segment and
    # is excluded from scoring. Neither solver sees future frames.
    distances = np.convolve(travel, np.ones(WINDOW), mode="valid")
    first = int(np.argmax(distances))
    if distances[first] < 0.01:
        raise ValueError("No moving wrist segment")
    ik, fk = TiangongIK(), FullFK()
    report = {
        "capture_sha256": sha256(path.read_bytes()).hexdigest(),
        "rows": len(time_s),
        "duration_s": float(time_s[-1]),
        "selection": "Full capture and overlapping 256-step window of maximum summed wrist path.",
        "mapping": "Wrist XYZ and hand WXYZ relative to segment start, aligned axes and synthetic robot start.",
        "scope": "Offline IK on consecutive CSV rows, no live pacing, calibration, control loop or hardware.",
        "scoring": "Worse TCP each frame, holds included, same thresholds as synthetic tests.",
        "max_step_rad": MAX_STEP,
        "position_tol_m": POS_TOL,
        "orientation_tol_rad": ROT_TOL,
        "cases": {},
    }
    # Position and orientation gains from run_ik_config.json replay settings.
    for label, start, stop in (
        ("full", 0, len(time_s)),
        ("active", first, first + WINDOW + 1),
    ):
        targets = wrist_targets(
            ik, fk.poses(HOME), pos[start:stop], rot[start:stop], 0.35, 0.25
        )
        case = {
            "reference_row_zero_based": start,
            "duration_s": float(time_s[stop - 1] - time_s[start]),
            "position_gain": 0.35,
            "rotation_gain": 0.25,
        }
        for method, refine in (("original", False), ("refined", True)):
            ik.solve(HOME, targets[0], refine=refine)
            case[method] = evaluate(ik, fk, HOME, targets, refine)
        report["cases"][label] = case
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "evidence/mocap.json")
    args = parser.parse_args()
    report = benchmark(args.capture)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(args.output)
