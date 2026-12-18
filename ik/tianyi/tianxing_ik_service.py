#!/usr/bin/env python3
"""Loopback-only numerical IK service; never imports ROS or controls hardware."""

import argparse
import json
import logging
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from tianxing_ik import (ARM_JOINTS, TORSO_JOINTS, VERSION, TianxingArmIK,
                         pose_to_matrix)

SOLVERS = {}
MAX_BODY_BYTES = 16384


class IKHandler(BaseHTTPRequestHandler):
    server_version = "TianyiIK/2.0"

    def _send(self, status, payload):
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path not in ("/health", "/"):
            self._send(404, {"success": False, "error": "not found"})
            return
        self._send(200, {
            "ok": len(SOLVERS) == 2, "service": "tianxing_ik", "version": VERSION,
            "sides": list(SOLVERS), "frame_id": "base_footprint",
            "tip_frames": {side: f"{side}_tcp_link" for side in SOLVERS},
            "urdf": next(iter(SOLVERS.values())).urdf_path,
            "model_sha256": next(iter(SOLVERS.values())).model_sha256,
            "contract": "tianxing-tcp-base-v2",
            "input_description": "base_footprint TCP xyz + normalized xyzw; measured arm seed + four torso radians",
            "torso_joint_names": list(TORSO_JOINTS), "joint_names": ARM_JOINTS,
            "collision_checked": False,
        })

    def do_POST(self):
        if self.path != "/solve":
            self._send(404, {"success": False, "error": "not found"})
            return
        try:
            if self.headers.get("Transfer-Encoding"):
                raise ValueError("Transfer-Encoding is unsupported")
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_BODY_BYTES:
                raise ValueError(f"Content-Length must be in [1, {MAX_BODY_BYTES}]")
            self.connection.settimeout(3)
            raw = self.rfile.read(length)
            if len(raw) != length:
                raise ValueError("incomplete request body")
            payload = json.loads(raw.decode("utf-8"), parse_constant=lambda value: (
                (_ for _ in ()).throw(ValueError(f"invalid JSON constant: {value}"))))
            if not isinstance(payload, dict):
                raise ValueError("request must be a JSON object")
            side = payload["side"]
            if side not in SOLVERS:
                raise ValueError("side must be left or right")
            if payload.get("frame_id", "base_footprint") != "base_footprint":
                raise ValueError("only base_footprint TCP targets are accepted")
            target = pose_to_matrix(payload["position"], payload["orientation"])
            diversity = bool(payload.get("diversity", False))
            avoid_torso = bool(payload.get("avoid_torso", False))
            max_candidates = int(payload.get("max_candidates", 8))
            result = SOLVERS[side].solve(
                target, payload["seed"], payload["torso"],
                payload.get("position_tolerance", 0.001),
                payload.get("orientation_tolerance", 0.005),
                diversity=diversity,
                avoid_torso=avoid_torso,
                max_candidates=max_candidates,
            )
            result.update(side=side, frame_id="base_footprint", tip_frame=f"{side}_tcp_link",
                          contract="tianxing-tcp-base-v2")
            pos_mm = float(result.get("position_error", -1.0)) * 1000.0
            ori_deg = float(result.get("orientation_error", -1.0)) * 57.2957795
            positions = result.get("positions") or []
            sh_roll = float(positions[1]) if len(positions) >= 2 else float("nan")
            logging.info(
                "SOLVE side=%s ok=%s div=%s avoid_torso=%s cands=%d pos=%.2fmm ori=%.2fdeg "
                "sh_roll=%.3f margin=%.3f ms=%.1f reason=%s",
                side, result.get("success"), diversity, avoid_torso,
                len(result.get("candidates") or []), pos_mm, ori_deg, sh_roll,
                float(result.get("min_limit_margin", -1.0)),
                float(result.get("solve_ms", 0.0)), result.get("reason"),
            )
            self._send(200, result)
        except (ValueError, KeyError, TypeError, OverflowError) as exc:
            self._send(400, {"ok": False, "success": False, "reason": "invalid_request", "error": str(exc)})
        except Exception:
            logging.exception("IK request failed")
            self._send(500, {"ok": False, "success": False, "reason": "internal_error"})

    def log_message(self, fmt, *args):
        logging.info("%s - %s", self.address_string(), fmt % args)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1", choices=["127.0.0.1"])
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--urdf", default=os.path.join(os.path.dirname(__file__), "tianxing.urdf"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    for side in ("left", "right"):
        logging.info("Loading %s actual Tianyi arm model", side)
        SOLVERS[side] = TianxingArmIK(side, args.urdf)
    server = ThreadingHTTPServer((args.host, args.port), IKHandler)
    server.daemon_threads = True
    logging.info("%s ready on %s:%s", VERSION, args.host, args.port)
    try:
        server.serve_forever()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
