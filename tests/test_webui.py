"""Integration and design-constraint tests for the Platform IK minimalist WebUI."""

from __future__ import annotations

import http.client
import json
import math
from pathlib import Path
import re
import threading
import unittest
from typing import Any

import numpy as np

from ik.types import Pose
from ik.webui.server import STATIC_DIR, create_server, rot_matrix_to_rpy_deg


REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures"


class TestWebUIStaticDesignConstraints(unittest.TestCase):
    """Enforce zero-fluff CAD aesthetic: no gradients, no status dots, no emojis, no CDN."""

    def _read_static(self, name: str) -> str:
        path = STATIC_DIR / name
        self.assertTrue(path.is_file(), f"Missing static asset: {path}")
        return path.read_text(encoding="utf-8")

    def test_zero_gradients_glass_shadows_or_status_dots(self) -> None:
        css = self._read_static("style.css")
        html = self._read_static("index.html")
        js = self._read_static("app.js")
        combined = "\n".join((css, html, js))

        forbidden_css = [
            r"linear-gradient",
            r"radial-gradient",
            r"conic-gradient",
            r"backdrop-filter",
            r"box-shadow",
            r"border-radius\s*:\s*50%",
            r"border-radius\s*:\s*999",
            r"@keyframes",
            r"status-dot",
        ]
        for pat in forbidden_css:
            self.assertIsNone(
                re.search(pat, css, flags=re.IGNORECASE),
                f"Forbidden CSS pattern matched: {pat}",
            )

        self.assertNotIn("<svg", html.lower(), "Decorative SVG elements are forbidden")
        self.assertIsNone(
            re.search(r"https?://", combined, flags=re.IGNORECASE),
            "External CDN or remote URLs are forbidden (must be 100% offline)",
        )

    def test_zero_emojis_or_prose(self) -> None:
        for name in ("index.html", "style.css", "app.js"):
            text = self._read_static(name)
            non_ascii = [ch for ch in text if ord(ch) > 127]
            self.assertEqual(
                non_ascii,
                [],
                f"{name} must remain pure ASCII (no emojis or decorative symbols), found: {non_ascii[:10]}",
            )

        html_lower = self._read_static("index.html").lower()
        for phrase in ("welcome", "powered by", "select a robot", "get started", "interactive 3d"):
            self.assertNotIn(phrase, html_lower, f"Marketing/descriptive prose forbidden: {phrase!r}")

    def test_flat_cad_palette_and_single_viewport(self) -> None:
        css = self._read_static("style.css")
        for token in ("#f4f5f6", "#ffffff", "#111315", "#5c636a", "#d5d8dc", "#2f5d8a"):
            self.assertIn(token, css)
        self.assertIn("100vh", css)
        self.assertIn("overflow: hidden", css)
        self.assertIn("tabular-nums", css)
        # Current EE column width fix: ensure values like -399.07 mm / -145.90 deg never truncate
        self.assertIn(".kv-table.kv-ee td.v", css)
        self.assertIn("width: 39%", css)

        html = self._read_static("index.html")
        for elem_id in (
            'id="collision-toggle"',
            'id="obstacle-select"',
            'id="plan-btn"',
            'id="out-clearance"',
            'id="out-detour"',
            'id="out-dur"',
            'id="out-pair"',
            'class="kv-table kv-ee"',
        ):
            self.assertIn(elem_id, html, f"Missing expected control/readout: {elem_id}")


class TestRpyRoundTrip(unittest.TestCase):
    def test_rpy_conversion_roundtrip_and_gimbal_lock(self) -> None:
        samples = [
            (0.0, 0.0, 0.0),
            (35.0, -20.0, 110.0),
            (-145.0, 42.5, -75.0),
            (0.0, 90.0, 48.0),
            (0.0, -90.0, -33.0),
        ]
        for r, p, y in samples:
            pose = Pose.from_rpy(r, p, y, x=0.1, y=-0.2, z=0.3, degrees=True)
            r2, p2, y2 = rot_matrix_to_rpy_deg(pose.rotation)
            pose2 = Pose.from_rpy(r2, p2, y2, x=0.1, y=-0.2, z=0.3, degrees=True)
            np.testing.assert_allclose(pose2.rotation, pose.rotation, atol=1e-6)


class TestWebUIServerAPI(unittest.TestCase):
    server: Any
    thread: threading.Thread
    port: int

    @classmethod
    def setUpClass(cls) -> None:
        cls.server = create_server(host="127.0.0.1", port=0, robot="cobot_6dof", quiet=True)
        cls.port = int(cls.server.server_address[1])
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=3.0)

    def _request(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
    ) -> tuple[int, dict[str, str], bytes]:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=15)
        try:
            headers = {}
            payload = None
            if body is not None:
                payload = json.dumps(body).encode("utf-8")
                headers["Content-Type"] = "application/json"
            conn.request(method, path, body=payload, headers=headers)
            resp = conn.getresponse()
            raw = resp.read()
            resp_headers = {k.lower(): v for k, v in resp.getheaders()}
            return resp.status, resp_headers, raw
        finally:
            conn.close()

    def _json(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
        expected_status: int = 200,
    ) -> dict[str, Any]:
        status, _, raw = self._request(method, path, body)
        self.assertEqual(status, expected_status, f"{method} {path} returned {status}: {raw!r}")
        return json.loads(raw.decode("utf-8"))

    def test_static_routes_and_security(self) -> None:
        status, hdrs, raw = self._request("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn("text/html", hdrs.get("content-type", ""))
        self.assertIn(b"PLATFORM IK", raw)

        for rel, mime in (
            ("/static/style.css", "text/css"),
            ("/static/app.js", "application/javascript"),
        ):
            st, hd, data = self._request("GET", rel)
            self.assertEqual(st, 200)
            self.assertIn(mime, hd.get("content-type", ""))
            self.assertGreater(len(data), 100)

        st_trav, _, _ = self._request("GET", "/static/../server.py")
        self.assertIn(st_trav, (403, 404))

        st_404, _, _ = self._request("GET", "/api/does_not_exist")
        self.assertEqual(st_404, 404)

    def test_robots_catalog_and_all_7_archetypes_load_and_fk(self) -> None:
        catalog = self._json("GET", "/api/robots")
        names = [r["name"] for r in catalog["robots"]]
        expected = [
            "scara_4dof",
            "arm_5dof",
            "cobot_6dof",
            "redundant_7dof",
            "mobile_prismatic_8dof",
            "dual_arm_fixed_14dof",
            "humanoid_waist_15dof",
        ]
        self.assertEqual(names, expected)
        self.assertEqual(
            set(catalog["control_modes"]),
            {"position", "velocity", "delta_position", "trajectory"},
        )
        self.assertEqual(
            set(catalog["task_modes"]),
            {"pose", "position_only", "axis_free", "position_yaw", "orientation_only"},
        )

        for rname in expected:
            loaded = self._json("POST", "/api/load", {"robot": rname})
            self.assertEqual(loaded["robot"]["id"], rname)
            dof = loaded["robot"]["dof"]
            self.assertEqual(len(loaded["q"]), dof)
            self.assertEqual(len(loaded["skeleton"]["joints"]), dof)
            self.assertGreater(len(loaded["skeleton"]["segments"]), 0)
            self.assertEqual(
                set(loaded["ee_poses"].keys()),
                {ee["name"] for ee in loaded["robot"]["end_effectors"]},
            )
            self.assertTrue(loaded["collision_enabled"])
            self.assertIn("collision", loaded)
            self.assertIn("collision_geometry", loaded)
            for key in ("in_collision", "min_clearance_mm", "worst_pair", "witness_a", "witness_b"):
                self.assertIn(key, loaded["collision"])
            for key in ("capsules", "spheres", "boxes"):
                self.assertIn(key, loaded["collision_geometry"])

            # Perturb joint 0 slightly via /api/fk and then reset.
            q_mod = list(loaded["q"])
            j0 = loaded["robot"]["joints"][0]
            q_mod[0] = min(j0["upper"] - 1e-3, max(j0["lower"] + 1e-3, q_mod[0] + 0.05))
            fk = self._json("POST", "/api/fk", {"q": q_mod})
            self.assertAlmostEqual(fk["q"][0], q_mod[0], places=6)
            self.assertIn("collision", fk)
            self.assertIn("collision_geometry", fk)
            reset = self._json("POST", "/api/fk", {"reset": True})
            self.assertAlmostEqual(reset["q"][0], loaded["q"][0], places=6)

    def test_all_4_control_modes_across_multiple_archetypes(self) -> None:
        matrix = [
            ("scara_4dof", "position_yaw"),
            ("arm_5dof", "axis_free"),
            ("cobot_6dof", "pose"),
            ("redundant_7dof", "position_only"),
            ("mobile_prismatic_8dof", "pose"),
            ("dual_arm_fixed_14dof", "pose"),
            ("humanoid_waist_15dof", "pose"),
        ]

        for idx, (rname, task_mode) in enumerate(matrix):
            with self.subTest(robot=rname, task_mode=task_mode):
                loaded = self._json("POST", "/api/load", {"robot": rname, "task_mode": task_mode})
                q_nom = loaded["q"]

                rnd = self._json("POST", "/api/random", {"seed": 100 + idx})
                targets = {
                    ee: {"pos_mm": t["pos_mm"], "rpy_deg": t["rpy_deg"]}
                    for ee, t in rnd["targets"].items()
                }

                # 1. Position IK
                pos_res = self._json(
                    "POST",
                    "/api/solve",
                    {
                        "control_mode": "position",
                        "task_mode": task_mode,
                        "q": q_nom,
                        "targets": targets,
                    },
                )
                self.assertTrue(pos_res["success"], pos_res.get("message"))
                self.assertEqual(pos_res["status"], "OK")
                self.assertLess(pos_res["pos_err_mm"], 0.5)
                self.assertLess(pos_res["ori_err_deg"], 0.5)
                self.assertGreaterEqual(pos_res["solve_time_ms"], 0.0)
                self.assertIsNotNone(pos_res["iterations"])

                # 2. Velocity IK (pose servo)
                vel_res = self._json(
                    "POST",
                    "/api/solve",
                    {
                        "control_mode": "velocity",
                        "task_mode": task_mode,
                        "q": q_nom,
                        "targets": targets,
                        "dt": 0.02,
                    },
                )
                self.assertTrue(vel_res["success"], vel_res.get("message"))
                self.assertEqual(vel_res["status"], "OK")
                self.assertEqual(len(vel_res["joint_velocities"]), loaded["robot"]["dof"])

                # 3. Delta-position IK
                delta_res = self._json(
                    "POST",
                    "/api/solve",
                    {
                        "control_mode": "delta_position",
                        "task_mode": task_mode,
                        "q": q_nom,
                        "targets": targets,
                        "dt": 0.02,
                    },
                )
                self.assertTrue(delta_res["success"], delta_res.get("message"))
                self.assertEqual(delta_res["status"], "OK")
                self.assertEqual(len(delta_res["joint_deltas"]), loaded["robot"]["dof"])

                # 4. Trajectory mode (via /api/trajectory)
                rnd2 = self._json("POST", "/api/random", {"seed": 200 + idx})
                targets2 = {
                    ee: {"pos_mm": t["pos_mm"], "rpy_deg": t["rpy_deg"]}
                    for ee, t in rnd2["targets"].items()
                }
                profile = "quintic" if idx % 2 == 0 else "trapezoidal"
                traj_res = self._json(
                    "POST",
                    "/api/trajectory",
                    {
                        "waypoints": [targets, targets2],
                        "q_start": q_nom,
                        "dt": 0.02,
                        "profile": profile,
                        "task_mode": task_mode,
                    },
                )
                self.assertTrue(traj_res["success"], traj_res.get("message"))
                self.assertEqual(traj_res["status"], "OK")
                self.assertGreaterEqual(traj_res["num_points"], 2)
                self.assertGreater(traj_res["duration_s"], 0.0)
                self.assertGreaterEqual(len(traj_res["points"]), 2)
                self.assertEqual(set(traj_res["ee_paths"].keys()), set(targets.keys()))
                self.assertLess(traj_res["pos_err_mm"], 0.5)

    def test_velocity_explicit_twist_and_solve_trajectory_dispatch(self) -> None:
        loaded = self._json("POST", "/api/load", {"robot": "cobot_6dof"})
        q_nom = loaded["q"]
        vel_tw = self._json(
            "POST",
            "/api/solve",
            {
                "control_mode": "velocity",
                "task_mode": "pose",
                "q": q_nom,
                "dt": 0.02,
                "twists": {
                    "ee": {
                        "linear_mm_s": [20.0, 0.0, -10.0],
                        "angular_deg_s": [0.0, 0.0, 5.0],
                        "frame": "tool",
                    }
                },
            },
        )
        self.assertTrue(vel_tw["success"], vel_tw.get("message"))
        self.assertEqual(vel_tw["status"], "OK")
        self.assertTrue(any(abs(v) > 1e-6 for v in vel_tw["joint_velocities"].values()))

        # Trajectory via /api/solve dispatch
        rnd = self._json("POST", "/api/random", {"seed": 77})
        targets = {
            ee: {"pos_mm": t["pos_mm"], "rpy_deg": t["rpy_deg"]}
            for ee, t in rnd["targets"].items()
        }
        traj = self._json(
            "POST",
            "/api/solve",
            {
                "control_mode": "trajectory",
                "waypoints": [targets],
                "q": q_nom,
                "dt": 0.02,
            },
        )
        self.assertTrue(traj["success"])
        self.assertGreaterEqual(traj["num_points"], 2)

        # Straight clear /api/trajectory must report detour_used=False
        q_near = list(q_nom)
        q_near[0] += 0.08
        fk_near = self._json("POST", "/api/fk", {"q": q_near})
        near_targets = {
            ee: {"pos_mm": p["pos_mm"], "rpy_deg": p["rpy_deg"]}
            for ee, p in fk_near["ee_poses"].items()
        }
        traj_clear = self._json(
            "POST",
            "/api/trajectory",
            {
                "waypoints": [near_targets],
                "q_start": q_nom,
                "dt": 0.02,
                "collision_enabled": True,
                "obstacle": "none",
            },
        )
        self.assertTrue(traj_clear["success"], traj_clear.get("message"))
        self.assertFalse(traj_clear["detour_used"])

    def test_custom_local_urdf_and_json_loading_and_errors(self) -> None:
        urdf_path = FIXTURES_DIR / "redundant_arm.urdf"
        json_path = FIXTURES_DIR / "redundant_arm.json"
        self.assertTrue(urdf_path.is_file())
        self.assertTrue(json_path.is_file())

        res_u = self._json("POST", "/api/load", {"path": str(urdf_path), "obstacle": "none", "collision_enabled": True})
        self.assertEqual(res_u["robot"]["source"], "file")
        self.assertGreater(res_u["robot"]["dof"], 0)
        self.assertGreater(len(res_u["skeleton"]["segments"]), 0)
        self.assertIn("collision", res_u)
        self.assertGreater(len(res_u["collision_geometry"]["capsules"]), 0)

        res_j = self._json("POST", "/api/load", {"path": str(json_path)})
        self.assertEqual(res_j["robot"]["source"], "file")
        self.assertGreater(res_j["robot"]["dof"], 0)

        # Missing file -> 404
        err_404 = self._json("POST", "/api/load", {"path": str(FIXTURES_DIR / "no_such_robot.urdf")}, expected_status=404)
        self.assertIn("error", err_404)

        # Invalid control mode -> 400
        err_400 = self._json("POST", "/api/solve", {"control_mode": "invalid_mode"}, expected_status=400)
        self.assertIn("error", err_400)

        # Invalid q length -> 400
        err_q = self._json("POST", "/api/fk", {"q": [0.0]}, expected_status=400)
        self.assertIn("error", err_q)

        # Invalid obstacle / collision_enabled / missing plan_motion targets -> 400
        err_obs = self._json("POST", "/api/collision", {"obstacle": "pyramid"}, expected_status=400)
        self.assertIn("error", err_obs)
        err_col = self._json("POST", "/api/collision", {"collision_enabled": "maybe"}, expected_status=400)
        self.assertIn("error", err_col)
        err_pm = self._json("POST", "/api/plan_motion", {}, expected_status=400)
        self.assertIn("error", err_pm)

        # Malformed field types (TypeError) -> 400
        err_dt = self._json("POST", "/api/solve", {"control_mode": "position", "dt": None}, expected_status=400)
        self.assertIn("error", err_dt)
        err_seed = self._json("POST", "/api/random", {"seed": []}, expected_status=400)
        self.assertIn("error", err_seed)

        # Negative Content-Length -> 400
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            conn.putrequest("POST", "/api/fk")
            conn.putheader("Content-Length", "-1")
            conn.putheader("Content-Type", "application/json")
            conn.endheaders()
            resp = conn.getresponse()
            raw = resp.read()
            self.assertEqual(resp.status, 400, f"Expected 400 for negative Content-Length, got {resp.status}: {raw!r}")
        finally:
            conn.close()

    def test_collision_toggles_solve_and_plan_motion(self) -> None:
        # 1. Humanoid waist 15-DoF: collision ON/OFF on /api/solve and /api/plan_motion
        loaded_h = self._json(
            "POST",
            "/api/load",
            {"robot": "humanoid_waist_15dof", "collision_enabled": True, "obstacle": "none"},
        )
        self.assertTrue(loaded_h["collision_enabled"])
        self.assertFalse(loaded_h["collision"]["in_collision"])
        self.assertGreater(len(loaded_h["collision_geometry"]["capsules"]), 0)
        q_h0 = loaded_h["q"]

        rnd_h = self._json("POST", "/api/random", {"seed": 42})
        targets_h = {
            ee: {"pos_mm": t["pos_mm"], "rpy_deg": t["rpy_deg"]}
            for ee, t in rnd_h["targets"].items()
        }

        solve_on = self._json(
            "POST",
            "/api/solve",
            {
                "control_mode": "position",
                "q": q_h0,
                "targets": targets_h,
                "collision_enabled": True,
            },
        )
        self.assertTrue(solve_on["success"], solve_on.get("message"))
        self.assertTrue(solve_on["collision_enabled"])
        self.assertFalse(solve_on["collision"]["in_collision"])
        self.assertIn("collision_geometry", solve_on)

        solve_off = self._json(
            "POST",
            "/api/solve",
            {
                "control_mode": "position",
                "q": q_h0,
                "targets": targets_h,
                "collision_enabled": False,
            },
        )
        self.assertTrue(solve_off["success"], solve_off.get("message"))
        self.assertFalse(solve_off["collision_enabled"])
        self.assertIn("collision", solve_off)

        plan_h = self._json(
            "POST",
            "/api/plan_motion",
            {
                "q": q_h0,
                "targets": targets_h,
                "collision_enabled": True,
                "dt": 0.02,
                "rng_seed": 42,
            },
        )
        self.assertTrue(plan_h["success"], plan_h.get("message"))
        self.assertEqual(plan_h["status"], "OK")
        self.assertGreater(plan_h["duration_s"], 0.0)
        self.assertGreaterEqual(plan_h["solve_ms"], 0.0)
        self.assertIsInstance(plan_h["detour_used"], bool)
        self.assertFalse(plan_h["in_collision"])
        self.assertGreaterEqual(len(plan_h["points"]), 2)
        self.assertIn("collision", plan_h["points"][0])
        self.assertIn("collision_geometry", plan_h["points"][0])
        self.assertIn("skeleton", plan_h["points"][0])
        self.assertIn("min_clearance_mm", plan_h["points"][0])
        self.assertLess(plan_h["pos_err_mm"], 1.0)

        # 2. Cobot 6-DoF with obstacle presets (front_box & table) + /api/plan_motion
        loaded_c = self._json(
            "POST",
            "/api/load",
            {"robot": "cobot_6dof", "collision_enabled": True, "obstacle": "front_box"},
        )
        self.assertEqual(loaded_c["obstacle"], "front_box")
        self.assertFalse(loaded_c["collision"]["in_collision"])
        obs_boxes = [b for b in loaded_c["collision_geometry"]["boxes"] if b.get("is_obstacle")]
        self.assertEqual(len(obs_boxes), 1)
        q_c0 = loaded_c["q"]

        rnd_c = self._json("POST", "/api/random", {"seed": 73})
        targets_c = {
            ee: {"pos_mm": t["pos_mm"], "rpy_deg": t["rpy_deg"]}
            for ee, t in rnd_c["targets"].items()
        }
        plan_c = self._json(
            "POST",
            "/api/plan_motion",
            {
                "q": q_c0,
                "targets": targets_c,
                "collision_enabled": True,
                "obstacle": "front_box",
                "dt": 0.02,
                "rng_seed": 73,
            },
        )
        self.assertTrue(plan_c["success"], plan_c.get("message"))
        self.assertEqual(plan_c["obstacle"], "front_box")
        self.assertFalse(plan_c["in_collision"])
        self.assertGreater(plan_c["duration_s"], 0.0)
        self.assertGreaterEqual(len(plan_c["points"]), 2)
        self.assertEqual(
            len([b for b in plan_c["collision_geometry"]["boxes"] if b.get("is_obstacle")]),
            1,
        )

        # Switch to table obstacle and back to none via /api/collision
        tab = self._json("POST", "/api/collision", {"obstacle": "table", "collision_enabled": True})
        self.assertEqual(tab["obstacle"], "table")
        self.assertEqual(
            len([b for b in tab["collision_geometry"]["boxes"] if b.get("is_obstacle")]),
            1,
        )
        cleared = self._json("POST", "/api/collision", {"obstacle": "none", "collision_enabled": True})
        self.assertEqual(cleared["obstacle"], "none")
        self.assertEqual(
            len([b for b in cleared["collision_geometry"]["boxes"] if b.get("is_obstacle")]),
            0,
        )


if __name__ == "__main__":
    unittest.main()
