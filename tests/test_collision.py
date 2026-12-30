"""Unit tests for ik.collision: exact geometry, Jacobians, URDF synthesis, humanoids, latency."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import tempfile
import time
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.multi_robot_bench import ARCHETYPE_NAMES, get_archetype_specs, write_archetype_urdf
from ik.collision import (
    Box,
    Capsule,
    CollisionBody,
    CollisionModel,
    Sphere,
    point_box_signed_distance,
    point_segment_distance,
    segment_box_signed_distance,
    segment_segment_distance,
)
from ik.config import EndEffectorConfig, RobotConfig
from ik.kinematics import RobotKinematics


FIXTURE_ARM_URDF = ROOT / "tests" / "fixtures" / "redundant_arm.urdf"
TIANGONG_URDF = Path(
    r"D:\vr_pose_bridge\app\src\models\walker_tienkung_ei_description\walker_tienkung_ei.urdf"
)


def _rot_z(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)


def _rot_xyz(rx: float, ry: float, rz: float) -> np.ndarray:
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    rxm = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
    rym = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    rzm = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    return rzm @ rym @ rxm


class TestAnalyticGeometry(unittest.TestCase):
    """Exact analytic signed-distance tests including all degenerate & edge cases."""

    def test_point_segment_distance(self) -> None:
        # Interior projection
        d, c = point_segment_distance([0.5, 0.3, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0])
        self.assertAlmostEqual(d, 0.3, places=12)
        np.testing.assert_allclose(c, [0.5, 0.0, 0.0], atol=1e-12)

        # Clamped to start endpoint
        d, c = point_segment_distance([-0.4, 0.3, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0])
        self.assertAlmostEqual(d, 0.5, places=12)
        np.testing.assert_allclose(c, [0.0, 0.0, 0.0], atol=1e-12)

        # Degenerate zero-length segment
        d, c = point_segment_distance([1.0, 2.0, 2.0], [1.0, 2.0, 5.0], [1.0, 2.0, 5.0])
        self.assertAlmostEqual(d, 3.0, places=12)
        np.testing.assert_allclose(c, [1.0, 2.0, 5.0], atol=1e-12)

    def test_segment_segment_skew_parallel_crossing_and_degenerate(self) -> None:
        # Skew perpendicular segments separated by 0.4 along Z
        d, ca, cb = segment_segment_distance(
            [-1.0, 0.0, 0.0], [1.0, 0.0, 0.0],
            [0.0, -1.0, 0.4], [0.0, 1.0, 0.4],
        )
        self.assertAlmostEqual(d, 0.4, places=12)
        np.testing.assert_allclose(ca, [0.0, 0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(cb, [0.0, 0.0, 0.4], atol=1e-12)

        # Parallel overlapping segments (same direction): witness at overlap midpoint
        d, ca, cb = segment_segment_distance(
            [0.0, 0.0, 0.0], [1.0, 0.0, 0.0],
            [0.2, 0.5, 0.0], [0.8, 0.5, 0.0],
        )
        self.assertAlmostEqual(d, 0.5, places=12)
        np.testing.assert_allclose(ca, [0.5, 0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(cb, [0.5, 0.5, 0.0], atol=1e-12)

        # Parallel overlapping segments (opposite direction)
        d, ca, cb = segment_segment_distance(
            [0.0, 0.0, 0.0], [1.0, 0.0, 0.0],
            [0.8, 0.5, 0.0], [0.2, 0.5, 0.0],
        )
        self.assertAlmostEqual(d, 0.5, places=12)
        np.testing.assert_allclose(ca, [0.5, 0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(cb, [0.5, 0.5, 0.0], atol=1e-12)

        # Parallel non-overlapping segments
        d, ca, cb = segment_segment_distance(
            [0.0, 0.0, 0.0], [1.0, 0.0, 0.0],
            [2.0, 0.5, 0.0], [3.0, 0.5, 0.0],
        )
        self.assertAlmostEqual(d, math.hypot(1.0, 0.5), places=12)
        np.testing.assert_allclose(ca, [1.0, 0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(cb, [2.0, 0.5, 0.0], atol=1e-12)

        # Crossing segments (distance == 0)
        d, ca, cb = segment_segment_distance(
            [-1.0, 0.0, 0.0], [1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0], [0.0, 1.0, 0.0],
        )
        self.assertAlmostEqual(d, 0.0, places=12)
        np.testing.assert_allclose(ca, [0.0, 0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(cb, [0.0, 0.0, 0.0], atol=1e-12)

        # Degenerate zero-length segment vs segment, and point vs point
        d, ca, cb = segment_segment_distance(
            [0.5, 0.25, 0.0], [0.5, 0.25, 0.0],
            [0.0, 0.0, 0.0], [1.0, 0.0, 0.0],
        )
        self.assertAlmostEqual(d, 0.25, places=12)
        np.testing.assert_allclose(cb, [0.5, 0.0, 0.0], atol=1e-12)

        d, ca, cb = segment_segment_distance(
            [1.0, 2.0, 3.0], [1.0, 2.0, 3.0],
            [1.0, 5.0, 7.0], [1.0, 5.0, 7.0],
        )
        self.assertAlmostEqual(d, 5.0, places=12)

    def test_point_box_signed_distance_outside_and_inside(self) -> None:
        center = np.array([1.0, 0.0, 0.0])
        he = np.array([0.5, 0.3, 0.2])
        rot = _rot_z(math.radians(45.0))

        # Outside along rotated +X face by 0.25 m
        p_out = center + rot @ np.array([0.5 + 0.25, 0.1, 0.0])
        sd, q_box, n = point_box_signed_distance(p_out, center, he, rot)
        self.assertAlmostEqual(sd, 0.25, places=12)
        np.testing.assert_allclose(q_box, center + rot @ np.array([0.5, 0.1, 0.0]), atol=1e-12)
        np.testing.assert_allclose(n, -(rot @ np.array([1.0, 0.0, 0.0])), atol=1e-12)

        # Inside near rotated +Z face (depth 0.05)
        p_in = center + rot @ np.array([0.1, 0.0, 0.15])
        sd, q_box, n = point_box_signed_distance(p_in, center, he, rot)
        self.assertAlmostEqual(sd, -0.05, places=12)
        np.testing.assert_allclose(q_box, center + rot @ np.array([0.1, 0.0, 0.20]), atol=1e-12)
        # Moving p along -n = +Z increases signed distance toward 0
        np.testing.assert_allclose(-n, rot @ np.array([0.0, 0.0, 1.0]), atol=1e-12)

    def test_segment_box_signed_distance_outside_parallel_and_penetrating(self) -> None:
        center = np.array([0.0, 0.0, 0.0])
        he = np.array([0.5, 0.4, 0.3])

        # 1) Outside segment passing diagonally past corner (0.5, 0.4, 0.0)
        p0 = np.array([0.8, 0.0, 0.0])
        p1 = np.array([0.3, 0.9, 0.0])
        sd, pt_s, pt_b, n = segment_box_signed_distance(p0, p1, center, he)
        # Verify optimality by dense brute-force sampling on [0, 1]
        ts = np.linspace(0.0, 1.0, 20001)
        pts = p0[None, :] + ts[:, None] * (p1 - p0)[None, :]
        clamped = np.clip(pts, -he, he)
        brute = float(np.min(np.linalg.norm(pts - clamped, axis=1)))
        self.assertGreater(sd, 0.0)
        self.assertAlmostEqual(sd, brute, places=7)
        self.assertAlmostEqual(float(np.linalg.norm(pt_b - pt_s)), sd, places=10)
        np.testing.assert_allclose((pt_b - pt_s) / sd, n, atol=1e-10)

        # 1b) Grazing corner contact (sd == 0)
        sd_g, pt_sg, pt_bg, n_g = segment_box_signed_distance(
            [0.7, 0.0, 0.0], [0.3, 0.8, 0.0], center, he
        )
        self.assertAlmostEqual(sd_g, 0.0, places=12)
        np.testing.assert_allclose(pt_sg, [0.5, 0.4, 0.0], atol=1e-12)
        np.testing.assert_allclose(pt_bg, [0.5, 0.4, 0.0], atol=1e-12)
        self.assertAlmostEqual(float(np.linalg.norm(n_g)), 1.0, places=12)

        # 2) Segment parallel to +X face at x = 0.65
        sd, pt_s, pt_b, n = segment_box_signed_distance(
            [0.65, -0.2, 0.0], [0.65, 0.2, 0.0], center, he
        )
        self.assertAlmostEqual(sd, 0.15, places=12)
        np.testing.assert_allclose(pt_s, [0.65, 0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(pt_b, [0.5, 0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(n, [-1.0, 0.0, 0.0], atol=1e-12)

        # 3) Segment penetrating straight through rotated OBB center
        rot = _rot_xyz(0.3, -0.4, 0.5)
        p0_r = rot @ np.array([-1.0, 0.0, 0.0])
        p1_r = rot @ np.array([1.0, 0.0, 0.0])
        sd, pt_s, pt_b, n = segment_box_signed_distance(p0_r, p1_r, center, he, rot)
        # At center, nearest face is Z (he[2] = 0.3) -> signed distance = -0.3
        self.assertAlmostEqual(sd, -0.3, places=12)
        np.testing.assert_allclose(pt_s, [0.0, 0.0, 0.0], atol=1e-10)
        self.assertAlmostEqual(float(np.linalg.norm(n)), 1.0, places=12)

        # 4) Segment shallowly grazing/penetrating one corner inside OBB
        sd, pt_s, pt_b, n = segment_box_signed_distance(
            [0.4, -0.5, 0.0], [0.4, 0.5, 0.0], center, he
        )
        # Inside x=0.4 (depth 0.1 from +X face), y in [-0.4, 0.4] -> max depth is 0.1
        self.assertAlmostEqual(sd, -0.1, places=12)
        np.testing.assert_allclose(-n, [1.0, 0.0, 0.0], atol=1e-12)

    def test_box_box_separated_and_penetrating(self) -> None:
        from ik.collision import _box_box_signed_distance

        he = np.array([0.5, 0.5, 0.5])
        # Face-to-face separated by 0.25 m
        sd, pa, pb, n = _box_box_signed_distance(
            np.array([0.0, 0.0, 0.0]), he, np.eye(3),
            np.array([1.25, 0.0, 0.0]), he, np.eye(3),
        )
        self.assertAlmostEqual(sd, 0.25, places=12)
        np.testing.assert_allclose(n, [1.0, 0.0, 0.0], atol=1e-12)

        # Penetrating by 0.20 m along X
        sd, pa, pb, n = _box_box_signed_distance(
            np.array([0.0, 0.0, 0.0]), he, np.eye(3),
            np.array([0.80, 0.0, 0.0]), he, np.eye(3),
        )
        self.assertAlmostEqual(sd, -0.20, places=12)
        np.testing.assert_allclose(n, [1.0, 0.0, 0.0], atol=1e-12)

        # Rotated 45-deg box separated along X: half-diagonal = 0.5 * sqrt(2)
        rot45 = _rot_z(math.radians(45.0))
        expected_gap = 2.0 - 0.5 - 0.5 * math.sqrt(2.0)
        sd, pa, pb, n = _box_box_signed_distance(
            np.array([0.0, 0.0, 0.0]), he, np.eye(3),
            np.array([2.0, 0.0, 0.0]), he, rot45,
        )
        self.assertAlmostEqual(sd, expected_gap, places=10)
        np.testing.assert_allclose(n, [1.0, 0.0, 0.0], atol=1e-10)


class TestURDFParsingAndSynthesis(unittest.TestCase):
    """URDF primitive parsing, automatic bone/torso synthesis, and ACM across all archetypes."""

    def test_urdf_primitive_collision_parsing(self) -> None:
        urdf_xml = """<?xml version="1.0"?>
<robot name="prim_test">
  <link name="base_link">
    <collision>
      <origin xyz="0 0 0.1" rpy="0 0 0"/>
      <geometry><box size="0.2 0.2 0.2"/></geometry>
    </collision>
  </link>
  <link name="l1">
    <collision>
      <origin xyz="0 0 0.15" rpy="0 0 0"/>
      <geometry><cylinder radius="0.05" length="0.30"/></geometry>
    </collision>
  </link>
  <link name="l2">
    <collision>
      <origin xyz="0 0 0.10" rpy="0 0 0"/>
      <geometry><sphere radius="0.06"/></geometry>
    </collision>
  </link>
  <link name="l3">
    <collision>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry><mesh filename="dummy.stl"/></geometry>
    </collision>
  </link>
  <link name="tcp"/>
  <joint name="j1" type="revolute">
    <parent link="base_link"/><child link="l1"/>
    <origin xyz="0 0 0.2"/><axis xyz="0 0 1"/>
    <limit lower="-3.0" upper="3.0" effort="10" velocity="2"/>
  </joint>
  <joint name="j2" type="revolute">
    <parent link="l1"/><child link="l2"/>
    <origin xyz="0 0 0.3"/><axis xyz="0 1 0"/>
    <limit lower="-3.0" upper="3.0" effort="10" velocity="2"/>
  </joint>
  <joint name="j3" type="revolute">
    <parent link="l2"/><child link="l3"/>
    <origin xyz="0 0 0.25"/><axis xyz="0 1 0"/>
    <limit lower="-3.0" upper="3.0" effort="10" velocity="2"/>
  </joint>
  <joint name="j_tcp" type="fixed">
    <parent link="l3"/><child link="tcp"/>
    <origin xyz="0 0 0.15"/>
  </joint>
</robot>
"""
        with tempfile.TemporaryDirectory() as td:
            urdf_path = Path(td) / "prim_test.urdf"
            urdf_path.write_text(urdf_xml, encoding="utf-8")
            cfg = RobotConfig(
                urdf_path=urdf_path,
                base_frame="base_link",
                end_effectors=(EndEffectorConfig(name="ee", frame_name="tcp"),),
            )
            kin = RobotKinematics(cfg)
            cm = CollisionModel.from_kinematics(kin)
            by_name = {b.name: b for b in cm.bodies}

            self.assertIsInstance(by_name["base_link"].primitive, Box)
            np.testing.assert_allclose(by_name["base_link"].primitive.half_extents, [0.1, 0.1, 0.1])

            self.assertIsInstance(by_name["l1"].primitive, Capsule)
            np.testing.assert_allclose(by_name["l1"].primitive.p0, [0.0, 0.0, 0.0], atol=1e-12)
            np.testing.assert_allclose(by_name["l1"].primitive.p1, [0.0, 0.0, 0.3], atol=1e-12)
            self.assertAlmostEqual(by_name["l1"].primitive.radius, 0.05)

            self.assertIsInstance(by_name["l2"].primitive, Sphere)
            self.assertAlmostEqual(by_name["l2"].primitive.radius, 0.06)

            # Mesh-only link l3 should fall back to synthesized EE capsule
            l3_bodies = [b for b in cm.bodies if b.frame_name == "l3"]
            self.assertEqual(len(l3_bodies), 1)
            self.assertIsInstance(l3_bodies[0].primitive, Capsule)

    def test_all_7_archetypes_nominal_collision_free(self) -> None:
        specs = get_archetype_specs()
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            for name in ARCHETYPE_NAMES:
                spec = specs[name]
                urdf = write_archetype_urdf(name, td_p)
                cfg = RobotConfig(
                    urdf_path=urdf,
                    base_frame=spec.base_frame,
                    end_effectors=tuple(
                        EndEffectorConfig(name=ee_n, frame_name=ee_f)
                        for ee_n, ee_f in spec.ee_frames
                    ),
                    nominal_positions=spec.nominal_positions,
                )
                kin = RobotKinematics(cfg)
                cm = CollisionModel.from_kinematics(kin)
                rep = cm.check(kin.nominal_q)
                self.assertFalse(rep.in_collision, msg=f"{name} nominal should be collision-free")
                self.assertTrue(cm.is_collision_free(kin.nominal_q))
                self.assertGreater(len(cm.bodies), 0)
                self.assertGreater(len(cm.active_pairs), 0)
                self.assertAlmostEqual(rep.min_clearance_m, cm.min_clearance(kin.nominal_q), places=12)

                # Verify strict JSON wireframe export (no NaN/Infinity)
                wf = cm.wireframe_geometry(kin.nominal_q)
                raw = json.dumps(wf, allow_nan=False)
                self.assertIn("capsules", raw)
                self.assertFalse(wf["in_collision"])


class TestGradientsAndHumanoidCollisions(unittest.TestCase):
    """Finite-difference Jacobian checks, humanoid torso collisions, obstacles, and latency."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._tmp_dir = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _build_archetype(self, name: str) -> tuple[RobotKinematics, CollisionModel]:
        spec = get_archetype_specs()[name]
        urdf = write_archetype_urdf(name, self._tmp_dir)
        cfg = RobotConfig(
            urdf_path=urdf,
            base_frame=spec.base_frame,
            end_effectors=tuple(
                EndEffectorConfig(name=ee_n, frame_name=ee_f) for ee_n, ee_f in spec.ee_frames
            ),
            nominal_positions=spec.nominal_positions,
        )
        kin = RobotKinematics(cfg)
        cm = CollisionModel.from_kinematics(kin)
        return kin, cm

    def test_finite_difference_distance_jacobian_and_repulsion_gradient(self) -> None:
        kin, cm = self._build_archetype("humanoid_waist_15dof")
        # Add a rotated box obstacle near the left arm so capsule-capsule, capsule-sphere,
        # and capsule-box Jacobians are ALL exercised!
        obs_box = CollisionBody(
            name="front_box",
            primitive=Box(
                center=[0.32, 0.16, 0.22],
                half_extents=[0.08, 0.08, 0.12],
                rotation=_rot_xyz(0.2, -0.3, 0.4),
            ),
            frame_name="world",
            is_obstacle=True,
            category="obstacle",
        )
        cm.add_obstacle(obs_box)

        # Bring left arm closer to torso & obstacle without landing on a non-smooth kink
        q = kin.nominal_q.copy()
        q[kin.joint_q_indices["left_j1"]] = -0.55
        q[kin.joint_q_indices["left_j2"]] = -0.15
        q[kin.joint_q_indices["left_j4"]] = -1.35

        # 1) Verify individual distance_jacobian against central finite differences
        rep = cm.check(q)
        eps = 1e-6
        checked_self = False
        checked_box = False
        for pair in rep.pairs[:8]:
            jac_ana = cm.distance_jacobian(q, pair)
            jac_fd = np.zeros(kin.nq, dtype=float)
            for i in range(kin.nq):
                qp = q.copy()
                qm = q.copy()
                qp[i] += eps
                qm[i] -= eps
                dp = next(
                    p.distance_m
                    for p in cm.check(qp).pairs
                    if p.body_a == pair.body_a and p.body_b == pair.body_b
                )
                dm = next(
                    p.distance_m
                    for p in cm.check(qm).pairs
                    if p.body_a == pair.body_a and p.body_b == pair.body_b
                )
                jac_fd[i] = (dp - dm) / (2.0 * eps)
            np.testing.assert_allclose(
                jac_ana,
                jac_fd,
                atol=1e-5,
                rtol=1e-4,
                err_msg=f"Jacobian mismatch on pair ({pair.body_a}, {pair.body_b})",
            )
            if pair.body_b == "front_box" or pair.body_a == "front_box":
                checked_box = True
            else:
                checked_self = True
        self.assertTrue(checked_self)
        self.assertTrue(checked_box)

        # 2) Verify repulsion_gradient == -grad(repulsion_potential) via central FD
        infl = 0.25
        gain = 2.5
        g_ana = cm.repulsion_gradient(q, influence_distance_m=infl, gain=gain)
        self.assertGreater(float(np.linalg.norm(g_ana)), 1e-4)

        g_fd = np.zeros(kin.nq, dtype=float)
        for i in range(kin.nq):
            qp = q.copy()
            qm = q.copy()
            qp[i] += eps
            qm[i] -= eps
            up = cm.repulsion_potential(qp, influence_distance_m=infl, gain=gain)
            um = cm.repulsion_potential(qm, influence_distance_m=infl, gain=gain)
            g_fd[i] = -(up - um) / (2.0 * eps)
        np.testing.assert_allclose(g_ana, g_fd, atol=1e-5, rtol=1e-4)

        # 3) Verify repulsion_gradient pushes links APART (decreases potential, increases clearance)
        u0 = cm.repulsion_potential(q, influence_distance_m=infl, gain=gain)
        d0 = cm.min_clearance(q)
        q_step = q + 0.05 * (g_ana / float(np.linalg.norm(g_ana)))
        u1 = cm.repulsion_potential(q_step, influence_distance_m=infl, gain=gain)
        d1 = cm.min_clearance(q_step)
        self.assertLess(u1, u0)
        self.assertGreater(d1, d0)

        # 4) Verify active_distance_jacobians matches individual distance_jacobian
        active_jacs = cm.active_distance_jacobians(q, threshold_m=0.06)
        self.assertGreater(len(active_jacs), 0)
        for pair, j_vec in active_jacs:
            self.assertLess(pair.distance_m, 0.06)
            np.testing.assert_allclose(j_vec, cm.distance_jacobian(q, pair), atol=1e-12)

    def test_finite_difference_box_box_and_non_identity_base_frame(self) -> None:
        # Build a robot with non-identity base_frame ("link_1") and Box robot link vs Box obstacle
        kin = RobotKinematics(
            RobotConfig(
                urdf_path=FIXTURE_ARM_URDF,
                base_frame="link_1",
                end_effectors=(EndEffectorConfig(name="ee", frame_name="tcp"),),
            )
        )
        bodies = (
            CollisionBody(
                name="forearm_box",
                primitive=Box(center=[0.0, 0.0, -0.06], half_extents=[0.04, 0.04, 0.06]),
                frame_name="link_5",
            ),
        )
        obs = (
            CollisionBody(
                name="env_box",
                primitive=Box(
                    center=[0.05, 0.02, -0.35],
                    half_extents=[0.05, 0.06, 0.05],
                    rotation=_rot_xyz(0.1, 0.2, 0.3),
                ),
                frame_name="world",
                is_obstacle=True,
                category="obstacle",
            ),
        )
        cm = CollisionModel(kin, bodies, obstacles=obs)
        q = np.array([0.2, 0.15, -0.6, 0.3, -0.2, 0.1], dtype=float)
        rep = cm.check(q)
        self.assertEqual(len(rep.pairs), 1)
        pair = rep.worst_pair
        assert pair is not None

        jac_ana = cm.distance_jacobian(q, pair)
        eps = 1e-6
        jac_fd = np.zeros(kin.nq, dtype=float)
        for i in range(kin.nq):
            qp = q.copy()
            qm = q.copy()
            qp[i] += eps
            qm[i] -= eps
            jac_fd[i] = (cm.min_clearance(qp) - cm.min_clearance(qm)) / (2.0 * eps)
        np.testing.assert_allclose(jac_ana, jac_fd, atol=1e-4, rtol=1e-3)

    def test_humanoid_waist_15dof_cross_body_torso_penetration_and_path(self) -> None:
        kin, cm = self._build_archetype("humanoid_waist_15dof")

        # Start: left arm out to the left side (collision-free)
        q_start = kin.nominal_q.copy()
        q_start[kin.joint_q_indices["left_j1"]] = -0.30
        q_start[kin.joint_q_indices["left_j2"]] = 0.50
        q_start[kin.joint_q_indices["left_j4"]] = -0.90
        self.assertTrue(cm.is_collision_free(q_start))

        # Cross-body configuration: adduct left arm straight into the torso
        q_cross = kin.nominal_q.copy()
        q_cross[kin.joint_q_indices["left_j1"]] = -0.35
        q_cross[kin.joint_q_indices["left_j2"]] = -0.85
        q_cross[kin.joint_q_indices["left_j4"]] = -1.25
        rep_cross = cm.check(q_cross)
        self.assertTrue(rep_cross.in_collision)
        self.assertLess(rep_cross.min_clearance_m, 0.0)
        assert rep_cross.worst_pair is not None
        self.assertTrue(
            "torso" in rep_cross.worst_pair.body_a or "torso" in rep_cross.worst_pair.body_b,
            msg=f"Expected torso collision, got {rep_cross.worst_pair}",
        )

        # Verify gradient ascent pushes the penetrating arm OUT of the torso!
        q_cur = q_cross.copy()
        for _ in range(25):
            g = cm.repulsion_gradient(q_cur, influence_distance_m=0.08, gain=1.0)
            gn = float(np.linalg.norm(g))
            if gn < 1e-8:
                break
            q_cur = np.clip(q_cur + 0.04 * (g / gn), kin.lower_limits, kin.upper_limits)
        self.assertGreater(cm.min_clearance(q_cur), rep_cross.min_clearance_m + 0.05)

        # Swept path: start (free) -> cross (hit) -> start (free)
        path_rep = cm.check_path([q_start, q_cross, q_start], max_step_rad=0.05)
        self.assertTrue(path_rep.in_collision)
        self.assertEqual(path_rep.first_collision_segment, 0)
        self.assertGreater(path_rep.num_samples, 20)
        self.assertFalse(cm.is_path_collision_free([q_start, q_cross, q_start]))
        self.assertTrue(cm.is_path_collision_free([q_start, kin.nominal_q]))

    @unittest.skipUnless(TIANGONG_URDF.is_file(), "Tiangong 2 Pro URDF not available")
    def test_tiangong_real_urdf_torso_collision_and_repulsion(self) -> None:
        cfg = RobotConfig(
            urdf_path=TIANGONG_URDF,
            base_frame="pelvis",
            end_effectors=(
                EndEffectorConfig(name="left", frame_name="wrist_roll_l_link"),
                EndEffectorConfig(name="right", frame_name="wrist_roll_r_link"),
            ),
            nominal_positions={
                "shoulder_roll_l_joint": 0.25,
                "elbow_pitch_l_joint": -0.80,
                "shoulder_roll_r_joint": -0.25,
                "elbow_pitch_r_joint": -0.80,
            },
        )
        kin = RobotKinematics(cfg)
        cm = CollisionModel.from_kinematics(kin)

        # Nominal posture must be collision-free
        rep_nom = cm.check(kin.nominal_q)
        self.assertFalse(rep_nom.in_collision)
        self.assertGreater(rep_nom.min_clearance_m, 0.025)

        # Sweep left arm across chest into torso
        q_pen = kin.nominal_q.copy()
        q_pen[kin.joint_q_indices["shoulder_pitch_l_joint"]] = -0.35
        q_pen[kin.joint_q_indices["shoulder_roll_l_joint"]] = -0.30
        q_pen[kin.joint_q_indices["shoulder_yaw_l_joint"]] = -0.90
        q_pen[kin.joint_q_indices["elbow_pitch_l_joint"]] = -1.45
        rep_pen = cm.check(q_pen)
        self.assertTrue(rep_pen.in_collision)
        self.assertLess(rep_pen.min_clearance_m, 0.0)
        assert rep_pen.worst_pair is not None
        self.assertTrue(
            "torso" in rep_pen.worst_pair.body_a or "torso" in rep_pen.worst_pair.body_b,
            msg=f"Expected Tiangong torso collision, got {rep_pen.worst_pair}",
        )

        # Repulsion gradient separates penetrating arm from torso
        g = cm.repulsion_gradient(q_pen, influence_distance_m=0.08, gain=1.0)
        self.assertGreater(float(np.linalg.norm(g)), 1e-3)
        q_pushed = np.clip(
            q_pen + 0.05 * (g / float(np.linalg.norm(g))),
            kin.lower_limits,
            kin.upper_limits,
        )
        self.assertGreater(cm.min_clearance(q_pushed), rep_pen.min_clearance_m)

    def test_dynamic_obstacles_and_table_base_immunity(self) -> None:
        kin, cm = self._build_archetype("cobot_6dof")
        self.assertEqual(len(cm.obstacles), 0)

        # Table directly under base_link (z in [-0.10, 0.00]) should NOT collide with fixed base
        table = CollisionBody(
            name="table",
            primitive=Box(center=[0.0, 0.0, -0.05], half_extents=[0.8, 0.8, 0.05]),
            frame_name="world",
            is_obstacle=True,
            category="obstacle",
        )
        cm_table = cm.with_obstacles([table])
        self.assertEqual(len(cm.obstacles), 0)  # original unchanged
        self.assertEqual(len(cm_table.obstacles), 1)
        self.assertTrue(cm_table.is_collision_free(kin.nominal_q))

        # Place a sphere obstacle directly at current EE position -> MUST collide!
        ee_pos = kin.forward_kinematics(kin.nominal_q)["ee"].position
        ball = CollisionBody(
            name="ee_blocker",
            primitive=Sphere(center=ee_pos, radius=0.05),
            frame_name="world",
            is_obstacle=True,
            category="obstacle",
        )
        cm.add_obstacle(ball)
        rep = cm.check(kin.nominal_q)
        self.assertTrue(rep.in_collision)
        self.assertLess(rep.min_clearance_m, 0.0)
        assert rep.worst_pair is not None
        self.assertIn("ee_blocker", (rep.worst_pair.body_a, rep.worst_pair.body_b))

        # Removing obstacle restores collision-free state
        self.assertTrue(cm.remove_obstacle("ee_blocker"))
        self.assertFalse(cm.remove_obstacle("nonexistent"))
        self.assertTrue(cm.is_collision_free(kin.nominal_q))

        cm.add_obstacle(ball)
        cm.clear_obstacles()
        self.assertEqual(len(cm.obstacles), 0)

    def test_mixed_prismatic_path_step_sizing(self) -> None:
        kin, cm = self._build_archetype("mobile_prismatic_8dof")
        q0 = kin.nominal_q.copy()
        q1 = kin.nominal_q.copy()
        # Move prismatic rail by 0.20 m -> at max_step_m=0.02, requires >= 10 steps (+1 start = 11)
        q1[kin.joint_q_indices["base_slide_x"]] += 0.20
        rep = cm.check_path([q0, q1], max_step_rad=0.5, max_step_m=0.02)
        self.assertGreaterEqual(rep.num_samples, 11)
        self.assertFalse(rep.in_collision)

    def test_wireframe_geometry_empty_and_with_obstacles(self) -> None:
        kin, cm = self._build_archetype("cobot_6dof")
        obs = CollisionBody(
            name="front_box",
            primitive=Box(center=[0.4, 0.0, 0.3], half_extents=[0.1, 0.1, 0.1]),
            frame_name="world",
            is_obstacle=True,
            category="obstacle",
        )
        cm.add_obstacle(obs)
        wf = cm.wireframe_geometry(kin.nominal_q)
        self.assertEqual(len(wf["boxes"]), 1)
        self.assertEqual(len(wf["boxes"][0]["corners"]), 8)
        self.assertEqual(len(wf["boxes"][0]["edges"]), 12)
        self.assertIsNotNone(wf["closest_pair"])
        json.dumps(wf, allow_nan=False)

        # Empty CollisionModel (0 pairs) still produces strict JSON
        empty_cm = CollisionModel(kin, ())
        wf_empty = empty_cm.wireframe_geometry(kin.nominal_q)
        self.assertIsNone(wf_empty["closest_pair"])
        self.assertIsNone(wf_empty["min_clearance_m"])
        json.dumps(wf_empty, allow_nan=False)

    def test_latency_humanoid_15dof(self) -> None:
        kin, cm = self._build_archetype("humanoid_waist_15dof")
        q = kin.nominal_q.copy()
        # Warm-up
        for _ in range(20):
            cm.check(q)
            cm.is_collision_free(q)

        n_iters = 400
        t0 = time.perf_counter()
        for _ in range(n_iters):
            cm.check(q)
        check_ms = (time.perf_counter() - t0) * 1000.0 / n_iters

        t0 = time.perf_counter()
        for _ in range(n_iters):
            cm.is_collision_free(q)
        fast_ms = (time.perf_counter() - t0) * 1000.0 / n_iters

        # Generous upper bound for CI while verifying sub-millisecond performance
        self.assertLess(fast_ms, 0.35, msg=f"is_collision_free took {fast_ms:.3f} ms")
        self.assertLess(check_ms, 0.60, msg=f"check took {check_ms:.3f} ms")


if __name__ == "__main__":
    unittest.main()
