"""Independent URDF kinematics and MuJoCo replay checks. No display required."""
import unittest
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from ik.tianyi.sim import DEMO, URDF, Simulation


def urdf_tcp(side, q7, torso):
    """Walk up the selected branch. No MuJoCo names or indexing reused."""
    parents = {j.find("child").get("link"): j for j in ET.parse(URDF).findall("joint")}
    link = side + "_tcp_link"
    angles = list(torso) + list(q7)
    world = np.eye(4)
    while link != "base_footprint":
        joint = parents[link]
        origin = joint.find("origin")
        orientation = Rotation.from_euler("xyz", np.fromstring(origin.get("rpy"), sep=" "))
        if joint.get("type") == "revolute":
            axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
            orientation *= Rotation.from_rotvec(axis * angles.pop())
        local = np.eye(4)
        local[:3, :3] = orientation.as_matrix()
        local[:3, 3] = np.fromstring(origin.get("xyz"), sep=" ")
        world = local @ world
        link = joint.find("parent").get("link")
    assert not angles
    return world


class SimulationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.goal = DEMO.copy()
        cls.torso = np.array([.22, .36, -.48, .47])

    def setUp(self):
        self.sim = Simulation()

    def test_both_tcp_frames_and_locked_torso(self):
        rng = np.random.default_rng(415)
        for torso in (self.torso, np.zeros(4), -self.torso):
            q = rng.uniform(*self.sim.model.jnt_range.T)
            self.sim.reset(q, torso)
            stationary = self.sim.step(q, steps=100)
            np.testing.assert_allclose(stationary, q, atol=1e-12, rtol=0)
            for side, arm in zip(("left", "right"), np.split(q, 2)):
                np.testing.assert_allclose(self.sim.pose(side), urdf_tcp(side, arm, torso),
                                           atol=1e-12, rtol=0)
        # The incoming state can be a view into MuJoCo's own memory.
        self.sim.reset(self.sim.data.qpos, self.torso)
        np.testing.assert_array_equal(self.sim.data.qpos, stationary)
        self.assertEqual(self.sim.data.time, 0)

    def test_tcp_and_current_palm_convention(self):
        self.sim.reset(self.goal, np.zeros(4))
        for side, length in (("left", .0711), ("right", .0708)):
            tcp = self.sim.pose(side)
            palm = self.sim.pose(side, "palm")
            arm = np.split(self.goal, 2)[int(side == "right")]
            np.testing.assert_allclose(tcp, urdf_tcp(side, arm, np.zeros(4)), atol=1e-12)
            offset = np.array([[0, 0, 1, 0], [0, 1, 0, 0],
                               [-1, 0, 0, -length], [0, 0, 0, 1]])
            np.testing.assert_allclose(palm, tcp @ offset, atol=1e-12, rtol=0)

    def test_dynamic_response_limits_and_settling(self):
        self.sim.reset(np.zeros(14), self.torso)
        data = self.sim.data
        slew = self.sim.dt * np.tile([8.8, 12, 7.3, 7.3, 14.6, 7.2, 7.2], 2)
        effort = np.tile([91, 60, 30, 30, 15, 9, 9], 2)
        for step in range(200):
            previous = data.ctrl.copy()
            q = self.sim.step(self.goal)
            if step == 0:
                self.assertGreater(np.linalg.norm(q), 0)
                self.assertLess(np.linalg.norm(q), np.linalg.norm(data.ctrl))
                np.testing.assert_allclose(self.sim.pose("left"),
                                           urdf_tcp("left", q[:7], self.torso), atol=1e-12)
            self.assertTrue(np.all(np.abs(data.ctrl - previous) <= slew + 1e-12))
            self.assertTrue(np.all(np.abs(data.qfrc_actuator) <= effort))
        settled = self.sim.step(self.goal, steps=300)
        np.testing.assert_allclose(settled, self.goal, atol=1e-8, rtol=0)
        self.assertAlmostEqual(data.time, 500 * self.sim.dt)
        self.assertGreater(np.linalg.norm(data.qfrc_actuator), 1)
        self.assertEqual(data.ncon, 0)

    def test_invalid_inputs_do_not_advance_or_change_state(self):
        self.sim.reset(self.goal, self.torso)
        for bad in (self.goal[:-1], np.full(14, np.nan), self.goal + 5):
            with self.assertRaises(ValueError):
                self.sim.step(bad)
        for bad in (self.torso[:-1], self.torso + 5):
            with self.assertRaises(ValueError):
                self.sim.reset(self.goal, bad)
        with self.assertRaises(ValueError):
            self.sim.step(self.goal, steps=0)
        with self.assertRaises(ValueError):
            self.sim.pose("other")
        self.assertEqual(self.sim.data.time, 0)
        np.testing.assert_array_equal(self.sim.data.qpos, self.goal)


if __name__ == "__main__":
    unittest.main()
