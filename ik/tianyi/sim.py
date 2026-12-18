"""Offline TY2 arm tracking.  Run with python -B -m ik.tianyi.sim [--render FILE].

The torso is held at reset angles and the head is fixed at zero. Link frames,
inertias, axes and limits come from tianxing.urdf. Motors use synthetic PD
gains and reflected inertias with ideal gravity compensation. Geometry is
visual only. No contact, hand payload, network or hardware interface.
"""
import argparse
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parent
URDF = ROOT / "tianxing.urdf"
DEMO = np.array([-.46, .63, .24, -1.2, .40, .18, -.21,
                 -.53, -.74, -.27, -1.3, -.35, .19, .29])
TORSO = ("first_leg_pitch_joint", "second_leg_pitch_joint",
         "waist_pitch_joint", "waist_yaw_joint")
AXES = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw",
        "elbow_pitch", "elbow_yaw", "wrist_pitch", "wrist_roll")
SIDES = ("left", "right")
ARMS = tuple(f"{axis}_{side[0]}_joint" for side in SIDES for axis in AXES)
# Estimated offsets in Joint_EEFPose_Control/Tianxing_TY2/scripts/main.py.
PALM_Z = {"left": -0.0711, "right": -0.0708}
KP = (1700, 1500, 680, 720, 180, 140, 120)
KV = (59, 55, 18, 19, 4, 3.3, 2.9)
ARMATURE = (.045, .045, .025, .025, .012, .011, .010)


def _numbers(values):
    return " ".join(str(x) for x in values)


def _limits(joints, names):
    return np.array([[float(joints[n].find("limit").get(k))
                      for k in ("lower", "upper")] for n in names])


def _checked(values, limits, label):
    arr = np.asarray(values, dtype=float)
    if arr.shape != (len(limits),) or not np.isfinite(arr).all():
        raise ValueError(f"{label} must contain {len(limits)} finite joint angles")
    bad = (arr < limits[:, 0]) | (arr > limits[:, 1])
    if bad.any():
        raise ValueError(f"{label} outside URDF limits at {np.flatnonzero(bad)}")
    return arr


def _build(urdf, joints):
    xml = ET.parse(ROOT / "studio.xml").getroot()
    world, actuators = xml.find("worldbody"), xml.find("actuator")
    links = {l.get("name"): l for l in urdf.findall("link")}

    def add_link(parent, name, incoming=None):
        body = ET.SubElement(parent, "body", name=name)
        if incoming is not None:
            origin = incoming.find("origin")
            body.set("pos", origin.get("xyz"))
            body.set("euler", origin.get("rpy"))
            joint = incoming.get("name")
            if joint in ARMS:
                i = ARMS.index(joint) % 7
                limit = incoming.find("limit")
                effort = float(limit.get("effort"))
                bounds = limit.get("lower") + " " + limit.get("upper")
                body.set("gravcomp", "1")
                # Include gravity feedforward in the total effort limit.
                ET.SubElement(body, "joint", name=joint, type="hinge",
                              axis=incoming.find("axis").get("xyz"),
                              actuatorgravcomp="true", actuatorfrcrange=f"{-effort} {effort}",
                              range=bounds, armature=str(ARMATURE[i]))
                ET.SubElement(actuators, "position", name=joint, joint=joint,
                              kp=str(KP[i]), kv=str(KV[i]), ctrlrange=bounds,
                              forcerange=f"{-effort} {effort}")
        inertial = links[name].find("inertial")
        if inertial is not None:
            origin = inertial.find("origin")
            if any(map(float, origin.get("rpy").split())):
                raise ValueError(f"Unsupported rotated inertia for {name}")
            tensor = inertial.find("inertia")
            components = ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")
            ET.SubElement(body, "inertial", pos=origin.get("xyz"),
                          mass=inertial.find("mass").get("value"),
                          fullinertia=_numbers(tensor.get(k) for k in components))
        for side in SIDES:
            if name == f"{side}_tcp_link":
                ET.SubElement(body, "site", name=f"{side}_palm", size=".017", material=side,
                              pos=f"0 0 {PALM_Z[side]}", quat="1 0 1 0")
        for child in joints.values():
            if child.find("parent").get("link") == name:
                add_link(body, child.find("child").get("link"), child)

    add_link(world, "base_footprint")
    _visuals(world, links)
    return mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))


def _visuals(world, links):
    """Mesh-free illustration. Primitive shells do not participate in physics."""
    bodies = {b.get("name"): b for b in world.iter("body")}

    def shape(link, material, kind, size, pos=(0, 0, 0), **kwargs):
        ET.SubElement(bodies[link], "geom", type=kind, pos=_numbers(pos),
                      size=_numbers(np.atleast_1d(size)), material=material, **kwargs)

    def rod(link, material, radius, start, end, kind="cylinder"):
        ET.SubElement(bodies[link], "geom", type=kind, material=material,
                      size=str(radius), fromto=_numbers((*start, *end)))

    def barrel(link, material, radius, z0, z1):
        rod(link, material, radius, (0, 0, z0), (0, 0, z1))

    # Lower chassis follows the URDF box and cylindrical leg support.
    base = links["base"]
    box, cylinder = base.findall("collision")
    half = np.fromstring(box.find("geometry/box").get("size"), sep=" ") / 2
    center = np.fromstring(box.find("origin").get("xyz"), sep=" ")
    shape("base", "pearl", "box", half, center)
    support = cylinder.find("geometry/cylinder")
    origin = cylinder.find("origin")
    shape("base", "slate", "cylinder",
          (float(support.get("radius")), float(support.get("length")) / 2),
          origin.get("xyz").split(), euler=origin.get("rpy"))
    shape("base", "rubber", "box", (.24, .216, .018), (0, 0, .018))
    shape("base", "slate", "box", (.253, .228, .038), (0, 0, .065))
    shape("base", "slate", "box", (.252, .227, .025), (0, 0, .257))
    shape("base", "glass", "box", (.006, .137, .019), (.252, 0, .257))
    shape("base", "left", "box", (.001, .067, .003), (.259, 0, .257))
    for sign in (-1, 1):
        for radius, y0, y1, material in ((.081, .148, .158, "alloy"),
                                         (.061, .158, .161, "slate")):
            rod("base", material, radius, (.05, sign*y0, .35), (.05, sign*y1, .35))
    for name, x in (("first_leg_pitch_link", -.20785), ("second_leg_pitch_link", .20785)):
        rod(name, "pearl", .062, (0, 0, 0), (x, 0, .12), "capsule")
        rod(name, "slate", .065, (x, -.086, .12), (x, .086, .12))
        rod(name, "alloy", .049, (x, -.09, .12), (x, .09, .12))
    barrel("waist_pitch_link", "slate", .091, 0, .07)
    torso = "waist_yaw_link"
    barrel(torso, "alloy", .093, 0, .028)
    barrel(torso, "slate", .097, .028, .214)
    for z in (.046, .083, .12):
        barrel(torso, "rubber", .098, z, z+.008)
    shape(torso, "pearl", "ellipsoid", (.119, .145, .19), (0, 0, .303))
    rod(torso, "pearl", .106, (0, -.063, .367), (0, .063, .367), "capsule")
    shape(torso, "slate", "ellipsoid", (.018, .064, .055), (.106, 0, .345))
    rod(torso, "left", .004, (.125, -.03, .345), (.125, .03, .345), "capsule")
    barrel(torso, "slate", .048, .47, .572)
    barrel(torso, "alloy", .052, .487, .511)
    # Camera pose follows the URDF. Surrounding housing is illustrative.
    head = "camera_link"
    shape(head, "pearl", "ellipsoid", (.09, .119, .085), (-.062, 0, 0))
    shape(head, "glass", "ellipsoid", (.037, .111, .059), (.008, 0, .002))
    for y in (-.051, .051):
        rod(head, "slate", .023, (.03, y, 0), (.045, y, 0))
        rod(head, "glass", .018, (.045, y, 0), (.047, y, 0))
        rod(head, "left", .009, (.047, y, 0), (.048, y, 0))

    for side, sign in zip(SIDES, (1, -1)):
        pitch, roll, yaw, elbow, forearm, wrist, flange = (
            f"{name}_{side[0]}_link" for name in AXES)
        rod(pitch, "slate", .062, (0, 0, 0), (0, .077*sign, 0))
        rod(pitch, "alloy", .063, (0, .023*sign, 0), (0, .031*sign, 0))
        shape(roll, "pearl", "sphere", .064)
        barrel(roll, "pearl", .053, -.095, 0)
        barrel(roll, side, .053, -.103, -.095)
        barrel(yaw, "slate", .05, -.032, 0)
        barrel(yaw, "pearl", .046, -.146, -.032)
        rod(yaw, "alloy", .036, (0, 0, -.14), (.02, 0, -.1975), "capsule")
        rod(elbow, "slate", .046, (0, -.05, 0), (0, .05, 0))
        rod(elbow, "alloy", .034, (0, -.053, 0), (0, .053, 0))
        rod(elbow, side, .019, (0, -.054, 0), (0, .054, 0))
        rod(elbow, "slate", .035, (0, 0, 0), (-.02, 0, -.0543))
        barrel(forearm, "alloy", .042, -.021, 0)
        barrel(forearm, "pearl", .043, -.122, -.021)
        barrel(forearm, side, .042, -.13, -.122)
        barrel(forearm, "slate", .038, -.18, -.13)
        shape(wrist, "alloy", "sphere", .032)
        roller = links[flange].find("collision/geometry/cylinder")
        shape(flange, "slate", "cylinder",
              (float(roller.get("radius")), float(roller.get("length"))/2),
              euler=links[flange].find("collision/origin").get("rpy"))
        barrel(flange, "alloy", .032, -.066, -.023)
        barrel(flange, side, .032, -.075, -.066)
        barrel(flange, "rubber", .032, -.084799, -.075)
        # No hand geometry or mass in the URDF. Show TCP-to-palm displacement.
        barrel(f"{side}_tcp_link", side, .0045, PALM_Z[side], 0)


class Simulation:
    """Angles in rad, left 7 then right 7. See TORSO and ARMS for exact order."""

    def __init__(self):
        urdf = ET.parse(URDF)
        joints = {j.get("name"): j for j in urdf.findall("joint")}
        self.model = _build(urdf, joints)
        self.data = mj.MjData(self.model)
        if tuple(self.model.joint(i).name for i in range(self.model.njnt)) != ARMS:
            raise ValueError("Unexpected TY2 arm order")
        self._torso_limits = _limits(joints, TORSO)
        self._torso_bodies = []
        for name in TORSO:
            joint = joints[name]
            body = self.model.body(joint.find("child").get("link"))
            axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
            self._torso_bodies.append((body, body.quat.copy(), axis))
        self.dt = self.model.opt.timestep
        velocity = [float(joints[n].find("limit").get("velocity")) for n in ARMS]
        self._slew = self.dt * np.array(velocity)
        self.reset(np.zeros(14), np.zeros(4))

    def reset(self, q14, torso4):
        """Set initial conditions at rest. Keep torso transforms fixed thereafter."""
        # A caller may pass data.qpos, which mj_resetData clears in place.
        q = _checked(q14, self.model.jnt_range, "q14").copy()
        torso = _checked(torso4, self._torso_limits, "torso4")
        for angle, (body, rest, axis) in zip(torso, self._torso_bodies):
            quat = np.empty(4)
            mj.mju_axisAngle2Quat(quat, axis, angle)
            mj.mju_mulQuat(body.quat, rest, quat)
        mj.mj_resetData(self.model, self.data)
        self.data.qpos[:] = q
        self.data.ctrl[:] = q
        mj.mj_forward(self.model, self.data)

    def step(self, q14, steps=1):
        """Rate-limit position references and advance physics by steps * dt seconds."""
        target = _checked(q14, self.model.jnt_range, "q14")
        if not isinstance(steps, (int, np.integer)) or steps < 1:
            raise ValueError("steps must be a positive integer")
        ctrl = self.data.ctrl
        for i in range(steps):
            delta = target - ctrl
            if (np.abs(delta) <= self._slew).all():
                ctrl[:] = target
                mj.mj_step(self.model, self.data, nstep=steps-i)
                break
            ctrl[:] += np.clip(delta, -self._slew, self._slew)
            mj.mj_step(self.model, self.data)
        # mj_step leaves frame transforms at the start of the last timestep.
        mj.mj_forward(self.model, self.data)
        return self.data.qpos.copy()

    def pose(self, side, frame="tcp"):
        """Return base_footprint_T_tcp or base_footprint_T_palm in metres."""
        if side not in SIDES or frame not in ("tcp", "palm"):
            raise ValueError("Expected left/right and tcp/palm")
        item = (self.data.body(f"{side}_tcp_link") if frame == "tcp"
                else self.data.site(f"{side}_palm"))
        transform = np.eye(4)
        transform[:3, :3] = item.xmat.reshape(3, 3)
        transform[:3, 3] = item.xpos
        return transform


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render", type=Path, help="Save final pose to a PNG")
    args = parser.parse_args()
    sim = Simulation()
    target = DEMO.copy()
    # Smooth rest-to-rest command over 2 seconds, followed by a 0.5 s hold.
    for t in np.linspace(0, 1, 201)[1:]:
        sim.step(target * (10*t**3 - 15*t**4 + 6*t**5), steps=5)
    actual = sim.step(target, steps=250)
    print(f"t={sim.data.time:.3f}s  max error={np.max(np.abs(actual-target)):.6g} rad")
    for side in SIDES:
        print(side, "TCP [m]", sim.pose(side)[:3, 3], "palm [m]", sim.pose(side, "palm")[:3, 3])
    if args.render:
        from PIL import Image
        with mj.Renderer(sim.model, height=1200, width=1600) as renderer:
            renderer.update_scene(sim.data, camera="overview")
            Image.fromarray(renderer.render()).save(args.render)


if __name__ == "__main__":
    main()
