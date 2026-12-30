"""Pure-NumPy + Pinocchio differentiable self-collision and obstacle-collision engine.

Works on any URDF without external C++/coal/FCL dependencies:
- Parses primitive <collision> shapes (cylinder, capsule, sphere, box) from URDF XML.
- Automatically synthesizes realistic bone capsules (plus torso/head protection on
  dual-arm / humanoid robots) when links have no collision primitives or only meshes.
- Builds an automatic Allowed Collision Matrix (ACM) skipping same-link, adjacent
  parent-child, short fixed-chain, and nominally-overlapping pairs.
- Provides vectorized exact signed-distance geometry (capsule/sphere/OBB), dense
  swept path checking, analytical Pinocchio collision-repulsion Jacobians, and
  JSON-ready 3D wireframe export for the WebUI.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
import math
from pathlib import Path
import threading
from typing import Any, TypeAlias
import xml.etree.ElementTree as ET

import numpy as np
import pinocchio as pin

from .kinematics import RobotKinematics


_EPS = 1e-12
_BOX_LOCAL_SIGNS = np.array(
    [
        [-1.0, -1.0, -1.0],
        [1.0, -1.0, -1.0],
        [1.0, 1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
        [1.0, -1.0, 1.0],
        [1.0, 1.0, 1.0],
        [-1.0, 1.0, 1.0],
    ],
    dtype=float,
)
_BOX_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 0),
    (4, 5),
    (5, 6),
    (6, 7),
    (7, 4),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
)
_BOX_EDGE_I0 = np.array([e[0] for e in _BOX_EDGES], dtype=int)
_BOX_EDGE_I1 = np.array([e[1] for e in _BOX_EDGES], dtype=int)

_TORSO_KEYWORDS = ("torso", "chest", "trunk", "waist", "pelvis", "spine", "abdomen")
_HEAD_KEYWORDS = ("head", "neck")


# ---------------------------------------------------------------------------
# Primitives & Bodies
# ---------------------------------------------------------------------------


def _as_vec3(value: Sequence[float] | np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(value, dtype=float).reshape(-1)
    if arr.shape != (3,) or not np.isfinite(arr).all():
        raise ValueError(f"{name} must be a finite 3D vector, got shape {arr.shape}")
    return arr.copy()


def _as_rot3(value: Sequence[Sequence[float]] | np.ndarray | None, name: str) -> np.ndarray:
    if value is None:
        return np.eye(3, dtype=float)
    arr = np.asarray(value, dtype=float)
    if arr.shape != (3, 3) or not np.isfinite(arr).all():
        raise ValueError(f"{name} must be a finite 3x3 matrix, got shape {arr.shape}")
    return arr.copy()


@dataclass(frozen=True, slots=True)
class Capsule:
    """Line-segment capsule (p0 -> p1) with spherical endcaps of `radius` in link frame."""

    p0: np.ndarray
    p1: np.ndarray
    radius: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "p0", _as_vec3(self.p0, "Capsule.p0"))
        object.__setattr__(self, "p1", _as_vec3(self.p1, "Capsule.p1"))
        r = float(self.radius)
        if not math.isfinite(r) or r < 0.0:
            raise ValueError(f"Capsule.radius must be finite and >= 0, got {self.radius}")
        object.__setattr__(self, "radius", r)


@dataclass(frozen=True, slots=True)
class Sphere:
    """Sphere primitive in link or world frame."""

    center: np.ndarray
    radius: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "center", _as_vec3(self.center, "Sphere.center"))
        r = float(self.radius)
        if not math.isfinite(r) or r < 0.0:
            raise ValueError(f"Sphere.radius must be finite and >= 0, got {self.radius}")
        object.__setattr__(self, "radius", r)


@dataclass(frozen=True, slots=True)
class Box:
    """Oriented bounding box (OBB) defined by center, half-extents, and rotation matrix."""

    center: np.ndarray
    half_extents: np.ndarray
    rotation: np.ndarray = field(default_factory=lambda: np.eye(3, dtype=float))

    def __post_init__(self) -> None:
        object.__setattr__(self, "center", _as_vec3(self.center, "Box.center"))
        he = _as_vec3(self.half_extents, "Box.half_extents")
        if np.any(he < 0.0):
            raise ValueError(f"Box.half_extents must be >= 0, got {he}")
        object.__setattr__(self, "half_extents", he)
        object.__setattr__(self, "rotation", _as_rot3(self.rotation, "Box.rotation"))


CollisionPrimitive: TypeAlias = Capsule | Sphere | Box


@dataclass(frozen=True, slots=True)
class CollisionBody:
    """Collision primitive attached to a Pinocchio frame or the static base/world frame."""

    name: str
    primitive: CollisionPrimitive
    frame_name: str = "world"
    is_obstacle: bool = False
    category: str = "link"

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("CollisionBody.name must be a non-empty string")
        if not isinstance(self.primitive, (Capsule, Sphere, Box)):
            raise TypeError(
                f"CollisionBody.primitive must be Capsule, Sphere, or Box, got {type(self.primitive).__name__}"
            )
        if not isinstance(self.frame_name, str) or not self.frame_name:
            raise ValueError("CollisionBody.frame_name must be a non-empty string")


# ---------------------------------------------------------------------------
# Distance & Path Reports
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CollisionPairDistance:
    """Signed-distance witness result for one body pair in the robot base frame.

    Convention:
    - `distance_m < 0` indicates penetration; `distance_m > 0` indicates clearance.
    - `normal_a_to_b` is a unit vector in base_frame such that moving `body_a` along
      `-normal_a_to_b` and/or `body_b` along `+normal_a_to_b` increases `distance_m`.
    """

    body_a: str
    body_b: str
    distance_m: float
    point_a: np.ndarray
    point_b: np.ndarray
    normal_a_to_b: np.ndarray


@dataclass(frozen=True, slots=True)
class CollisionReport:
    """Single-configuration collision check report."""

    in_collision: bool
    min_clearance_m: float
    margin_m: float
    pairs: tuple[CollisionPairDistance, ...]
    worst_pair: CollisionPairDistance | None


@dataclass(frozen=True, slots=True)
class PathCollisionReport:
    """Dense continuous swept-path collision check report."""

    in_collision: bool
    min_clearance_m: float
    margin_m: float
    num_samples: int
    first_collision_index: int | None
    first_collision_segment: int | None
    worst_sample_index: int | None
    worst_pair: CollisionPairDistance | None
    worst_q: np.ndarray | None


# ---------------------------------------------------------------------------
# Exact Signed-Distance Geometry Primitives
# ---------------------------------------------------------------------------


def _fallback_unit_normal(d1: np.ndarray, d2: np.ndarray) -> np.ndarray:
    """Deterministic unit normal when two segment skeletons intersect (dist == 0)."""
    cross = np.cross(d1, d2)
    cn = float(np.linalg.norm(cross))
    if cn > 1e-10:
        return cross / cn
    ref = d1 if float(np.linalg.norm(d1)) > 1e-10 else d2
    rn = float(np.linalg.norm(ref))
    if rn > 1e-10:
        u = ref / rn
        basis = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        perp = np.cross(u, basis)
        return perp / float(np.linalg.norm(perp))
    return np.array([0.0, 0.0, 1.0], dtype=float)


def _dot3(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Fast row-wise 3D dot product for (M, 3) arrays without einsum dispatch overhead."""
    return u[:, 0] * v[:, 0] + u[:, 1] * v[:, 1] + u[:, 2] * v[:, 2]


def _batch_segment_segment_distance(
    p0: np.ndarray,
    p1: np.ndarray,
    q0: np.ndarray,
    q1: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized exact closest points between M pairs of 3D segments.

    Handles all degenerate cases (zero-length segments / spheres, parallel overlapping
    segments, intersecting segments) without division by zero.

    Returns:
        dists: (M,) Euclidean distances between closest skeleton points (>= 0).
        ca:    (M, 3) closest points on segments (p0 -> p1).
        cb:    (M, 3) closest points on segments (q0 -> q1).
    """
    m = p0.shape[0]
    if m == 0:
        return (
            np.empty((0,), dtype=float),
            np.empty((0, 3), dtype=float),
            np.empty((0, 3), dtype=float),
        )

    d1 = p1 - p0
    d2 = q1 - q0
    r = p0 - q0

    a = _dot3(d1, d1)
    e = _dot3(d2, d2)
    f = _dot3(d2, r)
    b = _dot3(d1, d2)
    c = _dot3(d1, r)

    deg1 = a <= _EPS
    deg2 = e <= _EPS
    has_deg = bool(deg1.any() or deg2.any())

    if not has_deg:
        denom = a * e - b * b
        non_par = denom > (_EPS * a * e)
        if non_par.all():
            s = np.clip((b * f - c * e) / denom, 0.0, 1.0)
        else:
            s = np.empty(m, dtype=float)
            if non_par.any():
                s[non_par] = np.clip(
                    (b[non_par] * f[non_par] - c[non_par] * e[non_par]) / denom[non_par],
                    0.0,
                    1.0,
                )
            par = ~non_par
            u0 = -c[par] / a[par]
            u1 = (b[par] - c[par]) / a[par]
            s_lo = np.clip(np.minimum(u0, u1), 0.0, 1.0)
            s_hi = np.clip(np.maximum(u0, u1), 0.0, 1.0)
            s[par] = 0.5 * (s_lo + s_hi)

        tnom = b * s + f
        lo_t = tnom < 0.0
        hi_t = tnom > e
        if not (lo_t.any() or hi_t.any()):
            t = tnom / e
        else:
            t = tnom / e
            if lo_t.any():
                t[lo_t] = 0.0
                s[lo_t] = np.clip(-c[lo_t] / a[lo_t], 0.0, 1.0)
            if hi_t.any():
                t[hi_t] = 1.0
                s[hi_t] = np.clip((b[hi_t] - c[hi_t]) / a[hi_t], 0.0, 1.0)
    else:
        s = np.zeros(m, dtype=float)
        t = np.zeros(m, dtype=float)

        # Case 2: segment 1 degenerate (point/sphere vs segment)
        only1 = deg1 & (~deg2)
        if only1.any():
            t[only1] = np.clip(f[only1] / e[only1], 0.0, 1.0)

        # Case 3: segment 2 degenerate (segment vs point/sphere)
        only2 = (~deg1) & deg2
        if only2.any():
            s[only2] = np.clip(-c[only2] / a[only2], 0.0, 1.0)

        # Case 4: general non-degenerate segments
        gen = (~deg1) & (~deg2)
        if gen.any():
            ag = a[gen]
            bg = b[gen]
            cg = c[gen]
            eg = e[gen]
            fg = f[gen]

            denom = ag * eg - bg * bg
            non_par = denom > (_EPS * ag * eg)

            sg = np.zeros_like(ag)
            if non_par.any():
                sg[non_par] = np.clip(
                    (bg[non_par] * fg[non_par] - cg[non_par] * eg[non_par]) / denom[non_par],
                    0.0,
                    1.0,
                )

            par = ~non_par
            if par.any():
                u0 = -cg[par] / ag[par]
                u1 = (bg[par] - cg[par]) / ag[par]
                s_lo = np.clip(np.minimum(u0, u1), 0.0, 1.0)
                s_hi = np.clip(np.maximum(u0, u1), 0.0, 1.0)
                sg[par] = 0.5 * (s_lo + s_hi)

            tnom = bg * sg + fg
            tg = tnom / eg
            lo_t = tnom < 0.0
            hi_t = tnom > eg
            if lo_t.any():
                tg[lo_t] = 0.0
                sg[lo_t] = np.clip(-cg[lo_t] / ag[lo_t], 0.0, 1.0)
            if hi_t.any():
                tg[hi_t] = 1.0
                sg[hi_t] = np.clip((bg[hi_t] - cg[hi_t]) / ag[hi_t], 0.0, 1.0)

            s[gen] = sg
            t[gen] = tg

    ca = p0 + s[:, None] * d1
    cb = q0 + t[:, None] * d2
    diff = cb - ca
    dists = np.sqrt(_dot3(diff, diff))
    return dists, ca, cb


def point_segment_distance(
    p: Sequence[float] | np.ndarray,
    q0: Sequence[float] | np.ndarray,
    q1: Sequence[float] | np.ndarray,
) -> tuple[float, np.ndarray]:
    """Exact Euclidean distance from point `p` to segment `(q0, q1)` and closest point."""
    pa = _as_vec3(p, "p")
    qa = _as_vec3(q0, "q0")
    qb = _as_vec3(q1, "q1")
    d = qb - qa
    dd = float(np.dot(d, d))
    if dd <= _EPS:
        closest = qa
    else:
        t = float(np.clip(np.dot(pa - qa, d) / dd, 0.0, 1.0))
        closest = qa + t * d
    return float(np.linalg.norm(pa - closest)), closest


def segment_segment_distance(
    p0: Sequence[float] | np.ndarray,
    p1: Sequence[float] | np.ndarray,
    q0: Sequence[float] | np.ndarray,
    q1: Sequence[float] | np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Exact Euclidean distance between two 3D segments and their closest points."""
    p0a = _as_vec3(p0, "p0")[None, :]
    p1a = _as_vec3(p1, "p1")[None, :]
    q0a = _as_vec3(q0, "q0")[None, :]
    q1a = _as_vec3(q1, "q1")[None, :]
    dists, ca, cb = _batch_segment_segment_distance(p0a, p1a, q0a, q1a)
    return float(dists[0]), ca[0], cb[0]


def _point_aabb_signed_distance_local(
    p_local: np.ndarray,
    half_extents: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Exact signed distance from point to axis-aligned box [-h, h] in box-local frame.

    Returns:
        signed_dist: > 0 outside, <= 0 inside or on boundary.
        closest_local: closest point on box surface (or clamped point).
        outward_normal_local: unit vector pointing OUT of the box toward the point.
    """
    q_local = np.clip(p_local, -half_extents, half_extents)
    delta = p_local - q_local
    dist_sq = float(np.dot(delta, delta))
    if dist_sq > _EPS * _EPS:
        dist = math.sqrt(dist_sq)
        return dist, q_local, delta / dist

    # Inside or on surface: find nearest face among the 6 faces.
    d_pos = half_extents - p_local
    d_neg = half_extents + p_local
    best_depth = float("inf")
    best_axis = 0
    best_sign = 1.0
    for i in range(3):
        if d_pos[i] < best_depth:
            best_depth = float(d_pos[i])
            best_axis = i
            best_sign = 1.0
        if d_neg[i] < best_depth:
            best_depth = float(d_neg[i])
            best_axis = i
            best_sign = -1.0

    surf_local = p_local.copy()
    surf_local[best_axis] = best_sign * half_extents[best_axis]
    outward = np.zeros(3, dtype=float)
    outward[best_axis] = best_sign
    return -best_depth, surf_local, outward


def point_box_signed_distance(
    p: Sequence[float] | np.ndarray,
    center: Sequence[float] | np.ndarray,
    half_extents: Sequence[float] | np.ndarray,
    rotation: Sequence[Sequence[float]] | np.ndarray | None = None,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Exact signed distance from point `p` to an OBB.

    Returns:
        signed_dist: > 0 outside box, <= 0 inside or on boundary.
        closest_on_box: closest point on OBB surface in world/base frame.
        normal_point_to_box: unit vector pointing from `p` toward the box (moving `p`
            along `-normal_point_to_box` increases `signed_dist`).
    """
    pa = _as_vec3(p, "p")
    c = _as_vec3(center, "center")
    he = _as_vec3(half_extents, "half_extents")
    rot = _as_rot3(rotation, "rotation")

    p_local = rot.T @ (pa - c)
    sd, q_local, outward_local = _point_aabb_signed_distance_local(p_local, he)
    q_world = c + rot @ q_local
    normal_p_to_box = -(rot @ outward_local)
    return sd, q_world, normal_p_to_box


_AABB_FACE_NORMALS = np.array(
    [
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ],
    dtype=float,
)


def _segment_box_signed_distance_detail(
    p0a: np.ndarray,
    p1a: np.ndarray,
    c: np.ndarray,
    he: np.ndarray,
    rot: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact segment-OBB signed distance plus exact gradient normal vector.

    Returns:
        signed_dist: > 0 separated, <= 0 touching or penetrating.
        point_seg: witness point on segment (p0a, p1a) in base frame.
        point_box: witness point on OBB surface in base frame.
        normal_seg_to_box: unit 3-vector in base frame.
        grad_seg_to_box: exact sensitivity vector g such that d(sd) = g . (dp_box - dp_seg).
            Equals `normal_seg_to_box` everywhere except interior penetrating 2-face ridges,
            where it equals the exact minimax convex combination of the two active face normals.
    """
    a = rot.T @ (p0a - c)
    b = rot.T @ (p1a - c)
    d = b - a

    if float(np.dot(d, d)) <= _EPS:
        sd, q_local, outward_local = _point_aabb_signed_distance_local(a, he)
        n = -(rot @ outward_local)
        return sd, p0a.copy(), c + rot @ q_local, n, n

    # Slab test for segment intersection with AABB [-he, +he] over s in [0, 1].
    t_enter = 0.0
    t_exit = 1.0
    intersects = True
    for i in range(3):
        di = float(d[i])
        ai = float(a[i])
        hi = float(he[i])
        if abs(di) <= _EPS:
            if ai < -hi - 1e-15 or ai > hi + 1e-15:
                intersects = False
                break
        else:
            inv_d = 1.0 / di
            t1 = (-hi - ai) * inv_d
            t2 = (hi - ai) * inv_d
            if t1 > t2:
                t1, t2 = t2, t1
            t_enter = max(t_enter, t1)
            t_exit = min(t_exit, t2)
            if t_enter > t_exit + 1e-14:
                intersects = False
                break

    if intersects:
        # Clamp slight numerical overshoot on grazing contacts.
        t_lo = float(np.clip(t_enter, 0.0, 1.0))
        t_hi = float(np.clip(t_exit, 0.0, 1.0))
        if t_lo > t_hi:
            t_mid = 0.5 * (t_lo + t_hi)
            t_lo = t_hi = t_mid

        # Inside [t_lo, t_hi], depth(s) = min_k (alpha_k + beta_k * s) over 6 faces.
        # Concave piecewise-linear -> maximum occurs at endpoints or pairwise crossings.
        alphas = np.array(
            [he[0] - a[0], he[0] + a[0], he[1] - a[1], he[1] + a[1], he[2] - a[2], he[2] + a[2]],
            dtype=float,
        )
        betas = np.array([-d[0], d[0], -d[1], d[1], -d[2], d[2]], dtype=float)

        cand_s = [t_lo, t_hi]
        for j in range(6):
            for k in range(j + 1, 6):
                db = betas[j] - betas[k]
                if abs(db) > _EPS:
                    sc = float((alphas[k] - alphas[j]) / db)
                    if t_lo < sc < t_hi:
                        cand_s.append(sc)

        s_arr = np.asarray(cand_s, dtype=float)
        vals = np.min(alphas[:, None] + betas[:, None] * s_arr[None, :], axis=0)
        max_depth = float(np.max(vals))
        best_mask = vals >= max_depth - 1e-12
        best_s = 0.5 * (float(np.min(s_arr[best_mask])) + float(np.max(s_arr[best_mask])))

        x_local = a + best_s * d
        sd, q_local, outward_local = _point_aabb_signed_distance_local(x_local, he)
        pt_seg = p0a + best_s * (p1a - p0a)
        pt_box = c + rot @ q_local

        # Check for interior minimax 2-face ridge where active faces have opposite slopes.
        if 1e-11 < best_s < 1.0 - 1e-11:
            face_vals = alphas + betas * best_s
            min_fv = float(np.min(face_vals))
            active = np.flatnonzero(face_vals <= min_fv + 1e-10)
            neg = [int(idx) for idx in active if betas[idx] < -1e-11]
            pos = [int(idx) for idx in active if betas[idx] > 1e-11]
            zero = [int(idx) for idx in active if abs(betas[idx]) <= 1e-11]
            if neg and pos and not zero:
                j_idx = neg[0]
                k_idx = pos[0]
                bj = float(betas[j_idx])
                bk = float(betas[k_idx])
                denom_b = bk - bj
                lam_j = bk / denom_b
                lam_k = -bj / denom_b
                u_eff_local = lam_j * _AABB_FACE_NORMALS[j_idx] + lam_k * _AABB_FACE_NORMALS[k_idx]
                u_eff = rot @ u_eff_local
                u_norm = float(np.linalg.norm(u_eff))
                if u_norm > 1e-10:
                    return sd, pt_seg, pt_box, -(u_eff / u_norm), -u_eff
                return sd, pt_seg, pt_box, -(rot @ outward_local), np.zeros(3, dtype=float)

        n = -(rot @ outward_local)
        return sd, pt_seg, pt_box, n, n

    # Strictly outside: minimize convex piecewise-quadratic F(s) = ||x(s) - clip(x(s), -h, h)||^2.
    breaks = [0.0, 1.0]
    for i in range(3):
        di = float(d[i])
        if abs(di) > _EPS:
            for bound in (-float(he[i]), float(he[i])):
                sb = (bound - float(a[i])) / di
                if 0.0 < sb < 1.0:
                    breaks.append(sb)
    breaks.sort()

    # Deduplicate breakpoints.
    uniq: list[float] = [breaks[0]]
    for sb in breaks[1:]:
        if sb - uniq[-1] > 1e-13:
            uniq.append(sb)

    cand_pts: list[float] = list(uniq)
    for idx in range(len(uniq) - 1):
        s0 = uniq[idx]
        s1 = uniq[idx + 1]
        smid = 0.5 * (s0 + s1)
        xmid = a + smid * d

        # Active coordinates strictly outside [-he, +he] on (s0, s1).
        num = 0.0
        den = 0.0
        for i in range(3):
            if xmid[i] > he[i]:
                num += d[i] * (a[i] - he[i])
                den += d[i] * d[i]
            elif xmid[i] < -he[i]:
                num += d[i] * (a[i] + he[i])
                den += d[i] * d[i]
        if den > _EPS:
            s_opt = float(np.clip(-num / den, s0, s1))
            cand_pts.append(s_opt)

    s_arr = np.asarray(cand_pts, dtype=float)
    xs = a[None, :] + s_arr[:, None] * d[None, :]
    clamped = np.clip(xs, -he[None, :], he[None, :])
    diff = xs - clamped
    dist_sq = _dot3(diff, diff)

    min_d2 = float(np.min(dist_sq))
    tol = max(1e-14, 1e-11 * min_d2)
    best_mask = dist_sq <= min_d2 + tol
    best_s = 0.5 * (float(np.min(s_arr[best_mask])) + float(np.max(s_arr[best_mask])))

    x_local = a + best_s * d
    sd, q_local, outward_local = _point_aabb_signed_distance_local(x_local, he)
    n = -(rot @ outward_local)
    return sd, p0a + best_s * (p1a - p0a), c + rot @ q_local, n, n


def segment_box_signed_distance(
    p0: Sequence[float] | np.ndarray,
    p1: Sequence[float] | np.ndarray,
    center: Sequence[float] | np.ndarray,
    half_extents: Sequence[float] | np.ndarray,
    rotation: Sequence[Sequence[float]] | np.ndarray | None = None,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Exact signed distance from segment `(p0, p1)` to an OBB.

    Handles both strictly separated segments (exact piecewise-quadratic minimization)
    and penetrating segments (exact piecewise-linear concave maximization of depth).

    Returns:
        signed_dist: > 0 separated, <= 0 touching or penetrating.
        point_seg: witness point on segment `(p0, p1)` in base frame.
        point_box: witness point on OBB surface in base frame.
        normal_seg_to_box: unit vector in base frame such that moving segment along
            `-normal_seg_to_box` (or box along `+normal_seg_to_box`) increases `signed_dist`.
    """
    p0a = _as_vec3(p0, "p0")
    p1a = _as_vec3(p1, "p1")
    c = _as_vec3(center, "center")
    he = _as_vec3(half_extents, "half_extents")
    rot = _as_rot3(rotation, "rotation")
    sd, pt_seg, pt_box, n, _ = _segment_box_signed_distance_detail(p0a, p1a, c, he, rot)
    return sd, pt_seg, pt_box, n


def _box_box_signed_distance(
    c_a: np.ndarray,
    he_a: np.ndarray,
    r_a: np.ndarray,
    c_b: np.ndarray,
    he_b: np.ndarray,
    r_b: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Exact OBB-OBB signed distance via SAT (penetrating) + vertex/edge enumeration (separated)."""
    t_vec = c_b - c_a

    # Test 15 SAT axes, tagging each axis as ('face_a', i), ('face_b', j), or ('edge', i, j).
    axes_tagged: list[tuple[np.ndarray, str, int, int]] = [
        (r_a[:, 0], "face_a", 0, -1),
        (r_a[:, 1], "face_a", 1, -1),
        (r_a[:, 2], "face_a", 2, -1),
        (r_b[:, 0], "face_b", -1, 0),
        (r_b[:, 1], "face_b", -1, 1),
        (r_b[:, 2], "face_b", -1, 2),
    ]
    for i in range(3):
        for j in range(3):
            ax = np.cross(r_a[:, i], r_b[:, j])
            nrm = float(np.linalg.norm(ax))
            if nrm > 1e-9:
                axes_tagged.append((ax / nrm, "edge", i, j))

    separated = False
    min_overlap = float("inf")
    best_axis = np.array([0.0, 0.0, 1.0], dtype=float)
    best_kind = "face_a"
    best_i = 2
    best_j = -1
    for ax, kind, ai, bj in axes_tagged:
        proj_a = float(np.sum(he_a * np.abs(r_a.T @ ax)))
        proj_b = float(np.sum(he_b * np.abs(r_b.T @ ax)))
        center_dist = float(np.dot(t_vec, ax))
        overlap = proj_a + proj_b - abs(center_dist)
        if overlap < 0.0:
            separated = True
            break
        if overlap < min_overlap:
            min_overlap = overlap
            best_axis = ax if center_dist >= 0.0 else -ax
            best_kind = kind
            best_i = ai
            best_j = bj

    if not separated:
        # Penetrating: best_axis points from A toward B; moving A along -best_axis
        # or B along +best_axis increases distance.
        if best_kind == "edge":
            # Compute closest points along the two contacting support edges rather
            # than arbitrary box corners (which flip discontinuously on 1e-16 noise
            # because r_a[:, best_i] and r_b[:, best_j] are orthogonal to best_axis).
            proj_a_v = r_a.T @ best_axis
            proj_b_v = r_b.T @ best_axis
            mid_a = c_a.copy()
            for k in range(3):
                if k != best_i:
                    mid_a = mid_a + (1.0 if proj_a_v[k] >= 0.0 else -1.0) * he_a[k] * r_a[:, k]
            mid_b = c_b.copy()
            for k in range(3):
                if k != best_j:
                    mid_b = mid_b + (-1.0 if proj_b_v[k] >= 0.0 else 1.0) * he_b[k] * r_b[:, k]
            ea0 = mid_a - he_a[best_i] * r_a[:, best_i]
            ea1 = mid_a + he_a[best_i] * r_a[:, best_i]
            eb0 = mid_b - he_b[best_j] * r_b[:, best_j]
            eb1 = mid_b + he_b[best_j] * r_b[:, best_j]
            _, ca_arr, cb_arr = _batch_segment_segment_distance(
                ea0[None, :], ea1[None, :], eb0[None, :], eb1[None, :]
            )
            return -min_overlap, ca_arr[0], cb_arr[0], best_axis

        if best_kind == "face_a":
            # Deepest support vertex of B projected onto the contacting face of A.
            sb = np.where((r_b.T @ best_axis) >= 0.0, -1.0, 1.0)
            pt_b = c_b + r_b @ (sb * he_b)
            local_b_in_a = r_a.T @ (pt_b - c_a)
            local_a = np.clip(local_b_in_a, -he_a, he_a)
            local_a[best_i] = he_a[best_i] if float(np.dot(r_a[:, best_i], best_axis)) >= 0.0 else -he_a[best_i]
            pt_a = c_a + r_a @ local_a
            return -min_overlap, pt_a, pt_b, best_axis

        # best_kind == "face_b": deepest support vertex of A projected onto face of B.
        sa = np.where((r_a.T @ best_axis) >= 0.0, 1.0, -1.0)
        pt_a = c_a + r_a @ (sa * he_a)
        local_a_in_b = r_b.T @ (pt_a - c_b)
        local_b = np.clip(local_a_in_b, -he_b, he_b)
        local_b[best_j] = -he_b[best_j] if float(np.dot(r_b[:, best_j], best_axis)) >= 0.0 else he_b[best_j]
        pt_b = c_b + r_b @ local_b
        return -min_overlap, pt_a, pt_b, best_axis

    # Separated: closest pair is realized by (vertex of A, B), (A, vertex of B), or (edge of A, edge of B).
    verts_a = c_a[None, :] + (_BOX_LOCAL_SIGNS * he_a[None, :]) @ r_a.T
    verts_b = c_b[None, :] + (_BOX_LOCAL_SIGNS * he_b[None, :]) @ r_b.T

    best_dist = float("inf")
    best_pa = c_a.copy()
    best_pb = c_b.copy()
    best_n = np.array([0.0, 0.0, 1.0], dtype=float)

    # Vertices of A against Box B
    for va in verts_a:
        sd, qb, n_ab = point_box_signed_distance(va, c_b, he_b, r_b)
        if sd < best_dist:
            best_dist = sd
            best_pa = va.copy()
            best_pb = qb
            best_n = n_ab

    # Vertices of B against Box A
    for vb in verts_b:
        sd, qa, n_ba = point_box_signed_distance(vb, c_a, he_a, r_a)
        if sd < best_dist:
            best_dist = sd
            best_pa = qa
            best_pb = vb.copy()
            best_n = -n_ba

    # All 12 x 12 = 144 edge-edge pairs (vectorized)
    ea0 = verts_a[_BOX_EDGE_I0]
    ea1 = verts_a[_BOX_EDGE_I1]
    eb0 = verts_b[_BOX_EDGE_I0]
    eb1 = verts_b[_BOX_EDGE_I1]
    p0_rep = np.repeat(ea0, 12, axis=0)
    p1_rep = np.repeat(ea1, 12, axis=0)
    q0_tile = np.tile(eb0, (12, 1))
    q1_tile = np.tile(eb1, (12, 1))
    edists, ca, cb = _batch_segment_segment_distance(p0_rep, p1_rep, q0_tile, q1_tile)
    idx_min = int(np.argmin(edists))
    if float(edists[idx_min]) < best_dist:
        best_dist = float(edists[idx_min])
        best_pa = ca[idx_min]
        best_pb = cb[idx_min]
        diff = best_pb - best_pa
        dn = float(np.linalg.norm(diff))
        if dn > _EPS:
            best_n = diff / dn

    return best_dist, best_pa, best_pb, best_n


# ---------------------------------------------------------------------------
# URDF Parsing & Automatic Bone/Torso Synthesis
# ---------------------------------------------------------------------------


def _rpy_to_rot(rpy: Sequence[float]) -> np.ndarray:
    roll, pitch, yaw = float(rpy[0]), float(rpy[1]), float(rpy[2])
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=float,
    )


def _parse_origin(elem: ET.Element | None) -> tuple[np.ndarray, np.ndarray]:
    if elem is None:
        return np.zeros(3, dtype=float), np.eye(3, dtype=float)
    xyz_str = elem.get("xyz", "0 0 0")
    rpy_str = elem.get("rpy", "0 0 0")
    xyz = np.array([float(v) for v in xyz_str.split()], dtype=float)
    rpy = [float(v) for v in rpy_str.split()]
    return xyz, _rpy_to_rot(rpy)


def _parse_urdf_collision_primitives(urdf_path: Path) -> dict[str, list[CollisionPrimitive]]:
    """Parse primitive <collision> shapes from URDF XML per link name.

    Cylinders are mapped to Capsules along local Z. Mesh stubs are ignored so the
    caller can synthesize bone capsules for mesh-only links.
    """
    if not urdf_path.is_file():
        return {}
    root = ET.fromstring(urdf_path.read_bytes())
    by_link: dict[str, list[CollisionPrimitive]] = {}
    for link in root.findall("link"):
        link_name = link.get("name", "")
        if not link_name:
            continue
        prims: list[CollisionPrimitive] = []
        for col in link.findall("collision"):
            geom = col.find("geometry")
            if geom is None:
                continue
            xyz, rot = _parse_origin(col.find("origin"))

            cyl = geom.find("cylinder")
            if cyl is not None:
                r = float(cyl.get("radius", "0.0"))
                length = float(cyl.get("length", "0.0"))
                half_axis = rot[:, 2] * (0.5 * max(0.0, length))
                prims.append(Capsule(p0=xyz - half_axis, p1=xyz + half_axis, radius=max(0.0, r)))
                continue

            cap = geom.find("capsule")
            if cap is not None:
                r = float(cap.get("radius", "0.0"))
                length = float(cap.get("length", "0.0"))
                half_axis = rot[:, 2] * (0.5 * max(0.0, length))
                prims.append(Capsule(p0=xyz - half_axis, p1=xyz + half_axis, radius=max(0.0, r)))
                continue

            sph = geom.find("sphere")
            if sph is not None:
                r = float(sph.get("radius", "0.0"))
                prims.append(Sphere(center=xyz, radius=max(0.0, r)))
                continue

            box = geom.find("box")
            if box is not None:
                size = [float(v) for v in box.get("size", "0 0 0").split()]
                if len(size) == 3:
                    prims.append(
                        Box(
                            center=xyz,
                            half_extents=np.array(size, dtype=float) * 0.5,
                            rotation=rot,
                        )
                    )
        if prims:
            by_link[link_name] = prims
    return by_link


def _find_body_frame_id(model: pin.Model, frame_name: str) -> int:
    if frame_name == "world":
        return -1
    fid = model.getFrameId(frame_name, pin.FrameType.BODY)
    if fid < model.nframes:
        return int(fid)
    fid = model.getFrameId(frame_name)
    if fid < model.nframes:
        return int(fid)
    raise ValueError(f"Frame '{frame_name}' not found in Pinocchio model")


def _active_tree_distance_and_ancestry(
    parents: np.ndarray,
    jid_a: int,
    jid_b: int,
) -> tuple[int, bool]:
    """Return (edge distance in active joint tree, whether one is an ancestor of the other)."""
    if jid_a == jid_b:
        return 0, True

    path_a: list[int] = []
    cur = int(jid_a)
    while True:
        path_a.append(cur)
        if cur == 0:
            break
        cur = int(parents[cur])
    depth_a = {j: idx for idx, j in enumerate(path_a)}

    cur = int(jid_b)
    steps_b = 0
    while cur not in depth_a:
        cur = int(parents[cur])
        steps_b += 1

    lca = cur
    dist = depth_a[lca] + steps_b
    is_ancestor_pair = (lca == jid_a) or (lca == jid_b)
    return dist, is_ancestor_pair


# ---------------------------------------------------------------------------
# Compiled Pair Table for Sub-0.25ms Vectorized Evaluation
# ---------------------------------------------------------------------------


@dataclass
class _CompiledScene:
    """Pre-indexed arrays for fast vectorized collision checks."""

    all_bodies: tuple[CollisionBody, ...]
    body_frame_ids: tuple[int, ...]  # -1 for world/base-static
    body_parent_joints: tuple[int, ...]  # -1 for world/base-static
    body_index_by_name: dict[str, int]
    unique_fids: tuple[int, ...]
    body_fid_slot: tuple[int, ...]  # -1 for world/base-static

    # All Capsule and Sphere bodies stored in unified segment+radius layout
    cs_body_indices: tuple[int, ...]
    cs_fid_slots: tuple[int, ...]  # -1 if static in base frame
    cs_p0_is_zero: tuple[bool, ...]
    cs_is_sphere: tuple[bool, ...]
    cs_local_p0: np.ndarray  # (N_cs, 3)
    cs_local_p1: np.ndarray  # (N_cs, 3)
    cs_radii: np.ndarray  # (N_cs,)

    # Vectorized capsule/sphere-vs-capsule/sphere pairs
    cs_pair_a: np.ndarray  # (M_cs,) index into cs arrays
    cs_pair_b: np.ndarray  # (M_cs,) index into cs arrays
    cs_pair_ra: np.ndarray  # (M_cs,) radius of body a
    cs_pair_rb: np.ndarray  # (M_cs,) radius of body b
    cs_pair_sum_r: np.ndarray  # (M_cs,) ra + rb
    cs_pair_name_a: tuple[str, ...]
    cs_pair_name_b: tuple[str, ...]
    cs_pair_body_a: tuple[int, ...]  # index into all_bodies
    cs_pair_body_b: tuple[int, ...]  # index into all_bodies

    # All Box bodies
    box_body_indices: tuple[int, ...]
    box_fid_slots: tuple[int, ...]
    box_local_center: tuple[np.ndarray, ...]
    box_half_extents: tuple[np.ndarray, ...]
    box_local_rot: tuple[np.ndarray, ...]

    # Box pairs: (cs_idx, box_idx, body_a_idx, body_b_idx, box_is_first)
    cb_pairs: tuple[tuple[int, int, int, int, bool], ...]
    # Box-box pairs: (box_idx_a, box_idx_b, body_a_idx, body_b_idx)
    bb_pairs: tuple[tuple[int, int, int, int], ...]

    active_pair_names: tuple[tuple[str, str], ...]


# ---------------------------------------------------------------------------
# CollisionModel
# ---------------------------------------------------------------------------


class CollisionModel:
    """Fast differentiable self-collision and environment-collision engine."""

    def __init__(
        self,
        kinematics: RobotKinematics,
        bodies: Sequence[CollisionBody],
        *,
        min_clearance_m: float = 0.015,
        allowed_pairs: Iterable[tuple[str, str]] | None = None,
        obstacles: Sequence[CollisionBody] | None = None,
        skip_static_obstacle_pairs: bool = False,
    ) -> None:
        self._kinematics = kinematics
        self._min_clearance_m = float(min_clearance_m)
        self._skip_static_obstacle_pairs = bool(skip_static_obstacle_pairs)
        self._lock = threading.RLock()

        # Validate unique robot body names and frame existence.
        robot_bodies: list[CollisionBody] = []
        seen_names: set[str] = set()
        for body in bodies:
            if body.name in seen_names:
                raise ValueError(f"Duplicate collision body name: '{body.name}'")
            seen_names.add(body.name)
            if not body.is_obstacle and body.frame_name != "world":
                _find_body_frame_id(kinematics.model, body.frame_name)
            robot_bodies.append(body)
        self._robot_bodies: tuple[CollisionBody, ...] = tuple(robot_bodies)

        self._allowed_pairs: set[frozenset[str]] = set()
        if allowed_pairs is not None:
            for a, b in allowed_pairs:
                self._allowed_pairs.add(frozenset((str(a), str(b))))

        self._obstacles: list[CollisionBody] = []
        if obstacles is not None:
            for obs in obstacles:
                self._obstacles.append(self._normalize_obstacle(obs))

        self._scene: _CompiledScene = self._compile_scene()

    @staticmethod
    def _normalize_obstacle(obstacle: CollisionBody) -> CollisionBody:
        if obstacle.is_obstacle and obstacle.frame_name == "world":
            return obstacle
        return CollisionBody(
            name=obstacle.name,
            primitive=obstacle.primitive,
            frame_name="world",
            is_obstacle=True,
            category="obstacle",
        )

    @property
    def kinematics(self) -> RobotKinematics:
        return self._kinematics

    @property
    def min_clearance_m(self) -> float:
        return self._min_clearance_m

    @property
    def bodies(self) -> tuple[CollisionBody, ...]:
        return self._robot_bodies

    @property
    def obstacles(self) -> tuple[CollisionBody, ...]:
        with self._lock:
            return tuple(self._obstacles)

    @property
    def active_pairs(self) -> tuple[tuple[str, str], ...]:
        return self._scene.active_pair_names

    # ------------------------------------------------------------------
    # Dynamic obstacle management
    # ------------------------------------------------------------------

    def add_obstacle(self, obstacle: CollisionBody) -> None:
        """Add (or replace by name) a world/base-frame environment obstacle."""
        norm = self._normalize_obstacle(obstacle)
        with self._lock:
            robot_names = {b.name for b in self._robot_bodies}
            if norm.name in robot_names:
                raise ValueError(f"Obstacle name '{norm.name}' conflicts with a robot body")
            self._obstacles = [o for o in self._obstacles if o.name != norm.name]
            self._obstacles.append(norm)
            self._scene = self._compile_scene()

    def remove_obstacle(self, name: str) -> bool:
        """Remove an obstacle by name. Returns True if found and removed."""
        with self._lock:
            before = len(self._obstacles)
            self._obstacles = [o for o in self._obstacles if o.name != name]
            if len(self._obstacles) == before:
                return False
            self._scene = self._compile_scene()
            return True

    def clear_obstacles(self) -> None:
        """Remove all environment obstacles."""
        with self._lock:
            if not self._obstacles:
                return
            self._obstacles.clear()
            self._scene = self._compile_scene()

    def with_obstacles(self, obstacles: Sequence[CollisionBody]) -> CollisionModel:
        """Return a new CollisionModel sharing robot bodies/ACM with replaced obstacles."""
        return CollisionModel(
            self._kinematics,
            self._robot_bodies,
            min_clearance_m=self._min_clearance_m,
            allowed_pairs=[(a, b) for pair in self._allowed_pairs if len(pair) == 2 for a, b in [tuple(pair)]],
            obstacles=obstacles,
            skip_static_obstacle_pairs=self._skip_static_obstacle_pairs,
        )

    # ------------------------------------------------------------------
    # Factory: Auto-parsing + Bone/Torso Synthesis + Automatic ACM
    # ------------------------------------------------------------------

    @classmethod
    def from_kinematics(
        cls,
        kinematics: RobotKinematics,
        *,
        urdf_path: str | Path | None = None,
        default_link_radius: float = 0.042,
        torso_radius: float = 0.135,
        auto_synthesize_torso: bool = True,
        min_clearance_m: float = 0.015,
        allowed_pairs: Iterable[tuple[str, str]] | None = None,
        obstacles: Sequence[CollisionBody] | None = None,
    ) -> CollisionModel:
        """Build a CollisionModel directly from a RobotKinematics instance."""
        model = kinematics.model
        resolved_urdf = Path(urdf_path) if urdf_path is not None else Path(kinematics.config.urdf_path)
        xml_prims = _parse_urdf_collision_primitives(resolved_urdf)

        # Compute nominal frame poses in universe for geometry analysis.
        data = kinematics.get_data()
        pin.framesForwardKinematics(model, data, kinematics.nominal_q)

        # Identify active joints along each EE chain.
        ee_chain_jids: dict[str, list[int]] = {}
        active_chain_jids: set[int] = {0}
        for ee_name, ee_fid in kinematics.ee_frame_ids.items():
            chain: list[int] = []
            jid = int(model.frames[ee_fid].parentJoint)
            while jid != 0:
                chain.append(jid)
                active_chain_jids.add(jid)
                jid = int(model.parents[jid])
            chain.reverse()
            ee_chain_jids[ee_name] = chain

        # Map each active joint -> canonical BODY frame (preferring link whose parentJoint == jid).
        joint_to_body_fid: dict[int, int] = {}
        joint_to_body_name: dict[int, str] = {}
        base_fid = kinematics.base_frame_id
        base_jid = int(model.frames[base_fid].parentJoint)
        joint_to_body_fid[base_jid] = base_fid
        joint_to_body_name[base_jid] = model.frames[base_fid].name

        for fid in range(model.nframes):
            fr = model.frames[fid]
            if fr.type != pin.FrameType.BODY:
                continue
            jid = int(fr.parentJoint)
            if jid not in active_chain_jids:
                continue
            # Prefer the body frame closest to the joint origin (the primary link of that joint).
            if jid not in joint_to_body_fid:
                joint_to_body_fid[jid] = fid
                joint_to_body_name[jid] = fr.name
            elif jid != base_jid:
                cur_norm = float(np.linalg.norm(model.frames[joint_to_body_fid[jid]].placement.translation))
                new_norm = float(np.linalg.norm(fr.placement.translation))
                if new_norm < cur_norm - 1e-9:
                    joint_to_body_fid[jid] = fid
                    joint_to_body_name[jid] = fr.name

        # Build active-joint children map (restricted to joints on active EE chains).
        children_of_jid: dict[int, list[int]] = {jid: [] for jid in active_chain_jids}
        for jid in active_chain_jids:
            if jid == 0:
                continue
            pjid = int(model.parents[jid])
            if pjid in children_of_jid:
                children_of_jid[pjid].append(jid)

        # Find torso branching joint (if dual-arm / multi-EE robot has a branching link).
        torso_jids: set[int] = set()
        if auto_synthesize_torso and len(kinematics.ee_frame_ids) >= 2:
            for jid, kids in children_of_jid.items():
                if len(kids) >= 2:
                    torso_jids.add(jid)

        # Map each active joint to any EE frames directly attached to it.
        ee_fids_by_jid: dict[int, list[tuple[str, int]]] = {}
        for ee_name, ee_fid in kinematics.ee_frame_ids.items():
            pjid = int(model.frames[ee_fid].parentJoint)
            ee_fids_by_jid.setdefault(pjid, []).append((ee_name, ee_fid))

        bodies: list[CollisionBody] = []
        used_names: set[str] = set()

        def _unique_name(base: str) -> str:
            if base not in used_names:
                used_names.add(base)
                return base
            k = 2
            while f"{base}_{k}" in used_names:
                k += 1
            out = f"{base}_{k}"
            used_names.add(out)
            return out

        # Synthesize or load primitives for each active joint's primary link.
        for jid in sorted(active_chain_jids):
            if jid not in joint_to_body_fid:
                continue
            fid = joint_to_body_fid[jid]
            link_name = joint_to_body_name[jid]
            link_pose = data.oMf[fid]
            link_inv = link_pose.inverse()

            # 1) If URDF defines explicit primitive <collision> shapes for this link, use them!
            if link_name in xml_prims:
                is_torso_link = (jid in torso_jids) or any(
                    kw in link_name.lower() for kw in _TORSO_KEYWORDS
                )
                cat = "torso" if is_torso_link else ("ee" if jid in ee_fids_by_jid else "link")
                for prim in xml_prims[link_name]:
                    bodies.append(
                        CollisionBody(
                            name=_unique_name(link_name),
                            primitive=prim,
                            frame_name=link_name,
                            is_obstacle=False,
                            category=cat,
                        )
                    )
                continue

            # 2) Auto-synthesize torso + head for branching humanoid/dual-arm torso joint.
            if jid in torso_jids:
                child_jids = children_of_jid[jid]
                child_positions_local: list[np.ndarray] = []
                for cjid in child_jids:
                    cfid = joint_to_body_fid.get(cjid)
                    cpos_w = data.oMi[cjid].translation if cfid is None else data.oMf[cfid].translation
                    child_positions_local.append(link_inv.act(cpos_w))

                mid = np.mean(np.stack(child_positions_local, axis=0), axis=0)
                mid_z = float(mid[2])
                # Vertical torso capsule spanning from pelvis/abdomen up to shoulder line.
                z_top = mid_z
                if mid_z >= 0.30:
                    z_bot = max(0.02, mid_z - 0.35)
                else:
                    z_bot = mid_z - 0.28
                p0 = np.array([float(mid[0]), float(mid[1]), z_bot], dtype=float)
                p1 = np.array([float(mid[0]), float(mid[1]), z_top], dtype=float)
                bodies.append(
                    CollisionBody(
                        name=_unique_name(f"{link_name}_torso"),
                        primitive=Capsule(p0=p0, p1=p1, radius=float(torso_radius)),
                        frame_name=link_name,
                        is_obstacle=False,
                        category="torso",
                    )
                )

                # Also check for a locked/child head link attached to the same parentJoint!
                head_positions: list[np.ndarray] = []
                for hfid in range(model.nframes):
                    hfr = model.frames[hfid]
                    if hfr.type != pin.FrameType.BODY:
                        continue
                    if int(hfr.parentJoint) != jid:
                        continue
                    if any(kw in hfr.name.lower() for kw in _HEAD_KEYWORDS):
                        hpos_local = link_inv.act(data.oMf[hfid].translation)
                        if float(np.linalg.norm(hpos_local - p1)) > 0.05:
                            head_positions.append(hpos_local)
                if head_positions:
                    # Pick the lowest/primary head frame (avoid camera offsets far out front).
                    head_positions.sort(key=lambda v: float(np.linalg.norm(v - p1)))
                    h_center = head_positions[0]
                    h_radius = min(0.095, 0.72 * float(torso_radius))
                    bodies.append(
                        CollisionBody(
                            name=_unique_name("head"),
                            primitive=Sphere(center=h_center, radius=h_radius),
                            frame_name=link_name,
                            is_obstacle=False,
                            category="torso",
                        )
                    )
                continue

            # 3) Pelvis/base below a moving torso joint (e.g. base_link -> waist_yaw -> torso_link).
            child_jids = children_of_jid.get(jid, [])
            if (
                auto_synthesize_torso
                and len(child_jids) == 1
                and child_jids[0] in torso_jids
                and len(kinematics.ee_frame_ids) >= 2
            ):
                cjid = child_jids[0]
                cpos_local = link_inv.act(data.oMi[cjid].translation)
                seg_len = float(np.linalg.norm(cpos_local))
                if seg_len > 0.05:
                    bodies.append(
                        CollisionBody(
                            name=_unique_name(f"{link_name}_pelvis"),
                            primitive=Capsule(
                                p0=np.zeros(3, dtype=float),
                                p1=cpos_local * 0.5,
                                radius=min(0.115, 0.85 * float(torso_radius)),
                            ),
                            frame_name=link_name,
                            is_obstacle=False,
                            category="torso",
                        )
                    )
                continue

            # 4) Standard bone capsule along link -> child joint(s).
            created_for_link = False
            for cjid in child_jids:
                cpos_local = link_inv.act(data.oMi[cjid].translation)
                seg_len = float(np.linalg.norm(cpos_local))
                if seg_len < 0.015:
                    continue
                rad = float(default_link_radius)
                cat = "link"
                if jid == 0 and any(kw in link_name.lower() for kw in _TORSO_KEYWORDS):
                    rad = float(torso_radius)
                    cat = "torso"
                bodies.append(
                    CollisionBody(
                        name=_unique_name(link_name),
                        primitive=Capsule(
                            p0=np.zeros(3, dtype=float),
                            p1=cpos_local,
                            radius=rad,
                        ),
                        frame_name=link_name,
                        is_obstacle=False,
                        category=cat,
                    )
                )
                created_for_link = True

            # 5) End-effector link segment: last joint -> EE frame (or wrist sphere if co-located).
            if jid in ee_fids_by_jid:
                for ee_name, ee_fid in ee_fids_by_jid[jid]:
                    ee_local = link_inv.act(data.oMf[ee_fid].translation)
                    seg_len = float(np.linalg.norm(ee_local))
                    ee_rad = max(0.025, 0.88 * float(default_link_radius))
                    ee_label = f"{link_name}_ee" if ee_name == "ee" else f"{link_name}_{ee_name}_ee"
                    if seg_len >= 0.01:
                        bodies.append(
                            CollisionBody(
                                name=_unique_name(ee_label),
                                primitive=Capsule(
                                    p0=np.zeros(3, dtype=float),
                                    p1=ee_local,
                                    radius=ee_rad,
                                ),
                                frame_name=link_name,
                                is_obstacle=False,
                                category="ee",
                            )
                        )
                        created_for_link = True
                    elif not created_for_link:
                        bodies.append(
                            CollisionBody(
                                name=_unique_name(ee_label),
                                primitive=Sphere(
                                    center=ee_local,
                                    radius=ee_rad,
                                ),
                                frame_name=link_name,
                                is_obstacle=False,
                                category="ee",
                            )
                        )
                        created_for_link = True

        # Build automatic Allowed Collision Matrix (ACM).
        auto_allowed: set[tuple[str, str]] = set()
        if allowed_pairs is not None:
            for a, b in allowed_pairs:
                auto_allowed.add((str(a), str(b)))

        parents = np.asarray(model.parents, dtype=int)
        body_jids = [
            int(model.frames[_find_body_frame_id(model, b.frame_name)].parentJoint)
            for b in bodies
        ]

        for i in range(len(bodies)):
            for j in range(i + 1, len(bodies)):
                ba, bb = bodies[i], bodies[j]
                ja, jb = body_jids[i], body_jids[j]
                dist_tree, is_anc = _active_tree_distance_and_ancestry(parents, ja, jb)

                # Same rigid body (fixed-chain) or direct parent-child active joint.
                if dist_tree <= 1:
                    auto_allowed.add((ba.name, bb.name))
                    continue

                # Pairs separated by <= 1 active joint along the same non-torso chain.
                if (
                    dist_tree == 2
                    and is_anc
                    and ba.category != "torso"
                    and bb.category != "torso"
                ):
                    auto_allowed.add((ba.name, bb.name))
                    continue

        # Also skip robot-robot pairs that are already colliding/within margin at nominal_q.
        # (Obstacles are NEVER added to ACM!)
        probe_model = cls(
            kinematics,
            bodies,
            min_clearance_m=min_clearance_m,
            allowed_pairs=auto_allowed,
            obstacles=None,
            skip_static_obstacle_pairs=True,
        )
        nom_report = probe_model.check(kinematics.nominal_q, margin=min_clearance_m)
        for pair in nom_report.pairs:
            if pair.distance_m < min_clearance_m:
                auto_allowed.add((pair.body_a, pair.body_b))

        return cls(
            kinematics,
            bodies,
            min_clearance_m=min_clearance_m,
            allowed_pairs=auto_allowed,
            obstacles=obstacles,
            skip_static_obstacle_pairs=True,
        )

    # ------------------------------------------------------------------
    # Scene Compilation
    # ------------------------------------------------------------------

    def _compile_scene(self) -> _CompiledScene:
        model = self._kinematics.model
        all_bodies = tuple(self._robot_bodies) + tuple(self._obstacles)
        body_index_by_name = {b.name: idx for idx, b in enumerate(all_bodies)}

        fids: list[int] = []
        parent_joints: list[int] = []
        unique_fid_list: list[int] = []
        fid_to_slot: dict[int, int] = {}
        body_fid_slot: list[int] = []

        for body in all_bodies:
            if body.is_obstacle or body.frame_name == "world":
                fids.append(-1)
                parent_joints.append(-1)
                body_fid_slot.append(-1)
            else:
                fid = _find_body_frame_id(model, body.frame_name)
                fids.append(fid)
                parent_joints.append(int(model.frames[fid].parentJoint))
                slot = fid_to_slot.get(fid)
                if slot is None:
                    slot = len(unique_fid_list)
                    fid_to_slot[fid] = slot
                    unique_fid_list.append(fid)
                body_fid_slot.append(slot)

        # Partition bodies into capsule/sphere array vs box list.
        cs_body_indices: list[int] = []
        cs_fid_slots: list[int] = []
        cs_p0: list[np.ndarray] = []
        cs_p1: list[np.ndarray] = []
        cs_r: list[float] = []
        body_to_cs: dict[int, int] = {}

        box_body_indices: list[int] = []
        box_fid_slots: list[int] = []
        box_c: list[np.ndarray] = []
        box_he: list[np.ndarray] = []
        box_rot: list[np.ndarray] = []
        body_to_box: dict[int, int] = {}

        for idx, body in enumerate(all_bodies):
            prim = body.primitive
            if isinstance(prim, Capsule):
                body_to_cs[idx] = len(cs_body_indices)
                cs_body_indices.append(idx)
                cs_fid_slots.append(body_fid_slot[idx])
                cs_p0.append(prim.p0)
                cs_p1.append(prim.p1)
                cs_r.append(prim.radius)
            elif isinstance(prim, Sphere):
                body_to_cs[idx] = len(cs_body_indices)
                cs_body_indices.append(idx)
                cs_fid_slots.append(body_fid_slot[idx])
                cs_p0.append(prim.center)
                cs_p1.append(prim.center)
                cs_r.append(prim.radius)
            else:
                assert isinstance(prim, Box)
                body_to_box[idx] = len(box_body_indices)
                box_body_indices.append(idx)
                box_fid_slots.append(body_fid_slot[idx])
                box_c.append(prim.center)
                box_he.append(prim.half_extents)
                box_rot.append(prim.rotation)

        # Build active pairs list.
        cs_pair_a: list[int] = []
        cs_pair_b: list[int] = []
        cs_pair_body_a: list[int] = []
        cs_pair_body_b: list[int] = []
        cb_pairs: list[tuple[int, int, int, int, bool]] = []
        bb_pairs: list[tuple[int, int, int, int]] = []
        active_names: list[tuple[str, str]] = []

        n_bodies = len(all_bodies)
        base_is_moving = self._kinematics._base_is_moving

        for i in range(n_bodies):
            bi = all_bodies[i]
            for j in range(i + 1, n_bodies):
                bj = all_bodies[j]
                # Never check obstacle against obstacle.
                if bi.is_obstacle and bj.is_obstacle:
                    continue
                # Explicit ACM check.
                if frozenset((bi.name, bj.name)) in self._allowed_pairs:
                    continue
                # Robot-robot bodies rigidly attached to the exact same joint cannot move relatively.
                if (not bi.is_obstacle) and (not bj.is_obstacle):
                    if parent_joints[i] == parent_joints[j]:
                        continue
                elif self._skip_static_obstacle_pairs and not base_is_moving:
                    # Skip immovable robot base (parentJoint == 0) against static world obstacles.
                    robot_idx = j if bi.is_obstacle else i
                    if parent_joints[robot_idx] == 0:
                        continue

                active_names.append((bi.name, bj.name))
                i_is_box = i in body_to_box
                j_is_box = j in body_to_box
                if (not i_is_box) and (not j_is_box):
                    cs_pair_a.append(body_to_cs[i])
                    cs_pair_b.append(body_to_cs[j])
                    cs_pair_body_a.append(i)
                    cs_pair_body_b.append(j)
                elif (not i_is_box) and j_is_box:
                    cb_pairs.append((body_to_cs[i], body_to_box[j], i, j, False))
                elif i_is_box and (not j_is_box):
                    cb_pairs.append((body_to_cs[j], body_to_box[i], i, j, True))
                else:
                    bb_pairs.append((body_to_box[i], body_to_box[j], i, j))

        cs_radii_arr = np.array(cs_r, dtype=float)
        cs_pair_a_arr = np.array(cs_pair_a, dtype=int)
        cs_pair_b_arr = np.array(cs_pair_b, dtype=int)
        cs_pair_ra = cs_radii_arr[cs_pair_a_arr] if cs_pair_a_arr.size else np.empty((0,), dtype=float)
        cs_pair_rb = cs_radii_arr[cs_pair_b_arr] if cs_pair_b_arr.size else np.empty((0,), dtype=float)

        cs_local_p0_arr = np.stack(cs_p0, axis=0) if cs_p0 else np.empty((0, 3), dtype=float)
        cs_local_p1_arr = np.stack(cs_p1, axis=0) if cs_p1 else np.empty((0, 3), dtype=float)
        cs_p0_is_zero = tuple(bool(np.all(p == 0.0)) for p in cs_p0)
        cs_is_sphere = tuple(
            isinstance(all_bodies[idx].primitive, Sphere) for idx in cs_body_indices
        )

        return _CompiledScene(
            all_bodies=all_bodies,
            body_frame_ids=tuple(fids),
            body_parent_joints=tuple(parent_joints),
            body_index_by_name=body_index_by_name,
            unique_fids=tuple(unique_fid_list),
            body_fid_slot=tuple(body_fid_slot),
            cs_body_indices=tuple(cs_body_indices),
            cs_fid_slots=tuple(cs_fid_slots),
            cs_p0_is_zero=cs_p0_is_zero,
            cs_is_sphere=cs_is_sphere,
            cs_local_p0=cs_local_p0_arr,
            cs_local_p1=cs_local_p1_arr,
            cs_radii=cs_radii_arr,
            cs_pair_a=cs_pair_a_arr,
            cs_pair_b=cs_pair_b_arr,
            cs_pair_ra=cs_pair_ra,
            cs_pair_rb=cs_pair_rb,
            cs_pair_sum_r=cs_pair_ra + cs_pair_rb,
            cs_pair_name_a=tuple(all_bodies[idx].name for idx in cs_pair_body_a),
            cs_pair_name_b=tuple(all_bodies[idx].name for idx in cs_pair_body_b),
            cs_pair_body_a=tuple(cs_pair_body_a),
            cs_pair_body_b=tuple(cs_pair_body_b),
            box_body_indices=tuple(box_body_indices),
            box_fid_slots=tuple(box_fid_slots),
            box_local_center=tuple(box_c),
            box_half_extents=tuple(box_he),
            box_local_rot=tuple(box_rot),
            cb_pairs=tuple(cb_pairs),
            bb_pairs=tuple(bb_pairs),
            active_pair_names=tuple(active_names),
        )

    # ------------------------------------------------------------------
    # Internal Fast Forward Kinematics & Distance Kernels
    # ------------------------------------------------------------------

    def _validate_q(self, q: Sequence[float] | np.ndarray) -> np.ndarray:
        q_arr = np.asarray(q, dtype=float).reshape(-1)
        if q_arr.shape != (self._kinematics.nq,) or not np.isfinite(q_arr).all():
            raise ValueError(f"q must be a finite vector of length {self._kinematics.nq}")
        return q_arr

    def _compute_world_geometry(
        self,
        q_arr: np.ndarray,
        scene: _CompiledScene,
        *,
        data: pin.Data | None = None,
    ) -> tuple[np.ndarray, np.ndarray, list[tuple[np.ndarray, np.ndarray, np.ndarray]]]:
        """Transform all primitives into kinematics.base_frame."""
        kin = self._kinematics
        if data is None:
            data = kin.get_data()
            pin.framesForwardKinematics(kin.model, data, q_arr)

        oMf = data.oMf
        if kin._base_is_identity_pose:
            slot_rot = [oMf[fid].rotation for fid in scene.unique_fids]
            slot_pos = [oMf[fid].translation for fid in scene.unique_fids]
        else:
            base_inv = (
                kin._static_base_inv
                if kin._static_base_inv is not None
                else oMf[kin.base_frame_id].inverse()
            )
            slot_rot = []
            slot_pos = []
            for fid in scene.unique_fids:
                rel = base_inv * oMf[fid]
                slot_rot.append(rel.rotation)
                slot_pos.append(rel.translation)

        n_cs = len(scene.cs_body_indices)
        if n_cs > 0:
            w_p0 = scene.cs_local_p0.copy()
            w_p1 = scene.cs_local_p1.copy()
            slots = scene.cs_fid_slots
            if len(slot_rot) > 0:
                slot_rot_arr = np.asarray(slot_rot, dtype=float)
                slot_pos_arr = np.asarray(slot_pos, dtype=float)
                slots_arr = np.asarray(slots, dtype=int)
                moving = slots_arr >= 0
                if np.any(moving):
                    m_slots = slots_arr[moving]
                    r_m = slot_rot_arr[m_slots]
                    t_m = slot_pos_arr[m_slots]
                    w_p0[moving] = np.einsum("ijk,ik->ij", r_m, w_p0[moving]) + t_m
                    w_p1[moving] = np.einsum("ijk,ik->ij", r_m, w_p1[moving]) + t_m
        else:
            w_p0 = np.empty((0, 3), dtype=float)
            w_p1 = np.empty((0, 3), dtype=float)

        w_boxes: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for k in range(len(scene.box_body_indices)):
            s = scene.box_fid_slots[k]
            c_loc = scene.box_local_center[k]
            he = scene.box_half_extents[k]
            r_loc = scene.box_local_rot[k]
            if s >= 0:
                r_mat = slot_rot[s]
                t_vec = slot_pos[s]
                w_boxes.append((r_mat @ c_loc + t_vec, he, r_mat @ r_loc))
            else:
                w_boxes.append((c_loc, he, r_loc))

        return w_p0, w_p1, w_boxes

    def _min_clearance_fast(self, q_arr: np.ndarray, scene: _CompiledScene) -> float:
        """Fast scalar min_clearance without constructing Python pair dataclasses."""
        if not scene.active_pair_names:
            return float("inf")

        w_p0, w_p1, w_boxes = self._compute_world_geometry(q_arr, scene)
        best = float("inf")

        if scene.cs_pair_a.size > 0:
            ia = scene.cs_pair_a
            ib = scene.cs_pair_b
            seg_dists, _, _ = _batch_segment_segment_distance(w_p0[ia], w_p1[ia], w_p0[ib], w_p1[ib])
            best = float(np.min(seg_dists - scene.cs_pair_sum_r))

        for cs_idx, box_idx, _, _, _ in scene.cb_pairs:
            bc, bhe, brot = w_boxes[box_idx]
            sd, _, _, _ = segment_box_signed_distance(w_p0[cs_idx], w_p1[cs_idx], bc, bhe, brot)
            d = sd - float(scene.cs_radii[cs_idx])
            if d < best:
                best = d

        for b_a, b_b, _, _ in scene.bb_pairs:
            ca, hea, ra = w_boxes[b_a]
            cb, heb, rb = w_boxes[b_b]
            sd, _, _, _ = _box_box_signed_distance(ca, hea, ra, cb, heb, rb)
            if sd < best:
                best = sd

        return best

    # ------------------------------------------------------------------
    # Public Queries
    # ------------------------------------------------------------------

    def check(
        self,
        q: Sequence[float] | np.ndarray,
        *,
        margin: float | None = None,
    ) -> CollisionReport:
        """Compute exact signed distances for all active collision pairs at configuration `q`."""
        q_arr = self._validate_q(q)
        eff_margin = self._min_clearance_m if margin is None else float(margin)
        scene = self._scene

        if not scene.active_pair_names:
            return CollisionReport(
                in_collision=False,
                min_clearance_m=float("inf"),
                margin_m=eff_margin,
                pairs=(),
                worst_pair=None,
            )

        w_p0, w_p1, w_boxes = self._compute_world_geometry(q_arr, scene)
        all_bodies = scene.all_bodies
        pair_results: list[CollisionPairDistance] = []

        if scene.cs_pair_a.size > 0:
            ia = scene.cs_pair_a
            ib = scene.cs_pair_b
            p0a = w_p0[ia]
            p1a = w_p1[ia]
            p0b = w_p0[ib]
            p1b = w_p1[ib]
            seg_dists, ca, cb = _batch_segment_segment_distance(p0a, p1a, p0b, p1b)
            signed_dists = seg_dists - scene.cs_pair_sum_r
            diff = cb - ca

            valid = seg_dists > _EPS
            normals = np.empty_like(diff)
            if np.all(valid):
                normals = diff / seg_dists[:, None]
            else:
                if np.any(valid):
                    normals[valid] = diff[valid] / seg_dists[valid, None]
                for k in np.flatnonzero(~valid):
                    normals[k] = _fallback_unit_normal(p1a[k] - p0a[k], p1b[k] - p0b[k])

            pts_a = ca + scene.cs_pair_ra[:, None] * normals
            pts_b = cb - scene.cs_pair_rb[:, None] * normals
            names_a = scene.cs_pair_name_a
            names_b = scene.cs_pair_name_b
            sd_list = signed_dists.tolist()

            if not scene.cb_pairs and not scene.bb_pairs:
                order = np.argsort(signed_dists).tolist()
                pair_tuple = tuple(
                    CollisionPairDistance(
                        names_a[k],
                        names_b[k],
                        sd_list[k],
                        pts_a[k],
                        pts_b[k],
                        normals[k],
                    )
                    for k in order
                )
                worst = pair_tuple[0]
                return CollisionReport(
                    in_collision=bool(worst.distance_m < eff_margin),
                    min_clearance_m=worst.distance_m,
                    margin_m=eff_margin,
                    pairs=pair_tuple,
                    worst_pair=worst,
                )

            pair_results.extend(
                CollisionPairDistance(
                    names_a[k],
                    names_b[k],
                    sd_list[k],
                    pts_a[k],
                    pts_b[k],
                    normals[k],
                )
                for k in range(ia.size)
            )

        for cs_idx, box_idx, body_a_idx, body_b_idx, box_is_first in scene.cb_pairs:
            bc, bhe, brot = w_boxes[box_idx]
            sd, pt_seg, pt_box, n_seg_to_box = segment_box_signed_distance(
                w_p0[cs_idx], w_p1[cs_idx], bc, bhe, brot
            )
            rad = float(scene.cs_radii[cs_idx])
            dist = sd - rad
            pt_cap_surf = pt_seg + rad * n_seg_to_box
            if not box_is_first:
                pair_results.append(
                    CollisionPairDistance(
                        body_a=all_bodies[body_a_idx].name,
                        body_b=all_bodies[body_b_idx].name,
                        distance_m=float(dist),
                        point_a=pt_cap_surf,
                        point_b=pt_box,
                        normal_a_to_b=n_seg_to_box,
                    )
                )
            else:
                pair_results.append(
                    CollisionPairDistance(
                        body_a=all_bodies[body_a_idx].name,
                        body_b=all_bodies[body_b_idx].name,
                        distance_m=float(dist),
                        point_a=pt_box,
                        point_b=pt_cap_surf,
                        normal_a_to_b=-n_seg_to_box,
                    )
                )

        for b_a, b_b, body_a_idx, body_b_idx in scene.bb_pairs:
            ca, hea, ra = w_boxes[b_a]
            cb, heb, rb = w_boxes[b_b]
            sd, pt_a, pt_b, n_ab = _box_box_signed_distance(ca, hea, ra, cb, heb, rb)
            pair_results.append(
                CollisionPairDistance(
                    body_a=all_bodies[body_a_idx].name,
                    body_b=all_bodies[body_b_idx].name,
                    distance_m=float(sd),
                    point_a=pt_a,
                    point_b=pt_b,
                    normal_a_to_b=n_ab,
                )
            )

        pair_results.sort(key=lambda item: item.distance_m)
        worst = pair_results[0]
        min_d = worst.distance_m
        return CollisionReport(
            in_collision=bool(min_d < eff_margin),
            min_clearance_m=float(min_d),
            margin_m=eff_margin,
            pairs=tuple(pair_results),
            worst_pair=worst,
        )

    def min_clearance(self, q: Sequence[float] | np.ndarray) -> float:
        """Fast minimum signed distance across all active pairs at `q`."""
        q_arr = self._validate_q(q)
        return self._min_clearance_fast(q_arr, self._scene)

    def is_collision_free(
        self,
        q: Sequence[float] | np.ndarray,
        *,
        margin: float | None = None,
    ) -> bool:
        """Fast boolean collision test at `q`."""
        eff_margin = self._min_clearance_m if margin is None else float(margin)
        return self.min_clearance(q) >= eff_margin

    # ------------------------------------------------------------------
    # Continuous Path Checking
    # ------------------------------------------------------------------

    def _segment_steps(
        self,
        q0: np.ndarray,
        q1: np.ndarray,
        *,
        max_step_rad: float,
        max_step_m: float,
    ) -> int:
        if max_step_rad <= 0.0 or max_step_m <= 0.0:
            raise ValueError("max_step_rad and max_step_m must be > 0")
        scale = np.where(self._kinematics.prismatic_mask, float(max_step_m), float(max_step_rad))
        max_ratio = float(np.max(np.abs(q1 - q0) / scale)) if q0.size > 0 else 0.0
        return max(1, int(math.ceil(max_ratio)))

    def check_path(
        self,
        q_waypoints: Sequence[Sequence[float] | np.ndarray],
        *,
        margin: float | None = None,
        max_step_rad: float = 0.05,
        max_step_m: float = 0.02,
    ) -> PathCollisionReport:
        """Densely interpolate between consecutive waypoints and check every sample."""
        if len(q_waypoints) == 0:
            raise ValueError("q_waypoints must contain at least one configuration")
        eff_margin = self._min_clearance_m if margin is None else float(margin)
        scene = self._scene
        wps = [self._validate_q(wp) for wp in q_waypoints]

        if len(wps) == 1:
            rep = self.check(wps[0], margin=eff_margin)
            return PathCollisionReport(
                in_collision=rep.in_collision,
                min_clearance_m=rep.min_clearance_m,
                margin_m=eff_margin,
                num_samples=1,
                first_collision_index=0 if rep.in_collision else None,
                first_collision_segment=0 if rep.in_collision else None,
                worst_sample_index=0 if rep.worst_pair is not None else None,
                worst_pair=rep.worst_pair,
                worst_q=wps[0].copy() if rep.worst_pair is not None else None,
            )

        sample_idx = 0
        first_col_idx: int | None = None
        first_col_seg: int | None = None
        worst_d = float("inf")
        worst_idx: int | None = None
        worst_q: np.ndarray | None = None

        # Evaluate initial waypoint (index 0).
        d0 = self._min_clearance_fast(wps[0], scene)
        worst_d = d0
        worst_idx = 0
        worst_q = wps[0].copy()
        if d0 < eff_margin:
            first_col_idx = 0
            first_col_seg = 0
        sample_idx = 1

        for seg_idx in range(len(wps) - 1):
            q0 = wps[seg_idx]
            q1 = wps[seg_idx + 1]
            n_steps = self._segment_steps(
                q0, q1, max_step_rad=max_step_rad, max_step_m=max_step_m
            )
            dq = q1 - q0
            for step in range(1, n_steps + 1):
                alpha = step / n_steps
                qs = q0 + alpha * dq
                d = self._min_clearance_fast(qs, scene)
                if d < eff_margin and first_col_idx is None:
                    first_col_idx = sample_idx
                    first_col_seg = seg_idx
                if d < worst_d:
                    worst_d = d
                    worst_idx = sample_idx
                    worst_q = qs.copy()
                sample_idx += 1

        worst_pair: CollisionPairDistance | None = None
        if worst_q is not None and scene.active_pair_names:
            worst_pair = self.check(worst_q, margin=eff_margin).worst_pair

        return PathCollisionReport(
            in_collision=bool(first_col_idx is not None),
            min_clearance_m=float(worst_d),
            margin_m=eff_margin,
            num_samples=sample_idx,
            first_collision_index=first_col_idx,
            first_collision_segment=first_col_seg,
            worst_sample_index=worst_idx if worst_pair is not None else None,
            worst_pair=worst_pair,
            worst_q=worst_q if worst_pair is not None else None,
        )

    def is_path_collision_free(
        self,
        q_waypoints: Sequence[Sequence[float] | np.ndarray],
        *,
        margin: float | None = None,
        max_step_rad: float = 0.05,
        max_step_m: float = 0.02,
    ) -> bool:
        """Fast early-exit swept path check using binary subdivision order per segment."""
        if len(q_waypoints) == 0:
            raise ValueError("q_waypoints must contain at least one configuration")
        eff_margin = self._min_clearance_m if margin is None else float(margin)
        scene = self._scene
        if not scene.active_pair_names:
            return True

        wps = [self._validate_q(wp) for wp in q_waypoints]
        # Check all waypoint endpoints first.
        for wp in wps:
            if self._min_clearance_fast(wp, scene) < eff_margin:
                return False

        # Binary subdivision sweep inside each segment for fast early rejection.
        for seg_idx in range(len(wps) - 1):
            q0 = wps[seg_idx]
            q1 = wps[seg_idx + 1]
            n_steps = self._segment_steps(
                q0, q1, max_step_rad=max_step_rad, max_step_m=max_step_m
            )
            if n_steps <= 1:
                continue
            dq = q1 - q0
            # Breadth-first bisection over integer steps 1 .. n_steps - 1.
            queue: list[tuple[int, int]] = [(0, n_steps)]
            head = 0
            while head < len(queue):
                lo, hi = queue[head]
                head += 1
                mid = (lo + hi) // 2
                if mid == lo or mid == hi:
                    continue
                qs = q0 + (mid / n_steps) * dq
                if self._min_clearance_fast(qs, scene) < eff_margin:
                    return False
                if mid - lo > 1:
                    queue.append((lo, mid))
                if hi - mid > 1:
                    queue.append((mid, hi))
        return True

    # ------------------------------------------------------------------
    # Differentiable Pinocchio Collision Jacobians & Repulsion Gradient
    # ------------------------------------------------------------------

    def _pair_distance_jacobian_from_data(
        self,
        data: pin.Data,
        scene: _CompiledScene,
        pair: CollisionPairDistance,
        q_arr: np.ndarray | None = None,
    ) -> np.ndarray:
        """Compute exact analytical d(distance_m)/dq using precomputed Pinocchio Jacobians."""
        kin = self._kinematics
        model = kin.model
        idx_a = scene.body_index_by_name[pair.body_a]
        idx_b = scene.body_index_by_name[pair.body_b]
        fid_a = scene.body_frame_ids[idx_a]
        fid_b = scene.body_frame_ids[idx_b]

        # For a capsule penetrating an OBB along an interior 2-face ridge, the exact
        # minimax sensitivity vector is a sub-unit convex combination of the two active faces.
        grad_base = pair.normal_a_to_b
        pa_base = pair.point_a
        pb_base = pair.point_b
        if pair.distance_m < 0.0 and q_arr is not None:
            prim_a = scene.all_bodies[idx_a].primitive
            prim_b = scene.all_bodies[idx_b].primitive
            if (isinstance(prim_a, Capsule) and isinstance(prim_b, Box)) or (
                isinstance(prim_a, Box) and isinstance(prim_b, Capsule)
            ):
                w_p0, w_p1, w_boxes = self._compute_world_geometry(q_arr, scene, data=data)
                if isinstance(prim_a, Capsule):
                    cs_idx = scene.cs_body_indices.index(idx_a)
                    box_idx = scene.box_body_indices.index(idx_b)
                    bc, bhe, brot = w_boxes[box_idx]
                    _, pt_seg, pt_box, _, g_vec = _segment_box_signed_distance_detail(
                        w_p0[cs_idx], w_p1[cs_idx], bc, bhe, brot
                    )
                    grad_base = g_vec
                    pa_base = pt_seg
                    pb_base = pt_box
                else:
                    cs_idx = scene.cs_body_indices.index(idx_b)
                    box_idx = scene.box_body_indices.index(idx_a)
                    bc, bhe, brot = w_boxes[box_idx]
                    _, pt_seg, pt_box, _, g_vec = _segment_box_signed_distance_detail(
                        w_p0[cs_idx], w_p1[cs_idx], bc, bhe, brot
                    )
                    grad_base = -g_vec
                    pa_base = pt_box
                    pb_base = pt_seg

        # Express witness points and sensitivity vector in Pinocchio world frame.
        if kin._base_is_identity_pose:
            n_w = grad_base
            pa_w = pa_base
            pb_w = pb_base
        else:
            base_pose = data.oMf[kin.base_frame_id]
            r_wb = base_pose.rotation
            t_wb = base_pose.translation
            n_w = r_wb @ grad_base
            pa_w = r_wb @ pa_base + t_wb
            pb_w = r_wb @ pb_base + t_wb

        def _point_normal_jac(fid: int, p_w: np.ndarray) -> np.ndarray:
            if fid < 0:
                if not kin._base_is_moving:
                    return np.zeros(kin.nv, dtype=float)
                eff_fid = kin.base_frame_id
            else:
                eff_fid = fid
            if int(model.frames[eff_fid].parentJoint) == 0:
                return np.zeros(kin.nv, dtype=float)
            jac_lwa = pin.getFrameJacobian(model, data, eff_fid, pin.LOCAL_WORLD_ALIGNED).reshape(
                6, kin.nv
            )
            r_w = p_w - data.oMf[eff_fid].translation
            rxn = np.cross(r_w, n_w)
            return n_w @ jac_lwa[:3, :] + rxn @ jac_lwa[3:, :]

        # d(distance)/dq = n_w^T (J_pb - J_pa)
        return _point_normal_jac(fid_b, pb_w) - _point_normal_jac(fid_a, pa_w)

    def distance_jacobian(
        self,
        q: Sequence[float] | np.ndarray,
        pair: CollisionPairDistance,
    ) -> np.ndarray:
        """Analytical gradient d(distance_m)/dq (shape (nq,)) for a single pair."""
        q_arr = self._validate_q(q)
        kin = self._kinematics
        data = kin.get_data()
        pin.computeJointJacobians(kin.model, data, q_arr)
        pin.updateFramePlacements(kin.model, data)
        return self._pair_distance_jacobian_from_data(data, self._scene, pair, q_arr=q_arr)

    def _active_pairs_below(
        self,
        q_arr: np.ndarray,
        scene: _CompiledScene,
        threshold_m: float,
        *,
        data: pin.Data | None = None,
    ) -> list[CollisionPairDistance]:
        """Fast threshold-filtered pair query constructing dataclasses only for pairs < threshold_m."""
        if not scene.active_pair_names:
            return []
        w_p0, w_p1, w_boxes = self._compute_world_geometry(q_arr, scene, data=data)
        all_bodies = scene.all_bodies
        active: list[CollisionPairDistance] = []

        if scene.cs_pair_a.size > 0:
            ia = scene.cs_pair_a
            ib = scene.cs_pair_b
            p0a = w_p0[ia]
            p1a = w_p1[ia]
            p0b = w_p0[ib]
            p1b = w_p1[ib]
            seg_dists, ca, cb = _batch_segment_segment_distance(p0a, p1a, p0b, p1b)
            signed_dists = seg_dists - scene.cs_pair_sum_r
            hit_idx = np.flatnonzero(signed_dists < threshold_m)
            if hit_idx.size > 0:
                names_a = scene.cs_pair_name_a
                names_b = scene.cs_pair_name_b
                ra = scene.cs_pair_ra
                rb = scene.cs_pair_rb
                for k in hit_idx.tolist():
                    sd_seg = float(seg_dists[k])
                    if sd_seg > _EPS:
                        n = (cb[k] - ca[k]) / sd_seg
                    else:
                        n = _fallback_unit_normal(p1a[k] - p0a[k], p1b[k] - p0b[k])
                    active.append(
                        CollisionPairDistance(
                            names_a[k],
                            names_b[k],
                            float(signed_dists[k]),
                            ca[k] + ra[k] * n,
                            cb[k] - rb[k] * n,
                            n,
                        )
                    )

        for cs_idx, box_idx, body_a_idx, body_b_idx, box_is_first in scene.cb_pairs:
            bc, bhe, brot = w_boxes[box_idx]
            sd, pt_seg, pt_box, n_seg_to_box = segment_box_signed_distance(
                w_p0[cs_idx], w_p1[cs_idx], bc, bhe, brot
            )
            rad = float(scene.cs_radii[cs_idx])
            dist = sd - rad
            if dist < threshold_m:
                pt_cap_surf = pt_seg + rad * n_seg_to_box
                if not box_is_first:
                    active.append(
                        CollisionPairDistance(
                            body_a=all_bodies[body_a_idx].name,
                            body_b=all_bodies[body_b_idx].name,
                            distance_m=float(dist),
                            point_a=pt_cap_surf,
                            point_b=pt_box,
                            normal_a_to_b=n_seg_to_box,
                        )
                    )
                else:
                    active.append(
                        CollisionPairDistance(
                            body_a=all_bodies[body_a_idx].name,
                            body_b=all_bodies[body_b_idx].name,
                            distance_m=float(dist),
                            point_a=pt_box,
                            point_b=pt_cap_surf,
                            normal_a_to_b=-n_seg_to_box,
                        )
                    )

        for b_a, b_b, body_a_idx, body_b_idx in scene.bb_pairs:
            ca, hea, ra = w_boxes[b_a]
            cb, heb, rb = w_boxes[b_b]
            sd, pt_a, pt_b, n_ab = _box_box_signed_distance(ca, hea, ra, cb, heb, rb)
            if sd < threshold_m:
                active.append(
                    CollisionPairDistance(
                        body_a=all_bodies[body_a_idx].name,
                        body_b=all_bodies[body_b_idx].name,
                        distance_m=float(sd),
                        point_a=pt_a,
                        point_b=pt_b,
                        normal_a_to_b=n_ab,
                    )
                )

        if len(active) > 1:
            active.sort(key=lambda item: item.distance_m)
        return active

    def active_distance_jacobians(
        self,
        q: Sequence[float] | np.ndarray,
        *,
        threshold_m: float = 0.05,
    ) -> list[tuple[CollisionPairDistance, np.ndarray]]:
        """Return (pair, d(distance_m)/dq) for all active pairs with distance_m < threshold_m."""
        q_arr = self._validate_q(q)
        scene = self._scene
        active = self._active_pairs_below(q_arr, scene, float(threshold_m))
        if not active:
            return []

        kin = self._kinematics
        data = kin.get_data()
        pin.computeJointJacobians(kin.model, data, q_arr)
        pin.updateFramePlacements(kin.model, data)
        return [
            (pair, self._pair_distance_jacobian_from_data(data, scene, pair, q_arr=q_arr))
            for pair in active
        ]

    def repulsion_potential(
        self,
        q: Sequence[float] | np.ndarray,
        *,
        influence_distance_m: float = 0.08,
        gain: float = 1.0,
    ) -> float:
        """Smooth C1 quadratic collision potential U(q) = 0.5 * gain * sum(max(0, d0 - d_k)^2)."""
        d0 = float(influence_distance_m)
        if d0 <= 0.0:
            raise ValueError("influence_distance_m must be > 0")
        q_arr = self._validate_q(q)
        scene = self._scene
        if not scene.active_pair_names:
            return 0.0
        w_p0, w_p1, w_boxes = self._compute_world_geometry(q_arr, scene)
        total = 0.0
        if scene.cs_pair_a.size > 0:
            seg_dists, _, _ = _batch_segment_segment_distance(
                w_p0[scene.cs_pair_a], w_p1[scene.cs_pair_a],
                w_p0[scene.cs_pair_b], w_p1[scene.cs_pair_b],
            )
            pen = d0 - (seg_dists - scene.cs_pair_sum_r)
            active_pen = pen[pen > 0.0]
            if active_pen.size > 0:
                total += float(np.dot(active_pen, active_pen))
        for cs_idx, box_idx, _, _, _ in scene.cb_pairs:
            bc, bhe, brot = w_boxes[box_idx]
            sd, _, _, _ = segment_box_signed_distance(w_p0[cs_idx], w_p1[cs_idx], bc, bhe, brot)
            diff = d0 - (sd - float(scene.cs_radii[cs_idx]))
            if diff > 0.0:
                total += diff * diff
        for b_a, b_b, _, _ in scene.bb_pairs:
            ca, hea, ra = w_boxes[b_a]
            cb, heb, rb = w_boxes[b_b]
            sd, _, _, _ = _box_box_signed_distance(ca, hea, ra, cb, heb, rb)
            diff = d0 - sd
            if diff > 0.0:
                total += diff * diff
        return 0.5 * float(gain) * total

    def repulsion_gradient(
        self,
        q: Sequence[float] | np.ndarray,
        *,
        influence_distance_m: float = 0.08,
        gain: float = 1.0,
    ) -> np.ndarray:
        """Analytical collision-avoidance step direction -grad_q U(q) pushing links apart.

        Matches `-d(repulsion_potential)/dq` exactly (verified by finite differences).
        Moving `q -> q + alpha * repulsion_gradient(q)` with small `alpha > 0` increases
        signed distance for all pairs within `influence_distance_m`.
        """
        q_arr = self._validate_q(q)
        d0 = float(influence_distance_m)
        if d0 <= 0.0:
            raise ValueError("influence_distance_m must be > 0")
        g_scale = float(gain)
        if g_scale == 0.0:
            return np.zeros(self._kinematics.nq, dtype=float)
        scene = self._scene

        active = self._active_pairs_below(q_arr, scene, d0)
        if not active:
            return np.zeros(self._kinematics.nq, dtype=float)

        kin = self._kinematics
        data = kin.get_data()
        pin.computeJointJacobians(kin.model, data, q_arr)
        pin.updateFramePlacements(kin.model, data)

        grad = np.zeros(kin.nq, dtype=float)
        for pair in active:
            jac_d = self._pair_distance_jacobian_from_data(data, scene, pair, q_arr=q_arr)
            grad += (g_scale * (d0 - pair.distance_m)) * jac_d
        return grad

    # ------------------------------------------------------------------
    # WebUI Wireframe Export
    # ------------------------------------------------------------------

    def wireframe_geometry(
        self,
        q: Sequence[float] | np.ndarray,
        *,
        margin: float | None = None,
    ) -> dict[str, Any]:
        """Export world/base-frame collision primitives and closest witness pair for 3D WebUI."""
        q_arr = self._validate_q(q)
        eff_margin = self._min_clearance_m if margin is None else float(margin)
        scene = self._scene
        w_p0, w_p1, w_boxes = self._compute_world_geometry(q_arr, scene)
        report = self.check(q_arr, margin=eff_margin)

        capsules: list[dict[str, Any]] = []
        spheres: list[dict[str, Any]] = []
        boxes: list[dict[str, Any]] = []

        for k, body_idx in enumerate(scene.cs_body_indices):
            body = scene.all_bodies[body_idx]
            if isinstance(body.primitive, Capsule):
                capsules.append(
                    {
                        "name": body.name,
                        "frame": body.frame_name,
                        "category": body.category,
                        "is_obstacle": bool(body.is_obstacle),
                        "p0": [float(v) for v in w_p0[k]],
                        "p1": [float(v) for v in w_p1[k]],
                        "radius": float(scene.cs_radii[k]),
                    }
                )
            else:
                spheres.append(
                    {
                        "name": body.name,
                        "frame": body.frame_name,
                        "category": body.category,
                        "is_obstacle": bool(body.is_obstacle),
                        "center": [float(v) for v in w_p0[k]],
                        "radius": float(scene.cs_radii[k]),
                    }
                )

        for k, body_idx in enumerate(scene.box_body_indices):
            body = scene.all_bodies[body_idx]
            bc, bhe, brot = w_boxes[k]
            corners = bc[None, :] + (_BOX_LOCAL_SIGNS * bhe[None, :]) @ brot.T
            boxes.append(
                {
                    "name": body.name,
                    "frame": body.frame_name,
                    "category": body.category,
                    "is_obstacle": bool(body.is_obstacle),
                    "center": [float(v) for v in bc],
                    "half_extents": [float(v) for v in bhe],
                    "rotation": [[float(c) for c in row] for row in brot],
                    "corners": [[float(c) for c in pt] for pt in corners],
                    "edges": [[int(e[0]), int(e[1])] for e in _BOX_EDGES],
                }
            )

        closest_pair: dict[str, Any] | None = None
        if report.worst_pair is not None:
            wp = report.worst_pair
            closest_pair = {
                "body_a": wp.body_a,
                "body_b": wp.body_b,
                "distance_m": float(wp.distance_m),
                "distance_mm": float(wp.distance_m * 1000.0),
                "in_collision": bool(wp.distance_m < eff_margin),
                "point_a": [float(v) for v in wp.point_a],
                "point_b": [float(v) for v in wp.point_b],
                "normal_a_to_b": [float(v) for v in wp.normal_a_to_b],
            }

        finite_min = math.isfinite(report.min_clearance_m)
        return {
            "capsules": capsules,
            "spheres": spheres,
            "boxes": boxes,
            "closest_pair": closest_pair,
            "in_collision": bool(report.in_collision),
            "min_clearance_m": float(report.min_clearance_m) if finite_min else None,
            "min_clearance_mm": float(report.min_clearance_m * 1000.0) if finite_min else None,
            "margin_m": float(eff_margin),
        }


__all__ = [
    "Box",
    "Capsule",
    "CollisionBody",
    "CollisionModel",
    "CollisionPairDistance",
    "CollisionPrimitive",
    "CollisionReport",
    "PathCollisionReport",
    "Sphere",
    "point_box_signed_distance",
    "point_segment_distance",
    "segment_box_signed_distance",
    "segment_segment_distance",
]
