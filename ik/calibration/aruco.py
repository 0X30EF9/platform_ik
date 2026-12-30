"""Real-camera OpenCV ArUco / AprilTag / ChArUco detection for 6D calibration.

OpenCV (``cv2``) is imported lazily so ``platform_ik`` core remains usable
without vision dependencies when only kinematic solving is required.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .estimator import (
    CameraModel,
    MarkerObservation,
    ReferenceCheckResult,
    check_camera_reference_markers,
)


def _require_cv2():
    try:
        import cv2
    except ImportError as exc:
        raise ImportError(
            "OpenCV is required for ArUco/ChArUco detection. Install with: "
            "pip install 'platform-ik[vision]' (or opencv-python-headless>=4.8)"
        ) from exc
    if not hasattr(cv2, "aruco"):
        raise ImportError("Installed OpenCV build does not include cv2.aruco")
    return cv2


def _get_aruco_dict(cv2, dictionary_name: str):
    if not hasattr(cv2.aruco, dictionary_name):
        raise ValueError(f"Unknown OpenCV ArUco dictionary: '{dictionary_name}'")
    return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary_name))


def marker_local_corners_2d(marker_size_m: float) -> np.ndarray:
    """Return 4 ArUco corners in marker frame (TL, TR, BR, BL), matching OpenCV order."""
    half = float(marker_size_m) * 0.5
    if half <= 0.0:
        raise ValueError("marker_size_m must be positive")
    return np.array(
        [
            [-half, +half, 0.0],
            [+half, +half, 0.0],
            [+half, -half, 0.0],
            [-half, -half, 0.0],
        ],
        dtype=float,
    )


@dataclass(frozen=True)
class ArucoMarkerMount:
    """Rigid mounting specification of one ArUco/AprilTag marker."""

    marker_id: int
    marker_size_m: float
    T_parent_marker: np.ndarray
    ee_name: str | None = None  # None means fixed in robot base frame (reference marker)

    def __post_init__(self) -> None:
        T = np.array(self.T_parent_marker, dtype=float, copy=True)
        if T.shape != (4, 4) or not np.all(np.isfinite(T)):
            raise ValueError("T_parent_marker must be a finite 4x4 SE(3) matrix")
        if self.marker_size_m <= 0.0:
            raise ValueError("marker_size_m must be positive")
        T.setflags(write=False)
        object.__setattr__(self, "marker_id", int(self.marker_id))
        object.__setattr__(self, "T_parent_marker", T)

    def corners_in_parent(self) -> np.ndarray:
        """Transform the 4 marker corners into the parent frame (EE or base)."""
        local = marker_local_corners_2d(self.marker_size_m)
        return local @ self.T_parent_marker[:3, :3].T + self.T_parent_marker[:3, 3]


class ArucoTracker:
    """Sub-pixel ArUco / AprilTag detector for real USB/industrial cameras."""

    def __init__(self, dictionary_name: str = "DICT_4X4_50") -> None:
        self.dictionary_name = dictionary_name
        cv2 = _require_cv2()
        self._cv2 = cv2
        self._dict = _get_aruco_dict(cv2, dictionary_name)
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        params.cornerRefinementWinSize = 5
        params.cornerRefinementMaxIterations = 50
        params.cornerRefinementMinAccuracy = 1e-3
        self._detector = cv2.aruco.ArucoDetector(self._dict, params)

    def detect_image(self, image: np.ndarray) -> dict[int, np.ndarray]:
        """Detect markers and return ``{marker_id: (4, 2) float64 corners}``."""
        img = np.asarray(image)
        if img.ndim == 3:
            gray = self._cv2.cvtColor(img, self._cv2.COLOR_BGR2GRAY)
        elif img.ndim == 2:
            gray = img
        else:
            raise ValueError(f"Expected 2D grayscale or 3D BGR image, got shape {img.shape}")
        corners, ids, _ = self._detector.detectMarkers(gray)
        result: dict[int, np.ndarray] = {}
        if ids is None:
            return result
        for marker_corners, marker_id in zip(corners, ids.ravel()):
            mid = int(marker_id)
            if mid not in result:
                result[mid] = np.asarray(marker_corners, dtype=float).reshape(4, 2)
        return result

    def estimate_camera_extrinsics(
        self,
        image: np.ndarray,
        reference_mounts: Sequence[ArucoMarkerMount],
        K: np.ndarray,
        dist_coeffs: np.ndarray | None = None,
    ) -> CameraModel:
        """Solve ``T_cam_base`` from fixed workspace reference ArUco markers."""
        detected = self.detect_image(image)
        obj_pts: list[np.ndarray] = []
        img_pts: list[np.ndarray] = []
        for mount in reference_mounts:
            if mount.ee_name is not None:
                raise ValueError("Reference mounts must have ee_name=None (base frame)")
            if mount.marker_id in detected:
                obj_pts.append(mount.corners_in_parent())
                img_pts.append(detected[mount.marker_id])
        if not obj_pts:
            raise RuntimeError("No workspace reference markers detected in image")
        obj = np.vstack(obj_pts).astype(np.float64)
        img = np.vstack(img_pts).astype(np.float64)
        dist = np.zeros(5, dtype=np.float64) if dist_coeffs is None else np.asarray(dist_coeffs, dtype=np.float64)
        K64 = np.asarray(K, dtype=np.float64)
        flag = self._cv2.SOLVEPNP_SQPNP if obj.shape[0] >= 4 else self._cv2.SOLVEPNP_ITERATIVE
        ok, rvec, tvec = self._cv2.solvePnP(obj, img, K64, dist, flags=flag)
        if not ok:
            raise RuntimeError("cv2.solvePnP failed to estimate T_cam_base")
        ok, rvec, tvec = self._cv2.solvePnP(
            obj, img, K64, dist, rvec=rvec, tvec=tvec, useExtrinsicGuess=True, flags=self._cv2.SOLVEPNP_ITERATIVE
        )
        R, _ = self._cv2.Rodrigues(rvec)
        T = np.eye(4, dtype=float)
        T[:3, :3] = R
        T[:3, 3] = tvec.ravel()
        h, w = image.shape[:2]
        return CameraModel(K=K64, T_cam_base=T, image_size=(w, h), dist_coeffs=dist)

    def extract_observations(
        self,
        image: np.ndarray,
        q_measured: np.ndarray,
        wrist_mounts: Sequence[ArucoMarkerMount],
        *,
        camera: CameraModel | None = None,
        reference_mounts: Sequence[ArucoMarkerMount] = (),
        max_ref_drift_px: float = 0.8,
        timestamp: float | None = None,
    ) -> tuple[list[MarkerObservation], ReferenceCheckResult | None]:
        """Detect markers, guard against camera drift, and emit MarkerObservations."""
        detected = self.detect_image(image)
        ref_check: ReferenceCheckResult | None = None
        if reference_mounts:
            if camera is None:
                raise ValueError("camera is required when reference_mounts are provided")
            ref_pts = np.vstack([m.corners_in_parent() for m in reference_mounts])
            ref_obs = np.vstack(
                [
                    detected[m.marker_id] if m.marker_id in detected else np.full((4, 2), np.nan)
                    for m in reference_mounts
                ]
            )
            ref_check = check_camera_reference_markers(
                camera, ref_pts, ref_obs, max_pixel_drift=max_ref_drift_px
            )
            if not ref_check.ok:
                return [], ref_check

        by_ee_local: dict[str, list[np.ndarray]] = {}
        by_ee_uv: dict[str, list[np.ndarray]] = {}
        for mount in wrist_mounts:
            if not mount.ee_name:
                raise ValueError("wrist_mounts must specify ee_name")
            if mount.marker_id in detected:
                by_ee_local.setdefault(mount.ee_name, []).append(mount.corners_in_parent())
                by_ee_uv.setdefault(mount.ee_name, []).append(detected[mount.marker_id])

        observations = [
            MarkerObservation(
                ee_name=ee_name,
                q_measured=q_measured,
                local_points=np.vstack(by_ee_local[ee_name]),
                observed_pixels=np.vstack(by_ee_uv[ee_name]),
                timestamp=timestamp,
            )
            for ee_name in sorted(by_ee_local)
        ]
        return observations, ref_check


def generate_marker_sheet(
    marker_ids: Sequence[int],
    output_dir: str | Path,
    *,
    dictionary_name: str = "DICT_4X4_50",
    marker_px: int = 400,
    border_px: int = 40,
) -> list[Path]:
    """Export printable white-bordered PNG ArUco/AprilTag markers for real setups."""
    cv2 = _require_cv2()
    aruco_dict = _get_aruco_dict(cv2, dictionary_name)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for mid in marker_ids:
        raw = cv2.aruco.generateImageMarker(aruco_dict, int(mid), int(marker_px))
        canvas = np.full((marker_px + 2 * border_px, marker_px + 2 * border_px), 255, dtype=np.uint8)
        canvas[border_px : border_px + marker_px, border_px : border_px + marker_px] = raw
        path = out / f"{dictionary_name}_id{int(mid):02d}.png"
        cv2.imwrite(str(path), canvas)
        saved.append(path)
    return saved


def render_synthetic_aruco_scene(
    camera: CameraModel,
    marker_corners_base: Mapping[int, np.ndarray],
    *,
    dictionary_name: str = "DICT_4X4_50",
    background_gray: int = 190,
    marker_px: int = 240,
    quiet_zone_ratio: float = 0.18,
    blur_sigma: float = 0.5,
) -> np.ndarray:
    """Render perspective-warped ArUco markers into a clean grayscale frame.

    Used for deterministic end-to-end tests of the real OpenCV ArucoDetector ->
    KinematicCalibrator -> CalibrationProfile -> IK compensation pipeline.
    """
    cv2 = _require_cv2()
    aruco_dict = _get_aruco_dict(cv2, dictionary_name)
    w, h = camera.image_size
    canvas = np.full((h, w), int(background_gray), dtype=np.uint8)
    pad = max(4, int(round(marker_px * quiet_zone_ratio)))
    total = marker_px + 2 * pad
    # Source quad for the inner black-border edges inside the white-bordered patch
    # (pixel centers are at integer indices, so edge transitions lie at +/- 0.5).
    src_inner = np.array(
        [
            [pad - 0.5, pad - 0.5],
            [pad + marker_px - 0.5, pad - 0.5],
            [pad + marker_px - 0.5, pad + marker_px - 0.5],
            [pad - 0.5, pad + marker_px - 0.5],
        ],
        dtype=np.float32,
    )
    src_outer_mask = np.full((total, total), 255, dtype=np.uint8)
    # Sort markers back-to-front by depth in camera frame
    items: list[tuple[float, int, np.ndarray]] = []
    for mid, corners_3d in marker_corners_base.items():
        pts_cam = corners_3d @ camera.T_cam_base[:3, :3].T + camera.T_cam_base[:3, 3]
        depth = float(np.mean(pts_cam[:, 2]))
        items.append((depth, int(mid), np.asarray(corners_3d, dtype=float)))
    items.sort(key=lambda item: item[0], reverse=True)

    for _, mid, corners_3d in items:
        dst_inner = camera.project(corners_3d).astype(np.float32)
        tag = cv2.aruco.generateImageMarker(aruco_dict, mid, marker_px)
        patch = np.full((total, total), 255, dtype=np.uint8)
        patch[pad : pad + marker_px, pad : pad + marker_px] = tag
        H = cv2.getPerspectiveTransform(src_inner, dst_inner)
        warped = cv2.warpPerspective(patch, H, (w, h), flags=cv2.INTER_LINEAR, borderValue=int(background_gray))
        mask = cv2.warpPerspective(src_outer_mask, H, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
        canvas = np.where(mask > 127, warped, canvas)

    if blur_sigma > 0.0:
        canvas = cv2.GaussianBlur(canvas, (0, 0), sigmaX=float(blur_sigma))
    return canvas
