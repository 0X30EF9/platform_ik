"""Real-camera 6D kinematic self-calibration and pose compensation for Platform IK."""

from .aruco import (
    ArucoMarkerMount,
    ArucoTracker,
    generate_marker_sheet,
    marker_local_corners_2d,
    render_synthetic_aruco_scene,
)
from .estimator import (
    CalibrationResult,
    CameraModel,
    IdentifiabilityReport,
    KinematicCalibrator,
    MarkerObservation,
    ReferenceCheckResult,
    check_camera_reference_markers,
)
from .profile import (
    ArmCalibration,
    CalibrationBounds,
    CalibrationProfile,
    PROFILE_LAYOUT,
    PROFILE_VERSION,
    payload_sha256,
)

__all__ = [
    "ArmCalibration",
    "ArucoMarkerMount",
    "ArucoTracker",
    "CalibrationBounds",
    "CalibrationProfile",
    "CalibrationResult",
    "CameraModel",
    "IdentifiabilityReport",
    "KinematicCalibrator",
    "MarkerObservation",
    "PROFILE_LAYOUT",
    "PROFILE_VERSION",
    "ReferenceCheckResult",
    "check_camera_reference_markers",
    "generate_marker_sheet",
    "marker_local_corners_2d",
    "payload_sha256",
    "render_synthetic_aruco_scene",
]
