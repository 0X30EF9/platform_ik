"""Unit and end-to-end real OpenCV ArUco tests for 6D kinematic self-calibration."""

from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pinocchio as pin

from ik import (
    ArmCalibration,
    ArucoMarkerMount,
    ArucoTracker,
    CalibrationBounds,
    CalibrationProfile,
    CameraModel,
    GeneralPositionIK,
    KinematicCalibrator,
    MarkerObservation,
    Pose,
    RobotConfig,
    RobotKinematics,
    check_camera_reference_markers,
)
from ik.calibration import generate_marker_sheet, render_synthetic_aruco_scene


def _redundant_arm_config() -> RobotConfig:
    return RobotConfig.from_json(Path(__file__).parent / "fixtures" / "redundant_arm.json")


def _look_at_camera(cam_pos_base: np.ndarray, target_base: np.ndarray, fx: float = 950.0, size=(1280, 960)) -> CameraModel:
    w, h = size
    K = np.array([[fx, 0.0, w / 2.0], [0.0, fx, h / 2.0], [0.0, 0.0, 1.0]], dtype=float)
    z_axis = target_base - cam_pos_base
    z_axis = z_axis / np.linalg.norm(z_axis)
    up = np.array([0.0, 0.0, 1.0], dtype=float)
    x_axis = np.cross(z_axis, up)
    x_axis = x_axis / np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    R_base_cam = np.column_stack((x_axis, y_axis, z_axis))
    R_cam_base = R_base_cam.T
    t_cam_base = -R_cam_base @ cam_pos_base
    T_cam_base = np.eye(4, dtype=float)
    T_cam_base[:3, :3] = R_cam_base
    T_cam_base[:3, 3] = t_cam_base
    return CameraModel(K=K, T_cam_base=T_cam_base, image_size=size)


def _sample_diverse_poses(
    kin: RobotKinematics,
    camera: CameraModel,
    count: int,
    seed: int,
    *,
    tag_rot_in_ee: np.ndarray | None = None,
) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    nom = kin.nominal_q.copy()
    lo = kin.lower_limits
    hi = kin.upper_limits
    R_tag = np.eye(3) if tag_rot_in_ee is None else tag_rot_in_ee
    cam_back = -camera.T_cam_base[2, :3]
    poses: list[np.ndarray] = []
    for _ in range(5000):
        if len(poses) >= count:
            break
        q = nom + rng.uniform(-0.45, 0.45, size=kin.nq)
        q = np.clip(q, lo + 0.15, hi - 0.15)
        ee = kin.forward_kinematics(q, ee_names=("left",))["left"]
        marker_normal = (ee.rotation @ R_tag)[:, 2]
        if float(marker_normal @ cam_back) < 0.45:
            continue
        uv = camera.project(ee.position)
        w, h = camera.image_size
        if 140.0 < uv[0] < w - 140.0 and 140.0 < uv[1] < h - 140.0:
            poses.append(q)
    if len(poses) < count:
        raise RuntimeError(f"Only sampled {len(poses)}/{count} visible poses")
    return poses


class CalibrationProfileTests(unittest.TestCase):
    def test_pose_compensation_and_freeze_integrity(self) -> None:
        kin = RobotKinematics(_redundant_arm_config())
        arm = ArmCalibration(
            ee_name="left",
            joint_names=kin.active_joint_names,
            joint_offsets=np.array([0.01, -0.008, 0.006, -0.012, 0.009, -0.005, 0.0]),
            tool_translation=np.array([0.007, -0.005, 0.004]),
            tool_rotvec=np.array([0.015, -0.02, 0.012]),
            fixed_joint_indices=(6,),
        )
        desired = Pose(
            position=np.array([0.45, 0.12, 0.35], dtype=float),
            rotation=pin.exp3(np.array([0.2, -0.4, 0.5], dtype=float)),
        )
        nom = arm.compensate_target_pose(desired)
        recovered = arm.forward_physical_pose(nom)
        np.testing.assert_allclose(recovered.position, desired.position, atol=1e-12)
        np.testing.assert_allclose(recovered.rotation, desired.rotation, atol=1e-12)

        profile = CalibrationProfile(
            robot_name="redundant_7dof",
            config_fingerprint=kin.config_fingerprint(),
            arms={"left": arm},
        )
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "cal.json"
            profile.save(path)
            loaded = CalibrationProfile.load(path, robot_name="redundant_7dof", kinematics=kin)
            np.testing.assert_allclose(loaded.arms["left"].joint_offsets, arm.joint_offsets)
            np.testing.assert_allclose(loaded.arms["left"].tool_translation, arm.tool_translation)
            np.testing.assert_allclose(loaded.arms["left"].tool_rotvec, arm.tool_rotvec)

            # Tampering must be rejected by SHA-256 check
            raw = json.loads(path.read_text(encoding="utf-8"))
            raw["payload"]["arms"]["left"]["tool_translation"][0] += 0.001
            path.write_text(json.dumps(raw), encoding="utf-8")
            with self.assertRaises(ValueError):
                CalibrationProfile.load(path, robot_name="redundant_7dof", kinematics=kin)

    def test_identifiability_detects_terminal_joint_collinearity(self) -> None:
        kin = RobotKinematics(_redundant_arm_config())
        ee_nom = kin.forward_kinematics(kin.nominal_q, ee_names=("left",))["left"]
        camera = _look_at_camera(ee_nom.position + np.array([0.85, 0.05, 0.45]), ee_nom.position)
        cam_back = -camera.T_cam_base[2, :3]
        ref_rot = np.column_stack((camera.T_cam_base[0, :3], -camera.T_cam_base[1, :3], cam_back))
        R_ee_tag = ee_nom.rotation.T @ ref_rot
        qs = _sample_diverse_poses(kin, camera, 18, seed=7, tag_rot_in_ee=R_ee_tag)
        # 4 corners of an 80 mm wrist marker mounted facing the camera
        base_corners = np.array(
            [[-0.04, 0.04, 0.0], [0.04, 0.04, 0.0], [0.04, -0.04, 0.0], [-0.04, -0.04, 0.0]],
            dtype=float,
        )
        local_pts = base_corners @ R_ee_tag.T + np.array([0.0, 0.0, 0.02])
        obs = []
        for q in qs:
            ee = kin.forward_kinematics(q, ee_names=("left",))["left"]
            pts_base = local_pts @ ee.rotation.T + ee.position
            obs.append(
                MarkerObservation(
                    ee_name="left",
                    q_measured=q,
                    local_points=local_pts,
                    observed_pixels=camera.project(pts_base),
                )
            )
        # Unfixed: 7 joint offsets + 6 tool params = 13 columns, rank MUST drop to 12!
        unfixed = KinematicCalibrator(kin, camera, fixed_joint_indices={"left": ()})
        rep_unfixed = unfixed.check_identifiability("left", obs)
        self.assertEqual(rep_unfixed.n_params, 13)
        self.assertEqual(rep_unfixed.rank, 12)
        self.assertFalse(rep_unfixed.full_rank)

        # Default gauge-fixed (last joint fixed): 12 columns, full rank 12!
        fixed = KinematicCalibrator(kin, camera)
        rep_fixed = fixed.check_identifiability("left", obs)
        self.assertEqual(rep_fixed.n_params, 12)
        self.assertEqual(rep_fixed.rank, 12)
        self.assertTrue(rep_fixed.full_rank)
        self.assertIsNotNone(rep_fixed.condition_number)
        self.assertLess(rep_fixed.condition_number, 1e4)

    def test_multi_height_reference_markers_catch_coupled_camera_drift(self) -> None:
        camera = _look_at_camera(np.array([1.25, 0.0, 0.85]), np.array([0.35, 0.0, 0.35]))
        ref_pts = np.array(
            [
                [0.20, -0.25, 0.05],
                [0.20, 0.25, 0.05],
                [0.55, 0.0, 0.05],
                [0.20, -0.20, 0.55],
                [0.20, 0.20, 0.55],
            ],
            dtype=float,
        )
        ok_check = check_camera_reference_markers(camera, ref_pts, camera.project(ref_pts), max_pixel_drift=0.6)
        self.assertTrue(ok_check.ok)

        # Perturb camera by 6 mm X shift + 0.004 rad Y tilt
        T_bumped = camera.T_cam_base.copy()
        T_bumped[:3, :3] = pin.exp3(np.array([0.0, 0.004, 0.0])) @ T_bumped[:3, :3]
        T_bumped[0, 3] += 0.006
        bumped_cam = CameraModel(K=camera.K, T_cam_base=T_bumped, image_size=camera.image_size)
        bad_check = check_camera_reference_markers(
            camera, ref_pts, bumped_cam.project(ref_pts), max_pixel_drift=0.6
        )
        self.assertFalse(bad_check.ok)
        self.assertEqual(bad_check.reason, "camera_drift_detected")
        self.assertGreater(bad_check.max_error_px, 1.5)


def _has_cv2_aruco() -> bool:
    try:
        import cv2
        return hasattr(cv2, "aruco")
    except ImportError:
        return False


@unittest.skipUnless(_has_cv2_aruco(), "opencv-python-headless with cv2.aruco not installed")
class RealOpenCvArucoEndToEndTests(unittest.TestCase):
    def test_aruco_sheet_and_full_6d_calibration_pipeline(self) -> None:
        """Full real-image OpenCV ArucoDetector -> PnP -> 12-param fit -> calibrated IK."""
        cfg = _redundant_arm_config()
        kin = RobotKinematics(cfg)
        solver = GeneralPositionIK(cfg, kinematics=kin)
        ee_nom = kin.forward_kinematics(kin.nominal_q, ee_names=("left",))["left"]
        true_camera = _look_at_camera(
            ee_nom.position + np.array([0.85, 0.05, 0.42]), ee_nom.position, fx=1050.0
        )

        # 3 fixed multi-height workspace reference ArUco markers facing camera
        cam_back = -true_camera.T_cam_base[2, :3]
        ref_rot = np.column_stack(
            (
                true_camera.T_cam_base[0, :3],
                -true_camera.T_cam_base[1, :3],
                cam_back,
            )
        )
        c = ee_nom.position
        ref_positions = [
            (10, c + np.array([-0.22, -0.36, -0.20])),
            (11, c + np.array([-0.22, 0.36, -0.20])),
            (12, c + np.array([-0.04, 0.34, 0.24])),
        ]
        ref_mounts = []
        for mid, pos in ref_positions:
            T = np.eye(4, dtype=float)
            T[:3, :3] = ref_rot
            T[:3, 3] = pos
            ref_mounts.append(ArucoMarkerMount(marker_id=mid, marker_size_m=0.09, T_parent_marker=T, ee_name=None))

        # 1 wrist-mounted ArUco marker (90 mm) rigidly attached to EE facing camera at nominal_q
        T_ee_tag = np.eye(4, dtype=float)
        T_ee_tag[:3, :3] = ee_nom.rotation.T @ ref_rot
        T_ee_tag[:3, 3] = np.array([0.0, 0.0, 0.015])
        wrist_mount = ArucoMarkerMount(marker_id=1, marker_size_m=0.09, T_parent_marker=T_ee_tag, ee_name="left")

        # True unknown physical injection (including non-zero 7th joint offset!)
        true_b = np.array([0.016, -0.013, 0.011, -0.015, 0.012, -0.010, 0.008], dtype=float)
        true_t = np.array([0.008, -0.006, 0.005], dtype=float)
        true_w = np.array([0.018, -0.022, 0.015], dtype=float)
        true_R = pin.exp3(true_w)

        def physical_ee_pose(q_cmd: np.ndarray) -> Pose:
            nom = kin.forward_kinematics(q_cmd + true_b, ee_names=("left",))["left"]
            return Pose(position=nom.position + nom.rotation @ true_t, rotation=nom.rotation @ true_R)

        tracker = ArucoTracker("DICT_4X4_50")

        # 1) Estimate camera extrinsics T_cam_base directly from rendered reference markers!
        ref_corners_base = {m.marker_id: m.corners_in_parent() for m in ref_mounts}
        ref_image = render_synthetic_aruco_scene(true_camera, ref_corners_base, blur_sigma=0.4)
        est_camera = tracker.estimate_camera_extrinsics(ref_image, ref_mounts, true_camera.K)
        cam_pos_err_mm = float(np.linalg.norm(est_camera.T_cam_base[:3, 3] - true_camera.T_cam_base[:3, 3]) * 1000.0)
        self.assertLess(cam_pos_err_mm, 2.0)

        # 2) Capture 22 train + 6 validation real rendered ArUco frames
        all_qs = _sample_diverse_poses(kin, true_camera, 28, seed=123, tag_rot_in_ee=T_ee_tag[:3, :3])
        wrist_local = wrist_mount.corners_in_parent()
        observations: list[MarkerObservation] = []
        for q_meas in all_qs:
            phys = physical_ee_pose(q_meas)
            scene_markers = dict(ref_corners_base)
            scene_markers[wrist_mount.marker_id] = wrist_local @ phys.rotation.T + phys.position
            frame = render_synthetic_aruco_scene(true_camera, scene_markers, blur_sigma=0.4)
            obs_list, ref_check = tracker.extract_observations(
                frame,
                q_meas,
                [wrist_mount],
                camera=est_camera,
                reference_mounts=ref_mounts,
                max_ref_drift_px=1.0,
            )
            self.assertIsNotNone(ref_check)
            if ref_check.ok and obs_list:
                observations.append(obs_list[0])

        self.assertGreaterEqual(len(observations), 24)
        train_obs = observations[:20]
        val_obs = observations[20:]

        # 3) Fit gauge-fixed 12-parameter calibration
        calibrator = KinematicCalibrator(kin, est_camera, bounds=CalibrationBounds())
        result = calibrator.fit(train_obs, val_obs, robot_name="redundant_7dof", max_val_pixel_rmse=1.0)
        self.assertTrue(result.accepted, f"Calibration rejected: {result.rejection_reasons}")
        self.assertTrue(result.identifiability["left"].full_rank)
        self.assertLess(result.val_pixel_rmse["left"], 0.6)

        # 4) Compare uncalibrated IK vs calibrated IK on 10 unseen physical target poses!
        unseen_qs = _sample_diverse_poses(kin, true_camera, 10, seed=999, tag_rot_in_ee=T_ee_tag[:3, :3])
        uncal_pos_mm = []
        cal_pos_mm = []
        uncal_ori_deg = []
        cal_ori_deg = []
        for q_ref in unseen_qs:
            desired_phys = kin.forward_kinematics(q_ref, ee_names=("left",))["left"]
            res_uncal = solver.solve({"left": desired_phys}, q_init=q_ref)
            self.assertTrue(res_uncal.success)
            actual_uncal = physical_ee_pose(res_uncal.q)
            uncal_pos_mm.append(float(np.linalg.norm(actual_uncal.position - desired_phys.position) * 1000.0))
            uncal_ori_deg.append(
                float(math.degrees(np.linalg.norm(pin.log3(desired_phys.rotation.T @ actual_uncal.rotation))))
            )

            res_cal = solver.solve_calibrated({"left": desired_phys}, result.profile, q_init=q_ref)
            self.assertTrue(res_cal.success)
            actual_cal = physical_ee_pose(res_cal.q)
            cal_pos_mm.append(float(np.linalg.norm(actual_cal.position - desired_phys.position) * 1000.0))
            cal_ori_deg.append(
                float(math.degrees(np.linalg.norm(pin.log3(desired_phys.rotation.T @ actual_cal.rotation))))
            )

        self.assertGreater(float(np.mean(uncal_pos_mm)), 5.0)
        self.assertLess(float(np.mean(cal_pos_mm)), 0.5)
        self.assertLess(float(np.mean(cal_ori_deg)), 0.15)

        # 5) Test printable marker sheet generation
        with tempfile.TemporaryDirectory() as td:
            files = generate_marker_sheet([1, 10], td, marker_px=120, border_px=12)
            self.assertEqual(len(files), 2)
            for f in files:
                self.assertTrue(f.is_file())


if __name__ == "__main__":
    unittest.main()
