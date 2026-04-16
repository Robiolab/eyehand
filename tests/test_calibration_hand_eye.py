"""Tests for hand-eye calibration: HandEyeCalibrator and PoseCollector.

Covers CALIB-03, CALIB-04, CALIB-05.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from eyehand.calibration.hand_eye import HandEyeCalibrationResult, HandEyeCalibrator, PoseCollector


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_4x4(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Assemble a 4x4 homogeneous transform from (3,3) R and (3,) or (3,1) t."""
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(t).flatten()
    return T


def _generate_synthetic_hand_eye_data(
    num_poses: int = 20,
    seed: int = 42,
) -> tuple[
    list[np.ndarray],  # R_gripper2base
    list[np.ndarray],  # t_gripper2base
    list[np.ndarray],  # R_target2cam
    list[np.ndarray],  # t_target2cam
]:
    """Generate synthetic hand-eye pose pairs for a known T_cam_in_gripper.

    A fixed T_cam_in_gripper is chosen, then for each random gripper pose we
    compute the corresponding target-in-camera pose so that
    T_cam_in_gripper satisfies the AX=XB equation exactly.
    """
    rng = np.random.default_rng(seed)

    # Known ground-truth transform (camera in gripper frame)
    R_gt = Rotation.from_euler("xyz", [10, -20, 5], degrees=True).as_matrix()
    t_gt = np.array([0.05, -0.03, 0.12])
    T_cam_in_gripper = _make_4x4(R_gt, t_gt)

    # Fixed target in robot base frame
    T_target_in_base = _make_4x4(
        Rotation.from_euler("x", 30, degrees=True).as_matrix(),
        np.array([0.5, 0.0, 0.3]),
    )

    R_gripper2base_list: list[np.ndarray] = []
    t_gripper2base_list: list[np.ndarray] = []
    R_target2cam_list: list[np.ndarray] = []
    t_target2cam_list: list[np.ndarray] = []

    for _ in range(num_poses):
        # Random gripper-in-base pose with diverse rotations
        R_g = Rotation.random(random_state=rng).as_matrix()
        t_g = rng.uniform(-0.3, 0.3, 3)
        T_gripper_in_base = _make_4x4(R_g, t_g)

        # Compute target-in-camera from the known ground truth
        T_base_in_gripper = np.linalg.inv(T_gripper_in_base)
        T_gripper_in_cam = np.linalg.inv(T_cam_in_gripper)
        T_target_in_cam = T_gripper_in_cam @ T_base_in_gripper @ T_target_in_base

        R_gripper2base_list.append(R_g)
        t_gripper2base_list.append(t_g.reshape(3, 1))
        R_target2cam_list.append(T_target_in_cam[:3, :3])
        t_target2cam_list.append(T_target_in_cam[:3, 3].reshape(3, 1))

    return (
        R_gripper2base_list,
        t_gripper2base_list,
        R_target2cam_list,
        t_target2cam_list,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestHandEyeCalibrator:
    """Tests for HandEyeCalibrator."""

    def test_park_solver_returns_matrix(self):
        """calibrate() returns HandEyeCalibrationResult with correct shapes and method."""
        R_g, t_g, R_t, t_t = _generate_synthetic_hand_eye_data()
        calibrator = HandEyeCalibrator()
        result = calibrator.calibrate(R_g, t_g, R_t, t_t)

        assert isinstance(result, HandEyeCalibrationResult)
        assert result.R_cam2gripper.shape == (3, 3), (
            f"Expected R_cam2gripper shape (3, 3), got {result.R_cam2gripper.shape}"
        )
        assert result.t_cam2gripper.shape == (3, 1), (
            f"Expected t_cam2gripper shape (3, 1), got {result.t_cam2gripper.shape}"
        )
        assert result.method == "PARK", f"Expected method 'PARK', got {result.method!r}"
        assert result.num_poses == 20

    def test_andreff_cross_check(self):
        """calibrate(cross_check=True) populates discrepancy_deg as a float."""
        R_g, t_g, R_t, t_t = _generate_synthetic_hand_eye_data()
        calibrator = HandEyeCalibrator()
        result = calibrator.calibrate(R_g, t_g, R_t, t_t, cross_check=True)

        assert result.discrepancy_deg is not None, (
            "Expected discrepancy_deg to be populated when cross_check=True"
        )
        assert isinstance(result.discrepancy_deg, float), (
            f"Expected discrepancy_deg to be float, got {type(result.discrepancy_deg)}"
        )
        # Discrepancy should be non-negative
        assert result.discrepancy_deg >= 0.0


class TestPoseCollector:
    """Tests for PoseCollector."""

    def _make_pose(self, euler_xyz_deg: tuple[float, float, float], t: tuple[float, float, float] = (0, 0, 0)) -> np.ndarray:
        """Build a 4x4 pose from Euler angles (degrees) and translation."""
        R = Rotation.from_euler("xyz", euler_xyz_deg, degrees=True).as_matrix()
        return _make_4x4(R, np.array(t))

    def test_pose_collector_coverage(self):
        """is_ready() is True with 15+ poses covering >= 30 deg per axis."""
        collector = PoseCollector()

        # Add 20 poses with good coverage across all three axes.
        # Spread angles 10 deg apart cycling through axes to ensure each axis
        # accumulates >= 30 deg.
        for i in range(20):
            angle = (i + 1) * 8.0  # 8, 16, 24, ..., 160 degrees
            pose = self._make_pose((angle, angle * 0.7, angle * 0.5), t=(i * 0.01, 0, 0))
            collector.add(pose)

        assert collector.is_ready() is True, (
            "Expected is_ready()=True with 20 diverse poses"
        )

        # Fewer than 15 poses → not ready
        collector_small = PoseCollector()
        for i in range(10):
            angle = (i + 1) * 8.0
            collector_small.add(self._make_pose((angle, angle * 0.7, angle * 0.5)))
        assert collector_small.is_ready() is False, (
            "Expected is_ready()=False with only 10 poses"
        )

        # 15+ poses but only Z-axis rotation → X and Y coverage insufficient
        collector_z_only = PoseCollector()
        for i in range(15):
            angle = (i + 1) * 3.0  # small steps to avoid near-identity rejection while rotating only Z
            pose = self._make_pose((0.0, 0.0, angle))
            collector_z_only.add(pose)
        # With only Z rotation, x and y rotvec components will be near 0
        assert collector_z_only.is_ready() is False, (
            "Expected is_ready()=False when only Z-axis is rotated"
        )

    def test_near_identity_rejection(self):
        """add() returns False when consecutive pose has < 5 deg rotation change."""
        collector = PoseCollector()

        # First pose is always accepted (no previous to compare against)
        first_pose = self._make_pose((10.0, 5.0, 3.0))
        result_first = collector.add(first_pose)
        assert result_first is True, "First pose should always be accepted"

        # Second pose: only 2 deg rotation difference → should be rejected
        small_change_pose = self._make_pose((12.0, 5.0, 3.0))  # ~2 deg more on X
        result_small = collector.add(small_change_pose)
        assert result_small is False, (
            "Pose with < 5 deg rotation change should be rejected"
        )

        # Third pose: 10 deg difference from accepted last pose → should be accepted
        large_change_pose = self._make_pose((20.0, 5.0, 3.0))  # ~10 deg more on X
        result_large = collector.add(large_change_pose)
        assert result_large is True, (
            "Pose with >= 5 deg rotation change should be accepted"
        )

    def test_coverage_report(self):
        """coverage_report() returns dict with 'x', 'y', 'z' float values."""
        collector = PoseCollector()

        # Add a few known poses
        collector.add(self._make_pose((45.0, 0.0, 0.0)))
        collector.add(self._make_pose((0.0, 30.0, 0.0)))  # >5 deg from previous
        collector.add(self._make_pose((0.0, 0.0, 60.0)))  # >5 deg from previous

        report = collector.coverage_report()

        assert isinstance(report, dict), f"Expected dict, got {type(report)}"
        assert set(report.keys()) == {"x", "y", "z"}, (
            f"Expected keys {{'x', 'y', 'z'}}, got {set(report.keys())}"
        )
        for key in ("x", "y", "z"):
            assert isinstance(report[key], float), (
                f"Expected report[{key!r}] to be float, got {type(report[key])}"
            )

        # All coverage values should be non-negative
        for key, val in report.items():
            assert val >= 0.0, f"Expected non-negative coverage for {key!r}, got {val}"
