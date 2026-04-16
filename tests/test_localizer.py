"""Unit tests for WorkspaceLocalizer (IFACE-04).

Tests verify that the eye-in-hand localization pipeline correctly composes
detection, calibration, and FK pose to produce base-frame tag positions.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from eyehand.interfaces.camera import Frame, Intrinsics
from eyehand.localization import LocalizationResult, WorkspaceLocalizer
from eyehand.transforms.types import Pose


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _identity_pose() -> Pose:
    """Return an identity pose (zero position, quaternion [0,0,0,1])."""
    return Pose(
        position=np.array([0.0, 0.0, 0.0]),
        quaternion=np.array([0.0, 0.0, 0.0, 1.0]),
    )


def _identity_hand_eye():
    """Return a HandEyeCalibrationResult with identity rotation and zero translation."""
    from eyehand.calibration.hand_eye import HandEyeCalibrationResult

    return HandEyeCalibrationResult(
        R_cam2gripper=np.eye(3, dtype=np.float64),
        t_cam2gripper=np.zeros((3, 1), dtype=np.float64),
        method="PARK",
        num_poses=10,
    )


def _blank_frame() -> Frame:
    """Return a blank 480x640x3 RGB frame."""
    return Frame(rgb=np.zeros((480, 640, 3), dtype=np.uint8), depth=None)


def _make_intrinsics() -> Intrinsics:
    """Return synthetic camera intrinsics."""
    return Intrinsics(fx=500.0, fy=500.0, cx=320.0, cy=240.0)


def _make_april_result(tag_id: int, pose: Pose, is_ambiguous: bool = False):
    """Create a fake AprilTagResult with the given parameters."""
    from eyehand.detection.apriltag import AprilTagResult

    return AprilTagResult(
        tag_id=tag_id,
        pose=pose,
        pose_err=0.1,
        corners=np.zeros((4, 2), dtype=np.float64),
        is_ambiguous=is_ambiguous,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_identity_chain():
    """With identity FK pose and identity hand-eye, tag base-frame pose equals camera-frame pose.

    Verifies the transform chain:
        T_tag_in_base = T_ee_in_base @ T_cam_in_ee @ T_tag_in_cam
    When T_ee_in_base = I and T_cam_in_ee = I, T_tag_in_base == T_tag_in_cam.
    """
    from eyehand.detection.apriltag import AprilTagDetector

    hand_eye = _identity_hand_eye()
    intrinsics = _make_intrinsics()
    detector = MagicMock(spec=AprilTagDetector)

    tag_pose_cam = Pose(
        position=np.array([0.3, -0.1, 0.8]),
        quaternion=np.array([0.0, 0.0, 0.0, 1.0]),
    )
    detector.detect.return_value = [
        _make_april_result(tag_id=5, pose=tag_pose_cam),
    ]

    localizer = WorkspaceLocalizer(
        hand_eye=hand_eye,
        detector=detector,
        intrinsics=intrinsics,
    )
    fk_identity = _identity_pose()
    result = localizer.localize(_blank_frame(), fk_identity)

    assert isinstance(result, LocalizationResult)
    assert 5 in result.tag_poses
    base_pose = result.tag_poses[5]
    np.testing.assert_allclose(
        base_pose.position, tag_pose_cam.position, atol=1e-10
    )
    np.testing.assert_allclose(
        np.abs(np.dot(base_pose.quaternion, tag_pose_cam.quaternion)),
        1.0,
        atol=1e-10,
    )
    assert result.ambiguous_ids == []


def test_no_detections():
    """When detector returns empty list, localize() returns empty tag_poses and ambiguous_ids.

    Verifies the contract: no crash, no None, just empty dicts/lists.
    """
    from eyehand.detection.apriltag import AprilTagDetector

    hand_eye = _identity_hand_eye()
    intrinsics = _make_intrinsics()
    detector = MagicMock(spec=AprilTagDetector)
    detector.detect.return_value = []

    localizer = WorkspaceLocalizer(
        hand_eye=hand_eye,
        detector=detector,
        intrinsics=intrinsics,
    )
    result = localizer.localize(_blank_frame(), _identity_pose())

    assert isinstance(result, LocalizationResult)
    assert result.tag_poses == {}
    assert result.ambiguous_ids == []


def test_ambiguous_tags_reported():
    """Tag IDs with is_ambiguous=True must appear in result.ambiguous_ids.

    Non-ambiguous tags must NOT appear in ambiguous_ids.
    """
    from eyehand.detection.apriltag import AprilTagDetector

    hand_eye = _identity_hand_eye()
    intrinsics = _make_intrinsics()
    detector = MagicMock(spec=AprilTagDetector)

    pose_a = Pose(position=np.array([0.1, 0.0, 0.5]), quaternion=np.array([0, 0, 0, 1.0]))
    pose_b = Pose(position=np.array([0.2, 0.0, 0.5]), quaternion=np.array([0, 0, 0, 1.0]))
    detector.detect.return_value = [
        _make_april_result(tag_id=1, pose=pose_a, is_ambiguous=True),
        _make_april_result(tag_id=2, pose=pose_b, is_ambiguous=False),
    ]

    localizer = WorkspaceLocalizer(
        hand_eye=hand_eye,
        detector=detector,
        intrinsics=intrinsics,
    )
    result = localizer.localize(_blank_frame(), _identity_pose())

    assert 1 in result.ambiguous_ids, "Ambiguous tag 1 should be in ambiguous_ids"
    assert 2 not in result.ambiguous_ids, "Non-ambiguous tag 2 should not be in ambiguous_ids"
    assert 1 in result.tag_poses
    assert 2 in result.tag_poses


def test_translation_offset():
    """Hand-eye translation [0.1, 0, 0] shifts tag base-frame position by that offset.

    With identity FK (T_ee_in_base = I), the full chain becomes:
        T_tag_in_base = I @ T_cam_in_ee @ T_tag_in_cam
    Where T_cam_in_ee has translation [0.1, 0, 0].
    For a tag at camera-frame origin [0,0,0], base position should be [0.1, 0, 0].
    """
    from eyehand.calibration.hand_eye import HandEyeCalibrationResult
    from eyehand.detection.apriltag import AprilTagDetector

    hand_eye = HandEyeCalibrationResult(
        R_cam2gripper=np.eye(3, dtype=np.float64),
        t_cam2gripper=np.array([[0.1], [0.0], [0.0]], dtype=np.float64),  # shape (3,1)
        method="PARK",
        num_poses=10,
    )
    intrinsics = _make_intrinsics()
    detector = MagicMock(spec=AprilTagDetector)

    # Tag at camera origin: position [0,0,0], identity rotation
    tag_pose_cam = Pose(
        position=np.array([0.0, 0.0, 0.0]),
        quaternion=np.array([0.0, 0.0, 0.0, 1.0]),
    )
    detector.detect.return_value = [
        _make_april_result(tag_id=7, pose=tag_pose_cam),
    ]

    localizer = WorkspaceLocalizer(
        hand_eye=hand_eye,
        detector=detector,
        intrinsics=intrinsics,
    )
    result = localizer.localize(_blank_frame(), _identity_pose())

    assert 7 in result.tag_poses
    base_pos = result.tag_poses[7].position
    # With T_cam_in_ee having translation [0.1,0,0] and identity FK:
    # T_tag_in_base = T_ee_in_base @ T_cam_in_ee @ T_tag_in_cam
    # = I @ [[I, [0.1,0,0]], [0,1]] @ [[I, [0,0,0]], [0,1]]
    # = [[I, [0.1,0,0]], [0,1]]
    # So base position of tag at camera origin = [0.1, 0, 0]
    np.testing.assert_allclose(base_pos, np.array([0.1, 0.0, 0.0]), atol=1e-10)
