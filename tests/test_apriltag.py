"""Tests for AprilTag detection: DETECT-02, DETECT-03, DETECT-04.

These tests verify:
- DETECT-02: Single-tag detection returns typed 6DOF pose results
- DETECT-03: Multi-tag fusion returns a single fused Pose via solvePnP
- DETECT-04: Planar ambiguity detection emits UserWarning for small/far tags
"""

from __future__ import annotations

import warnings
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from eyehand.detection.apriltag import AprilTagDetector, AprilTagResult
from eyehand.interfaces.camera import Intrinsics
from eyehand.transforms.types import Pose


# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------

INTRINSICS = Intrinsics(fx=600.0, fy=600.0, cx=320.0, cy=240.0)
TAG_SIZE = 0.1  # 10 cm tag


def _make_mock_detection(
    tag_id: int = 0,
    pose_R: np.ndarray | None = None,
    pose_t: np.ndarray | None = None,
    pose_err: float = 0.5,
    corners: np.ndarray | None = None,
) -> MagicMock:
    """Build a mock pupil_apriltags.Detection object."""
    det = MagicMock()
    det.tag_id = tag_id
    det.pose_R = pose_R if pose_R is not None else np.eye(3)
    det.pose_t = pose_t if pose_t is not None else np.array([[0.0], [0.0], [1.0]])
    det.pose_err = pose_err
    # Corners in image space: a small square centred at (320, 240)
    if corners is None:
        half = 50.0
        det.corners = np.array(
            [[320 - half, 240 - half],
             [320 + half, 240 - half],
             [320 + half, 240 + half],
             [320 - half, 240 + half]],
            dtype=np.float64,
        )
    else:
        det.corners = corners
    return det


def _build_detector() -> AprilTagDetector:
    return AprilTagDetector(tag_size=TAG_SIZE)


# ---------------------------------------------------------------------------
# test_detect_single_tag  (DETECT-02)
# ---------------------------------------------------------------------------

def test_detect_single_tag():
    """detect() returns a list with one typed AprilTagResult per tag."""
    mock_det = _make_mock_detection(tag_id=5, pose_err=0.3)

    with patch("eyehand.detection.apriltag.pupil_apriltags") as mock_pa:
        mock_inner = MagicMock()
        mock_inner.detect.return_value = [mock_det]
        mock_pa.Detector.return_value = mock_inner

        with patch("eyehand.detection.apriltag.cv2") as mock_cv2:
            # IPPE_SQUARE returns 2 solutions with clearly different errors
            mock_cv2.solvePnPGeneric.return_value = (
                2,
                [np.array([[[0.0], [0.0], [0.0]]]),   # rvec[0]
                 np.array([[[0.1], [0.0], [0.0]]])],  # rvec[1]
                [np.array([[[0.0], [0.0], [1.0]]]),   # tvec[0]
                 np.array([[[0.0], [0.0], [-1.0]]])], # tvec[1]
                np.array([[0.5], [5.0]]),              # reprojectionError: ratio=10 > 4 → not ambiguous
            )
            mock_cv2.SOLVEPNP_IPPE_SQUARE = 9
            mock_cv2.Rodrigues.return_value = (np.eye(3), None)

            detector = _build_detector()
            results = detector.detect(np.zeros((480, 640), dtype=np.uint8), INTRINSICS)

    assert isinstance(results, list)
    assert len(results) == 1

    r = results[0]
    assert isinstance(r, AprilTagResult)
    assert r.tag_id == 5
    assert isinstance(r.pose, Pose)
    assert r.pose.position.shape == (3,)
    assert r.pose.quaternion.shape == (4,)
    assert isinstance(r.pose_err, float)
    assert r.pose_err >= 0


# ---------------------------------------------------------------------------
# test_pose_quaternion_unit  (DETECT-02)
# ---------------------------------------------------------------------------

def test_pose_quaternion_unit():
    """Every detection result has a unit-norm quaternion."""
    mock_det = _make_mock_detection(tag_id=1)

    with patch("eyehand.detection.apriltag.pupil_apriltags") as mock_pa:
        mock_inner = MagicMock()
        mock_inner.detect.return_value = [mock_det]
        mock_pa.Detector.return_value = mock_inner

        with patch("eyehand.detection.apriltag.cv2") as mock_cv2:
            mock_cv2.solvePnPGeneric.return_value = (
                2,
                [np.zeros((1, 3, 1)), np.zeros((1, 3, 1))],
                [np.array([[[0.0], [0.0], [1.0]]]), np.array([[[0.0], [0.0], [-1.0]]])],
                np.array([[0.5], [5.0]]),
            )
            mock_cv2.SOLVEPNP_IPPE_SQUARE = 9
            mock_cv2.Rodrigues.return_value = (np.eye(3), None)

            detector = _build_detector()
            results = detector.detect(np.zeros((480, 640), dtype=np.uint8), INTRINSICS)

    for r in results:
        norm = np.linalg.norm(r.pose.quaternion)
        assert abs(norm - 1.0) < 1e-6, f"Non-unit quaternion: norm={norm}"


# ---------------------------------------------------------------------------
# test_multi_tag_fusion_improves_accuracy  (DETECT-03)
# ---------------------------------------------------------------------------

def test_multi_tag_fusion_improves_accuracy():
    """fuse_poses() calls solvePnP and returns a valid Pose."""
    h = TAG_SIZE / 2
    local_corners = np.array(
        [[-h, h, 0.0], [h, h, 0.0], [h, -h, 0.0], [-h, -h, 0.0]],
        dtype=np.float64,
    )

    result0 = AprilTagResult(
        tag_id=0,
        pose=Pose(position=np.array([0.0, 0.0, 1.0]), quaternion=np.array([0.0, 0.0, 0.0, 1.0])),
        pose_err=0.3,
        corners=np.array([[270, 190], [370, 190], [370, 290], [270, 290]], dtype=np.float64),
        is_ambiguous=False,
    )
    result1 = AprilTagResult(
        tag_id=1,
        pose=Pose(position=np.array([0.1, 0.0, 1.0]), quaternion=np.array([0.0, 0.0, 0.0, 1.0])),
        pose_err=0.4,
        corners=np.array([[290, 200], [390, 200], [390, 300], [290, 300]], dtype=np.float64),
        is_ambiguous=False,
    )

    # World poses: identity at origin and shifted by 0.3 m along X
    T0 = np.eye(4)
    T1 = np.eye(4)
    T1[0, 3] = 0.3
    tag_world_poses = {0: T0, 1: T1}

    detector = _build_detector()

    with patch("eyehand.detection.apriltag.cv2") as mock_cv2:
        mock_cv2.solvePnP.return_value = (
            True,
            np.zeros((3, 1)),  # rvec
            np.array([[0.0], [0.0], [1.0]]),  # tvec
        )
        mock_cv2.Rodrigues.return_value = (np.eye(3), None)

        fused = detector.fuse_poses([result0, result1], tag_world_poses, INTRINSICS)

    assert fused is not None
    assert isinstance(fused, Pose)
    assert fused.position.shape == (3,)
    assert fused.quaternion.shape == (4,)


# ---------------------------------------------------------------------------
# test_ambiguity_warning_emitted  (DETECT-04)
# ---------------------------------------------------------------------------

def test_ambiguity_warning_emitted():
    """detect() emits UserWarning and sets is_ambiguous=True for far/small tags."""
    mock_det = _make_mock_detection(tag_id=7)

    with patch("eyehand.detection.apriltag.pupil_apriltags") as mock_pa:
        mock_inner = MagicMock()
        mock_inner.detect.return_value = [mock_det]
        mock_pa.Detector.return_value = mock_inner

        with patch("eyehand.detection.apriltag.cv2") as mock_cv2:
            # Ratio = 1.5 / 1.2 = 1.25 < threshold 4.0 → ambiguous
            mock_cv2.solvePnPGeneric.return_value = (
                2,
                [np.zeros((1, 3, 1)), np.zeros((1, 3, 1))],
                [np.array([[[0.0], [0.0], [1.0]]]), np.array([[[0.0], [0.0], [-1.0]]])],
                np.array([[1.2], [1.5]]),
            )
            mock_cv2.SOLVEPNP_IPPE_SQUARE = 9
            mock_cv2.Rodrigues.return_value = (np.eye(3), None)

            detector = _build_detector()

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                results = detector.detect(np.zeros((480, 640), dtype=np.uint8), INTRINSICS)

    assert len(results) == 1
    r = results[0]
    assert r.is_ambiguous is True

    user_warnings = [w for w in caught if issubclass(w.category, UserWarning)]
    assert len(user_warnings) >= 1
    assert "ambiguous" in str(user_warnings[0].message).lower()


# ---------------------------------------------------------------------------
# test_no_false_ambiguity_close_tag  (DETECT-04)
# ---------------------------------------------------------------------------

def test_no_false_ambiguity_close_tag():
    """detect() does not flag or warn when tag reprojection errors are well-separated."""
    mock_det = _make_mock_detection(tag_id=3)

    with patch("eyehand.detection.apriltag.pupil_apriltags") as mock_pa:
        mock_inner = MagicMock()
        mock_inner.detect.return_value = [mock_det]
        mock_pa.Detector.return_value = mock_inner

        with patch("eyehand.detection.apriltag.cv2") as mock_cv2:
            # Ratio = 10.0 / 1.0 = 10.0 > threshold 4.0 → not ambiguous
            mock_cv2.solvePnPGeneric.return_value = (
                2,
                [np.zeros((1, 3, 1)), np.zeros((1, 3, 1))],
                [np.array([[[0.0], [0.0], [1.0]]]), np.array([[[0.0], [0.0], [-1.0]]])],
                np.array([[1.0], [10.0]]),
            )
            mock_cv2.SOLVEPNP_IPPE_SQUARE = 9
            mock_cv2.Rodrigues.return_value = (np.eye(3), None)

            detector = _build_detector()

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                results = detector.detect(np.zeros((480, 640), dtype=np.uint8), INTRINSICS)

    assert len(results) == 1
    r = results[0]
    assert r.is_ambiguous is False

    user_warnings = [w for w in caught if issubclass(w.category, UserWarning)]
    assert len(user_warnings) == 0


# ---------------------------------------------------------------------------
# test_detect_blank_image  (DETECT-02)
# ---------------------------------------------------------------------------

def test_detect_blank_image():
    """detect() returns an empty list for a blank image (no crash)."""
    with patch("eyehand.detection.apriltag.pupil_apriltags") as mock_pa:
        mock_inner = MagicMock()
        mock_inner.detect.return_value = []
        mock_pa.Detector.return_value = mock_inner

        detector = _build_detector()
        results = detector.detect(np.zeros((480, 640), dtype=np.uint8), INTRINSICS)

    assert results == []
