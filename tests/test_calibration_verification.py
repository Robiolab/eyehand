"""Tests for TouchTestVerifier — CALIB-07 touch-test error computation.

Verifies that :class:`~eyehand.calibration.verification.TouchTestVerifier`
correctly computes translation error in metres and rotation error in degrees
from the eye-in-hand transform chain::

    T_tag_in_base = T_gripper_in_base @ T_cam_in_gripper @ T_tag_in_cam
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from eyehand.calibration.verification import TouchTestVerifier, VerificationResult


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_transform(translation: list[float], euler_deg: list[float], seq: str = "xyz") -> np.ndarray:
    """Build a 4x4 homogeneous transform from translation and Euler angles."""
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = Rotation.from_euler(seq, euler_deg, degrees=True).as_matrix()
    T[:3, 3] = translation
    return T


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_touch_test_zero_error():
    """When transforms compose perfectly, verify() returns near-zero error.

    Set all constituent transforms so the chain T_gripper_in_base @
    T_cam_in_gripper @ T_tag_in_cam equals T_tag_in_base_expected exactly.
    """
    verifier = TouchTestVerifier()

    # Identity extrinsics — camera mounted directly at gripper origin, no rotation.
    T_cam_in_gripper = np.eye(4, dtype=np.float64)
    T_gripper_in_base = np.eye(4, dtype=np.float64)

    # A known tag pose in camera frame.
    T_tag_in_cam = _make_transform([0.1, 0.2, 0.5], [0.0, 0.0, 0.0])

    # Expected = exact chain composition.
    T_tag_in_base_expected = T_gripper_in_base @ T_cam_in_gripper @ T_tag_in_cam

    result = verifier.verify(
        T_tag_in_cam=T_tag_in_cam,
        T_gripper_in_base=T_gripper_in_base,
        T_cam_in_gripper=T_cam_in_gripper,
        T_tag_in_base_expected=T_tag_in_base_expected,
    )

    assert isinstance(result, VerificationResult)
    assert result.translation_error_m == pytest.approx(0.0, abs=1e-10)
    assert result.rotation_error_deg == pytest.approx(0.0, abs=1e-10)


def test_touch_test_known_translation_error():
    """verify() returns the correct translation error for a known offset.

    The expected tag position is offset by [0.01, 0, 0] from the actual,
    so translation_error_m should be 0.01 m.
    """
    verifier = TouchTestVerifier()

    T_cam_in_gripper = np.eye(4, dtype=np.float64)
    T_gripper_in_base = np.eye(4, dtype=np.float64)
    T_tag_in_cam = _make_transform([0.3, 0.0, 0.8], [0.0, 0.0, 0.0])

    # Actual = exact chain.
    T_tag_in_base_actual = T_gripper_in_base @ T_cam_in_gripper @ T_tag_in_cam

    # Expected differs by +0.01 m along X.
    T_tag_in_base_expected = T_tag_in_base_actual.copy()
    T_tag_in_base_expected[0, 3] += 0.01

    result = verifier.verify(
        T_tag_in_cam=T_tag_in_cam,
        T_gripper_in_base=T_gripper_in_base,
        T_cam_in_gripper=T_cam_in_gripper,
        T_tag_in_base_expected=T_tag_in_base_expected,
    )

    assert result.translation_error_m == pytest.approx(0.01, abs=1e-10)


def test_touch_test_known_rotation_error():
    """verify() returns the correct rotation error for a known angular offset.

    The expected rotation is offset by 5 degrees around Z from the actual,
    so rotation_error_deg should be 5.0 degrees.
    """
    verifier = TouchTestVerifier()

    T_cam_in_gripper = np.eye(4, dtype=np.float64)
    T_gripper_in_base = np.eye(4, dtype=np.float64)
    T_tag_in_cam = np.eye(4, dtype=np.float64)

    # Actual = identity chain (tag at origin, no rotation).
    T_tag_in_base_actual = T_gripper_in_base @ T_cam_in_gripper @ T_tag_in_cam

    # Expected has same translation but an extra 5-degree rotation around Z.
    extra_rot = Rotation.from_euler("z", 5.0, degrees=True).as_matrix()
    T_tag_in_base_expected = T_tag_in_base_actual.copy()
    T_tag_in_base_expected[:3, :3] = extra_rot @ T_tag_in_base_actual[:3, :3]

    result = verifier.verify(
        T_tag_in_cam=T_tag_in_cam,
        T_gripper_in_base=T_gripper_in_base,
        T_cam_in_gripper=T_cam_in_gripper,
        T_tag_in_base_expected=T_tag_in_base_expected,
    )

    assert result.rotation_error_deg == pytest.approx(5.0, abs=1e-8)


def test_touch_test_with_realistic_transforms():
    """verify() returns finite, non-negative values with realistic robot transforms.

    Uses non-trivial transforms representative of a real robot arm at some
    joint configuration with a camera mounted on the end-effector.
    """
    verifier = TouchTestVerifier()

    # Robot arm at some configuration — gripper 0.5 m above the table, rotated.
    T_gripper_in_base = _make_transform([0.4, 0.1, 0.5], [10.0, -15.0, 30.0])

    # Camera mounted on gripper with small offset and rotation.
    T_cam_in_gripper = _make_transform([0.05, 0.0, 0.1], [0.0, -5.0, 0.0])

    # Tag observed in camera frame at typical working distance.
    T_tag_in_cam = _make_transform([0.0, 0.0, 0.6], [3.0, -2.0, 1.0])

    # Ground-truth expected = exact chain (no error).
    T_tag_in_base_expected = T_gripper_in_base @ T_cam_in_gripper @ T_tag_in_cam

    # Add a small perturbation (5 mm, 2 deg) to simulate calibration residual.
    T_tag_in_base_perturbed = T_tag_in_base_expected.copy()
    T_tag_in_base_perturbed[0, 3] += 0.005  # +5 mm along X

    result = verifier.verify(
        T_tag_in_cam=T_tag_in_cam,
        T_gripper_in_base=T_gripper_in_base,
        T_cam_in_gripper=T_cam_in_gripper,
        T_tag_in_base_expected=T_tag_in_base_perturbed,
    )

    assert isinstance(result, VerificationResult)
    assert np.isfinite(result.translation_error_m)
    assert np.isfinite(result.rotation_error_deg)
    assert result.translation_error_m >= 0.0
    assert result.rotation_error_deg >= 0.0
    # Perturbed by 5 mm, so error should be close to 0.005 m.
    assert result.translation_error_m == pytest.approx(0.005, abs=1e-10)
