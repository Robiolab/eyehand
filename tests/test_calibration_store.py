"""Tests for CalibrationStore — covers CALIB-06 (round-trip persistence).

Both intrinsic and hand-eye calibration results are serialised to versioned
JSON and deserialised back.  All field values must survive the round-trip
without loss.

Tests in this module are the RED phase of the TDD cycle.  They fail until
CalibrationStore's save/load methods are fully implemented.
"""

from __future__ import annotations

import numpy as np
import pytest

from eyehand.calibration.hand_eye import HandEyeCalibrationResult
from eyehand.calibration.intrinsics import IntrinsicCalibrationResult
from eyehand.calibration.store import CalibrationStore
from eyehand.interfaces.camera import Intrinsics


# ---------------------------------------------------------------------------
# Helpers — construct known-value result objects
# ---------------------------------------------------------------------------


def _make_intrinsic_result() -> IntrinsicCalibrationResult:
    """Return an IntrinsicCalibrationResult with known field values."""
    intrinsics = Intrinsics(
        fx=800.0,
        fy=802.5,
        cx=400.0,
        cy=300.0,
        dist_coeffs=np.array([0.01, -0.02, 0.001, 0.0005, 0.003], dtype=np.float64),
    )
    per_view_errors = np.array([0.15, 0.22, 0.18, 0.20], dtype=np.float64)
    rms = float(np.mean(per_view_errors))
    quality_gate_passed = bool(np.all(per_view_errors < 0.5))
    return IntrinsicCalibrationResult(
        intrinsics=intrinsics,
        per_view_errors=per_view_errors,
        rms=rms,
        quality_gate_passed=quality_gate_passed,
        image_size=(800, 600),
    )


def _make_hand_eye_result() -> HandEyeCalibrationResult:
    """Return a HandEyeCalibrationResult with known field values."""
    R = np.array(
        [[1.0, 0.0, 0.0],
         [0.0, 0.866025, -0.5],
         [0.0, 0.5, 0.866025]],
        dtype=np.float64,
    )
    t = np.array([[0.05], [-0.01], [0.12]], dtype=np.float64)
    return HandEyeCalibrationResult(
        R_cam2gripper=R,
        t_cam2gripper=t,
        method="TSAI",
        num_poses=20,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_round_trip_intrinsics(tmp_path) -> None:
    """save_intrinsics / load_intrinsics preserves all fields without data loss.

    Checks:
    - JSON file is created at the given path.
    - Loaded Intrinsics (fx, fy, cx, cy, dist_coeffs) match the original.
    - per_view_errors array matches element-wise.
    - rms matches.
    - quality_gate_passed matches.
    - image_size matches.
    """
    original = _make_intrinsic_result()
    out_path = tmp_path / "intrinsics.json"

    CalibrationStore.save_intrinsics(out_path, original)

    assert out_path.exists(), "JSON file not created by save_intrinsics"

    loaded = CalibrationStore.load_intrinsics(out_path)

    assert isinstance(loaded, IntrinsicCalibrationResult)
    assert isinstance(loaded.intrinsics, Intrinsics)

    np.testing.assert_allclose(loaded.intrinsics.fx, original.intrinsics.fx, rtol=1e-6)
    np.testing.assert_allclose(loaded.intrinsics.fy, original.intrinsics.fy, rtol=1e-6)
    np.testing.assert_allclose(loaded.intrinsics.cx, original.intrinsics.cx, rtol=1e-6)
    np.testing.assert_allclose(loaded.intrinsics.cy, original.intrinsics.cy, rtol=1e-6)
    np.testing.assert_allclose(
        loaded.intrinsics.dist_coeffs,
        original.intrinsics.dist_coeffs,
        rtol=1e-6,
    )

    np.testing.assert_allclose(loaded.per_view_errors, original.per_view_errors, rtol=1e-6)
    np.testing.assert_allclose(loaded.rms, original.rms, rtol=1e-6)
    assert loaded.quality_gate_passed == original.quality_gate_passed
    assert loaded.image_size == original.image_size


def test_round_trip_hand_eye(tmp_path) -> None:
    """save_hand_eye / load_hand_eye preserves all fields without data loss.

    Checks:
    - JSON file is created at the given path.
    - R_cam2gripper (3x3) matches element-wise.
    - t_cam2gripper (3x1) matches element-wise.
    - method string matches exactly.
    - num_poses integer matches.
    """
    original = _make_hand_eye_result()
    out_path = tmp_path / "hand_eye.json"

    CalibrationStore.save_hand_eye(out_path, original)

    assert out_path.exists(), "JSON file not created by save_hand_eye"

    loaded = CalibrationStore.load_hand_eye(out_path)

    assert isinstance(loaded, HandEyeCalibrationResult)

    np.testing.assert_allclose(loaded.R_cam2gripper, original.R_cam2gripper, rtol=1e-6)
    np.testing.assert_allclose(loaded.t_cam2gripper, original.t_cam2gripper, rtol=1e-6)
    assert loaded.method == original.method
    assert loaded.num_poses == original.num_poses
