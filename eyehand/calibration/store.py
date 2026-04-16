"""Versioned JSON persistence for calibration results.

This module provides :class:`CalibrationStore`, a collection of static methods
for saving and loading intrinsic and hand-eye calibration results to/from JSON
files with a ``schema_version`` field for forward-compatible evolution.

Example::

    from pathlib import Path
    from eyehand.calibration.store import CalibrationStore

    CalibrationStore.save_intrinsics(Path("intrinsics.json"), result)
    loaded = CalibrationStore.load_intrinsics(Path("intrinsics.json"))
    # loaded is an IntrinsicCalibrationResult identical to result
"""

from __future__ import annotations

import datetime
import json
from pathlib import Path

import numpy as np

from eyehand.calibration.hand_eye import HandEyeCalibrationResult
from eyehand.calibration.intrinsics import IntrinsicCalibrationResult
from eyehand.interfaces.camera import Intrinsics

_SCHEMA_VERSION = 1


class CalibrationStore:
    """Save and load calibration results as versioned JSON.

    All methods are static — no instance state is required.  The JSON schema
    uses a ``schema_version`` integer field so future changes to the on-disk
    format can be detected and migrated.

    The current schema version is ``1``.

    Datetime values are stored as ISO 8601 UTC strings using
    ``datetime.datetime.now(datetime.timezone.utc).isoformat()`` (the
    ``datetime.utcnow()`` form is deprecated in Python 3.12+).

    NumPy arrays are serialised via ``.tolist()`` and reconstructed via
    ``np.array()``.
    """

    @staticmethod
    def save_intrinsics(path: Path, result: IntrinsicCalibrationResult) -> None:
        """Persist an intrinsic calibration result to a JSON file.

        Writes a JSON document with the following keys:

        - ``schema_version`` (int): Always ``1``.
        - ``calibration_date`` (str): UTC ISO 8601 timestamp.
        - ``image_resolution`` (list[int, int]): ``[width, height]``.
        - ``camera_matrix`` (list[list[float]]): 3×3 nested list.
        - ``dist_coeffs`` (list[float]): Flat distortion coefficients.
        - ``reprojection_error_rms`` (float): Overall RMS error in pixels.
        - ``per_view_errors`` (list[float]): Per-view RMS errors in pixels.

        Args:
            path: Destination file path.  Parent directory must exist.
            result: The calibration result to serialise.
        """
        data = {
            "schema_version": _SCHEMA_VERSION,
            "calibration_date": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "image_resolution": list(result.image_size),
            "camera_matrix": result.intrinsics.matrix.tolist(),
            "dist_coeffs": result.intrinsics.dist_coeffs.tolist(),
            "reprojection_error_rms": float(result.rms),
            "per_view_errors": result.per_view_errors.tolist(),
        }
        path = Path(path)
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    @staticmethod
    def load_intrinsics(path: Path) -> IntrinsicCalibrationResult:
        """Load an intrinsic calibration result from a JSON file.

        Args:
            path: Path to the JSON file produced by :meth:`save_intrinsics`.

        Returns:
            IntrinsicCalibrationResult: The deserialised result with all fields
            reconstructed faithfully from disk.

        Raises:
            AssertionError: If the JSON file has an unexpected ``schema_version``.
        """
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        assert data["schema_version"] == _SCHEMA_VERSION, (
            f"Expected schema_version={_SCHEMA_VERSION}, "
            f"got {data['schema_version']}"
        )

        cam_matrix = np.array(data["camera_matrix"], dtype=np.float64)
        dist_coeffs = np.array(data["dist_coeffs"], dtype=np.float64)
        per_view_errors = np.array(data["per_view_errors"], dtype=np.float64)
        image_size = tuple(int(v) for v in data["image_resolution"])

        intrinsics = Intrinsics(
            fx=float(cam_matrix[0, 0]),
            fy=float(cam_matrix[1, 1]),
            cx=float(cam_matrix[0, 2]),
            cy=float(cam_matrix[1, 2]),
            dist_coeffs=dist_coeffs,
        )

        quality_gate_passed = bool(np.all(per_view_errors < 0.5))

        return IntrinsicCalibrationResult(
            intrinsics=intrinsics,
            per_view_errors=per_view_errors,
            rms=float(data["reprojection_error_rms"]),
            quality_gate_passed=quality_gate_passed,
            image_size=image_size,
        )

    @staticmethod
    def save_hand_eye(path: Path, result: HandEyeCalibrationResult) -> None:
        """Persist a hand-eye calibration result to a JSON file.

        Writes a JSON document with the following keys:

        - ``schema_version`` (int): Always ``1``.
        - ``calibration_date`` (str): UTC ISO 8601 timestamp.
        - ``method`` (str): Name of the hand-eye solver used.
        - ``num_poses`` (int): Number of pose pairs used for calibration.
        - ``R_cam2gripper`` (list[list[float]]): 3×3 rotation matrix.
        - ``t_cam2gripper`` (list[float]): Flat 3-element translation vector.

        Args:
            path: Destination file path.  Parent directory must exist.
            result: The hand-eye calibration result to serialise.
        """
        data = {
            "schema_version": _SCHEMA_VERSION,
            "calibration_date": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "method": result.method,
            "num_poses": int(result.num_poses),
            "R_cam2gripper": result.R_cam2gripper.tolist(),
            "t_cam2gripper": result.t_cam2gripper.flatten().tolist(),
        }
        path = Path(path)
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    @staticmethod
    def load_hand_eye(path: Path) -> HandEyeCalibrationResult:
        """Load a hand-eye calibration result from a JSON file.

        Args:
            path: Path to the JSON file produced by :meth:`save_hand_eye`.

        Returns:
            HandEyeCalibrationResult: The deserialised result with all fields
            reconstructed faithfully from disk.

        Raises:
            AssertionError: If the JSON file has an unexpected ``schema_version``.
        """
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        assert data["schema_version"] == _SCHEMA_VERSION, (
            f"Expected schema_version={_SCHEMA_VERSION}, "
            f"got {data['schema_version']}"
        )

        R = np.array(data["R_cam2gripper"], dtype=np.float64)
        # Stored as a flat list; reconstruct as (3, 1) column vector
        t = np.array(data["t_cam2gripper"], dtype=np.float64).reshape(3, 1)

        return HandEyeCalibrationResult(
            R_cam2gripper=R,
            t_cam2gripper=t,
            method=str(data["method"]),
            num_poses=int(data["num_poses"]),
        )
