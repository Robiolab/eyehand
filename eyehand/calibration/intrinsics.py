"""Intrinsic camera calibration using ChArUco board images.

This module provides :class:`IntrinsicCalibrator` for computing camera intrinsic
parameters from a set of ChArUco board images, and
:class:`IntrinsicCalibrationResult` to carry the calibration output.

The calibrator uses the OpenCV ``calibrateCameraExtended`` API (not the legacy
``calibrateCamera``) to obtain per-view reprojection errors alongside the
standard camera matrix and distortion coefficients.

Example::

    from eyehand.calibration.intrinsics import IntrinsicCalibrator
    from eyehand.detection.charuco import CharucoDetector

    detector = CharucoDetector(
        squares_x=5, squares_y=7,
        square_length=0.04, marker_length=0.03,
    )
    calibrator = IntrinsicCalibrator()
    result = calibrator.calibrate(detector, gray_images)
    print(result.rms)
    print(result.quality_gate_passed)
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from eyehand.interfaces.camera import Intrinsics

_QUALITY_GATE_THRESHOLD_PX: float = 0.5
_MIN_VALID_VIEWS: int = 3
_MIN_CORNERS_PER_VIEW: int = 4


@dataclass
class IntrinsicCalibrationResult:
    """Result of an intrinsic camera calibration run.

    Args:
        intrinsics: Calibrated camera intrinsic parameters (focal lengths,
            principal point, distortion coefficients).
        per_view_errors: 1-D array of per-view root-mean-square reprojection
            errors, one entry per accepted calibration image.
        rms: Overall root-mean-square reprojection error across all views.
        quality_gate_passed: ``True`` when every per-view error is below the
            0.5 px quality threshold.
        image_size: ``(width, height)`` in pixels of the calibration images.
    """

    intrinsics: Intrinsics
    per_view_errors: np.ndarray  # shape (N,)
    rms: float
    quality_gate_passed: bool
    image_size: tuple[int, int]  # (width, height)


class IntrinsicCalibrator:
    """Estimate camera intrinsic parameters from ChArUco board images.

    Uses ``cv2.calibrateCameraExtended`` (not the legacy ``calibrateCamera``)
    to obtain per-view reprojection errors in addition to the standard camera
    matrix and distortion coefficients.

    A quality gate is applied automatically: calibration is considered
    successful only when *all* per-view reprojection errors are below 0.5 px.

    Example::

        calibrator = IntrinsicCalibrator()
        result = calibrator.calibrate(detector, gray_images)
        if result.quality_gate_passed:
            store.save_intrinsics(path, result)
    """

    def calibrate(
        self,
        detector,  # CharucoDetector – not type-annotated to avoid circular import
        gray_images: list[np.ndarray],
    ) -> IntrinsicCalibrationResult:
        """Calibrate camera intrinsics from a list of ChArUco board images.

        For each image, the detector finds ChArUco corners.  Views with fewer
        than 4 detected corners are silently skipped.  At least 3 valid views
        are required to produce a reliable calibration.

        The implementation uses ``cv2.calibrateCameraExtended`` which returns
        8 values including per-view reprojection errors as the final return
        value.

        Args:
            detector: A :class:`~eyehand.detection.charuco.CharucoDetector`
                instance used to find corners in each image.
            gray_images: List of ``(H, W)`` uint8 grayscale numpy arrays.

        Returns:
            IntrinsicCalibrationResult: Calibrated parameters with per-view
            errors and quality gate status.

        Raises:
            ValueError: If fewer than 3 valid views (>= 4 corners each) are
                found across all supplied images.
        """
        if not gray_images:
            raise ValueError(
                f"calibrate() requires at least {_MIN_VALID_VIEWS} valid views; "
                "received an empty image list."
            )

        h, w = gray_images[0].shape[:2]

        all_obj_pts: list[np.ndarray] = []
        all_img_pts: list[np.ndarray] = []

        for gray in gray_images:
            detection = detector.detect(gray)

            # Skip views where no corners or too few corners were detected.
            if detection.corners is None or detection.ids is None:
                continue
            if len(detection.ids) < _MIN_CORNERS_PER_VIEW:
                continue

            obj_pts, img_pts = detector.board.matchImagePoints(
                detection.corners, detection.ids
            )
            all_obj_pts.append(obj_pts)
            all_img_pts.append(img_pts)

        if len(all_obj_pts) < _MIN_VALID_VIEWS:
            raise ValueError(
                f"calibrate() requires at least {_MIN_VALID_VIEWS} valid views with "
                f">= {_MIN_CORNERS_PER_VIEW} corners each; only {len(all_obj_pts)} "
                "valid views were found."
            )

        # calibrateCameraExtended returns 8 values:
        # (rms, cam_matrix, dist_coeffs, rvecs, tvecs,
        #  std_intrinsics, std_extrinsics, per_view_errors)
        (
            rms,
            cam_matrix,
            dist_coeffs,
            _rvecs,
            _tvecs,
            _std_intrinsics,
            _std_extrinsics,
            per_view_errors,
        ) = cv2.calibrateCameraExtended(
            all_obj_pts,
            all_img_pts,
            (w, h),
            None,
            None,
        )

        intrinsics = Intrinsics(
            fx=float(cam_matrix[0, 0]),
            fy=float(cam_matrix[1, 1]),
            cx=float(cam_matrix[0, 2]),
            cy=float(cam_matrix[1, 2]),
            dist_coeffs=dist_coeffs.flatten(),
        )

        flat_errors = per_view_errors.flatten()
        quality_gate_passed = bool(np.all(flat_errors < _QUALITY_GATE_THRESHOLD_PX))

        return IntrinsicCalibrationResult(
            intrinsics=intrinsics,
            per_view_errors=flat_errors,
            rms=float(rms),
            quality_gate_passed=quality_gate_passed,
            image_size=(w, h),
        )
