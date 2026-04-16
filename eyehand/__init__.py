"""eyehand: Eye-in-hand robot calibration and workspace localization.

Public API:
  Transforms:   Pose, pose_to_matrix, matrix_to_pose, compose, invert_transform,
                pose_from_euler, wxyz_to_xyzw, xyzw_to_wxyz, pose_from_wxyz, FrameRegistry
  Interfaces:   RobotInterface, CameraInterface, MockRobot, MockCamera, Frame, Intrinsics
  Detection:    CharucoDetector, CharucoDetectionResult, AprilTagDetector, AprilTagResult
  Calibration:  IntrinsicCalibrator, IntrinsicCalibrationResult,
                HandEyeCalibrator, HandEyeCalibrationResult, PoseCollector,
                CalibrationStore, TouchTestVerifier, VerificationResult
  Localization: WorkspaceLocalizer, LocalizationResult
"""

from eyehand.localization import LocalizationResult, WorkspaceLocalizer
from eyehand.calibration import (
    CalibrationStore,
    HandEyeCalibrationResult,
    HandEyeCalibrator,
    IntrinsicCalibrationResult,
    IntrinsicCalibrator,
    PoseCollector,
    TouchTestVerifier,
    VerificationResult,
)
from eyehand.detection import (
    AprilTagDetector,
    AprilTagResult,
    CharucoDetectionResult,
    CharucoDetector,
)
from eyehand.interfaces import (
    CameraInterface,
    Frame,
    Intrinsics,
    MockCamera,
    MockRobot,
    RobotInterface,
)
from eyehand.transforms import (
    FrameRegistry,
    Pose,
    compose,
    invert_transform,
    matrix_to_pose,
    pose_from_euler,
    pose_from_wxyz,
    pose_to_matrix,
    wxyz_to_xyzw,
    xyzw_to_wxyz,
)

__all__ = [
    # Transforms
    "Pose",
    "pose_to_matrix",
    "matrix_to_pose",
    "compose",
    "invert_transform",
    "pose_from_euler",
    "wxyz_to_xyzw",
    "xyzw_to_wxyz",
    "pose_from_wxyz",
    "FrameRegistry",
    # Interfaces
    "RobotInterface",
    "CameraInterface",
    "MockRobot",
    "MockCamera",
    "Frame",
    "Intrinsics",
    # Detection
    "CharucoDetector",
    "CharucoDetectionResult",
    "AprilTagDetector",
    "AprilTagResult",
    # Calibration
    "IntrinsicCalibrator",
    "IntrinsicCalibrationResult",
    "HandEyeCalibrator",
    "HandEyeCalibrationResult",
    "PoseCollector",
    "CalibrationStore",
    "TouchTestVerifier",
    "VerificationResult",
    # Localization
    "WorkspaceLocalizer",
    "LocalizationResult",
]
