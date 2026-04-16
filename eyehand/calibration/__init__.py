"""eyehand.calibration — Camera and hand-eye calibration pipeline.

Public API:

- Intrinsic calibration: :class:`IntrinsicCalibrator`, :class:`IntrinsicCalibrationResult`
- Hand-eye calibration: :class:`HandEyeCalibrator`, :class:`HandEyeCalibrationResult`,
  :class:`PoseCollector`
- Persistence: :class:`CalibrationStore`
- Verification: :class:`TouchTestVerifier`, :class:`VerificationResult`
"""

from eyehand.calibration.hand_eye import (
    HandEyeCalibrationResult,
    HandEyeCalibrator,
    PoseCollector,
)
from eyehand.calibration.intrinsics import (
    IntrinsicCalibrationResult,
    IntrinsicCalibrator,
)
from eyehand.calibration.store import CalibrationStore
from eyehand.calibration.verification import TouchTestVerifier, VerificationResult

__all__ = [
    "IntrinsicCalibrator",
    "IntrinsicCalibrationResult",
    "HandEyeCalibrator",
    "HandEyeCalibrationResult",
    "PoseCollector",
    "CalibrationStore",
    "TouchTestVerifier",
    "VerificationResult",
]
