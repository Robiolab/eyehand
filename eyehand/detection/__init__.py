"""Detection package for eyehand.

Provides ChArUco board detection (CharucoDetector) and AprilTag detection
with 6DOF pose estimation and multi-tag fusion (AprilTagDetector).

Example::

    from eyehand.detection import CharucoDetector, CharucoDetectionResult
    from eyehand.detection import AprilTagDetector, AprilTagResult
"""

from eyehand.detection.apriltag import AprilTagDetector, AprilTagResult
from eyehand.detection.charuco import CharucoDetectionResult, CharucoDetector

__all__ = [
    "CharucoDetector",
    "CharucoDetectionResult",
    "AprilTagDetector",
    "AprilTagResult",
]
