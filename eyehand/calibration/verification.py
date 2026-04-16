"""Touch-test verification for calibration accuracy.

This module defines :class:`VerificationResult` (the data container for a
verification run) and :class:`TouchTestVerifier`, which numerically validates
the full calibration pipeline (intrinsics + hand-eye) by comparing predicted
versus actual tag positions in the robot base frame.

The eye-in-hand transform chain used for verification is::

    T_tag_in_base = T_gripper_in_base @ T_cam_in_gripper @ T_tag_in_cam

A ``VerificationResult`` with near-zero errors indicates that the calibrated
transforms are internally consistent.

Example::

    import numpy as np
    from eyehand.calibration.verification import TouchTestVerifier

    verifier = TouchTestVerifier()
    result = verifier.verify(
        T_tag_in_cam=T_tag_in_cam,
        T_gripper_in_base=T_gripper_in_base,
        T_cam_in_gripper=T_cam_in_gripper,
        T_tag_in_base_expected=T_tag_in_base_expected,
    )
    print(f"Translation error: {result.translation_error_m * 1000:.1f} mm")
    print(f"Rotation error:    {result.rotation_error_deg:.2f} deg")
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation


@dataclass
class VerificationResult:
    """Result of a touch-test calibration verification.

    Measures how accurately the calibration predicts physical robot-object
    relationships by comparing expected vs. observed tag positions in the
    robot base frame.

    Attributes:
        translation_error_m: Euclidean translation error in metres between the
            predicted and observed tag position in the base frame.
        rotation_error_deg: Geodesic rotation error in degrees between the
            predicted and observed tag orientation in the base frame, computed
            as the magnitude of the relative rotation vector.
    """

    translation_error_m: float
    rotation_error_deg: float


class TouchTestVerifier:
    """Verify calibration accuracy using the eye-in-hand transform chain.

    Computes the numerical error between a predicted tag pose (derived from
    the calibrated transforms) and the expected tag pose (measured or known
    ground truth).  The transform chain is::

        T_tag_in_base = T_gripper_in_base @ T_cam_in_gripper @ T_tag_in_cam

    A result with ``translation_error_m < 0.005`` (5 mm) is considered
    excellent for most applications.  An error above 10 mm suggests a
    systematic issue such as incorrect board dimensions or frame confusion.

    Example::

        verifier = TouchTestVerifier()
        result = verifier.verify(
            T_tag_in_cam=T_tag_in_cam,
            T_gripper_in_base=T_gripper_in_base,
            T_cam_in_gripper=T_cam_in_gripper,
            T_tag_in_base_expected=T_tag_in_base_expected,
        )
    """

    def verify(
        self,
        T_tag_in_cam: np.ndarray,
        T_gripper_in_base: np.ndarray,
        T_cam_in_gripper: np.ndarray,
        T_tag_in_base_expected: np.ndarray,
    ) -> VerificationResult:
        """Compute translation and rotation error for one touch-test pose.

        Applies the eye-in-hand chain to obtain the *actual* tag pose in the
        base frame, then compares it against *expected* using the Euclidean
        norm for translation and the geodesic distance for rotation.

        The geodesic rotation error is computed as the magnitude of the
        rotation vector of ``R_actual * R_expected^{-1}``, converted to
        degrees.  This is the minimal angle between the two orientations and
        is always non-negative.

        Args:
            T_tag_in_cam: Shape ``(4, 4)`` homogeneous transform expressing the
                tag pose in the camera frame, typically the output of
                :class:`~eyehand.detection.charuco.CharucoDetector`.
            T_gripper_in_base: Shape ``(4, 4)`` homogeneous transform
                expressing the robot gripper (end-effector) pose in the base
                frame, from the robot's forward kinematics.
            T_cam_in_gripper: Shape ``(4, 4)`` homogeneous transform
                expressing the camera pose in the gripper frame, from
                hand-eye calibration output.
            T_tag_in_base_expected: Shape ``(4, 4)`` homogeneous transform of
                the expected (ground-truth) tag pose in the base frame.

        Returns:
            :class:`VerificationResult` with ``translation_error_m`` (metres)
            and ``rotation_error_deg`` (degrees).
        """
        # Compute actual tag pose via the eye-in-hand chain.
        T_tag_in_base_actual = T_gripper_in_base @ T_cam_in_gripper @ T_tag_in_cam

        # Translation error: Euclidean distance between position vectors.
        t_actual = T_tag_in_base_actual[:3, 3]
        t_expected = T_tag_in_base_expected[:3, 3]
        translation_error_m = float(np.linalg.norm(t_actual - t_expected))

        # Rotation error: geodesic distance via the relative rotation vector.
        R_actual = Rotation.from_matrix(T_tag_in_base_actual[:3, :3])
        R_expected = Rotation.from_matrix(T_tag_in_base_expected[:3, :3])
        relative_rotvec = (R_actual * R_expected.inv()).as_rotvec()
        rotation_error_deg = float(np.degrees(np.linalg.norm(relative_rotvec)))

        return VerificationResult(
            translation_error_m=translation_error_m,
            rotation_error_deg=rotation_error_deg,
        )
