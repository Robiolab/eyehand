"""WorkspaceLocalizer: eye-in-hand pipeline for base-frame tag localization.

This module provides :class:`WorkspaceLocalizer`, the capstone class of the
eyehand library.  Given a camera frame and the robot end-effector's current FK
pose, it returns the detected AprilTag positions expressed in the robot base
frame.

The localization chain is:

    T_tag_in_base = T_ee_in_base @ T_cam_in_ee @ T_tag_in_cam

where:

- ``T_ee_in_base`` is provided as the FK pose argument (``fk_pose``).
- ``T_cam_in_ee`` is pre-computed from the hand-eye calibration result.
- ``T_tag_in_cam`` is produced by :class:`~eyehand.detection.apriltag.AprilTagDetector`.

Example::

    from eyehand.localization import WorkspaceLocalizer
    from eyehand.calibration.hand_eye import HandEyeCalibrationResult
    from eyehand.detection.apriltag import AprilTagDetector
    from eyehand.interfaces.camera import Intrinsics

    localizer = WorkspaceLocalizer(
        hand_eye=hand_eye_result,
        detector=AprilTagDetector(tag_size=0.1),
        intrinsics=intrinsics,
    )
    result = localizer.localize(frame, fk_pose)
    for tag_id, pose_in_base in result.tag_poses.items():
        print(f"Tag {tag_id}: {pose_in_base.position}")
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from eyehand.calibration.hand_eye import HandEyeCalibrationResult
from eyehand.detection.apriltag import AprilTagDetector
from eyehand.interfaces.camera import Frame, Intrinsics
from eyehand.transforms.types import Pose
from eyehand.transforms.utils import matrix_to_pose, pose_to_matrix


@dataclass
class LocalizationResult:
    """Result of a single :meth:`WorkspaceLocalizer.localize` call.

    Contains the base-frame poses of all detected AprilTags and the list of
    tag IDs whose pose estimates are geometrically unreliable (ambiguous).

    Args:
        tag_poses: Mapping from AprilTag ID to the tag's :class:`~eyehand.transforms.types.Pose`
            expressed in the robot base frame.  Empty dict when no tags are
            detected.
        ambiguous_ids: Tag IDs for which the IPPE_SQUARE pose solver produced
            two equally plausible solutions.  Callers should treat poses for
            these IDs with caution or filter them out entirely.

    Example::

        result = localizer.localize(frame, fk_pose)
        reliable_poses = {
            k: v for k, v in result.tag_poses.items()
            if k not in result.ambiguous_ids
        }
    """

    tag_poses: dict[int, Pose] = field(default_factory=dict)
    ambiguous_ids: list[int] = field(default_factory=list)


class WorkspaceLocalizer:
    """Compose detection, hand-eye calibration, and FK to localise tags in base frame.

    This is the primary user-facing class for the eyehand localization pipeline.
    It accepts a camera frame and the current end-effector FK pose and returns
    the positions of all detected AprilTags in the robot base frame.

    The transform chain applied on each :meth:`localize` call is::

        T_tag_in_base = T_ee_in_base @ T_cam_in_ee @ T_tag_in_cam

    ``T_cam_in_ee`` is pre-computed once at construction from the hand-eye
    calibration result.  ``T_ee_in_base`` is provided at each call as
    ``fk_pose``, which must express the end-effector **in** the base frame
    (i.e. the forward kinematics transform from base to EE).

    Args:
        hand_eye: Result of a hand-eye calibration run.  Provides the rigid
            transform from camera to gripper/end-effector frame.
        detector: An initialised :class:`~eyehand.detection.apriltag.AprilTagDetector`
            instance used to find tags in each frame.
        intrinsics: Camera intrinsic parameters passed to :meth:`~eyehand.detection.apriltag.AprilTagDetector.detect`.

    Example::

        localizer = WorkspaceLocalizer(
            hand_eye=calibration_result,
            detector=AprilTagDetector(tag_size=0.05),
            intrinsics=camera.get_intrinsics(),
        )
        result = localizer.localize(camera.capture(), robot.get_ee_pose())
    """

    def __init__(
        self,
        hand_eye: HandEyeCalibrationResult,
        detector: AprilTagDetector,
        intrinsics: Intrinsics,
    ) -> None:
        """Initialise the localizer and pre-compute the camera-in-EE transform.

        Pre-computes ``T_cam_in_ee`` as a 4×4 homogeneous matrix from the
        hand-eye calibration result.  The ``t_cam2gripper`` column vector is
        flattened via ``.flatten()`` because :class:`~eyehand.calibration.hand_eye.HandEyeCalibrationResult`
        stores it as shape ``(3, 1)``.

        Args:
            hand_eye: Completed hand-eye calibration result.
            detector: Initialised AprilTag detector.
            intrinsics: Camera intrinsic parameters.
        """
        self._detector = detector
        self._intrinsics = intrinsics

        # Pre-compute T_cam_in_ee once; shape (4, 4)
        T_cam_in_ee = np.eye(4, dtype=np.float64)
        T_cam_in_ee[:3, :3] = hand_eye.R_cam2gripper
        # t_cam2gripper is (3, 1) — must flatten to assign to (3,) slice
        T_cam_in_ee[:3, 3] = hand_eye.t_cam2gripper.flatten()
        self._T_cam_in_ee = T_cam_in_ee

    def localize(self, frame: Frame, fk_pose: Pose) -> LocalizationResult:
        """Detect AprilTags in *frame* and return their poses in the robot base frame.

        Converts the RGB frame to grayscale, runs the AprilTag detector, then
        applies the full kinematic chain for each detected tag:

            T_tag_in_base = T_ee_in_base @ T_cam_in_ee @ T_tag_in_cam

        ``fk_pose`` must represent the end-effector expressed **in** the base
        frame (the standard forward kinematics result: ``T_ee_in_base``).

        Args:
            frame: Camera frame captured at the same instant as ``fk_pose``.
                The RGB channel is used for tag detection; depth is ignored.
            fk_pose: Current end-effector pose in the robot base frame
                (``T_ee_in_base``).  Provided by the robot's forward kinematics.

        Returns:
            :class:`LocalizationResult` with ``tag_poses`` mapping each
            detected tag ID to its base-frame :class:`~eyehand.transforms.types.Pose`,
            and ``ambiguous_ids`` listing any geometrically unreliable tag IDs.
            When no tags are detected, both collections are empty.
        """
        # Convert RGB -> grayscale for the detector
        gray = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2GRAY)

        # Run AprilTag detection
        detections = self._detector.detect(gray, self._intrinsics)

        tag_poses: dict[int, Pose] = {}
        ambiguous_ids: list[int] = []

        # Build T_ee_in_base from FK pose
        T_ee_in_base = pose_to_matrix(fk_pose)

        for det in detections:
            T_tag_in_cam = pose_to_matrix(det.pose)
            T_tag_in_base = T_ee_in_base @ self._T_cam_in_ee @ T_tag_in_cam
            tag_poses[det.tag_id] = matrix_to_pose(T_tag_in_base)

            if det.is_ambiguous:
                ambiguous_ids.append(det.tag_id)

        return LocalizationResult(tag_poses=tag_poses, ambiguous_ids=ambiguous_ids)
