"""AprilTag detection with 6DOF pose estimation, multi-tag fusion, and ambiguity warnings.

This module provides :class:`AprilTagDetector` for detecting AprilTags in
grayscale camera frames and estimating their 6DOF pose in camera coordinates.

Key capabilities:

- Single-tag detection via ``pupil_apriltags`` with IPPE_SQUARE-based pose
- Planar ambiguity detection: emits ``UserWarning`` when two solutions are
  nearly equally plausible (tag is too small or far away)
- Multi-tag pose fusion via ``cv2.solvePnP`` on aggregated world corners

Example::

    import numpy as np
    from eyehand.detection.apriltag import AprilTagDetector
    from eyehand.interfaces.camera import Intrinsics

    intrinsics = Intrinsics(fx=600.0, fy=600.0, cx=320.0, cy=240.0)
    detector = AprilTagDetector(tag_size=0.1)
    gray = np.zeros((480, 640), dtype=np.uint8)
    results = detector.detect(gray, intrinsics)
    # results is [] for a blank image
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import cv2
import numpy as np
import pupil_apriltags
from scipy.spatial.transform import Rotation

from eyehand.interfaces.camera import Intrinsics
from eyehand.transforms.types import Pose


@dataclass
class AprilTagResult:
    """Result from a single AprilTag detection.

    Args:
        tag_id: Integer identifier of the detected tag.
        pose: 6DOF pose of the tag in camera coordinates.  Uses xyzw quaternion
            convention (scipy standard).
        pose_err: Reprojection error from ``pupil_apriltags`` pose estimator.
        corners: Detected image-plane corner positions, shape ``(4, 2)`` float64.
        is_ambiguous: ``True`` when the IPPE_SQUARE reprojection error ratio
            between the two candidate solutions is below the threshold,
            indicating the pose is geometrically unreliable.
    """

    tag_id: int
    pose: Pose
    pose_err: float
    corners: np.ndarray  # shape (4, 2)
    is_ambiguous: bool


class AprilTagDetector:
    """Detect AprilTags in a grayscale image and estimate 6DOF pose.

    Uses ``pupil_apriltags.Detector`` for tag detection and
    ``cv2.solvePnPGeneric`` with ``SOLVEPNP_IPPE_SQUARE`` for planar ambiguity
    detection.  Multi-tag pose fusion is available via :meth:`fuse_poses`.

    Args:
        tag_size: Physical side length of the AprilTag in metres.
        families: Tag family string passed to ``pupil_apriltags``.
            Defaults to ``"tag36h11"``.
        nthreads: Number of detector threads.  Defaults to ``1``.
        quad_decimate: Image decimation factor for faster detection.
            Defaults to ``1.0`` (no decimation).
        ambiguity_ratio_threshold: IPPE_SQUARE reprojection error ratio below
            which the pose is considered ambiguous.  A ratio close to 1.0 means
            both solutions are equally good.  Defaults to ``4.0``.

    Example::

        from eyehand.detection.apriltag import AprilTagDetector
        from eyehand.interfaces.camera import Intrinsics
        import numpy as np

        intrinsics = Intrinsics(fx=600.0, fy=600.0, cx=320.0, cy=240.0)
        detector = AprilTagDetector(tag_size=0.1)
        gray = np.zeros((480, 640), dtype=np.uint8)
        results = detector.detect(gray, intrinsics)
    """

    def __init__(
        self,
        tag_size: float,
        families: str = "tag36h11",
        nthreads: int = 1,
        quad_decimate: float = 1.0,
        ambiguity_ratio_threshold: float = 4.0,
    ) -> None:
        """Initialise the detector.

        Args:
            tag_size: Physical side length of the AprilTag in metres.
            families: AprilTag family string.
            nthreads: Number of detector threads.
            quad_decimate: Decimation factor for quad detection.
            ambiguity_ratio_threshold: Reprojection error ratio threshold for
                ambiguity flagging.
        """
        self._tag_size = tag_size
        self._ambiguity_ratio_threshold = ambiguity_ratio_threshold
        self._detector = pupil_apriltags.Detector(
            families=families,
            nthreads=nthreads,
            quad_decimate=quad_decimate,
            quad_sigma=0.0,
            refine_edges=1,
            decode_sharpening=0.25,
        )
        # Half-size local tag corners in tag frame (x right, y up, z out of tag):
        # Order: top-left, top-right, bottom-right, bottom-left
        h = tag_size / 2.0
        self._tag_corners_local = np.array(
            [[-h, h, 0.0], [h, h, 0.0], [h, -h, 0.0], [-h, -h, 0.0]],
            dtype=np.float64,
        )

    def detect(
        self,
        gray: np.ndarray,
        intrinsics: Intrinsics,
    ) -> list[AprilTagResult]:
        """Detect AprilTags in a grayscale frame and estimate their poses.

        For each detected tag, computes the 6DOF pose via IPPE_SQUARE and
        checks for planar ambiguity.  Emits a ``UserWarning`` when a tag is
        ambiguous.

        Args:
            gray: Grayscale image as a ``(H, W)`` uint8 numpy array.
            intrinsics: Camera intrinsic parameters used for pose estimation.

        Returns:
            list[AprilTagResult]: One entry per detected tag, ordered by
            detection order from ``pupil_apriltags``.  Empty list if no tags
            are visible.
        """
        raw_detections = self._detector.detect(
            gray,
            estimate_tag_pose=True,
            camera_params=(intrinsics.fx, intrinsics.fy, intrinsics.cx, intrinsics.cy),
            tag_size=self._tag_size,
        )

        results: list[AprilTagResult] = []
        for det in raw_detections:
            img_corners = det.corners.astype(np.float64)

            # Run IPPE_SQUARE for a geometrically principled single-tag pose
            # and to obtain both candidate solutions for ambiguity detection.
            retval, rvecs, tvecs, reproj_errors = cv2.solvePnPGeneric(
                self._tag_corners_local,
                img_corners,
                intrinsics.matrix,
                intrinsics.dist_coeffs,
                flags=cv2.SOLVEPNP_IPPE_SQUARE,
            )

            # Use the best (lowest-error) IPPE_SQUARE solution as the pose.
            R_best, _ = cv2.Rodrigues(rvecs[0])
            quat_xyzw = Rotation.from_matrix(R_best).as_quat()
            t_best = tvecs[0].flatten()
            pose = Pose(position=t_best, quaternion=quat_xyzw)

            # Ambiguity check: ratio of second-best to best reprojection error.
            is_ambiguous = False
            if retval == 2:
                err0 = float(reproj_errors[0][0])
                err1 = float(reproj_errors[1][0])
                if err0 > 0.0:
                    ratio = err1 / err0
                    if ratio < self._ambiguity_ratio_threshold:
                        is_ambiguous = True
                        warnings.warn(
                            f"AprilTag id={det.tag_id} pose is ambiguous "
                            f"(err ratio {ratio:.2f} < {self._ambiguity_ratio_threshold}). "
                            "Tag may be too small or far away.",
                            UserWarning,
                            stacklevel=2,
                        )

            results.append(
                AprilTagResult(
                    tag_id=det.tag_id,
                    pose=pose,
                    pose_err=float(det.pose_err) if det.pose_err is not None else 0.0,
                    corners=img_corners,
                    is_ambiguous=is_ambiguous,
                )
            )

        return results

    def fuse_poses(
        self,
        results: list[AprilTagResult],
        tag_world_poses: dict[int, np.ndarray],
        intrinsics: Intrinsics,
    ) -> Pose | None:
        """Fuse multiple tag detections into a single camera pose via solvePnP.

        Aggregates the 3D world-frame corners from all tags whose IDs appear in
        ``tag_world_poses``, together with their corresponding image-plane
        detections, and passes them as a single batch to ``cv2.solvePnP``.
        This jointly constrains the camera pose across all visible tags, giving
        a more accurate result than any single-tag estimate.

        Args:
            results: List of :class:`AprilTagResult` from :meth:`detect`.
            tag_world_poses: Mapping from tag ID to ``(4, 4)`` homogeneous
                transform matrix describing the tag's pose in the world frame.
            intrinsics: Camera intrinsic parameters.

        Returns:
            Pose | None: Fused camera pose in world coordinates, or ``None``
            if no results match any entry in ``tag_world_poses`` or if
            ``cv2.solvePnP`` fails to converge.
        """
        obj_pts_list: list[np.ndarray] = []
        img_pts_list: list[np.ndarray] = []

        for result in results:
            if result.tag_id not in tag_world_poses:
                continue
            T = tag_world_poses[result.tag_id]  # (4, 4) world pose of this tag
            R_w = T[:3, :3]
            t_w = T[:3, 3]
            # Transform local tag corners to world frame
            corners_world = (R_w @ self._tag_corners_local.T).T + t_w
            obj_pts_list.append(corners_world)
            img_pts_list.append(result.corners)

        if not obj_pts_list:
            return None

        obj_pts = np.vstack(obj_pts_list).astype(np.float64)
        img_pts = np.vstack(img_pts_list).astype(np.float64)

        success, rvec, tvec = cv2.solvePnP(
            obj_pts,
            img_pts,
            intrinsics.matrix,
            intrinsics.dist_coeffs,
        )
        if not success:
            return None

        R_fused, _ = cv2.Rodrigues(rvec)
        quat_xyzw = Rotation.from_matrix(R_fused).as_quat()
        return Pose(position=tvec.flatten(), quaternion=quat_xyzw)
