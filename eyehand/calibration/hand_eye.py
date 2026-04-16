"""Hand-eye calibration types, PoseCollector, and HandEyeCalibrator.

This module provides three public components:

- :class:`HandEyeCalibrationResult` — result dataclass for a hand-eye solve.
- :class:`PoseCollector` — collects gripper pose samples with near-identity
  rejection and per-axis rotation coverage tracking.
- :class:`HandEyeCalibrator` — wraps ``cv2.calibrateHandEye`` with PARK
  (default) and optional ANDREFF cross-check.

Example::

    from eyehand.calibration.hand_eye import HandEyeCalibrator, PoseCollector
    import numpy as np

    collector = PoseCollector()
    # ... add gripper poses during robot motion ...
    if collector.is_ready():
        calibrator = HandEyeCalibrator()
        result = calibrator.calibrate(
            R_gripper2base, t_gripper2base,
            R_target2cam, t_target2cam,
        )
        print(result.R_cam2gripper)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.spatial.transform import Rotation


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_MIN_POSES: int = 15
_COVERAGE_DEG: float = 30.0
_NEAR_IDENTITY_DEG: float = 5.0


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------


@dataclass
class HandEyeCalibrationResult:
    """Result of a hand-eye calibration run.

    Encodes the rigid transformation from camera to gripper frame as a rotation
    matrix and translation vector.

    Args:
        R_cam2gripper: 3×3 rotation matrix from camera to gripper frame.
        t_cam2gripper: 3×1 translation vector from camera to gripper frame,
            in the same units as the calibration board geometry (typically
            metres).
        method: Name of the hand-eye solver used (e.g. ``"PARK"``,
            ``"ANDREFF"``).
        num_poses: Number of robot–camera pose pairs used for calibration.
        discrepancy_deg: Rotation discrepancy (degrees) between PARK and
            ANDREFF solvers when ``cross_check=True``; ``None`` otherwise.
    """

    R_cam2gripper: np.ndarray  # shape (3, 3)
    t_cam2gripper: np.ndarray  # shape (3, 1)
    method: str
    num_poses: int
    discrepancy_deg: float | None = None


# ---------------------------------------------------------------------------
# PoseCollector
# ---------------------------------------------------------------------------


class PoseCollector:
    """Collect robot gripper pose samples for hand-eye calibration.

    Near-identity rejection ensures that consecutive poses differ by at least
    :data:`_NEAR_IDENTITY_DEG` (5 °) in rotation, preventing degenerate
    AX=XB systems caused by redundant measurements.

    Per-axis coverage tracking reports how many degrees of rotation each
    principal axis has seen across the collected samples. At least 30 ° per
    axis AND at least 15 accepted poses are required before
    :meth:`is_ready` returns ``True``.

    Example::

        collector = PoseCollector()
        while not collector.is_ready():
            T = robot.get_gripper_pose()  # 4x4 numpy array
            accepted = collector.add(T)
            if not accepted:
                print("Pose too similar to previous — move the robot more.")
        print(collector.coverage_report())
    """

    def __init__(self) -> None:
        """Initialise an empty collector."""
        self._poses: list[np.ndarray] = []
        self._rotations: list[Rotation] = []

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def add(self, gripper_pose_matrix: np.ndarray) -> bool:
        """Add a 4×4 gripper pose matrix to the collection.

        The pose is rejected if its rotation is fewer than
        :data:`_NEAR_IDENTITY_DEG` (5 °) from the previously accepted pose.

        Args:
            gripper_pose_matrix: A ``(4, 4)`` homogeneous transform representing
                the gripper pose in the robot base frame.

        Returns:
            ``True`` if the pose was accepted and stored; ``False`` if it was
            rejected as near-identical to the most recently accepted pose.
        """
        R = Rotation.from_matrix(gripper_pose_matrix[:3, :3])

        if self._rotations:
            # Relative rotation from last accepted pose to this one.
            rel = R * self._rotations[-1].inv()
            angle_deg = float(np.degrees(np.linalg.norm(rel.as_rotvec())))
            if angle_deg < _NEAR_IDENTITY_DEG:
                return False

        self._rotations.append(R)
        self._poses.append(gripper_pose_matrix)
        return True

    def coverage_report(self) -> dict[str, float]:
        """Return per-axis rotation coverage in degrees.

        Coverage is measured as the maximum absolute rotvec component seen
        across all accepted poses for each principal axis (x, y, z).  This
        is a conservative lower-bound estimate of how much each axis has been
        exercised.

        Returns:
            A dict with keys ``'x'``, ``'y'``, ``'z'`` mapping to ``float``
            coverage values in degrees.  Returns zeros on all axes if no poses
            have been collected.
        """
        if not self._rotations:
            return {"x": 0.0, "y": 0.0, "z": 0.0}

        # Stack rotvecs as (N, 3) array; each column is one axis component.
        rotvecs = np.stack([r.as_rotvec() for r in self._rotations], axis=0)  # (N, 3)
        max_abs_rad = np.max(np.abs(rotvecs), axis=0)  # (3,)
        max_abs_deg = np.degrees(max_abs_rad)

        return {
            "x": float(max_abs_deg[0]),
            "y": float(max_abs_deg[1]),
            "z": float(max_abs_deg[2]),
        }

    def is_ready(self) -> bool:
        """Return ``True`` when enough diverse poses have been collected.

        Requires:

        - At least :data:`_MIN_POSES` (15) accepted poses, AND
        - Per-axis rotation coverage >= :data:`_COVERAGE_DEG` (30 °) for
          **all three** principal axes.

        Returns:
            ``True`` if the collection satisfies both criteria; ``False``
            otherwise.
        """
        if len(self._rotations) < _MIN_POSES:
            return False

        report = self.coverage_report()
        return all(v >= _COVERAGE_DEG for v in report.values())

    @property
    def poses(self) -> list[np.ndarray]:
        """Return a shallow copy of the list of accepted 4×4 pose matrices."""
        return list(self._poses)

    def __len__(self) -> int:
        """Return the number of accepted poses."""
        return len(self._rotations)


# ---------------------------------------------------------------------------
# HandEyeCalibrator
# ---------------------------------------------------------------------------


class HandEyeCalibrator:
    """Compute the hand-eye transform from collected pose pairs.

    Uses ``cv2.calibrateHandEye`` with the PARK solver by default.  An
    optional ANDREFF cross-check can be requested to validate result quality
    by comparing the two solutions and reporting their rotation discrepancy.

    Example::

        calibrator = HandEyeCalibrator()
        result = calibrator.calibrate(
            R_gripper2base, t_gripper2base,
            R_target2cam,   t_target2cam,
            cross_check=True,
        )
        if result.discrepancy_deg < 1.0:
            store.save_hand_eye(path, result)
    """

    def calibrate(
        self,
        R_gripper2base: list[np.ndarray],
        t_gripper2base: list[np.ndarray],
        R_target2cam: list[np.ndarray],
        t_target2cam: list[np.ndarray],
        cross_check: bool = False,
    ) -> HandEyeCalibrationResult:
        """Compute the hand-eye calibration using the PARK solver.

        Solves the AX = XB equation to find the rigid transform
        (``R_cam2gripper``, ``t_cam2gripper``) between the camera and the
        robot gripper.

        Args:
            R_gripper2base: List of ``(3, 3)`` rotation matrices transforming
                gripper to robot base frame.
            t_gripper2base: List of ``(3, 1)`` translation vectors from
                gripper to robot base frame.
            R_target2cam: List of ``(3, 3)`` rotation matrices transforming
                calibration target to camera frame.
            t_target2cam: List of ``(3, 1)`` translation vectors from
                calibration target to camera frame.
            cross_check: If ``True``, also run the ANDREFF solver and compute
                the rotation discrepancy between PARK and ANDREFF results.
                The ``discrepancy_deg`` field of the returned result will be
                populated.

        Returns:
            :class:`HandEyeCalibrationResult` with the PARK solution.
            ``discrepancy_deg`` is ``None`` unless ``cross_check=True``.
        """
        # Primary solve: PARK
        R_park, t_park = cv2.calibrateHandEye(
            R_gripper2base,
            t_gripper2base,
            R_target2cam,
            t_target2cam,
            method=cv2.CALIB_HAND_EYE_PARK,
        )

        discrepancy_deg: float | None = None

        if cross_check:
            R_andreff, _t_andreff = cv2.calibrateHandEye(
                R_gripper2base,
                t_gripper2base,
                R_target2cam,
                t_target2cam,
                method=cv2.CALIB_HAND_EYE_ANDREFF,
            )
            # Rotation discrepancy between the two solvers.
            R_diff = Rotation.from_matrix(R_andreff) * Rotation.from_matrix(R_park).inv()
            discrepancy_deg = float(np.degrees(np.linalg.norm(R_diff.as_rotvec())))

        return HandEyeCalibrationResult(
            R_cam2gripper=R_park,
            t_cam2gripper=t_park,
            method="PARK",
            num_poses=len(R_gripper2base),
            discrepancy_deg=discrepancy_deg,
        )
