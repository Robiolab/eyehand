"""ChArUco board detection using the OpenCV 4.7+ CharucoDetector API.

This module provides :class:`CharucoDetector` for detecting ChArUco boards in
grayscale camera frames, and :class:`CharucoDetectionResult` for communicating
the results of a detection attempt.

The implementation uses the modern API exclusively:
- ``cv2.aruco.CharucoDetector.detectBoard``
- ``cv2.aruco.CharucoBoard.matchImagePoints``
- ``cv2.solvePnP``

All pre-4.7 legacy ArUco API calls are intentionally absent from this module.

Example::

    import cv2
    import numpy as np
    from eyehand.detection.charuco import CharucoDetector
    from eyehand.interfaces.camera import Intrinsics

    detector = CharucoDetector(squares_x=5, squares_y=7,
                               square_length=0.04, marker_length=0.03)
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    result = detector.detect(gray)
    if result.corners is not None:
        print(f"Detected {len(result.corners)} corners")
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import cv2.aruco
import numpy as np
from scipy.spatial.transform import Rotation

from eyehand.interfaces.camera import Intrinsics
from eyehand.transforms.types import Pose


@dataclass
class CharucoDetectionResult:
    """Result from a single ChArUco board detection attempt.

    All array fields use ``None`` when the corresponding feature was not
    detected.

    Args:
        corners: Detected ChArUco corner positions in image coordinates.
            Shape ``(N, 1, 2)`` float32, or ``None`` if no corners found.
        ids: Integer IDs of the detected ChArUco corners.
            Shape ``(N, 1)`` int32, or ``None`` if no corners found.
        marker_corners: Detected ArUco marker corner positions.
            Each element has shape ``(1, 4, 2)`` float32.  May be ``None``.
        marker_ids: Integer IDs of the detected ArUco markers.
            Shape ``(M, 1)`` int32, or ``None`` if no markers found.
        pose: 6DOF board pose estimated via solvePnP, or ``None`` if
            insufficient corners were detected or intrinsics were not provided.
    """

    corners: np.ndarray | None
    ids: np.ndarray | None
    marker_corners: np.ndarray | None
    marker_ids: np.ndarray | None
    pose: Pose | None


class CharucoDetector:
    """Detect ChArUco board corners and estimate board pose in camera frames.

    Constructs the ChArUco board model and wraps ``cv2.aruco.CharucoDetector``
    for corner detection.  Optionally computes a 6DOF pose estimate via
    ``solvePnP`` when camera intrinsics are provided.

    Args:
        squares_x: Number of chessboard squares along the X axis.
        squares_y: Number of chessboard squares along the Y axis.
        square_length: Side length of a single chessboard square in metres.
        marker_length: Side length of an ArUco marker in metres.
        dictionary_id: OpenCV ArUco dictionary ID.
            Defaults to ``cv2.aruco.DICT_6X6_250``.

    Example::

        from eyehand.detection.charuco import CharucoDetector
        from eyehand.interfaces.camera import Intrinsics
        import numpy as np

        detector = CharucoDetector(
            squares_x=5, squares_y=7,
            square_length=0.04, marker_length=0.03,
        )
        gray = np.zeros((480, 640), dtype=np.uint8)
        result = detector.detect(gray)
        # result.corners is None for a blank image
    """

    def __init__(
        self,
        squares_x: int,
        squares_y: int,
        square_length: float,
        marker_length: float,
        dictionary_id: int = cv2.aruco.DICT_6X6_250,
    ) -> None:
        """Initialise the detector by building the board and detector objects.

        Creates the ArUco dictionary, ChArUco board, and the
        ``cv2.aruco.CharucoDetector`` with refined marker detection enabled.

        Args:
            squares_x: Number of squares along the X axis.
            squares_y: Number of squares along the Y axis.
            square_length: Size of each chessboard square in metres.
            marker_length: Size of each ArUco marker in metres.
            dictionary_id: ArUco dictionary identifier.
        """
        dictionary = cv2.aruco.getPredefinedDictionary(dictionary_id)
        board = cv2.aruco.CharucoBoard(
            (squares_x, squares_y),
            square_length,
            marker_length,
            dictionary,
        )
        charuco_params = cv2.aruco.CharucoParameters()
        charuco_params.tryRefineMarkers = True
        detector_params = cv2.aruco.DetectorParameters()

        self._board = board
        self._detector = cv2.aruco.CharucoDetector(
            board, charuco_params, detector_params
        )

    @property
    def board(self) -> cv2.aruco.CharucoBoard:
        """Return the underlying ChArUco board model.

        Provides access to the board for ``generateImage()`` calls (in tests
        and calibration) and for ``matchImagePoints()`` during pose estimation.

        Returns:
            cv2.aruco.CharucoBoard: The board used for detection and
            ``generateImage`` / ``matchImagePoints`` calls.
        """
        return self._board

    def detect(
        self,
        gray: np.ndarray,
        intrinsics: Intrinsics | None = None,
    ) -> CharucoDetectionResult:
        """Detect ChArUco corners in a grayscale image and optionally estimate pose.

        Uses ``cv2.aruco.CharucoDetector.detectBoard`` (4.7+ API).  When
        ``intrinsics`` are supplied and at least 4 corners are found, computes
        a 6DOF pose via ``board.matchImagePoints`` + ``cv2.solvePnP`` and
        converts the result to a :class:`~eyehand.transforms.types.Pose` with
        xyzw quaternion convention.

        Args:
            gray: Grayscale image as a ``(H, W)`` uint8 numpy array.
            intrinsics: Camera intrinsic parameters.  When provided and at least
                4 corners are detected, a 6DOF pose is estimated via solvePnP.
                If ``None``, pose estimation is skipped.

        Returns:
            CharucoDetectionResult: Detection result with corner positions, IDs,
            and optional pose.  Corner fields are ``None`` when no board is
            visible; this is not an error.
        """
        charuco_corners, charuco_ids, marker_corners, marker_ids = (
            self._detector.detectBoard(gray)
        )

        # Normalise: treat empty arrays as None for a clean API contract
        if charuco_ids is None or len(charuco_ids) == 0:
            charuco_corners = None
            charuco_ids = None

        pose: Pose | None = None

        if (
            intrinsics is not None
            and charuco_corners is not None
            and charuco_ids is not None
            and len(charuco_ids) >= 4
        ):
            obj_pts, img_pts = self._board.matchImagePoints(
                charuco_corners, charuco_ids
            )
            success, rvec, tvec = cv2.solvePnP(
                obj_pts,
                img_pts,
                intrinsics.matrix,
                intrinsics.dist_coeffs,
            )
            if success:
                R, _ = cv2.Rodrigues(rvec)
                quat_xyzw = Rotation.from_matrix(R).as_quat()  # xyzw (scipy default)
                pose = Pose(
                    position=tvec.flatten(),
                    quaternion=quat_xyzw,
                )

        return CharucoDetectionResult(
            corners=charuco_corners,
            ids=charuco_ids,
            marker_corners=marker_corners if marker_corners is not None and len(marker_corners) > 0 else None,
            marker_ids=marker_ids if marker_ids is not None and len(marker_ids) > 0 else None,
            pose=pose,
        )
