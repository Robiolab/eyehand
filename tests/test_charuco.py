"""Tests for ChArUco board detection (DETECT-01).

Covers the CharucoDetector class in eyehand/detection/charuco.py using the
OpenCV 4.7+ CharucoDetector API exclusively.

All tests generate synthetic board images via board.generateImage() so that
no physical hardware or pre-recorded footage is required.
"""

from __future__ import annotations

import inspect

import cv2
import cv2.aruco
import numpy as np
import pytest

from eyehand.detection.charuco import CharucoDetectionResult, CharucoDetector
from eyehand.interfaces.camera import Intrinsics
from eyehand.transforms.types import Pose

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

SQUARES_X = 5
SQUARES_Y = 7
SQUARE_LEN = 0.04  # metres
MARKER_LEN = 0.03  # metres


@pytest.fixture(scope="module")
def detector() -> CharucoDetector:
    """A CharucoDetector configured with a standard 5x7 board."""
    return CharucoDetector(
        squares_x=SQUARES_X,
        squares_y=SQUARES_Y,
        square_length=SQUARE_LEN,
        marker_length=MARKER_LEN,
    )


@pytest.fixture(scope="module")
def board_gray(detector: CharucoDetector) -> np.ndarray:
    """Synthetic grayscale image of the board, large enough for detection."""
    img = detector.board.generateImage((800, 1120))
    # generateImage returns a grayscale image already
    return img


@pytest.fixture(scope="module")
def default_intrinsics() -> Intrinsics:
    """Synthetic pinhole intrinsics matching the board image dimensions."""
    return Intrinsics(fx=800.0, fy=800.0, cx=400.0, cy=560.0)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_detect_board_returns_corners(
    detector: CharucoDetector, board_gray: np.ndarray
) -> None:
    """Detect corners on a synthetic board image; result must be non-None.

    Given a camera frame containing a ChArUco board image, CharucoDetector
    returns a CharucoDetectionResult with:
    - corners: shape (N, 1, 2) — at least 1 corner
    - ids: shape (N, 1) — matching count to corners
    """
    result = detector.detect(board_gray)

    assert isinstance(result, CharucoDetectionResult)
    assert result.corners is not None, "Expected corners to be detected"
    assert result.ids is not None, "Expected corner IDs to be detected"
    assert result.corners.ndim == 3, f"Expected corners shape (N,1,2), got {result.corners.shape}"
    assert result.corners.shape[1] == 1
    assert result.corners.shape[2] == 2
    assert result.ids.ndim == 2, f"Expected ids shape (N,1), got {result.ids.shape}"
    assert result.ids.shape[1] == 1
    assert result.corners.shape[0] == result.ids.shape[0], (
        "corners and ids must have the same count"
    )


def test_detect_board_blank_image(detector: CharucoDetector) -> None:
    """Blank (black) image must return None corners/ids without crashing.

    When no board is visible, CharucoDetector.detect() must return a result
    with corners=None and ids=None — not raise an exception.
    """
    blank = np.zeros((480, 640), dtype=np.uint8)
    result = detector.detect(blank)

    assert isinstance(result, CharucoDetectionResult)
    assert result.corners is None, "Expected no corners on blank image"
    assert result.ids is None, "Expected no IDs on blank image"


def test_no_legacy_api() -> None:
    """charuco.py must not use any legacy ArUco API strings.

    Checks the source text of eyehand/detection/charuco.py for banned symbols.
    """
    import eyehand.detection.charuco as mod

    src = inspect.getsource(mod)
    banned = [
        "interpolateCornersCharuco",
        "estimatePoseCharucoBoard",
        "CharucoBoard_create",
    ]
    for symbol in banned:
        assert symbol not in src, (
            f"Legacy API symbol found in charuco.py: '{symbol}'"
        )

    # Also assert the modern API is present
    assert "detectBoard" in src, "Expected 'detectBoard' in charuco.py"


def test_detect_board_returns_pose_when_intrinsics_provided(
    detector: CharucoDetector,
    board_gray: np.ndarray,
    default_intrinsics: Intrinsics,
) -> None:
    """When intrinsics are provided and >= 4 corners detected, pose must be a Pose.

    The returned Pose must have:
    - position: shape (3,)
    - quaternion: shape (4,)
    """
    result = detector.detect(board_gray, intrinsics=default_intrinsics)

    assert isinstance(result, CharucoDetectionResult)
    assert result.pose is not None, (
        "Expected a Pose when intrinsics are provided and board is visible"
    )
    assert isinstance(result.pose, Pose)
    assert result.pose.position.shape == (3,), (
        f"Expected position shape (3,), got {result.pose.position.shape}"
    )
    assert result.pose.quaternion.shape == (4,), (
        f"Expected quaternion shape (4,), got {result.pose.quaternion.shape}"
    )


def test_detect_board_no_pose_without_sufficient_corners(
    detector: CharucoDetector,
) -> None:
    """Pose must be None when fewer than 4 corners are detected.

    Uses a blank image (0 corners) to ensure pose is None.
    """
    blank = np.zeros((480, 640), dtype=np.uint8)
    intrinsics = Intrinsics(fx=500.0, fy=500.0, cx=320.0, cy=240.0)
    result = detector.detect(blank, intrinsics=intrinsics)

    assert result.pose is None, (
        "Expected pose=None when insufficient corners are detected"
    )
