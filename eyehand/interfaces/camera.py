"""Camera hardware interface for eyehand.

Defines :class:`Frame` and :class:`Intrinsics` data containers,
the :class:`CameraInterface` Protocol that all camera drivers must satisfy,
and :class:`MockCamera`, a lightweight test double that generates synthetic
frames without requiring physical hardware.

Example::

    from eyehand.interfaces.camera import MockCamera

    camera = MockCamera(height=480, width=640, depth=True)
    frame = camera.capture()
    intrinsics = camera.get_intrinsics()
    # frame.rgb.shape == (480, 640, 3)
    # frame.depth.shape == (480, 640)
    # intrinsics.fx == 500.0
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np


@dataclass
class Frame:
    """A single captured camera frame.

    Holds an RGB image and an optional depth map.  The RGB array uses
    ``uint8`` values in ``[0, 255]``; the depth map uses ``float32`` values
    in metres.

    Args:
        rgb: Shape ``(H, W, 3)`` uint8 array.  Red-Green-Blue image.
        depth: Shape ``(H, W)`` float32 array of per-pixel depth in metres,
            or ``None`` if depth is unavailable or disabled.

    Example::

        import numpy as np
        from eyehand.interfaces.camera import Frame

        frame = Frame(rgb=np.zeros((480, 640, 3), dtype=np.uint8), depth=None)
    """

    rgb: np.ndarray
    depth: np.ndarray | None = None


@dataclass
class Intrinsics:
    """Camera intrinsic parameters.

    Stores the pinhole camera model parameters and an optional distortion
    coefficient array.  Provides a convenience :attr:`matrix` property that
    constructs the 3×3 camera matrix ``K``.

    Args:
        fx: Horizontal focal length in pixels.
        fy: Vertical focal length in pixels.
        cx: Principal point x-coordinate in pixels.
        cy: Principal point y-coordinate in pixels.
        dist_coeffs: Lens distortion coefficients.  Accepts shapes
            ``(5,)``, ``(8,)``, or ``(14,)``.  Defaults to ``np.zeros(5)``.

    Example::

        from eyehand.interfaces.camera import Intrinsics

        K = Intrinsics(fx=500.0, fy=500.0, cx=320.0, cy=240.0)
        print(K.matrix)  # 3x3 numpy array
    """

    fx: float
    fy: float
    cx: float
    cy: float
    dist_coeffs: np.ndarray = field(default_factory=lambda: np.zeros(5, dtype=np.float64))

    @property
    def matrix(self) -> np.ndarray:
        """Return the 3×3 camera (intrinsic) matrix K.

        .. code-block:: text

            K = [[fx,  0, cx],
                 [ 0, fy, cy],
                 [ 0,  0,  1]]

        Returns:
            Shape ``(3, 3)`` float64 array representing the pinhole camera
            matrix.
        """
        return np.array(
            [
                [self.fx, 0.0, self.cx],
                [0.0, self.fy, self.cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )


@runtime_checkable
class CameraInterface(Protocol):
    """Protocol for camera frame capture and intrinsic parameter access.

    Any class that implements both :meth:`capture` and :meth:`get_intrinsics`
    satisfies this protocol via structural subtyping.  The protocol is
    :func:`~typing.runtime_checkable` so ``isinstance(obj, CameraInterface)``
    works at runtime.

    Example::

        class MyCamera:
            def capture(self) -> Frame: ...
            def get_intrinsics(self) -> Intrinsics: ...

        assert isinstance(MyCamera(), CameraInterface)
    """

    def capture(self) -> Frame:
        """Capture and return a single frame.

        Returns:
            Frame: The captured frame containing at minimum an RGB image.
        """
        ...

    def get_intrinsics(self) -> Intrinsics:
        """Return the camera's intrinsic parameters.

        Returns:
            Intrinsics: Camera intrinsic parameters including focal lengths,
            principal point, and distortion coefficients.
        """
        ...


class MockCamera:
    """Test double for :class:`CameraInterface`.

    Generates synthetic (zeroed) frames of a configurable size without
    requiring real hardware.  Satisfies :class:`CameraInterface` via
    structural subtyping (does not inherit from it).

    Accepts an optional ``rgb_frame`` argument so Phase 2 code can inject
    synthetic images with rendered ArUco tags for marker-detection tests.

    Args:
        height: Frame height in pixels.  Defaults to ``480``.
        width: Frame width in pixels.  Defaults to ``640``.
        intrinsics: Camera intrinsic parameters.  Defaults to a synthetic
            pinhole camera with ``fx=fy=500``, ``cx=width/2``, ``cy=height/2``.
        depth: If ``True``, :meth:`capture` returns a depth array of shape
            ``(height, width)`` float32.  Defaults to ``False``.
        rgb_frame: Optional custom RGB image to return from :meth:`capture`.
            Shape must match ``(height, width, 3)`` uint8.  If ``None``,
            returns a black (zero-filled) image.

    Example::

        from eyehand.interfaces.camera import MockCamera

        cam = MockCamera(height=240, width=320, depth=True)
        frame = cam.capture()
        # frame.rgb.shape == (240, 320, 3), frame.depth.shape == (240, 320)
    """

    def __init__(
        self,
        height: int = 480,
        width: int = 640,
        intrinsics: Intrinsics | None = None,
        depth: bool = False,
        rgb_frame: np.ndarray | None = None,
    ) -> None:
        """Initialise MockCamera with configurable image dimensions and options.

        Args:
            height: Frame height in pixels.
            width: Frame width in pixels.
            intrinsics: Override intrinsic parameters.  If ``None``, uses
                a synthetic camera model: ``fx=fy=500``, principal point at
                frame centre.
            depth: Enable depth map generation.  When ``True``, captured frames
                include a ``(height, width)`` float32 depth array.
            rgb_frame: Custom RGB image to inject.  If provided, must have
                shape ``(height, width, 3)`` and dtype ``uint8``.
        """
        self._height = height
        self._width = width
        self._depth = depth
        self._rgb_frame = rgb_frame

        if intrinsics is None:
            intrinsics = Intrinsics(
                fx=500.0,
                fy=500.0,
                cx=float(width) / 2.0,
                cy=float(height) / 2.0,
            )
        self._intrinsics = intrinsics

    def capture(self) -> Frame:
        """Capture and return a synthetic frame.

        Generates a black RGB image (or uses the injected ``rgb_frame``) and,
        if depth was enabled at construction, a zero-filled float32 depth map.

        Returns:
            Frame: Synthetic frame with shape ``(height, width, 3)`` uint8 RGB
            and optionally a ``(height, width)`` float32 depth map.
        """
        if self._rgb_frame is not None:
            rgb = self._rgb_frame
        else:
            rgb = np.zeros((self._height, self._width, 3), dtype=np.uint8)

        depth: np.ndarray | None = None
        if self._depth:
            depth = np.zeros((self._height, self._width), dtype=np.float32)

        return Frame(rgb=rgb, depth=depth)

    def get_intrinsics(self) -> Intrinsics:
        """Return the configured (or default synthetic) camera intrinsics.

        Returns:
            Intrinsics: Camera intrinsic parameters.
        """
        return self._intrinsics
