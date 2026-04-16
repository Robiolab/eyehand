"""Tests for eyehand.interfaces — RobotInterface, CameraInterface, and mock implementations.

Covers IFACE-01 (robot protocol and mock), IFACE-02 (camera protocol, Frame, Intrinsics,
MockCamera), and IFACE-03 (mock imports, depth toggle, structural subtyping).
"""

from __future__ import annotations

import numpy as np
import pytest

from eyehand.transforms.types import Pose


# ---------------------------------------------------------------------------
# IFACE-01: RobotInterface and MockRobot
# ---------------------------------------------------------------------------


class TestRobotProtocol:
    """Tests for RobotInterface Protocol and MockRobot implementation."""

    def test_robot_protocol(self):
        """MockRobot satisfies RobotInterface at runtime (runtime_checkable)."""
        from eyehand.interfaces import MockRobot, RobotInterface

        assert isinstance(MockRobot(), RobotInterface)

    def test_mock_robot_pose(self):
        """MockRobot().get_ee_pose() returns a valid Pose with unit quaternion."""
        from eyehand.interfaces import MockRobot

        robot = MockRobot()
        pose = robot.get_ee_pose()

        assert isinstance(pose, Pose)
        assert pose.position.shape == (3,)
        assert pose.quaternion.shape == (4,)
        assert np.isclose(np.linalg.norm(pose.quaternion), 1.0)

    def test_mock_robot_custom_pose(self, sample_pose):
        """MockRobot constructed with a custom pose returns that exact pose."""
        from eyehand.interfaces import MockRobot

        robot = MockRobot(pose=sample_pose)
        returned = robot.get_ee_pose()

        assert returned == sample_pose

    def test_structural_subtyping(self):
        """A plain class not inheriting from anything passes isinstance(x, RobotInterface)."""
        from eyehand.interfaces import RobotInterface

        class PlainRobot:
            def get_ee_pose(self) -> Pose:
                return Pose(
                    position=np.zeros(3),
                    quaternion=np.array([0.0, 0.0, 0.0, 1.0]),
                )

        plain = PlainRobot()
        assert isinstance(plain, RobotInterface)


# ---------------------------------------------------------------------------
# IFACE-02: CameraInterface, Frame, Intrinsics, MockCamera
# ---------------------------------------------------------------------------


class TestCameraProtocol:
    """Tests for CameraInterface Protocol."""

    def test_camera_protocol(self):
        """MockCamera satisfies CameraInterface at runtime (runtime_checkable)."""
        from eyehand.interfaces import CameraInterface, MockCamera

        assert isinstance(MockCamera(), CameraInterface)


class TestFrame:
    """Tests for the Frame dataclass."""

    def test_mock_camera_frame(self):
        """MockCamera().capture() returns Frame with rgb shape (480, 640, 3) dtype uint8."""
        from eyehand.interfaces import Frame, MockCamera

        camera = MockCamera()
        frame = camera.capture()

        assert isinstance(frame, Frame)
        assert frame.rgb.shape == (480, 640, 3)
        assert frame.rgb.dtype == np.uint8

    def test_mock_camera_depth_default(self):
        """MockCamera().capture().depth is None by default."""
        from eyehand.interfaces import MockCamera

        frame = MockCamera().capture()
        assert frame.depth is None

    def test_mock_camera_depth_enabled(self):
        """MockCamera(depth=True).capture().depth has shape (480, 640) dtype float32."""
        from eyehand.interfaces import MockCamera

        frame = MockCamera(depth=True).capture()
        assert frame.depth is not None
        assert frame.depth.shape == (480, 640)
        assert frame.depth.dtype == np.float32

    def test_mock_camera_custom_size(self):
        """MockCamera(height=240, width=320).capture().rgb has shape (240, 320, 3)."""
        from eyehand.interfaces import MockCamera

        frame = MockCamera(height=240, width=320).capture()
        assert frame.rgb.shape == (240, 320, 3)


class TestIntrinsics:
    """Tests for the Intrinsics dataclass."""

    def test_mock_camera_intrinsics(self):
        """MockCamera().get_intrinsics() returns Intrinsics with float fx,fy,cx,cy and 3x3 matrix."""
        from eyehand.interfaces import Intrinsics, MockCamera

        camera = MockCamera()
        intrinsics = camera.get_intrinsics()

        assert isinstance(intrinsics, Intrinsics)
        assert isinstance(intrinsics.fx, float)
        assert isinstance(intrinsics.fy, float)
        assert isinstance(intrinsics.cx, float)
        assert isinstance(intrinsics.cy, float)
        mat = intrinsics.matrix
        assert mat.shape == (3, 3)
        assert mat.dtype == np.float64 or np.issubdtype(mat.dtype, np.floating)


# ---------------------------------------------------------------------------
# IFACE-03: Import surface
# ---------------------------------------------------------------------------


class TestImports:
    """Tests for the public import surface of eyehand.interfaces."""

    def test_mock_imports(self):
        """All public symbols are importable from eyehand.interfaces."""
        from eyehand.interfaces import (  # noqa: F401
            CameraInterface,
            Frame,
            Intrinsics,
            MockCamera,
            MockRobot,
            RobotInterface,
        )
