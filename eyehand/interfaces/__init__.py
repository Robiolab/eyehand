"""Public API for eyehand.interfaces.

Re-exports the robot and camera Protocol interfaces together with their mock
implementations so callers can import directly from ``eyehand.interfaces``
without knowing the internal module layout.

Example::

    from eyehand.interfaces import (
        RobotInterface,
        CameraInterface,
        MockRobot,
        MockCamera,
        Frame,
        Intrinsics,
    )
"""

from eyehand.interfaces.camera import CameraInterface, Frame, Intrinsics, MockCamera
from eyehand.interfaces.robot import MockRobot, RobotInterface

__all__ = [
    "RobotInterface",
    "MockRobot",
    "CameraInterface",
    "MockCamera",
    "Frame",
    "Intrinsics",
]
