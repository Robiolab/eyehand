"""Robot hardware interface for eyehand.

Defines the :class:`RobotInterface` Protocol that all robot drivers must satisfy,
and :class:`MockRobot`, a lightweight test double that returns a configurable
static pose without requiring physical hardware.

Example::

    from eyehand.interfaces.robot import MockRobot
    from eyehand.transforms.types import Pose
    import numpy as np

    robot = MockRobot()
    pose = robot.get_ee_pose()
    # Pose(position=[0. 0. 0.], quaternion=[0. 0. 0. 1.])
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

from eyehand.transforms.types import Pose


@runtime_checkable
class RobotInterface(Protocol):
    """Protocol for robot end-effector pose retrieval.

    Any class that implements :meth:`get_ee_pose` satisfies this protocol
    without needing to explicitly inherit from it (structural subtyping).
    The protocol is :func:`~typing.runtime_checkable` so
    ``isinstance(obj, RobotInterface)`` works at runtime.

    Example::

        class MyRobotDriver:
            def get_ee_pose(self) -> Pose:
                # Read from robot controller...
                return Pose(position=pos, quaternion=quat)

        assert isinstance(MyRobotDriver(), RobotInterface)
    """

    def get_ee_pose(self) -> Pose:
        """Return the current end-effector pose in the robot base frame.

        Returns:
            Pose: End-effector pose with position in metres and unit
            quaternion in xyzw convention.
        """
        ...


class MockRobot:
    """Test double for :class:`RobotInterface`.

    Returns a static configurable :class:`~eyehand.transforms.types.Pose` without
    requiring a real robot.  Satisfies :class:`RobotInterface` via structural
    subtyping (does not inherit from it).

    Args:
        pose: Pose to return from :meth:`get_ee_pose`.  Defaults to the
            identity pose (origin, no rotation).

    Example::

        from eyehand.interfaces.robot import MockRobot

        robot = MockRobot()
        pose = robot.get_ee_pose()
        assert pose.position.shape == (3,)
    """

    def __init__(self, pose: Pose | None = None) -> None:
        """Initialise MockRobot with an optional static pose.

        Args:
            pose: The :class:`~eyehand.transforms.types.Pose` to return on
                every call to :meth:`get_ee_pose`.  If ``None``, defaults to
                the identity pose: position ``[0, 0, 0]``, quaternion
                ``[0, 0, 0, 1]`` (xyzw).
        """
        if pose is None:
            pose = Pose(
                position=np.array([0.0, 0.0, 0.0]),
                quaternion=np.array([0.0, 0.0, 0.0, 1.0]),
            )
        self._pose = pose

    def get_ee_pose(self) -> Pose:
        """Return the configured static end-effector pose.

        Returns:
            Pose: The pose supplied at construction (or the identity pose if
            none was given).
        """
        return self._pose
