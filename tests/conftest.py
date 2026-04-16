"""Shared pytest fixtures for the eyehand test suite.

Provides canonical test poses and matrices used across multiple test modules.
"""

import numpy as np
import pytest

from eyehand.transforms.types import Pose


@pytest.fixture
def identity_pose() -> Pose:
    """Pose at the origin with identity (no rotation) orientation.

    Returns:
        Pose with position=[0, 0, 0] and quaternion=[0, 0, 0, 1] (xyzw).
    """
    return Pose(
        position=np.array([0.0, 0.0, 0.0]),
        quaternion=np.array([0.0, 0.0, 0.0, 1.0]),
    )


@pytest.fixture
def sample_pose() -> Pose:
    """Pose at [1, 2, 3] with a 90-degree rotation about the Z axis.

    The quaternion encodes a +90-degree rotation about Z in xyzw order:
    [0, 0, sin(45°), cos(45°)] ≈ [0, 0, 0.7071068, 0.7071068].

    Returns:
        Pose with position=[1, 2, 3] and quaternion for 90-deg Z rotation.
    """
    return Pose(
        position=np.array([1.0, 2.0, 3.0]),
        quaternion=np.array([0.0, 0.0, 0.7071068, 0.7071068]),
    )


@pytest.fixture
def sample_matrix() -> np.ndarray:
    """4x4 homogeneous transform matrix corresponding to sample_pose.

    Encodes a 90-degree rotation about Z and translation [1, 2, 3]:

    .. code-block:: text

        [[  0, -1,  0,  1],
         [  1,  0,  0,  2],
         [  0,  0,  1,  3],
         [  0,  0,  0,  1]]

    Returns:
        Shape (4, 4) float64 homogeneous transform matrix.
    """
    T = np.array([
        [ 0.0, -1.0,  0.0,  1.0],
        [ 1.0,  0.0,  0.0,  2.0],
        [ 0.0,  0.0,  1.0,  3.0],
        [ 0.0,  0.0,  0.0,  1.0],
    ], dtype=np.float64)
    return T
