"""Public API for eyehand.transforms.

Re-exports the canonical Pose type and all SE(3) utility functions so callers
can import directly from ``eyehand.transforms`` without knowing the internal
module structure.

Example::

    from eyehand.transforms import (
        Pose,
        pose_to_matrix,
        matrix_to_pose,
        compose,
        invert_transform,
        pose_from_euler,
        wxyz_to_xyzw,
        xyzw_to_wxyz,
        pose_from_wxyz,
        FrameRegistry,
    )
"""

from eyehand.transforms.types import Pose
from eyehand.transforms.utils import (
    FrameRegistry,
    compose,
    invert_transform,
    matrix_to_pose,
    pose_from_euler,
    pose_from_wxyz,
    pose_to_matrix,
    wxyz_to_xyzw,
    xyzw_to_wxyz,
)

__all__ = [
    "Pose",
    "pose_to_matrix",
    "matrix_to_pose",
    "compose",
    "invert_transform",
    "pose_from_euler",
    "wxyz_to_xyzw",
    "xyzw_to_wxyz",
    "pose_from_wxyz",
    "FrameRegistry",
]
