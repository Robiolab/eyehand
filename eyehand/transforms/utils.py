"""SE(3) transform utilities for eyehand.

This module provides stateless pure functions for rigid-body pose manipulation:
conversion between :class:`~eyehand.transforms.types.Pose` and 4x4 homogeneous
matrices, composition and inversion of SE(3) transforms, explicit quaternion
convention converters (wxyz <-> xyzw), and a named :class:`FrameRegistry` for
auto-composing transform chains.

**Quaternion convention:** The internal canonical format is **xyzw (scalar-last)**,
matching scipy's default.  Any wxyz (scalar-first) input must pass through
:func:`wxyz_to_xyzw` or :func:`pose_from_wxyz` before use.

**Composition naming convention:** In ``compose(T_B_in_A, T_C_in_B)``, the inner
frame labels *cancel* to yield ``T_C_in_A``.  Written out: the rightmost subscript
of the left operand must match the leftmost subscript of the right operand.

Example::

    from eyehand.transforms.utils import (
        pose_to_matrix, matrix_to_pose, compose, invert_transform,
        pose_from_euler, wxyz_to_xyzw, xyzw_to_wxyz, pose_from_wxyz,
        FrameRegistry,
    )
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

from eyehand.transforms.types import Pose


# ---------------------------------------------------------------------------
# Pose / matrix conversions
# ---------------------------------------------------------------------------


def pose_to_matrix(pose: Pose) -> np.ndarray:
    """Convert a :class:`~eyehand.transforms.types.Pose` to a 4x4 homogeneous transform.

    Delegates rotation conversion to :class:`scipy.spatial.transform.Rotation`
    using the pose's xyzw quaternion.

    Args:
        pose: The pose to convert.  Quaternion must be in xyzw (scalar-last)
            convention.

    Returns:
        Shape ``(4, 4)`` float64 homogeneous transform matrix.

    Example::

        T = pose_to_matrix(Pose(
            position=np.array([1.0, 2.0, 3.0]),
            quaternion=np.array([0.0, 0.0, 0.7071068, 0.7071068]),
        ))
    """
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = Rotation.from_quat(pose.quaternion).as_matrix()
    T[:3, 3] = pose.position
    return T


def matrix_to_pose(T: np.ndarray) -> Pose:
    """Convert a 4x4 homogeneous transform matrix to a :class:`~eyehand.transforms.types.Pose`.

    Delegates rotation extraction to :class:`scipy.spatial.transform.Rotation`.
    The returned quaternion is in xyzw (scalar-last) convention.

    Args:
        T: Shape ``(4, 4)`` rigid-body homogeneous transform matrix.

    Returns:
        :class:`~eyehand.transforms.types.Pose` with xyzw quaternion.

    Raises:
        ValueError: If ``T`` is not shape ``(4, 4)``.
    """
    T = np.asarray(T, dtype=np.float64)
    if T.shape != (4, 4):
        raise ValueError(f"matrix_to_pose expects shape (4, 4), got {T.shape}")
    rot = Rotation.from_matrix(T[:3, :3])
    return Pose(position=T[:3, 3].copy(), quaternion=rot.as_quat())


# ---------------------------------------------------------------------------
# SE(3) composition and inversion
# ---------------------------------------------------------------------------


def compose(T_B_in_A: np.ndarray, T_C_in_B: np.ndarray) -> np.ndarray:
    """Compose two SE(3) transforms: ``T_C_in_A = T_B_in_A @ T_C_in_B``.

    The naming convention enforces correct ordering: in
    ``compose(T_B_in_A, T_C_in_B)`` the inner frame labels cancel, yielding
    ``T_C_in_A``.  The rightmost subscript of the left operand must match the
    leftmost subscript of the right operand.

    Args:
        T_B_in_A: Shape ``(4, 4)``.  Transform expressing frame B in frame A.
        T_C_in_B: Shape ``(4, 4)``.  Transform expressing frame C in frame B.

    Returns:
        Shape ``(4, 4)`` transform expressing frame C in frame A.
    """
    return T_B_in_A @ T_C_in_B


def invert_transform(T: np.ndarray) -> np.ndarray:
    """Analytically invert a rigid SE(3) transform.

    Uses the closed-form ``R.T @ -t`` form which is more numerically stable
    than ``numpy.linalg.inv`` for proper rotation matrices.

    Given ``T = [[R, t], [0, 1]]``, the inverse is
    ``T_inv = [[R.T, -R.T @ t], [0, 1]]``.

    Args:
        T: Shape ``(4, 4)`` rigid-body homogeneous transform.

    Returns:
        Shape ``(4, 4)`` inverse of ``T``.
    """
    R = T[:3, :3]
    t = T[:3, 3]
    T_inv = np.eye(4, dtype=np.float64)
    T_inv[:3, :3] = R.T
    T_inv[:3, 3] = -R.T @ t
    return T_inv


# ---------------------------------------------------------------------------
# Convenience constructors
# ---------------------------------------------------------------------------


def pose_from_euler(
    position: np.ndarray,
    euler_deg: "list[float] | np.ndarray",
    seq: str = "xyz",
) -> Pose:
    """Construct a :class:`~eyehand.transforms.types.Pose` from Euler angles in degrees.

    Uses :class:`scipy.spatial.transform.Rotation` for the conversion.
    Euler angles are for human-readable convenience only — never store or
    compose Euler angles internally.

    Args:
        position: Shape ``(3,)`` translation in metres.
        euler_deg: Sequence of three rotation angles in **degrees**, applied in
            the order given by ``seq``.
        seq: Euler angle sequence string (e.g. ``"xyz"``, ``"zyx"``).  Passed
            directly to :meth:`scipy.spatial.transform.Rotation.from_euler`.

    Returns:
        :class:`~eyehand.transforms.types.Pose` with xyzw quaternion.
    """
    rot = Rotation.from_euler(seq, euler_deg, degrees=True)
    return Pose(
        position=np.asarray(position, dtype=np.float64).copy(),
        quaternion=rot.as_quat(),
    )


# ---------------------------------------------------------------------------
# Quaternion convention converters
# ---------------------------------------------------------------------------


def wxyz_to_xyzw(q_wxyz: np.ndarray) -> np.ndarray:
    """Convert scalar-first quaternion ``[w, x, y, z]`` to scalar-last ``[x, y, z, w]``.

    Named converters (rather than raw array slicing) are the only correct way
    to cross the wxyz/xyzw boundary.  See PITFALLS.md Pitfall 1.

    Args:
        q_wxyz: Shape ``(4,)`` quaternion in wxyz (scalar-first) convention.

    Returns:
        Shape ``(4,)`` quaternion in xyzw (scalar-last) convention.
    """
    q = np.asarray(q_wxyz, dtype=np.float64)
    return np.array([q[1], q[2], q[3], q[0]], dtype=np.float64)


def xyzw_to_wxyz(q_xyzw: np.ndarray) -> np.ndarray:
    """Convert scalar-last quaternion ``[x, y, z, w]`` to scalar-first ``[w, x, y, z]``.

    Named converters (rather than raw array slicing) are the only correct way
    to cross the xyzw/wxyz boundary.  See PITFALLS.md Pitfall 1.

    Args:
        q_xyzw: Shape ``(4,)`` quaternion in xyzw (scalar-last) convention.

    Returns:
        Shape ``(4,)`` quaternion in wxyz (scalar-first) convention.
    """
    q = np.asarray(q_xyzw, dtype=np.float64)
    return np.array([q[3], q[0], q[1], q[2]], dtype=np.float64)


def pose_from_wxyz(position: np.ndarray, q_wxyz: np.ndarray) -> Pose:
    """Construct a :class:`~eyehand.transforms.types.Pose` from a wxyz quaternion source.

    Uses ``scalar_first=True`` in :meth:`scipy.spatial.transform.Rotation.from_quat`
    to avoid manual reordering at the scipy boundary.  The stored quaternion is
    converted to xyzw (scalar-last) before storage.

    Args:
        position: Shape ``(3,)`` translation in metres.
        q_wxyz: Shape ``(4,)`` quaternion in wxyz (scalar-first) convention
            ``[w, x, y, z]``.

    Returns:
        :class:`~eyehand.transforms.types.Pose` with xyzw quaternion.
    """
    r = Rotation.from_quat(q_wxyz, scalar_first=True)
    return Pose(
        position=np.asarray(position, dtype=np.float64).copy(),
        quaternion=r.as_quat(),  # as_quat() always returns xyzw
    )


# ---------------------------------------------------------------------------
# FrameRegistry
# ---------------------------------------------------------------------------


class FrameRegistry:
    """Registry of named reference frames and their relative transforms.

    Stores transforms as ``T_child_in_parent`` (4x4 homogeneous matrices).
    Auto-composes chains on demand by walking the registered parent-child links.

    The chain topology for eyehand is linear: ``base -> ee -> camera -> tag``,
    so no graph library is needed.  Forward and reverse queries are both
    supported.

    Example::

        registry = FrameRegistry()
        registry.register("base", "ee", T_ee_in_base)
        registry.register("ee", "camera", T_camera_in_ee)
        T_camera_in_base = registry.get_transform("base", "camera")
        # Internally: T_ee_in_base @ T_camera_in_ee
    """

    def __init__(self) -> None:
        """Initialise an empty registry."""
        # Maps (parent, child) -> T_child_in_parent (4x4)
        self._transforms: Dict[Tuple[str, str], np.ndarray] = {}
        # Maps parent_frame -> child_frame (forward chain)
        self._children: Dict[str, str] = {}
        # Maps child_frame -> parent_frame (reverse chain)
        self._parents: Dict[str, str] = {}

    def register(
        self,
        parent: str,
        child: str,
        T_child_in_parent: np.ndarray,
    ) -> None:
        """Register the transform from *parent* frame to *child* frame.

        The transform ``T_child_in_parent`` expresses the child frame's origin
        in the parent frame's coordinates.

        Args:
            parent: Name of the parent frame (e.g. ``"base"``).
            child: Name of the child frame (e.g. ``"ee"``).
            T_child_in_parent: Shape ``(4, 4)`` homogeneous transform.

        Raises:
            ValueError: If ``parent`` already has a registered child (the
                registry enforces a linear chain).
        """
        T = np.asarray(T_child_in_parent, dtype=np.float64)
        self._transforms[(parent, child)] = T
        self._children[parent] = child
        self._parents[child] = parent

    def get_transform(self, from_frame: str, to_frame: str) -> np.ndarray:
        """Auto-compose the transform chain from *from_frame* to *to_frame*.

        Walks the registered chain to find a path between the two frames.
        Both forward (parent -> child) and reverse (child -> parent) queries
        are supported.  A reverse step is satisfied by inverting the stored
        forward transform.

        Args:
            from_frame: Name of the source frame.
            to_frame: Name of the target/destination frame.

        Returns:
            Shape ``(4, 4)`` transform ``T_to_frame_in_from_frame``.

        Raises:
            KeyError: If no path exists between ``from_frame`` and
                ``to_frame``, with a message listing the unknown frame.

        Example::

            T = registry.get_transform("base", "tag")
        """
        if from_frame == to_frame:
            return np.eye(4, dtype=np.float64)

        # ------------------------------------------------------------------
        # Try forward direction: from_frame -> ... -> to_frame
        # ------------------------------------------------------------------
        T_result = self._try_forward(from_frame, to_frame)
        if T_result is not None:
            return T_result

        # ------------------------------------------------------------------
        # Try reverse direction: to_frame -> ... -> from_frame then invert
        # ------------------------------------------------------------------
        T_result = self._try_forward(to_frame, from_frame)
        if T_result is not None:
            return invert_transform(T_result)

        # ------------------------------------------------------------------
        # No path found — determine which frame is unknown for the error msg
        # ------------------------------------------------------------------
        all_frames = set(self._children.keys()) | set(self._parents.keys())
        unknown = to_frame if to_frame not in all_frames else from_frame
        raise KeyError(
            f"No transform path between '{from_frame}' and '{to_frame}'. "
            f"Frame '{unknown}' is not registered."
        )

    def _try_forward(self, start: str, end: str) -> "np.ndarray | None":
        """Walk the forward chain from *start* to *end* and compose.

        Args:
            start: Source frame name.
            end: Target frame name.

        Returns:
            Composed 4x4 transform if a path exists, else ``None``.
        """
        current = start
        T_accumulated = np.eye(4, dtype=np.float64)
        visited: set[str] = {current}

        while current != end:
            child = self._children.get(current)
            if child is None:
                return None  # dead end — no forward path from here
            T_step = self._transforms[(current, child)]
            T_accumulated = compose(T_accumulated, T_step)
            current = child
            if current in visited:
                return None  # cycle guard
            visited.add(current)

        return T_accumulated
