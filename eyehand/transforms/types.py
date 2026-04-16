"""Canonical pose type for eyehand.

This module defines the Pose dataclass, which is the single source of truth
for representing a rigid-body pose (position + orientation) across all eyehand
modules.  The quaternion convention is **xyzw (scalar-last)**, matching
scipy's default.

Example::

    import numpy as np
    from eyehand.transforms.types import Pose

    pose = Pose(
        position=np.array([1.0, 2.0, 3.0]),
        quaternion=np.array([0.0, 0.0, 0.7071068, 0.7071068]),  # 90-deg Z
    )
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Pose:
    """Canonical pose: position [x, y, z] + quaternion [qx, qy, qz, qw] (scalar-last / xyzw).

    The quaternion uses the **xyzw (scalar-last)** convention, which is scipy's
    default.  Any external quaternion in wxyz (scalar-first) order must be
    converted via :func:`eyehand.transforms.utils.wxyz_to_xyzw` before
    constructing a Pose.

    The Pose is logically immutable: the underlying numpy arrays are copied on
    construction and marked non-writeable.  ``frozen=True`` prevents field
    re-assignment.  Mutating the original arrays passed to the constructor does
    not affect the stored values.

    Args:
        position: Shape ``(3,)`` float64.  Translation in metres [x, y, z].
        quaternion: Shape ``(4,)`` float64.  Unit quaternion in **xyzw**
            (scalar-last) convention [qx, qy, qz, qw].

    Raises:
        ValueError: If ``position`` is not shape (3,) or ``quaternion`` is not
            shape (4,).

    Example::

        pose = Pose(
            position=np.array([0.0, 0.0, 0.0]),
            quaternion=np.array([0.0, 0.0, 0.0, 1.0]),  # identity
        )
    """

    position: np.ndarray    # shape (3,)  – translation in metres
    quaternion: np.ndarray  # shape (4,)  – xyzw convention (scipy standard)

    def __post_init__(self) -> None:
        """Validate shapes, copy arrays, and make them non-writeable.

        Raises:
            ValueError: If ``position`` is not shape ``(3,)`` or
                ``quaternion`` is not shape ``(4,)``.
        """
        # Validate and copy position
        pos = np.array(self.position, dtype=np.float64)
        if pos.shape != (3,):
            raise ValueError(
                f"Pose.position must have shape (3,), got {pos.shape}"
            )
        pos.flags.writeable = False
        # Use object.__setattr__ because the dataclass is frozen
        object.__setattr__(self, "position", pos)

        # Validate and copy quaternion
        quat = np.array(self.quaternion, dtype=np.float64)
        if quat.shape != (4,):
            raise ValueError(
                f"Pose.quaternion must have shape (4,), got {quat.shape}"
            )
        quat.flags.writeable = False
        object.__setattr__(self, "quaternion", quat)

    def __eq__(self, other: object) -> bool:
        """Compare two Poses for approximate equality.

        Position is compared with :func:`numpy.allclose` (default tolerances).
        Quaternion equality accounts for the sign ambiguity: ``q`` and ``-q``
        represent the same rotation, so equality is defined as
        ``|q1 · q2| ≈ 1.0``.

        Args:
            other: The object to compare against.

        Returns:
            ``True`` if the other object is a Pose with an approximately equal
            position and equivalent quaternion (up to sign), ``False``
            otherwise.
        """
        if not isinstance(other, Pose):
            return NotImplemented
        position_equal = np.allclose(self.position, other.position)
        quat_dot = float(np.dot(self.quaternion, other.quaternion))
        quat_equal = np.isclose(abs(quat_dot), 1.0)
        return bool(position_equal and quat_equal)

    # Explicitly unhashable: numpy arrays inside cannot produce a stable hash.
    __hash__ = None  # type: ignore[assignment]

    def __repr__(self) -> str:
        """Return a developer-friendly string representation.

        Returns:
            String of the form ``Pose(position=..., quaternion=...)``.
        """
        pos = np.array2string(self.position, precision=6, suppress_small=True)
        quat = np.array2string(self.quaternion, precision=6, suppress_small=True)
        return f"Pose(position={pos}, quaternion={quat})"
