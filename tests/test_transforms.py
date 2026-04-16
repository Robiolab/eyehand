"""Tests for eyehand.transforms — XFORM-01 through XFORM-04.

Task 1 (RED): Pose dataclass tests pass; utility tests are xfail stubs.
Task 2 (GREEN): All tests pass after implementing utils.py.
"""

import numpy as np
import pytest

from eyehand.transforms.types import Pose


# ---------------------------------------------------------------------------
# XFORM-01 — Pose dataclass (Task 1: these should PASS)
# ---------------------------------------------------------------------------


def test_pose_creation() -> None:
    """Pose stores position and quaternion correctly."""
    pos = np.array([1.0, 2.0, 3.0])
    quat = np.array([0.0, 0.0, 0.0, 1.0])
    pose = Pose(position=pos, quaternion=quat)
    np.testing.assert_array_equal(pose.position, pos)
    np.testing.assert_array_equal(pose.quaternion, quat)


def test_pose_frozen() -> None:
    """Assigning to a Pose field raises FrozenInstanceError."""
    from dataclasses import FrozenInstanceError  # type: ignore[attr-defined]

    pose = Pose(
        position=np.array([0.0, 0.0, 0.0]),
        quaternion=np.array([0.0, 0.0, 0.0, 1.0]),
    )
    with pytest.raises(FrozenInstanceError):
        pose.position = np.array([1.0, 0.0, 0.0])  # type: ignore[misc]


def test_pose_array_immutability() -> None:
    """Mutating the original arrays does not affect stored Pose values."""
    pos = np.array([1.0, 2.0, 3.0])
    quat = np.array([0.0, 0.0, 0.0, 1.0])
    pose = Pose(position=pos, quaternion=quat)

    # Mutate originals
    pos[0] = 99.0
    quat[3] = 0.0

    # Stored values must be unchanged
    np.testing.assert_array_equal(pose.position, [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(pose.quaternion, [0.0, 0.0, 0.0, 1.0])


def test_pose_stored_arrays_not_writeable() -> None:
    """Stored numpy arrays are marked non-writeable."""
    pose = Pose(
        position=np.array([1.0, 2.0, 3.0]),
        quaternion=np.array([0.0, 0.0, 0.0, 1.0]),
    )
    assert not pose.position.flags.writeable
    assert not pose.quaternion.flags.writeable


def test_pose_eq() -> None:
    """Two Poses with allclose position and quaternion compare equal."""
    p1 = Pose(position=np.array([1.0, 2.0, 3.0]), quaternion=np.array([0.0, 0.0, 0.0, 1.0]))
    p2 = Pose(position=np.array([1.0, 2.0, 3.0]), quaternion=np.array([0.0, 0.0, 0.0, 1.0]))
    assert p1 == p2


def test_pose_eq_quat_sign() -> None:
    """q and -q represent the same rotation and should compare equal."""
    quat = np.array([0.0, 0.0, 0.7071068, 0.7071068])
    p1 = Pose(position=np.array([0.0, 0.0, 0.0]), quaternion=quat)
    p2 = Pose(position=np.array([0.0, 0.0, 0.0]), quaternion=-quat)
    assert p1 == p2


def test_pose_neq_different_position() -> None:
    """Two Poses with different positions compare unequal."""
    p1 = Pose(position=np.array([1.0, 0.0, 0.0]), quaternion=np.array([0.0, 0.0, 0.0, 1.0]))
    p2 = Pose(position=np.array([2.0, 0.0, 0.0]), quaternion=np.array([0.0, 0.0, 0.0, 1.0]))
    assert p1 != p2


def test_pose_invalid_position_shape() -> None:
    """Pose raises ValueError for position with wrong shape."""
    with pytest.raises(ValueError, match="position"):
        Pose(position=np.array([1.0, 2.0]), quaternion=np.array([0.0, 0.0, 0.0, 1.0]))


def test_pose_invalid_quaternion_shape() -> None:
    """Pose raises ValueError for quaternion with wrong shape."""
    with pytest.raises(ValueError, match="quaternion"):
        Pose(position=np.array([1.0, 2.0, 3.0]), quaternion=np.array([0.0, 0.0, 1.0]))


def test_pose_unhashable() -> None:
    """Pose instances cannot be used as dict keys or set members."""
    pose = Pose(position=np.array([0.0, 0.0, 0.0]), quaternion=np.array([0.0, 0.0, 0.0, 1.0]))
    with pytest.raises(TypeError):
        hash(pose)


# ---------------------------------------------------------------------------
# XFORM-01 — Utility functions (Task 2: GREEN)
# ---------------------------------------------------------------------------


def test_pose_matrix_roundtrip(sample_pose: Pose) -> None:
    """Pose -> matrix -> Pose round-trip preserves position and quaternion."""
    from eyehand.transforms.utils import matrix_to_pose, pose_to_matrix

    T = pose_to_matrix(sample_pose)
    recovered = matrix_to_pose(T)
    np.testing.assert_allclose(recovered.position, sample_pose.position, atol=1e-8)
    dot = abs(float(np.dot(recovered.quaternion, sample_pose.quaternion)))
    np.testing.assert_allclose(dot, 1.0, atol=1e-8)


def test_pose_euler_roundtrip() -> None:
    """pose_from_euler([1,2,3], [0,0,90], 'xyz') -> euler matches [0,0,90]."""
    from scipy.spatial.transform import Rotation

    from eyehand.transforms.utils import pose_from_euler

    euler_deg = [0.0, 0.0, 90.0]
    pose = pose_from_euler(np.array([1.0, 2.0, 3.0]), euler_deg, seq="xyz")
    recovered_euler = Rotation.from_quat(pose.quaternion).as_euler("xyz", degrees=True)
    np.testing.assert_allclose(recovered_euler, euler_deg, atol=1e-6)


# ---------------------------------------------------------------------------
# XFORM-02 — Compose and invert (Task 2: GREEN)
# ---------------------------------------------------------------------------


def test_compose() -> None:
    """compose(T_ee_in_base, T_cam_in_ee) yields correct T_cam_in_base."""
    from scipy.spatial.transform import Rotation

    from eyehand.transforms.utils import compose, pose_from_euler, pose_to_matrix

    # ee is 90-deg Z rotation from base, cam is 90-deg Z rotation from ee
    T_ee_in_base = pose_to_matrix(
        pose_from_euler(np.array([1.0, 0.0, 0.0]), [0.0, 0.0, 90.0])
    )
    T_cam_in_ee = pose_to_matrix(
        pose_from_euler(np.array([0.0, 1.0, 0.0]), [0.0, 0.0, 90.0])
    )
    T_cam_in_base = compose(T_ee_in_base, T_cam_in_ee)

    # Expected: 180-deg Z rotation
    R = Rotation.from_matrix(T_cam_in_base[:3, :3])
    euler = R.as_euler("xyz", degrees=True)
    np.testing.assert_allclose(abs(euler[2]), 180.0, atol=1e-5)


def test_invert_roundtrip(sample_pose: Pose) -> None:
    """compose(T, invert(T)) is identity (atol=1e-10)."""
    from eyehand.transforms.utils import compose, invert_transform, pose_to_matrix

    T = pose_to_matrix(sample_pose)
    T_inv = invert_transform(T)
    result = compose(T, T_inv)
    np.testing.assert_allclose(result, np.eye(4), atol=1e-10)


def test_chain_naming() -> None:
    """compose(T_B_in_A, T_C_in_B) == T_C_in_A (verified numerically)."""
    from eyehand.transforms.utils import compose, pose_from_euler, pose_to_matrix

    T_B_in_A = pose_to_matrix(pose_from_euler(np.array([1.0, 0.0, 0.0]), [0.0, 0.0, 45.0]))
    T_C_in_B = pose_to_matrix(pose_from_euler(np.array([0.0, 1.0, 0.0]), [0.0, 0.0, 45.0]))
    T_C_in_A = compose(T_B_in_A, T_C_in_B)

    # Manual computation
    T_expected = T_B_in_A @ T_C_in_B
    np.testing.assert_allclose(T_C_in_A, T_expected, atol=1e-12)


# ---------------------------------------------------------------------------
# XFORM-03 — Quaternion convention converters (Task 2: GREEN)
# ---------------------------------------------------------------------------


def test_quaternion_convention_roundtrip() -> None:
    """wxyz_to_xyzw(xyzw_to_wxyz(q)) == q for arbitrary quaternion."""
    from eyehand.transforms.utils import wxyz_to_xyzw, xyzw_to_wxyz

    q_xyzw = np.array([0.1, 0.2, 0.3, 0.9273])
    q_xyzw /= np.linalg.norm(q_xyzw)
    roundtripped = wxyz_to_xyzw(xyzw_to_wxyz(q_xyzw))
    np.testing.assert_allclose(roundtripped, q_xyzw, atol=1e-12)


def test_quaternion_convention_correctness() -> None:
    """Two 90-deg Z rotations composed yield 180-deg, not near-identity.

    This catches the silent wxyz/xyzw convention mismatch bug.
    """
    from scipy.spatial.transform import Rotation

    from eyehand.transforms.utils import compose, pose_from_wxyz, pose_to_matrix

    # 90-deg Z in wxyz: [cos(45), 0, 0, sin(45)]
    q_wxyz = np.array([0.7071068, 0.0, 0.0, 0.7071068])
    pos = np.zeros(3)
    T1 = pose_to_matrix(pose_from_wxyz(pos, q_wxyz))
    T2 = pose_to_matrix(pose_from_wxyz(pos, q_wxyz))
    T_result = compose(T1, T2)

    R = Rotation.from_matrix(T_result[:3, :3])
    angle = R.magnitude()
    # Should be ~pi (180 deg), not ~0
    np.testing.assert_allclose(abs(angle), np.pi, atol=1e-5)


def test_pose_from_wxyz() -> None:
    """pose_from_wxyz(pos, q_wxyz) produces Pose with correct xyzw quaternion."""
    from eyehand.transforms.utils import pose_from_wxyz, wxyz_to_xyzw

    q_wxyz = np.array([0.7071068, 0.0, 0.0, 0.7071068])  # 90-deg Z in wxyz
    pos = np.array([1.0, 2.0, 3.0])
    pose = pose_from_wxyz(pos, q_wxyz)

    expected_xyzw = wxyz_to_xyzw(q_wxyz)
    dot = abs(float(np.dot(pose.quaternion, expected_xyzw)))
    np.testing.assert_allclose(dot, 1.0, atol=1e-8)


# ---------------------------------------------------------------------------
# XFORM-04 — FrameRegistry (Task 2: GREEN)
# ---------------------------------------------------------------------------


def test_frame_registry_chain() -> None:
    """Register base->ee->cam->tag; get_transform(base,tag) == manual compose."""
    from eyehand.transforms.utils import (
        FrameRegistry,
        compose,
        pose_from_euler,
        pose_to_matrix,
    )

    T_ee_in_base = pose_to_matrix(pose_from_euler(np.array([1.0, 0.0, 0.0]), [0.0, 0.0, 45.0]))
    T_cam_in_ee = pose_to_matrix(pose_from_euler(np.array([0.0, 0.1, 0.0]), [0.0, 0.0, 45.0]))
    T_tag_in_cam = pose_to_matrix(pose_from_euler(np.array([0.0, 0.0, 0.5]), [0.0, 0.0, 0.0]))

    registry = FrameRegistry()
    registry.register("base", "ee", T_ee_in_base)
    registry.register("ee", "cam", T_cam_in_ee)
    registry.register("cam", "tag", T_tag_in_cam)

    T_tag_in_base = registry.get_transform("base", "tag")
    T_expected = compose(compose(T_ee_in_base, T_cam_in_ee), T_tag_in_cam)
    np.testing.assert_allclose(T_tag_in_base, T_expected, atol=1e-12)


def test_frame_registry_missing() -> None:
    """get_transform for unknown frame raises KeyError with informative message."""
    from eyehand.transforms.utils import FrameRegistry, pose_from_euler, pose_to_matrix

    registry = FrameRegistry()
    registry.register(
        "base", "ee",
        pose_to_matrix(pose_from_euler(np.zeros(3), [0.0, 0.0, 0.0]))
    )
    with pytest.raises(KeyError, match="nonexistent"):
        registry.get_transform("base", "nonexistent")


def test_frame_registry_reverse() -> None:
    """get_transform(tag, base) returns the inverse of get_transform(base, tag)."""
    from eyehand.transforms.utils import (
        FrameRegistry,
        compose,
        pose_from_euler,
        pose_to_matrix,
    )

    T_ee_in_base = pose_to_matrix(pose_from_euler(np.array([1.0, 0.0, 0.0]), [0.0, 0.0, 30.0]))
    registry = FrameRegistry()
    registry.register("base", "ee", T_ee_in_base)

    T_forward = registry.get_transform("base", "ee")
    T_reverse = registry.get_transform("ee", "base")
    result = compose(T_forward, T_reverse)
    np.testing.assert_allclose(result, np.eye(4), atol=1e-10)
