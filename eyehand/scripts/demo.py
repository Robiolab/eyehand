"""Run the full eyehand pipeline with synthetic data -- no hardware required.

Demonstrates all three pipeline stages (intrinsic calibration, hand-eye
calibration, workspace localization) using generated images and simulated
robot poses so a new user can see the end-to-end flow immediately after
install.

Usage::

    python -m eyehand.scripts.demo
    python -m eyehand.scripts.demo -o my_output/
"""

from __future__ import annotations

import argparse
from pathlib import Path
from unittest.mock import MagicMock

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

# ---------------------------------------------------------------------------
# Synthetic data generators (adapted from test suite)
# ---------------------------------------------------------------------------


def _make_synthetic_board_views(
    detector,
    n_views: int = 12,
) -> list[np.ndarray]:
    """Render a ChArUco board from varied synthetic viewpoints."""
    board_img = detector.board.generateImage((800, 1120), marginSize=20)
    h, w = board_img.shape[:2]
    rng = np.random.default_rng(42)

    images: list[np.ndarray] = []
    for _ in range(n_views):
        offsets = rng.integers(-30, 30, size=(4, 2)).astype(np.float32)
        src = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
        dst = src + offsets
        H, _ = cv2.findHomography(src, dst)
        warped = cv2.warpPerspective(board_img, H, (w, h))
        images.append(warped)
    return images


def _make_4x4(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(t).flatten()
    return T


def _generate_hand_eye_data(
    num_poses: int = 20,
) -> tuple[
    list[np.ndarray],
    list[np.ndarray],
    list[np.ndarray],
    list[np.ndarray],
    np.ndarray,
    np.ndarray,
]:
    """Generate synthetic AX=XB pairs for a known ground-truth hand-eye.

    Returns the four pose lists plus the ground-truth R and t for comparison.
    """
    rng = np.random.default_rng(42)

    # Known ground truth: camera offset from gripper
    R_gt = Rotation.from_euler("xyz", [10, -20, 5], degrees=True).as_matrix()
    t_gt = np.array([0.05, -0.03, 0.12])
    T_cam_in_gripper = _make_4x4(R_gt, t_gt)

    # Fixed calibration target in robot base frame
    T_target_in_base = _make_4x4(
        Rotation.from_euler("x", 30, degrees=True).as_matrix(),
        np.array([0.5, 0.0, 0.3]),
    )

    R_g, t_g, R_t, t_t = [], [], [], []

    for _ in range(num_poses):
        R_rand = Rotation.random(random_state=rng).as_matrix()
        t_rand = rng.uniform(-0.3, 0.3, 3)
        T_gripper_in_base = _make_4x4(R_rand, t_rand)

        T_target_in_cam = (
            np.linalg.inv(T_cam_in_gripper)
            @ np.linalg.inv(T_gripper_in_base)
            @ T_target_in_base
        )

        R_g.append(R_rand)
        t_g.append(t_rand.reshape(3, 1))
        R_t.append(T_target_in_cam[:3, :3])
        t_t.append(T_target_in_cam[:3, 3].reshape(3, 1))

    return R_g, t_g, R_t, t_t, R_gt, t_gt


# ---------------------------------------------------------------------------
# Demo steps
# ---------------------------------------------------------------------------


def _step1_intrinsics(output_dir: Path) -> None:
    """Calibrate camera intrinsics from synthetic board images."""
    from eyehand import CalibrationStore, CharucoDetector, IntrinsicCalibrator

    print("--- Step 1/3: Calibrate camera intrinsics ---")
    print("  Creating ChArUco detector (5x7 board, 36 mm squares, 27 mm markers)...")

    detector = CharucoDetector(
        squares_x=5, squares_y=7,
        square_length=0.036, marker_length=0.027,
    )

    print("  Rendering 12 synthetic board views from different angles...")
    views = _make_synthetic_board_views(detector, n_views=12)

    print("  Running intrinsic calibration...")
    calibrator = IntrinsicCalibrator()
    result = calibrator.calibrate(detector, views)

    path = output_dir / "intrinsics.json"
    CalibrationStore.save_intrinsics(path, result)

    gate = "PASSED" if result.quality_gate_passed else "FAILED"
    print(f"  RMS error:     {result.rms:.3f} px")
    print(f"  Quality gate:  {gate}")
    if not result.quality_gate_passed:
        print("  (Expected -- synthetic flat views lack the angle diversity of real captures.)")
        print("  (With a real camera and board, aim for < 0.5 px per view.)")
    print(f"  Saved to {path}")
    print()


def _step2_hand_eye(output_dir: Path) -> None:
    """Calibrate hand-eye transform from synthetic pose pairs."""
    from eyehand import CalibrationStore, HandEyeCalibrator

    print("--- Step 2/3: Calibrate hand-eye transform ---")
    print("  Generating 20 synthetic robot poses with diverse rotations...")

    R_g, t_g, R_t, t_t, R_gt, t_gt = _generate_hand_eye_data(num_poses=20)

    print("  Running PARK solver with ANDREFF cross-check...")
    calibrator = HandEyeCalibrator()
    result = calibrator.calibrate(R_g, t_g, R_t, t_t, cross_check=True)

    path = output_dir / "hand_eye.json"
    CalibrationStore.save_hand_eye(path, result)

    t = result.t_cam2gripper.flatten()
    euler = Rotation.from_matrix(result.R_cam2gripper).as_euler("xyz", degrees=True)
    print(f"  Translation:   [{t[0]:.4f}, {t[1]:.4f}, {t[2]:.4f}] m")
    print(f"  Rotation:      [{euler[0]:.1f}, {euler[1]:.1f}, {euler[2]:.1f}] deg")

    # Compare to ground truth
    t_err = np.linalg.norm(t - t_gt) * 1000
    R_diff = Rotation.from_matrix(result.R_cam2gripper) * Rotation.from_matrix(R_gt).inv()
    r_err = float(np.degrees(np.linalg.norm(R_diff.as_rotvec())))
    print(f"  vs ground truth: {t_err:.1f} mm translation error, {r_err:.2f} deg rotation error")

    if result.discrepancy_deg is not None:
        print(f"  PARK vs ANDREFF discrepancy: {result.discrepancy_deg:.2f} deg")

    print(f"  Saved to {path}")
    print()


def _step3_localize(output_dir: Path) -> None:
    """Run workspace localization with mock AprilTag detections."""
    from eyehand import CalibrationStore, WorkspaceLocalizer
    from eyehand.detection.apriltag import AprilTagDetector, AprilTagResult
    from eyehand.interfaces.camera import Frame
    from eyehand.transforms.types import Pose

    print("--- Step 3/3: Locate AprilTags in workspace ---")

    hand_eye = CalibrationStore.load_hand_eye(output_dir / "hand_eye.json")
    intr_result = CalibrationStore.load_intrinsics(output_dir / "intrinsics.json")
    intrinsics = intr_result.intrinsics

    # Mock the detector to return 3 synthetic tag detections
    detector = MagicMock(spec=AprilTagDetector)
    detector.detect.return_value = [
        AprilTagResult(
            tag_id=0,
            pose=Pose(
                position=np.array([0.30, 0.10, 0.80]),
                quaternion=np.array([0.0, 0.0, 0.0, 1.0]),
            ),
            pose_err=0.05,
            corners=np.zeros((4, 2)),
            is_ambiguous=False,
        ),
        AprilTagResult(
            tag_id=1,
            pose=Pose(
                position=np.array([-0.15, 0.20, 0.65]),
                quaternion=np.array([0.0, 0.0, 0.0, 1.0]),
            ),
            pose_err=0.04,
            corners=np.zeros((4, 2)),
            is_ambiguous=False,
        ),
        AprilTagResult(
            tag_id=2,
            pose=Pose(
                position=np.array([0.50, -0.05, 1.20]),
                quaternion=np.array([0.0, 0.0, 0.0, 1.0]),
            ),
            pose_err=0.25,
            corners=np.zeros((4, 2)),
            is_ambiguous=True,
        ),
    ]

    localizer = WorkspaceLocalizer(
        hand_eye=hand_eye,
        detector=detector,
        intrinsics=intrinsics,
    )

    # Simulate a robot pose: end-effector at [0.4, 0, 0.5], slightly tilted
    fk_pose = Pose(
        position=np.array([0.4, 0.0, 0.5]),
        quaternion=Rotation.from_euler("xyz", [0, 10, 0], degrees=True).as_quat(),
    )
    frame = Frame(rgb=np.zeros((480, 640, 3), dtype=np.uint8), depth=None)

    print(f"  Robot FK pose: position={fk_pose.position} m")
    print(f"  Simulating 3 visible AprilTags (1 ambiguous)...")

    result = localizer.localize(frame, fk_pose)

    print()
    print("  Detected tags in robot base frame:")
    for tag_id, pose in result.tag_poses.items():
        amb = " [ambiguous]" if tag_id in result.ambiguous_ids else ""
        print(f"    Tag {tag_id}: [{pose.position[0]:.3f}, {pose.position[1]:.3f}, {pose.position[2]:.3f}] m{amb}")

    reliable = {k: v for k, v in result.tag_poses.items() if k not in result.ambiguous_ids}
    print(f"  Reliable detections: {len(reliable)}/{len(result.tag_poses)}")
    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run the full eyehand pipeline with synthetic data.",
    )
    parser.add_argument(
        "-o", "--output", type=str, default="demo_output",
        help="Output directory for calibration files (default: demo_output/)",
    )
    args = parser.parse_args(argv)

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    print()
    print("=== eyehand Demo ===")
    print("Running the full eye-in-hand pipeline with synthetic data.")
    print("No hardware required.")
    print()

    _step1_intrinsics(output_dir)
    _step2_hand_eye(output_dir)
    _step3_localize(output_dir)

    print("--- Done! ---")
    print("The pipeline ran end-to-end. Inspect the generated calibration files:")
    print(f"  python -m eyehand.scripts.inspect_calibration {output_dir}/intrinsics.json")
    print(f"  python -m eyehand.scripts.inspect_calibration {output_dir}/hand_eye.json")
    print()
    print("To use eyehand with real hardware, follow the usage guide:")
    print("  docs/usage_guide.md")
    print()


if __name__ == "__main__":
    main()
