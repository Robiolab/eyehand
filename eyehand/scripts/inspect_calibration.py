"""Inspect a eyehand calibration JSON file.

Usage::

    python -m eyehand.scripts.inspect_calibration intrinsics.json
    python -m eyehand.scripts.inspect_calibration hand_eye.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _inspect_intrinsics(path: Path) -> None:
    from eyehand import CalibrationStore

    result = CalibrationStore.load_intrinsics(path)
    intr = result.intrinsics

    gate = "PASSED" if result.quality_gate_passed else "FAILED"
    per_view = ", ".join(f"{e:.3f}" for e in result.per_view_errors)

    print(f"Intrinsic Calibration  {path}")
    print(f"  Image size:    {result.image_size[0]} x {result.image_size[1]}")
    print(f"  Focal length:  fx={intr.fx:.1f}  fy={intr.fy:.1f}")
    print(f"  Principal pt:  cx={intr.cx:.1f}  cy={intr.cy:.1f}")
    print(f"  Distortion:    [{', '.join(f'{d:.6f}' for d in intr.dist_coeffs)}]")
    print(f"  RMS error:     {result.rms:.4f} px")
    print(f"  Quality gate:  {gate}")
    print(f"  Per-view errs: [{per_view}] px")


def _inspect_hand_eye(path: Path) -> None:
    from eyehand import CalibrationStore

    import numpy as np
    from scipy.spatial.transform import Rotation

    result = CalibrationStore.load_hand_eye(path)
    t = result.t_cam2gripper.flatten()
    euler = Rotation.from_matrix(result.R_cam2gripper).as_euler("xyz", degrees=True)
    dist = float(np.linalg.norm(t))

    print(f"Hand-Eye Calibration  {path}")
    print(f"  Method:        {result.method}")
    print(f"  Poses used:    {result.num_poses}")
    print(f"  Translation:   [{t[0]:.4f}, {t[1]:.4f}, {t[2]:.4f}] m  (norm {dist*1000:.1f} mm)")
    print(f"  Rotation:      [{euler[0]:.2f}, {euler[1]:.2f}, {euler[2]:.2f}] deg  (xyz euler)")
    if result.discrepancy_deg is not None:
        print(f"  Discrepancy:   {result.discrepancy_deg:.2f} deg  (PARK vs ANDREFF)")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Inspect a eyehand calibration JSON file.",
    )
    parser.add_argument(
        "file", type=str,
        help="Path to an intrinsics.json or hand_eye.json file",
    )
    args = parser.parse_args(argv)

    path = Path(args.file)
    if not path.exists():
        print(f"Error: {path} not found", file=sys.stderr)
        sys.exit(1)

    with open(path) as f:
        data = json.load(f)

    if "camera_matrix" in data:
        _inspect_intrinsics(path)
    elif "R_cam2gripper" in data:
        _inspect_hand_eye(path)
    else:
        print(f"Error: unrecognized calibration file — expected intrinsics or hand-eye JSON", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
