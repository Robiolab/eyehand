"""Detect AprilTags and display their 6DOF pose in the camera frame.

Usage::

    python -m eyehand.scripts.locate_tags
    python -m eyehand.scripts.locate_tags --intrinsics intrinsics.json --tag-size 0.05
    python -m eyehand.scripts.locate_tags --webcam 1
    python -m eyehand.scripts.locate_tags --image photo.png

Live webcam mode (default) opens a window with detected tag positions drawn as
an overlay. Press Q/ESC to quit. Single-image mode (``--image``) prints results
to the terminal and exits.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from eyehand.calibration.store import CalibrationStore
from eyehand.detection.apriltag import AprilTagDetector


def _draw_overlay(
    frame: np.ndarray,
    results: list,
) -> np.ndarray:
    overlay = frame.copy()
    for r in results:
        corners = r.corners.astype(np.int32)
        cv2.polylines(overlay, [corners], True, (0, 255, 0), 2)

        cx, cy = corners.mean(axis=0).astype(int)
        x, y, z = r.pose.position
        dist_mm = np.linalg.norm(r.pose.position) * 1000

        label = f"ID {r.tag_id}  {dist_mm:.0f}mm"
        color = (0, 0, 255) if r.is_ambiguous else (0, 255, 0)
        cv2.putText(
            overlay, label, (cx - 60, cy - 15),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA,
        )
        pos = f"x={x:.3f} y={y:.3f} z={z:.3f}"
        cv2.putText(
            overlay, pos, (cx - 80, cy + 15),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA,
        )
    return overlay


def _print_results(results: list) -> None:
    if not results:
        print("  No tags detected.")
        return
    for r in results:
        x, y, z = r.pose.position
        amb = " [ambiguous]" if r.is_ambiguous else ""
        print(
            f"  Tag {r.tag_id:3d}: "
            f"x={x:+.4f}  y={y:+.4f}  z={z:+.4f} m{amb}"
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Detect AprilTags and show their pose in the camera frame.",
    )
    parser.add_argument(
        "--intrinsics", type=str, default="intrinsics.json",
        help="Path to intrinsics JSON from calibrate_intrinsics (default: intrinsics.json)",
    )
    parser.add_argument(
        "--tag-size", type=float, default=0.05,
        help="Physical tag side length in metres (default: 0.05 = 50 mm)",
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--webcam", type=int, default=None,
        help="Webcam index for live detection (default: 0)",
    )
    source.add_argument(
        "--image", type=str, default=None,
        help="Path to a single image file (prints results and exits)",
    )
    parser.add_argument(
        "--csv", action="store_true",
        help="Print detections as CSV lines (webcam mode: one line per tag per frame)",
    )
    args = parser.parse_args(argv)

    intrinsics_path = Path(args.intrinsics)
    if not intrinsics_path.exists():
        raise SystemExit(
            f"Intrinsics file not found: {intrinsics_path}\n"
            f"Run: python -m eyehand.scripts.calibrate_intrinsics -o {intrinsics_path}"
        )

    intrinsics = CalibrationStore.load_intrinsics(intrinsics_path).intrinsics
    detector = AprilTagDetector(tag_size=args.tag_size)

    if args.image is not None:
        img = cv2.imread(args.image)
        if img is None:
            raise SystemExit(f"Could not read image: {args.image}")
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        results = detector.detect(gray, intrinsics)
        _print_results(results)
        return

    webcam_idx = args.webcam if args.webcam is not None else 0
    cap = cv2.VideoCapture(webcam_idx)
    if not cap.isOpened():
        raise SystemExit(
            f"Failed to open webcam {webcam_idx}. Try a different --webcam value."
        )

    if args.csv:
        print("tag_id,x,y,z,ambiguous")

    window = "locate_tags  (Q/ESC to quit)"
    print(f"Webcam {webcam_idx} opened. Press Q or ESC in the preview window to quit.")
    print()

    while True:
        ok, frame = cap.read()
        if not ok:
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        results = detector.detect(gray, intrinsics)

        if args.csv:
            for r in results:
                x, y, z = r.pose.position
                print(f"{r.tag_id},{x:.6f},{y:.6f},{z:.6f},{r.is_ambiguous}")
        elif results:
            _print_results(results)

        overlay = _draw_overlay(frame, results)
        cv2.imshow(window, overlay)

        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q"), ord("Q")):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
