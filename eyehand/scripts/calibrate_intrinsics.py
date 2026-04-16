"""Run camera intrinsic calibration from a directory of board images or live webcam.

Usage::

    # Live capture from the default webcam (index 0). SPACE captures, ENTER
    # finishes, Q/ESC aborts.
    python -m eyehand.scripts.calibrate_intrinsics

    # Use a different webcam index.
    python -m eyehand.scripts.calibrate_intrinsics --webcam 1

    # Load pre-captured images from a directory (any combination of jpg/png/bmp).
    python -m eyehand.scripts.calibrate_intrinsics --images calib_images/

    # Override the board geometry to match what your calipers measured. The
    # script defaults match generate_board.py's defaults.
    python -m eyehand.scripts.calibrate_intrinsics \\
        --square-length 0.034 --marker-length 0.0255 \\
        -o intrinsics.json
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from eyehand.calibration.intrinsics import IntrinsicCalibrator
from eyehand.calibration.store import CalibrationStore
from eyehand.detection.charuco import CharucoDetector

_VALID_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
_MIN_CORNERS_TO_KEEP = 4


def _load_images_from_dir(path: Path) -> list[np.ndarray]:
    if not path.is_dir():
        raise SystemExit(f"--images path is not a directory: {path}")
    images: list[np.ndarray] = []
    skipped: list[str] = []
    for p in sorted(path.iterdir()):
        if p.suffix.lower() not in _VALID_EXT:
            continue
        gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            skipped.append(p.name)
            continue
        images.append(gray)
    if skipped:
        print(f"  warning: could not read {len(skipped)} file(s): {', '.join(skipped[:5])}")
    return images


def _capture_from_webcam(
    index: int,
    detector: CharucoDetector,
    min_images: int,
) -> list[np.ndarray]:
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise SystemExit(
            f"Failed to open webcam index {index}. Try a different --webcam value."
        )

    print()
    print("Webcam capture — show the ChArUco board to the camera from many angles.")
    print(f"  SPACE  capture the current frame ({_MIN_CORNERS_TO_KEEP}+ corners required)")
    print( "  ENTER  finish capturing and run calibration")
    print( "  Q/ESC  abort without saving")
    print()
    print("Tips for good calibration:")
    print("  * 15-20 images, board filling > 50% of the frame in some shots")
    print("  * vary distance (close/far) AND tilt (left/right, up/down, rotated)")
    print("  * keep board flat against a rigid surface, well-lit, in focus")
    print()

    captured: list[np.ndarray] = []
    window = "calibrate_intrinsics  (SPACE=capture  ENTER=done  Q/ESC=abort)"

    while True:
        ok, frame = cap.read()
        if not ok:
            print("  warning: webcam read failed, retrying...")
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        detection = detector.detect(gray)
        n_corners = (
            len(detection.ids) if detection.ids is not None else 0
        )

        overlay = frame.copy()
        if detection.corners is not None and detection.ids is not None:
            cv2.aruco.drawDetectedCornersCharuco(
                overlay, detection.corners, detection.ids
            )
        status_color = (0, 200, 0) if n_corners >= _MIN_CORNERS_TO_KEEP else (0, 0, 200)
        cv2.putText(
            overlay,
            f"Captured: {len(captured)} (min {min_images})    Corners: {n_corners}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            status_color,
            2,
        )
        cv2.imshow(window, overlay)

        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q"), ord("Q")):
            cap.release()
            cv2.destroyAllWindows()
            raise SystemExit("Aborted — no calibration saved.")
        if key in (13, 10):  # ENTER (CR or LF)
            if len(captured) < min_images:
                print(
                    f"  need at least {min_images} images, have {len(captured)} — keep going."
                )
                continue
            break
        if key == 32:  # SPACE
            if n_corners < _MIN_CORNERS_TO_KEEP:
                print(
                    f"  rejected: only {n_corners} corner(s) visible "
                    f"(need {_MIN_CORNERS_TO_KEEP}+)"
                )
                continue
            captured.append(gray.copy())
            print(f"  captured #{len(captured)} ({n_corners} corners)")

    cap.release()
    cv2.destroyAllWindows()
    return captured


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Calibrate camera intrinsics from ChArUco board images.",
    )
    parser.add_argument(
        "--squares-x", type=int, default=5,
        help="Number of chessboard squares along X (default: 5)",
    )
    parser.add_argument(
        "--squares-y", type=int, default=7,
        help="Number of chessboard squares along Y (default: 7)",
    )
    parser.add_argument(
        "--square-length", type=float, default=0.036,
        help="Measured square side length in metres (default: 0.036)",
    )
    parser.add_argument(
        "--marker-length", type=float, default=0.027,
        help="Measured marker side length in metres (default: 0.027)",
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--images", type=str, default=None,
        help="Directory of pre-captured board images (jpg/png/bmp/tif). "
             "If omitted, the script captures interactively from a webcam.",
    )
    source.add_argument(
        "--webcam", type=int, default=None,
        help="Webcam index for interactive capture (default: 0)",
    )
    parser.add_argument(
        "--min-images", type=int, default=15,
        help="Minimum images required before calibration runs (default: 15)",
    )
    parser.add_argument(
        "-o", "--output", type=str, default="intrinsics.json",
        help="Output JSON path (default: intrinsics.json)",
    )
    args = parser.parse_args(argv)

    detector = CharucoDetector(
        squares_x=args.squares_x,
        squares_y=args.squares_y,
        square_length=args.square_length,
        marker_length=args.marker_length,
    )

    if args.images is not None:
        images_dir = Path(args.images)
        print(f"Loading images from {images_dir}...")
        images = _load_images_from_dir(images_dir)
        if not images:
            raise SystemExit(f"No readable images in {images_dir}.")
        print(f"Loaded {len(images)} image(s).")
    else:
        webcam_idx = args.webcam if args.webcam is not None else 0
        images = _capture_from_webcam(webcam_idx, detector, args.min_images)

    if len(images) < args.min_images:
        print(
            f"warning: only {len(images)} image(s) — recommend at least "
            f"{args.min_images} for good calibration."
        )

    print()
    print("Running intrinsic calibration...")
    calibrator = IntrinsicCalibrator()
    try:
        result = calibrator.calibrate(detector, images)
    except ValueError as exc:
        raise SystemExit(f"Calibration failed: {exc}")

    intr = result.intrinsics
    per_view = result.per_view_errors
    gate = "PASSED" if result.quality_gate_passed else "FAILED"
    print()
    print(f"  Image size:     {result.image_size[0]} x {result.image_size[1]}")
    print(f"  Focal length:   fx={intr.fx:.2f}  fy={intr.fy:.2f}")
    print(f"  Principal pt:   cx={intr.cx:.2f}  cy={intr.cy:.2f}")
    print(f"  RMS error:      {result.rms:.4f} px")
    print(
        f"  Per-view (px):  min={per_view.min():.3f}  "
        f"mean={per_view.mean():.3f}  max={per_view.max():.3f}  "
        f"(n={len(per_view)})"
    )
    print(f"  Quality gate:   {gate}  (threshold 0.5 px per view)")

    if not result.quality_gate_passed:
        print()
        print("WARNING: at least one view exceeded the 0.5 px threshold.")
        print("The calibration JSON is still saved, but accuracy may suffer.")
        print("Consider recapturing with more pose variety, sharper focus,")
        print("or better lighting, then re-run this script.")

    output_path = Path(args.output)
    CalibrationStore.save_intrinsics(output_path, result)
    print()
    print(f"Saved {output_path}")


if __name__ == "__main__":
    main()
