"""Generate a printable ChArUco board as PDF (default) or PNG.

Usage::

    python -m eyehand.scripts.generate_board
    python -m eyehand.scripts.generate_board --squares-x 5 --squares-y 7 -o board.pdf
    python -m eyehand.scripts.generate_board --paper a4 -o board.pdf
    python -m eyehand.scripts.generate_board -o board.png  # PNG output by extension

``--square-length`` is the physical size you want each square to be on the
printed page (the value you will pass to ``CharucoDetector``). The script
oversizes the generated image by ``1 / --printer-scale`` to compensate for
printer drivers that silently shrink content. With the default printer scale of
0.9444 (matches HP LaserJet M111w and similar), a ``--square-length`` of 0.036 m
produces an internal 38.12 mm board that, once the printer's ~94% shrink is
applied, prints at the requested 36 mm. Pass ``--printer-scale 1.0`` to disable
compensation if your printer is dimensionally faithful, or a measured ratio for
a different printer.

The board is centered on a white canvas matching ``--paper`` (default Letter),
giving the printer an unambiguous full page to render and avoiding "fit to
printable area" surprises. Pass ``--paper none`` to crop the canvas tightly to
the board.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


PAPER_SIZES_MM: dict[str, tuple[float, float] | None] = {
    "letter": (215.9, 279.4),
    "a4": (210.0, 297.0),
    "none": None,
}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Generate a printable ChArUco calibration board (PDF or PNG).",
    )
    parser.add_argument(
        "--squares-x", type=int, default=5,
        help="Number of chessboard squares along the X axis (default: 5)",
    )
    parser.add_argument(
        "--squares-y", type=int, default=7,
        help="Number of chessboard squares along the Y axis (default: 7)",
    )
    parser.add_argument(
        "--square-length", type=float, default=0.036,
        help="Target printed square side length in metres (default: 0.036)",
    )
    parser.add_argument(
        "--marker-length", type=float, default=0.027,
        help="Target printed marker side length in metres (default: 0.027)",
    )
    parser.add_argument(
        "--printer-scale", type=float, default=0.9444,
        help=(
            "Shrink factor applied by your printer driver (measured printed "
            "size / requested size). Default 0.9444 matches HP LaserJet M111w "
            "and similar. Pass 1.0 to disable compensation."
        ),
    )
    parser.add_argument(
        "--paper", type=str, default="letter",
        choices=sorted(PAPER_SIZES_MM.keys()),
        help=(
            "Paper size for the output page (default: letter). The board is "
            "centered on a white canvas of this size. Pass 'none' to crop the "
            "page tightly to the board."
        ),
    )
    parser.add_argument(
        "--dpi", type=int, default=300,
        help="Render resolution in dots-per-inch (default: 300)",
    )
    parser.add_argument(
        "-o", "--output", type=str, default="charuco_board.pdf",
        help="Output file path. Extension selects format: .pdf (default) or .png",
    )
    args = parser.parse_args(argv)

    if args.printer_scale <= 0:
        raise SystemExit("--printer-scale must be > 0")

    target_square_m = args.square_length
    target_marker_m = args.marker_length
    rendered_square_m = target_square_m / args.printer_scale
    rendered_marker_m = target_marker_m / args.printer_scale

    board_w_m = args.squares_x * rendered_square_m
    board_h_m = args.squares_y * rendered_square_m
    board_w_px = round(board_w_m / 0.0254 * args.dpi)
    board_h_px = round(board_h_m / 0.0254 * args.dpi)

    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)
    board = cv2.aruco.CharucoBoard(
        (args.squares_x, args.squares_y),
        rendered_square_m,
        rendered_marker_m,
        dictionary,
    )
    board_img = board.generateImage((board_w_px, board_h_px))

    paper_dims_mm = PAPER_SIZES_MM[args.paper]
    if paper_dims_mm is None:
        canvas = board_img
        page_w_mm = board_w_m * 1000
        page_h_mm = board_h_m * 1000
    else:
        page_w_mm, page_h_mm = paper_dims_mm
        page_w_px = round(page_w_mm / 25.4 * args.dpi)
        page_h_px = round(page_h_mm / 25.4 * args.dpi)
        if board_w_px > page_w_px or board_h_px > page_h_px:
            raise SystemExit(
                f"Board ({board_w_m * 1000:.1f}x{board_h_m * 1000:.1f} mm) "
                f"does not fit on {args.paper} "
                f"({page_w_mm:.1f}x{page_h_mm:.1f} mm). Reduce --square-length, "
                f"square count, or pick a larger --paper."
            )
        canvas = np.full((page_h_px, page_w_px), 255, dtype=np.uint8)
        ox = (page_w_px - board_w_px) // 2
        oy = (page_h_px - board_h_px) // 2
        canvas[oy : oy + board_h_px, ox : ox + board_w_px] = board_img

    output_path = Path(args.output)
    suffix = output_path.suffix.lower()
    if suffix == ".pdf":
        from PIL import Image

        Image.fromarray(canvas).save(
            output_path,
            "PDF",
            resolution=float(args.dpi),
        )
    elif suffix == ".png" or suffix == "":
        cv2.imwrite(str(output_path), canvas)
    else:
        raise SystemExit(
            f"Unsupported output extension '{suffix}'. Use .pdf or .png."
        )

    target_sq_mm = target_square_m * 1000
    target_mk_mm = target_marker_m * 1000
    rendered_sq_mm = rendered_square_m * 1000
    rendered_mk_mm = rendered_marker_m * 1000
    board_w_mm = board_w_m * 1000
    board_h_mm = board_h_m * 1000
    compensated = args.printer_scale != 1.0

    print(f"Saved {output_path}")
    print(f"  Squares: {args.squares_x} x {args.squares_y}")
    if compensated:
        print(
            f"  Target printed size: {target_sq_mm:.1f} mm square / "
            f"{target_mk_mm:.1f} mm marker"
        )
        print(
            f"  Rendered size (pre-printer): {rendered_sq_mm:.2f} mm square / "
            f"{rendered_mk_mm:.2f} mm marker"
        )
        print(
            f"  Printer scale compensation: {args.printer_scale:.4f} "
            f"(pass --printer-scale 1.0 to disable)"
        )
    else:
        print(
            f"  Square size: {target_sq_mm:.1f} mm  |  "
            f"Marker size: {target_mk_mm:.1f} mm"
        )
    print(f"  Board area: {board_w_mm:.1f} x {board_h_mm:.1f} mm")
    if paper_dims_mm is not None:
        margin_x = (page_w_mm - board_w_mm) / 2
        margin_y = (page_h_mm - board_h_mm) / 2
        print(
            f"  Page: {args.paper} ({page_w_mm:.1f} x {page_h_mm:.1f} mm), "
            f"board centered with {margin_x:.1f} / {margin_y:.1f} mm margins"
        )
    else:
        print(f"  Page: tight crop ({page_w_mm:.1f} x {page_h_mm:.1f} mm)")
    print()
    print("Print at 100% scale / 'actual size' (NOT 'fit to page').")
    print(
        f"After printing, measure a square with calipers: it should be "
        f"{target_sq_mm:.1f} mm."
    )
    print(
        "If the measured size differs, pass --printer-scale = "
        "(measured_mm / target_mm) and re-run."
    )


if __name__ == "__main__":
    main()
