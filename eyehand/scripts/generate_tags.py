"""Generate printable AprilTag images (tag36h11) as PDF (default) or PNG.

Usage::

    python -m eyehand.scripts.generate_tags
    python -m eyehand.scripts.generate_tags --ids 0-9 -o tags.pdf
    python -m eyehand.scripts.generate_tags --ids 0,3,7 --tag-size 0.04 -o tags.pdf
    python -m eyehand.scripts.generate_tags --paper a4 -o tags.pdf

Tags are laid out in a grid on a Letter (default) or A4 page, each surrounded
by its required white quiet zone, centered on the page. Multi-page PDFs are
produced automatically when tags don't all fit on one sheet. Like
``generate_board.py``, the rendered tag is oversized by ``1 / --printer-scale``
so the printed output matches the requested ``--tag-size`` on printers that
silently shrink content (e.g. HP LaserJet M111w).

``--tag-size`` is the physical side length of the black-bordered marker (the
value you pass as ``AprilTagDetector(tag_size=...)``). Verify by measuring the
outer edge of the black border with calipers after printing.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import cv2
import numpy as np


PAPER_SIZES_MM: dict[str, tuple[float, float] | None] = {
    "letter": (215.9, 279.4),
    "a4": (210.0, 297.0),
    "none": None,
}
PAGE_MARGIN_MM = 10.0
QUIET_ZONE_FRAC = 0.25  # white border around each tag as fraction of tag size
LABEL_HEIGHT_MM = 4.5


def _parse_ids(spec: str) -> list[int]:
    """Parse a tag ID spec like '0-4' or '0,3,7' into a sorted list."""
    ids: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            ids.extend(range(int(lo), int(hi) + 1))
        else:
            ids.append(int(part))
    return sorted(set(ids))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Generate printable AprilTag images (tag36h11) as PDF or PNG.",
    )
    parser.add_argument(
        "--ids", type=str, default="0-4",
        help="Tag IDs: '0-9' for a range, '0,3,7' for a list (default: 0-4)",
    )
    parser.add_argument(
        "--tag-size", type=float, default=0.05,
        help="Target printed tag side length in metres, measured at the outer "
             "edge of the black border (default: 0.05 = 50 mm)",
    )
    parser.add_argument(
        "--printer-scale", type=float, default=0.9444,
        help="Shrink factor applied by your printer (default: 0.9444, matches "
             "HP LaserJet M111w). Pass 1.0 to disable compensation.",
    )
    parser.add_argument(
        "--paper", type=str, default="letter",
        choices=sorted(PAPER_SIZES_MM.keys()),
        help="Paper size for the output page (default: letter). 'none' packs "
             "tags into a tight row strip with no margins.",
    )
    parser.add_argument(
        "--dpi", type=int, default=300,
        help="Render resolution in dots-per-inch (default: 300)",
    )
    parser.add_argument(
        "--no-labels", action="store_true",
        help="Don't print 'ID N' captions under each tag",
    )
    parser.add_argument(
        "-o", "--output", type=str, default="apriltags.pdf",
        help="Output file path. Extension selects format: .pdf (default) or .png",
    )
    args = parser.parse_args(argv)

    if args.printer_scale <= 0:
        raise SystemExit("--printer-scale must be > 0")
    if args.tag_size <= 0:
        raise SystemExit("--tag-size must be > 0")

    tag_ids = _parse_ids(args.ids)
    if not tag_ids:
        raise SystemExit("No tag IDs parsed from --ids")

    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)

    target_tag_m = args.tag_size
    rendered_tag_m = target_tag_m / args.printer_scale

    mm_to_px = args.dpi / 25.4
    tag_px = round(rendered_tag_m * 1000 * mm_to_px)
    quiet_px = round(tag_px * QUIET_ZONE_FRAC)
    cell_w_px = tag_px + 2 * quiet_px

    labels_on = not args.no_labels
    label_h_px = round(LABEL_HEIGHT_MM * mm_to_px) if labels_on else 0
    cell_h_px = cell_w_px + label_h_px

    paper = PAPER_SIZES_MM[args.paper]
    if paper is None:
        paper_w_mm = (cell_w_px / mm_to_px) * len(tag_ids)
        paper_h_mm = cell_h_px / mm_to_px
        margin_px = 0
    else:
        paper_w_mm, paper_h_mm = paper
        margin_px = round(PAGE_MARGIN_MM * mm_to_px)

    paper_w_px = round(paper_w_mm * mm_to_px)
    paper_h_px = round(paper_h_mm * mm_to_px)
    usable_w_px = paper_w_px - 2 * margin_px
    usable_h_px = paper_h_px - 2 * margin_px

    if paper is None:
        cols_per_page = len(tag_ids)
        rows_per_page = 1
    else:
        cols_per_page = max(1, usable_w_px // cell_w_px)
        rows_per_page = max(1, usable_h_px // cell_h_px)
        if cell_w_px > usable_w_px or cell_h_px > usable_h_px:
            raise SystemExit(
                f"A single tag ({target_tag_m * 1000:.1f} mm + quiet zone) "
                f"does not fit on {args.paper} with {PAGE_MARGIN_MM:.0f} mm "
                f"margins. Reduce --tag-size or pick a larger --paper."
            )

    tags_per_page = cols_per_page * rows_per_page
    n_pages = math.ceil(len(tag_ids) / tags_per_page)

    # Hershey SIMPLEX capital height at scale 1.0, thickness 2 is ~22 px.
    label_font = cv2.FONT_HERSHEY_SIMPLEX
    label_scale = (3.0 * mm_to_px) / 22.0 if labels_on else 0.0
    label_thickness = max(1, round(label_scale * 2))

    pages: list[np.ndarray] = []
    for page_idx in range(n_pages):
        canvas = np.full((paper_h_px, paper_w_px), 255, dtype=np.uint8)
        page_ids = tag_ids[page_idx * tags_per_page : (page_idx + 1) * tags_per_page]
        n_on_page = len(page_ids)
        rows_used = math.ceil(n_on_page / cols_per_page)

        grid_w_px = cols_per_page * cell_w_px
        grid_h_px = rows_used * cell_h_px
        origin_x = (paper_w_px - grid_w_px) // 2
        origin_y = (paper_h_px - grid_h_px) // 2

        for i, tag_id in enumerate(page_ids):
            row = i // cols_per_page
            col = i % cols_per_page
            tag_x = origin_x + col * cell_w_px + quiet_px
            tag_y = origin_y + row * cell_h_px + quiet_px
            marker = cv2.aruco.generateImageMarker(dictionary, tag_id, tag_px)
            canvas[tag_y : tag_y + tag_px, tag_x : tag_x + tag_px] = marker

            if labels_on:
                label = f"ID {tag_id}"
                (tw, th), _ = cv2.getTextSize(
                    label, label_font, label_scale, label_thickness
                )
                tx = tag_x + (tag_px - tw) // 2
                ty = tag_y + tag_px + quiet_px // 2 + th
                cv2.putText(
                    canvas, label, (tx, ty),
                    label_font, label_scale, 0, label_thickness, cv2.LINE_AA,
                )
        pages.append(canvas)

    output_path = Path(args.output)
    is_dir = (
        output_path.suffix == ""
        or args.output.endswith("/")
        or args.output.endswith("\\")
        or output_path.is_dir()
    )
    suffix = "" if is_dir else output_path.suffix.lower()

    if is_dir:
        output_path.mkdir(parents=True, exist_ok=True)
        saved_paths = []
        cell_size = tag_px + 2 * quiet_px
        for tag_id in tag_ids:
            single = np.full(
                (cell_size + label_h_px, cell_size), 255, dtype=np.uint8,
            )
            marker = cv2.aruco.generateImageMarker(dictionary, tag_id, tag_px)
            single[quiet_px : quiet_px + tag_px, quiet_px : quiet_px + tag_px] = marker
            if labels_on:
                label = f"ID {tag_id}"
                (tw, th), _ = cv2.getTextSize(
                    label, label_font, label_scale, label_thickness,
                )
                tx = (cell_size - tw) // 2
                ty = quiet_px + tag_px + quiet_px // 2 + th
                cv2.putText(
                    single, label, (tx, ty),
                    label_font, label_scale, 0, label_thickness, cv2.LINE_AA,
                )
            p = output_path / f"apriltag_{tag_id:03d}.png"
            cv2.imwrite(str(p), single)
            saved_paths.append(p)
    elif suffix == ".pdf":
        from PIL import Image

        pil_pages = [Image.fromarray(p) for p in pages]
        pil_pages[0].save(
            output_path,
            "PDF",
            resolution=float(args.dpi),
            save_all=True,
            append_images=pil_pages[1:],
        )
        saved_paths = [output_path]
    elif suffix == ".png":
        if len(pages) == 1:
            cv2.imwrite(str(output_path), pages[0])
            saved_paths = [output_path]
        else:
            stem = output_path.with_suffix("")
            saved_paths = []
            for i, p in enumerate(pages):
                path = Path(f"{stem}_p{i + 1}.png")
                cv2.imwrite(str(path), p)
                saved_paths.append(path)
    else:
        raise SystemExit(
            f"Unsupported output extension '{suffix}'. Use .pdf, .png, or a "
            f"directory path (e.g. -o tags/)."
        )

    compensated = args.printer_scale != 1.0
    target_mm = target_tag_m * 1000
    rendered_mm = rendered_tag_m * 1000

    if len(saved_paths) == 1:
        print(f"Saved {saved_paths[0]}")
    else:
        print(f"Saved {len(saved_paths)} file(s): {saved_paths[0]} .. {saved_paths[-1]}")
    ids_range = f"{tag_ids[0]}..{tag_ids[-1]}" if len(tag_ids) > 1 else f"{tag_ids[0]}"
    print(f"  Tags: {len(tag_ids)} ({ids_range}) across {n_pages} page(s)")
    if paper is not None:
        print(
            f"  Layout: {cols_per_page} col(s) x up to {rows_per_page} row(s) per page, "
            f"centered on {args.paper} ({paper_w_mm:.1f} x {paper_h_mm:.1f} mm)"
        )
    else:
        print(f"  Layout: tight strip ({paper_w_mm:.1f} x {paper_h_mm:.1f} mm)")
    if compensated:
        print(f"  Target printed tag size: {target_mm:.1f} mm")
        print(f"  Rendered size (pre-printer): {rendered_mm:.2f} mm")
        print(
            f"  Printer scale compensation: {args.printer_scale:.4f} "
            f"(pass --printer-scale 1.0 to disable)"
        )
    else:
        print(f"  Tag size: {target_mm:.1f} mm")
    print()
    print("Print at 100% scale / 'actual size' (NOT 'fit to page').")
    print(
        f"After printing, measure the OUTER edge of a tag's black border with "
        f"calipers: it should be {target_mm:.1f} mm. Pass whatever your calipers "
        f"read to AprilTagDetector(tag_size=...)."
    )


if __name__ == "__main__":
    main()
