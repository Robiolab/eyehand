# Calibration Tips: Getting the Best Results

This document covers practical guidance for achieving accurate intrinsic and
hand-eye calibration results with eyehand.  Following these recommendations
reduces the most common failure modes and helps you achieve translation errors
below 5 mm on the touch test.

---

## Pose Count

- Collect **at least 15 poses** for hand-eye calibration (`PoseCollector` enforces this
  minimum and will refuse to proceed with fewer).
- For intrinsic calibration, collect **at least 10 images** from different angles and
  distances.
- More poses improve accuracy, but returns diminish past approximately 25 poses.
- The **PARK solver** (default) converges poorly with fewer than 10 pose pairs; providing
  too few poses can produce wildly inaccurate extrinsics without any error signal.
- Spread poses across the robot's workspace — do not cluster all poses in the same region.

---

## Rotation Coverage

- Aim for **at least 30 degrees of rotation** around each axis (X, Y, Z).
- Use `PoseCollector.coverage_report()` to check per-axis coverage in degrees before
  running calibration.
- `PoseCollector` automatically rejects **near-identity consecutive pairs** (less than
  5 degrees of change) to prevent redundant poses from diluting the dataset.
- Rotate the **robot wrist** to cover roll, pitch, and yaw — do not rely solely on
  translational moves, which provide minimal rotational diversity.
- Diverse orientations are more important than sheer pose count for hand-eye accuracy.

---

## Board Printing

- Print the ChArUco board on **rigid, flat material** such as foam board or aluminium
  composite panel.
- Avoid paper pinned to a wall — even small amounts of warping introduce systematic
  corner-detection errors that propagate directly into calibration.
- Use a **matte finish** to prevent specular reflections that confuse corner detection.
- Verify that the print scale is exactly 100%: measure a known dimension with calipers
  before use.
- The `square_length` and `marker_length` parameters **must match the physical board**
  exactly — even 1 mm of discrepancy propagates through the entire calibration pipeline.

---

## Physical Measurement

- Measure `square_length` and `marker_length` with **calipers**, not a ruler, to
  sub-millimetre accuracy.
- Even a 1 mm error in board dimensions propagates through both intrinsic and hand-eye
  calibration, producing systematic errors that cannot be corrected afterward.
- **The most common calibration failure mode** is providing incorrect board dimension
  parameters — double-check these values before every calibration session.
- Record the measured values alongside the resulting calibration JSON file for
  traceability; `CalibrationStore` metadata fields are a convenient place to add them.
- If you reprint the board, remeasure — print scale can vary between printers and paper
  sizes.

---

## Verifying Results

- Use **touch-test verification** (`TouchTestVerifier`) to quantify calibration quality
  numerically after every calibration session.
- **Translation error < 5 mm** is excellent for most pick-and-place and manipulation
  applications.
- **Translation error > 10 mm** suggests a systematic issue: suspect incorrect board
  dimensions, a wrong frame convention, or insufficient rotational coverage.
- If the **PARK and ANDREFF solvers disagree by more than 5 degrees**, the pose set
  likely lacks rotational diversity — collect more diverse poses and recalibrate.
- Re-run the touch test after any mechanical change to the camera mount, even if the
  calibration file has not changed.
