"""Programmatic docstring completeness test for DOCS-03 and docs file checks for DOCS-04.

Verifies that every public class, function, and method in the eyehand.transforms,
eyehand.interfaces, and eyehand.calibration packages has a non-empty docstring.
Also verifies that required documentation files exist and contain the expected
sections.  A failure here means a symbol was added or modified without adequate
documentation, or a required docs file is missing.
"""

from __future__ import annotations

import inspect
import types
from pathlib import Path


def _collect_undocumented(module: types.ModuleType) -> list[str]:
    """Collect fully-qualified names of public symbols that lack docstrings.

    Inspects all public members of *module* (names not starting with ``_``).
    For each class found, also inspects its public methods.

    Args:
        module: The module to inspect.

    Returns:
        List of ``"module.Symbol"`` or ``"module.Class.method"`` strings for
        every public symbol that has a missing or empty ``__doc__`` attribute.
    """
    missing: list[str] = []
    module_name = module.__name__

    for name, obj in inspect.getmembers(module):
        if name.startswith("_"):
            continue

        # Only inspect objects actually defined in this module (skip re-exports
        # from other packages such as numpy, dataclasses, etc.).
        obj_module = getattr(obj, "__module__", None)
        if obj_module is None or not obj_module.startswith("eyehand"):
            continue

        qualified = f"{module_name}.{name}"

        if inspect.isclass(obj):
            if not (obj.__doc__ and obj.__doc__.strip()):
                missing.append(qualified)
            # Check public methods
            for mname, mobj in inspect.getmembers(obj, predicate=inspect.isfunction):
                if mname.startswith("_"):
                    continue
                if not (mobj.__doc__ and mobj.__doc__.strip()):
                    missing.append(f"{qualified}.{mname}")

        elif inspect.isfunction(obj):
            if not (obj.__doc__ and obj.__doc__.strip()):
                missing.append(qualified)

    return missing


def test_public_docstrings():
    """Every public class, function, and method in eyehand has a non-empty docstring."""
    import eyehand.calibration.hand_eye as hand_eye_mod
    import eyehand.calibration.intrinsics as intrinsics_mod
    import eyehand.calibration.store as store_mod
    import eyehand.calibration.verification as verification_mod
    import eyehand.interfaces.camera as camera_mod
    import eyehand.interfaces.robot as robot_mod
    import eyehand.localization.localizer as localizer_mod
    import eyehand.transforms.types as types_mod
    import eyehand.transforms.utils as utils_mod

    all_missing: list[str] = []
    for mod in (
        types_mod,
        utils_mod,
        robot_mod,
        camera_mod,
        intrinsics_mod,
        hand_eye_mod,
        store_mod,
        verification_mod,
        localizer_mod,
    ):
        all_missing.extend(_collect_undocumented(mod))

    assert not all_missing, (
        f"The following public symbols are missing non-empty docstrings "
        f"({len(all_missing)} total):\n"
        + "\n".join(f"  - {s}" for s in sorted(all_missing))
    )


def test_calibration_tips_exists():
    """docs/calibration_tips.md exists and contains all required sections.

    Verifies DOCS-04: the calibration tips document must cover the four
    topic areas needed for users to achieve good calibration quality.
    """
    tips_path = Path(__file__).parent.parent / "docs" / "calibration_tips.md"
    assert tips_path.exists(), (
        f"docs/calibration_tips.md not found at {tips_path}. "
        "Create this file as required by DOCS-04."
    )

    content = tips_path.read_text(encoding="utf-8")

    required_sections = [
        "Pose Count",
        "Rotation Coverage",
        "Board Printing",
        "Physical Measurement",
    ]
    missing_sections = [s for s in required_sections if s not in content]
    assert not missing_sections, (
        f"docs/calibration_tips.md is missing the following required sections "
        f"({len(missing_sections)} missing): "
        + ", ".join(f'"{s}"' for s in missing_sections)
    )


def test_readme_exists():
    """README.md exists at project root (DOCS-01)."""
    readme = Path(__file__).parent.parent / "README.md"
    assert readme.exists(), f"README.md not found at {readme}"


def test_readme_sections():
    """README.md contains all required sections (DOCS-01)."""
    readme = Path(__file__).parent.parent / "README.md"
    content = readme.read_text(encoding="utf-8")
    required = ["Installation", "Architecture", "Hardware Requirements"]
    missing = [s for s in required if s not in content]
    assert not missing, f"README.md missing sections: {missing}"


def test_usage_guide_exists():
    """docs/usage_guide.md exists (DOCS-02)."""
    guide = Path(__file__).parent.parent / "docs" / "usage_guide.md"
    assert guide.exists(), f"Usage guide not found at {guide}"


def test_usage_guide_sections():
    """docs/usage_guide.md contains the three pipeline phases (DOCS-02)."""
    guide = Path(__file__).parent.parent / "docs" / "usage_guide.md"
    content = guide.read_text(encoding="utf-8")
    required = ["Calibrate Intrinsics", "Calibrate Hand-Eye", "Locate Objects"]
    missing = [s for s in required if s not in content]
    assert not missing, f"Usage guide missing sections: {missing}"
