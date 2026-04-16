"""eyehand.localization: workspace tag localization via eye-in-hand pipeline.

Re-exports the public API of :mod:`eyehand.localization.localizer`.
"""

from eyehand.localization.localizer import LocalizationResult, WorkspaceLocalizer

__all__ = ["WorkspaceLocalizer", "LocalizationResult"]
