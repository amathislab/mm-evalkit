"""Combined gaze workflow for timestamped, head-relative target presentations."""

from .cli import main
from .pipeline import compare_gaze
from .rollout import Study

__all__ = ["Study", "compare_gaze", "main"]
