"""Combined gaze workflow for timestamped, head-relative target presentations."""

from .cli import main
from .controls import Control
from .pipeline import compare_gaze
from .rollout import Study

__all__ = ["Control", "Study", "compare_gaze", "main"]
