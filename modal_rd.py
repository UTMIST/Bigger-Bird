"""Compatibility for old `python -m modal_rd.<study>` commands.

New code imports the new packages. docs/MOVED_FILES.md lists where everything went.
The search path lets Python run the original scripts without copying them.
"""
from pathlib import Path

_root = Path(__file__).resolve().parent
__path__ = [str(_root / folder) for folder in (
    "bigger_bird/attention", "bigger_bird/eval", "bigger_bird/runtime",
    "experiments/prefill", "experiments/search", "experiments/atlas",
    "experiments/dual_memory", "experiments",
)]
