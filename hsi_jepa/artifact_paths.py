"""Portable paths within an independent checkout."""
import os
from pathlib import Path

RELEASE_ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = Path(os.environ.get("HSIJEPA_RESULTS_ROOT", RELEASE_ROOT / "runs")).expanduser().resolve()
def result_path(*parts):
    return RESULTS_ROOT.joinpath(*parts)
