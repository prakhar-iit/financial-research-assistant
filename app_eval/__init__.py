"""Evaluation code. The backend package `app` lives in app_backend/, so put it on the
import path for `python -m app_eval...` run from the project root."""

import sys
from pathlib import Path

_BACKEND = Path(__file__).resolve().parents[1] / "app_backend"
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))
