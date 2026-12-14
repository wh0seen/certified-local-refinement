"""Where the stored artefacts live.

Resolved relative to this package so the code runs from any checkout, and overridable with the
CNA_RESULTS environment variable if you keep networks and result files elsewhere.
"""
from __future__ import annotations

import os
from pathlib import Path

RESULTS = Path(os.environ.get("CNA_RESULTS", Path(__file__).resolve().parent.parent / "results"))
RESULTS.mkdir(parents=True, exist_ok=True)
