"""Pytest path configuration for the GeoFlow-DAMTransf test suite."""
from __future__ import annotations

import sys
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[2]  # .../GeoFlow_DAMTransf
WORKSPACE_ROOT = Path(__file__).resolve().parents[4]  # .../EchoSeg

for p in (PACKAGE_ROOT, WORKSPACE_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
