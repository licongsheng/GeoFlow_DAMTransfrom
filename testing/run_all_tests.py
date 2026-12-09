"""Run all unit and regression tests for the GeoFlow-DAMTransf codebase."""
from __future__ import annotations

import sys
from pathlib import Path
import pytest

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = Path(__file__).resolve().parents[4]

for p in (PACKAGE_ROOT, WORKSPACE_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def main() -> int:
    tests_dir = PACKAGE_ROOT / "src" / "tests"
    return pytest.main([str(tests_dir), "-v"])


if __name__ == "__main__":
    raise SystemExit(main())
