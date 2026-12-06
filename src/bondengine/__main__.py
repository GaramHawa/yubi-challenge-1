"""Module entry point for `python -m bondengine`."""

from __future__ import annotations

import sys

from bondengine.cli import main

if __name__ == "__main__":
    sys.exit(main())
