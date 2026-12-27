"""Entry point for `python -m campuslens`."""

from __future__ import annotations

import sys

from campuslens.cli import main

if __name__ == "__main__":
    sys.exit(main())
