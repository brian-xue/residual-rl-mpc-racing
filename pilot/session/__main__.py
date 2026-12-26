"""uv run python -m pilot.session: see pilot/session/check.py."""

import sys

from .check import main

if __name__ == "__main__":
    sys.exit(main())
