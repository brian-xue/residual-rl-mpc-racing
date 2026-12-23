"""Drive the same lap with several controllers: same plan, friction and start state.

    uv run python -m pilot.compare --track Austin --controllers slip-mpc slip-rl --mu-scale 0.6
"""

from __future__ import annotations

import argparse

from .control import CONTROLLERS
from .demo import add_lap_options, execute, parse


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m pilot.compare", description="Drive the same lap with several controllers.")
    ap.add_argument("--controllers", nargs="+", choices=CONTROLLERS, default=list(CONTROLLERS), help="default: %(default)s")
    add_lap_options(ap)
    a = parse(ap, argv)
    execute(a, list(dict.fromkeys(a.controllers)))


if __name__ == "__main__":
    main()
