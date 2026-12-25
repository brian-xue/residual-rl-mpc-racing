"""uv run python -m pilot.console: see pilot/console/__init__.py."""

from __future__ import annotations

import argparse
import sys
import threading
import webbrowser


def main() -> int:
    ap = argparse.ArgumentParser(prog="python -m pilot.console", description="The control debugging console: a page in the browser, served from this computer.")
    ap.add_argument("--port", type=int, default=8230, help="0 takes a free one (default: 8230)")
    ap.add_argument("--no-browser", action="store_true", help="only print the address")
    a = ap.parse_args()
    print("loading...", flush=True)
    from ..session.setup import available_seeds, seeds
    from .server import serve

    try:
        server = serve(a.port)
    except OSError as e:
        print(f"error: port {a.port} cannot be used ({e.strerror}). Is a console running already? Otherwise try --port 0", file=sys.stderr)
        return 1
    url = f"http://127.0.0.1:{server.server_address[1]}"
    if missing := sorted(set(seeds()) - set(available_seeds())):
        print(f"no policy file for seed {', '.join(map(str, missing))}: runs that need one are not possible (docs/reproducing.md, 'Get the policy'). SlipMPC alone works")
    print(f"console: {url}   (stop with Ctrl-C)", flush=True)
    if not a.no_browser:
        threading.Timer(0.3, webbrowser.open, [url]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
