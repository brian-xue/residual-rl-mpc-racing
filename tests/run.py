"""Runs the tests and says which were skipped, and why. A skipped test is not a passed one.

    uv run python tests/run.py                             # all tests
    uv run python tests/run.py -k phase3 -k phase1         # those with one of these words in their name, as with ``python -m unittest -k``
    uv run python tests/run.py --no-skips -k phase3        # a skipped test counts as a failure

On GitHub the same list goes into the summary of the job.
"""

import argparse
import os
import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent


def main() -> int:
    ap = argparse.ArgumentParser(description="Run the tests and list the skipped ones.")
    ap.add_argument("-k", action="append", metavar="NAME", help="only tests with this in their name; can be given more than once")
    ap.add_argument("--no-skips", action="store_true", help="fail if a test was skipped")
    a = ap.parse_args()
    sys.path.insert(0, str(HERE.parent))
    loader = unittest.TestLoader()
    loader.testNamePatterns = [x if "*" in x else f"*{x}*" for x in a.k] if a.k else None
    result = unittest.TextTestRunner(verbosity=2).run(loader.discover(str(HERE), top_level_dir=str(HERE)))
    skipped = sorted((t.id(), why) for t, why in result.skipped)
    bad = len(result.failures) + len(result.errors) + len(result.unexpectedSuccesses)
    text = [f"{result.testsRun} tests: {result.testsRun - bad - len(skipped)} passed, {bad} failed, {len(skipped)} skipped", *(f"  skipped: {t}: {why}" for t, why in skipped)]
    if not result.testsRun:
        text.append("  no test has such a name")
    print("\n" + "\n".join(text), flush=True)
    if f := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(f, "a") as out:
            out.write(f"**{text[0]}**\n" + "".join(f"- {t.strip()}\n" for t in text[1:]) + "\n")
    return int(not result.testsRun or not result.wasSuccessful() or (a.no_skips and bool(skipped)))


if __name__ == "__main__":
    sys.exit(main())
