"""Whole laps from the standard starts (Experiments 2-4).

    .venv/bin/python results/analysis/generalization/laps.py seen|val|test ARM ...     # resumable; laps_<set>.csv
"""

import sys

from common import OUT, SEEN, TEST, VAL, cells, job, run

if __name__ == "__main__":
    which, arms = sys.argv[1], sys.argv[2:]
    tr = dict(seen=SEEN, val=VAL, test=TEST)[which]
    # dict.fromkeys: two nominal starts can move to the same allowed point, which is one lap, not two
    run([job(a, *c) for a in arms for c in dict.fromkeys(cells(tr))], OUT / f"laps_{which}.csv")
