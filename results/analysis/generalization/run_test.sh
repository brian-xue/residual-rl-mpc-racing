#!/bin/bash
# The single test run (after freeze.json). About 10 min on 8 workers.
set -e
cd "$(dirname "$0")"
PY=../../../.venv/bin/python
ARMS=(SE R/s0 R/s1 R/s2 SE:c54)
$PY laps.py test "${ARMS[@]}"
$PY perturb.py test "${ARMS[@]}"
$PY report.py test
