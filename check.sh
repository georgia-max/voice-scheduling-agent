#!/usr/bin/env bash
# Run the offline tests. Usage: ./check.sh              (all offline tests)
#                               ./check.sh -k red_flag   (one group)
#                               ./check.sh -m live       (live checks; needs OPENROUTER_API_KEY)
cd "$(dirname "$0")"
PY=python3
[ -x .venv/bin/python ] && PY=.venv/bin/python
"$PY" -m pytest -q -p no:cacheprovider -m "not live" "$@"
