#!/usr/bin/env bash
# Run the tests. Usage: ./check.sh            (all)
#                       ./check.sh -k red_flag (one group)
cd "$(dirname "$0")"
python3 -m pytest -q -p no:cacheprovider "$@"
