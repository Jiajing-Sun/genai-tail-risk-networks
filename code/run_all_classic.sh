#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

python_cmd="${PYTHON:-python}"
dates="$("$python_cmd" -c 'import json; s = json.load(open("../configs/run_configs.json"))["sample"]; print(*s["refit_dates_validation"], *s["refit_dates_test"])')"
for date in $dates; do
    "$python_cmd" run_refit.py --date "$date" --gens SB,GARCH --workers "${W:-5}"
done
