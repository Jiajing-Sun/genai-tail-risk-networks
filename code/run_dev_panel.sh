#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

python_cmd="${PYTHON:-python}"
dates="$("$python_cmd" -c 'import json; print(*json.load(open("../configs/run_configs.json"))["sample"]["refit_dates_test"])')"
for date in $dates; do
    "$python_cmd" run_refit.py --panel dev --date "$date" --gens SB,GARCH --B 30 --workers "${W:-4}"
done
