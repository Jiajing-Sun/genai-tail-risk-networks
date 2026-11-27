#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

python_cmd="${PYTHON:-python}"
dates="$("$python_cmd" -c 'import json; print(*json.load(open("../configs/run_configs.json"))["sample"]["refit_dates_test"])')"
for date in $dates; do
    for generator in SB GARCH DDPM; do
        if [[ ! -f "../outputs/refits/conf/$date/paths_${generator}_s1.npz" ]]; then
            echo "Missing $generator paths for $date. Finish the primary refits first." >&2
            exit 1
        fi
    done
done

"$python_cmd" robustness_networks.py --workers "${W:-3}"
