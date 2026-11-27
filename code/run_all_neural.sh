#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

python_cmd="${PYTHON:-python}"
case "${MODE:-main}" in
    main)
        dates="$("$python_cmd" -c 'import json; s = json.load(open("../configs/run_configs.json"))["sample"]; print(*s["refit_dates_validation"], *s["refit_dates_test"])')"
        seeds=1
        ;;
    seeds)
        dates="$("$python_cmd" -c 'import json; dates = json.load(open("../configs/run_configs.json"))["sample"]["refit_dates_test"]; print(*(d for d in dates if d[5:7] == "01"))')"
        seeds=2,3
        ;;
    *)
        echo "MODE must be main or seeds." >&2
        exit 1
        ;;
esac

ddpm_cfg="${DDPM_CFG:-$("$python_cmd" -c 'import json; c = json.load(open("../configs/run_configs.json"))["generators"]["DDPM"]; del c["seeds"]; print(repr(c))')}"
for date in $dates; do
    if [[ ! -f "../outputs/refits/conf/$date/results_GARCH_s1.pkl" ]]; then
        echo "Missing conventional refit for $date. Run code/run_all_classic.sh first." >&2
        exit 1
    fi
done
for date in $dates; do
    "$python_cmd" run_refit.py --date "$date" --gens DDPM --seeds "$seeds" \
        --workers "${W:-3}" --ddpm_cfg "$ddpm_cfg"
done
