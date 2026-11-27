#!/bin/bash
# Robustness panel (proposal's development assets): classical generators, B = 30.
cd "$(dirname "$0")"
until grep -q ALL_CLASSIC_DONE ../outputs/logs/refits_classic.log; do sleep 120; done
for d in 2022-01-01 2022-04-01 2022-07-01 2022-10-01 2023-01-01 2023-04-01 2023-07-01 2023-10-01 2024-01-01 2024-04-01 2024-07-01 2024-10-01 2025-01-01 2025-04-01 2025-07-01 2025-10-01; do
  ../.venv/bin/python run_refit.py --panel dev --date $d --gens SB,GARCH --B 30 --workers ${W:-4} 2>&1 | grep --line-buffered -v -i "warn\|nanmean"
done
echo DEV_DONE
