#!/bin/bash
# Classical generators (SB, GARCH) for all refit dates; resumable (skips finished files).
cd "$(dirname "$0")"
for d in 2021-07-01 2021-10-01 2022-01-01 2022-04-01 2022-07-01 2022-10-01 2023-01-01 2023-04-01 2023-07-01 2023-10-01 2024-01-01 2024-04-01 2024-07-01 2024-10-01 2025-01-01 2025-04-01 2025-07-01 2025-10-01; do
  ../.venv/bin/python run_refit.py --date $d --gens SB,GARCH --workers ${W:-5} 2>&1 | grep -v -i "warn\|nanmean"
done
echo ALL_CLASSIC_DONE
