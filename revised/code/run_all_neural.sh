#!/bin/bash
# Neural generators for all refit dates (seed 1), or (MODE=seeds) seeds 2-3.
# Waits for each date's reference and
# classical results so that it never races the classical driver. Resumable.
# Seeds 2-3 are run on the four Q1 test refits (Protocol v2.0).
# Configurations are those selected in the pilot (docs/PROTOCOL.md, Version 2.0).
cd "$(dirname "$0")"
TG_CFG="${TG_CFG:?set TG_CFG}"
DDPM_CFG="${DDPM_CFG:?set DDPM_CFG}"
MODE="${MODE:-main}"
if [ "$MODE" = "main" ]; then
  DATES="2021-07-01 2021-10-01 2022-01-01 2022-04-01 2022-07-01 2022-10-01 2023-01-01 2023-04-01 2023-07-01 2023-10-01 2024-01-01 2024-04-01 2024-07-01 2024-10-01 2025-01-01 2025-04-01 2025-07-01 2025-10-01"
  SEEDS=1
else
  DATES="2022-01-01 2023-01-01 2024-01-01 2025-01-01"
  SEEDS=2,3
fi
for d in $DATES; do
  until [ -f ../outputs/refits/conf/$d/results_GARCH_s1.pkl ]; do sleep 60; done
  ../.venv/bin/python run_refit.py --date $d --gens ${GENS:-TG,DDPM} --seeds $SEEDS --workers ${W:-3} \
     --tg_cfg "$TG_CFG" --ddpm_cfg "$DDPM_CFG" 2>&1 | grep --line-buffered -v -i "warn\|nanmean\|detach"
done
echo ALL_NEURAL_${MODE}_DONE
