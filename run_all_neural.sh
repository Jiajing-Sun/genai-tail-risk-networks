#!/usr/bin/env bash
# Run from the repository root with the active Python environment.
set -euo pipefail
cd "$(dirname "$0")"
PYTHON="${PYTHON:-python}"

# Use the manuscript's selected DDPM configuration; Tail-GAN is audit-only.
# MODE=seeds runs seeds 2 and 3 on the four first-quarter test refits.
DDPM_CFG="${DDPM_CFG:-}"
if [ -z "$DDPM_CFG" ]; then
  DDPM_CFG="$("$PYTHON" -c 'import json; c=json.load(open("run_configs.json"))["generators"]["DDPM"]; c.pop("seeds"); print(repr(c))')"
fi
case "${MODE:-main}" in
  main)
    DATES="2021-07-01 2021-10-01 2022-01-01 2022-04-01 2022-07-01 2022-10-01
2023-01-01 2023-04-01 2023-07-01 2023-10-01
2024-01-01 2024-04-01 2024-07-01 2024-10-01
2025-01-01 2025-04-01 2025-07-01 2025-10-01"
    SEEDS=1
    ;;
  seeds)
    DATES="2022-01-01 2023-01-01 2024-01-01 2025-01-01"
    SEEDS=2,3
    ;;
  *) echo "MODE must be main or seeds" >&2; exit 1 ;;
esac

# Require completed conventional refits instead of waiting for another process.
for date in $DATES; do
  if [ ! -f "outputs/refits/conf/$date/results_GARCH_s1.pkl" ]; then
    echo "Missing conventional refit for $date; run run_all_classic.sh first." >&2
    exit 1
  fi
done
for date in $DATES; do
  "$PYTHON" run_refit.py --date "$date" --gens DDPM --seeds "$SEEDS" \
    --workers "${W:-3}" --ddpm_cfg "$DDPM_CFG"
done
