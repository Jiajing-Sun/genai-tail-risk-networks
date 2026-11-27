#!/bin/bash
# Robustness per test refit once all four generators' seed-1 paths exist. Resumable.
cd "$(dirname "$0")"
for d in 2022-01-01 2022-04-01 2022-07-01 2022-10-01 2023-01-01 2023-04-01 2023-07-01 2023-10-01 2024-01-01 2024-04-01 2024-07-01 2024-10-01 2025-01-01 2025-04-01 2025-07-01 2025-10-01; do
  until [ -f ../outputs/refits/conf/$d/results_TG_s1.pkl ] && [ -f ../outputs/refits/conf/$d/results_DDPM_s1.pkl ]; do sleep 120; done
  ../.venv/bin/python robustness_networks.py --dates $d --workers ${W:-3} 2>&1 | grep --line-buffered -v -i "warn\|nanmean"
done
../.venv/bin/python robustness_networks.py --workers 3 2>&1 | grep --line-buffered -v -i "warn\|nanmean"
echo ROBUST_DONE
