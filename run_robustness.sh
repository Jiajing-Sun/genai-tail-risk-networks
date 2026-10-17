#!/usr/bin/env bash
# Run from the repository root with the active Python environment.
set -euo pipefail
cd "$(dirname "$0")"
PYTHON="${PYTHON:-python}"

# Require generated paths for the three methods in the main comparison.
DATES="2022-01-01 2022-04-01 2022-07-01 2022-10-01
2023-01-01 2023-04-01 2023-07-01 2023-10-01
2024-01-01 2024-04-01 2024-07-01 2024-10-01
2025-01-01 2025-04-01 2025-07-01 2025-10-01"
for date in $DATES; do
  for generator in SB GARCH DDPM; do
    if [ ! -f "outputs/refits/conf/$date/paths_${generator}_s1.npz" ]; then
      echo "Missing $generator paths for $date; complete the main refits first." >&2
      exit 1
    fi
  done
done

# Evaluate alternative quantiles, four-hour aggregation, and the negative control.
for date in $DATES; do
  "$PYTHON" robustness_networks.py --dates "$date" --workers "${W:-3}"
done
"$PYTHON" robustness_networks.py --workers "${W:-3}"
