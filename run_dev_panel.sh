#!/usr/bin/env bash
# Run from the repository root with the active Python environment.
set -euo pipefail
cd "$(dirname "$0")"
PYTHON="${PYTHON:-python}"

# Refit conventional generators on the alternative asset panel (30 bootstraps).
DATES="2022-01-01 2022-04-01 2022-07-01 2022-10-01
2023-01-01 2023-04-01 2023-07-01 2023-10-01
2024-01-01 2024-04-01 2024-07-01 2024-10-01
2025-01-01 2025-04-01 2025-07-01 2025-10-01"
for date in $DATES; do
  "$PYTHON" run_refit.py --panel dev --date "$date" --gens SB,GARCH --B 30 --workers "${W:-4}"
done
