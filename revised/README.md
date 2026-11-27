# Revised replication code

This directory contains the source files for the November 2026 revision. Download and extract the [Online Resource 4 archive](https://github.com/Jiajing-Sun/genai-tail-risk-networks/releases/tag/paper-v1.0.0) to run the saved-result workflows with the accompanying numerical inputs, manifests, and article materials. Commands in the package guide below use the extracted ZIP as their working directory unless otherwise stated.

## Online Resource 4 package guide

Prepared after the 7 November 2026 stationary-bootstrap boundary correction.
This package contains the final revised manuscript, reviewer follow-up
analyses, compact numerical results and verification reports.

The revised code records every geometric SB restart and matches eligible
regression rows. Corrections cover the primary/validation panels, FRM,
alternative specifications, the alternative universe and all 200 conventional
simulation replications: 199 estimable and one explicit structural failure at
SB mean block length one. Recovery uses all planned replications; network/ES
means disclose the finite-case denominator. The short-block conditional sampler
preserves the SB law and original draws, but not scalar replenishment's PRNG
mapping. Revised tables/figures and compact results are under
outputs/. The original dated protocol and freeze log are retained; the new
correction is documented separately in docs/REVISION_20261107_BOUNDARY_CORRECTION.txt.

Saved-result reproduction and a complete rerun are different operations.
Corrected compact refits retain boundary_version and FRM row metadata. Supplied
evaluation CSVs and result pickles support rebuilding the article's tables and
figures. Compact files omit diagnostic blocks, full generated paths and model
checkpoints; they do not alone rerun energy-distance evaluation or neural
training. Asset-summary Table 1 additionally needs the documented observed
return panel. No raw or processed exchange price data are redistributed; use
the acquisition scripts and checksum manifest. The clean saved-result test
used that external return panel for Table 1 and is recorded precisely in
outputs/provenance/clean_rebuild_report.json.

The top-level code/common.py defaults to this package root for data acquisition
and outputs, so a fresh run does not write outside the archive. To build from
compact results, set REFITS_DIR to outputs/compact_refits (an absolute path is
recommended), then run the documented table-generation scripts. To run the
legacy migration queue, TAILRISK_SOURCE_ROOT must point to a complete archived
source project with its full refit paths and processed data; this optional
audit workflow has stronger input requirements than saved-result rebuilding.

Numerical baselines from the submitted archive are preserved separately under
outputs/submitted_20261024/. The file outputs/provenance/legacy_sb_path_hashes.json
contains hashes of every original SB scenario array. After obtaining the
documented processed return panels, code/validate_legacy_sb_paths.py regenerates
all 34 original arrays from their saved block lengths and sampling seed 1001,
checking their hashes without storing full generated paths in this package.

Analytical figure filenames differ from article numbering: article figures
1–6 correspond to F1,F6,F2,F3,F4,F5 respectively. The manuscript directory contains the article-ordered figure files.
SHA256SUMS.txt records the distributed files after manuscript and follow-up
analyses were added; verification reports are under outputs/provenance/.

## Environment
- macOS on Apple M2 Max (12 CPU cores; Apple GPU used via PyTorch MPS for the neural generators).
- Python 3.14.6 in a virtual environment (`.venv`). Package versions are listed in `outputs/logs/environment.txt`, produced with `pip freeze`. Main packages: numpy, pandas, scipy, statsmodels, arch, scikit-learn, matplotlib, python-docx, torch 2.14.1.
- Network estimation is single-threaded per process (`VECLIB_MAXIMUM_THREADS=1`) and parallelised across processes.
- The machine was shared with unrelated jobs during the run, so reported wall-clock times are upper bounds.

Create the environment:

```bash
python3.14 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

## Execution order (run from `code/`; long jobs can be started detached with `launch_detached.py`)
| Step | Command | Output |
|---|---|---|
| 1 Inventory and eligibility (pre-2022 information only) | `../.venv/bin/python 01_inventory.py` | `outputs/tables/asset_inventory_binance_usdt.csv` |
| 2 Binance hourly archives and checksums | `../.venv/bin/python 02_download_binance.py BTCUSDT ETHUSDT BNBUSDT DOGEUSDT XRPUSDT ADAUSDT MATICUSDT LTCUSDT LINKUSDT EOSUSDT TRXUSDT XLMUSDT ETCUSDT POLUSDT AUSDT` | `data/raw/binance_1h/`, `outputs/tables/data_manifest_binance_1h.csv` |
| 3 Kraken subset (HTTP range reads) | `../.venv/bin/python 03_kraken_extract.py XBTUSD ETHUSD XDGUSD XRPUSD ADAUSD LTCUSD LINKUSD EOSUSD MATICUSD POLUSD BNBUSD TRXUSD XLMUSD ETCUSD AUSD` | `data/raw/kraken_60/`, `outputs/tables/data_manifest_kraken_60.csv` |
| 4 Cleaned panels | `../.venv/bin/python 04_build_panel.py` | `data/processed/*.pkl`, `outputs/tables/cleaning_report_*.csv` |
| 5 Kraken panel | `../.venv/bin/python 05_kraken_panel.py` | `outputs/tables/kraken_coverage.csv` |
| 6 Neural pilots (validation refits only) | `pilot_neural.py`; Tail-GAN audit pilots `audit/pilot_tailgan_v21.py`, `audit/pilot_tailgan_v3.py` | `outputs/tables/pilot_*.csv` |
| 7 Refits (18 dates: 2 validation + 16 test) | `./run_all_classic.sh`; `GENS=DDPM ... ./run_all_neural.sh` (see script header) | `outputs/refits/conf/<date>/` |
| 8 Development panel | `./run_dev_panel.sh` | `outputs/refits/dev/<date>/` |
| 9 Network evaluation | `evaluate_networks.py --dates all`; `evaluate_networks.py --panel dev --dates test` | `outputs/tables/rq1_*`, `rq2_*` |
| 10 Allocation evaluation | `evaluate_allocation.py`; `evaluate_allocation.py --panel dev` | `outputs/tables/rq3_*` |
| 11 Strategy VaR/ES yardstick | `tg_target_metric.py` | `outputs/tables/tg_target_metric_conf.csv` |
| 12 Robustness (τ, 4-hour, negative control) | `./run_robustness.sh` | `outputs/tables/robust_variants_conf.csv`, `negative_control_conf.csv` |
| 13 Reference uncertainty; conventions; market state | `reference_uncertainty.py`; `supplementary_analyses.py` | `T11_*`, `T16_*`, `T17_*`, `F6_*` |
| 14 Seed sensitivity | `MODE=seeds ... ./run_all_neural.sh`; `seed_sensitivity.py` | `T12_*` |
| 15 Kraken robustness | `kraken_robustness.py` | `kraken_network_comparison.csv`, `kraken_allocation.csv` |
| 16 Corrected simulations | Revised `code/sim_study.py`; concrete fresh-run and legacy-migration commands are in [the simulation guide](docs/CORRECTED_SIMULATION_README.md). Saved results use `sim_evaluate.py`. | `outputs/simulation/`, `outputs/tables/sim_*.csv` |
| 17 Tail-GAN audit | `audit/tailgan_benchmark.py 3000 1e-4 1e-5 1 scaled` (selection; also `1e-6`, and unscaled checks); `audit/tailgan_benchmark.py eval 3000 1e-4 1e-5 SEED SCALE` for SEED 1–3 at SCALE 1 and SEED 1 at SCALE 0.25, 4 (evaluation); `audit/tailgan_benchmark.py decide` (applies the pass rule; checks the recorded decision) | `outputs/tables/tailgan_benchmark*.json`, `tailgan_audit_decision.json`, `T18_*` |
| 18 Tables and figures | `make_tables_figures.py` | `outputs/tables/T*.csv`, `outputs/figures/F*.png|pdf` |

The initial Tail-GAN implementation (`audit/tailgan_v21.py`, label `TG`) is retained only for the implementation audit. The author-aligned version is `audit/gens_tailgan_v3.py` (label `TG3`). Main tables include `TG3` only if `outputs/tables/tailgan_audit_decision.json` records a pass; it records a failure, so no `TG3` crypto refits were run.


## Hardware and approximate runtimes (measured on the shared Apple M2 Max, 12 CPU cores, 64 GB RAM, Metal GPU)
| Component | Approximate runtime | Retraining needed? |
|---|---|---|
| Data download, steps 1–5 (~100 MB) | 10–30 min, network-dependent | no |
| One refit, conventional generators: reference network, 100 bootstrap networks, SB/GARCH (5 workers) | 5–60 min, depending on machine load | yes, to regenerate `outputs/refits` |
| One DDPM fit (6,000 iterations, GPU) plus sampling and networks | ≈ 20–25 min | yes |
| One Tail-GAN v3 benchmark run (3,000 iterations, GPU) | ≈ 18 min alone; ≈ 50–110 min when several runs share the GPU | yes |
| All 18 refits × all generators | ≈ 1–2 days on this machine | yes |
| Classical simulations (4 batches × 50 replications, 6 workers) | ≈ 1–3 h per batch | yes |
| DDPM simulations (4 replications per design, both designs run concurrently) | ≈ 2 h 15 min in total (21–23 min per replication; the first replication took ≈ 67 min under GPU contention) | yes |
| Tables and figures from saved results | < 5 min | no |
| Manuscript build | < 1 min | no |

## Rebuilding tables, figures and the manuscript from saved results (no retraining)
The package includes `outputs/compact_refits/`: networks, penalties, FRM values, timings and future-quarter networks for every refit, in the same file layout as the full outputs. It also includes all evaluation outputs (`outputs/tables/*.csv`, `outputs/*.pkl`, `outputs/simulation/`).

```bash
cd code && export REFITS_DIR=../outputs/compact_refits
../.venv/bin/python 01_inventory.py && ../.venv/bin/python 02_download_binance.py BTCUSDT ETHUSDT BNBUSDT DOGEUSDT XRPUSDT ADAUSDT MATICUSDT LTCUSDT LINKUSDT EOSUSDT TRXUSDT XLMUSDT ETCUSDT POLUSDT AUSDT && ../.venv/bin/python 04_build_panel.py   # needed for Table 1 and the volatility threshold
../.venv/bin/python make_tables_figures.py
../.venv/bin/python reference_uncertainty.py && ../.venv/bin/python supplementary_analyses.py && ../.venv/bin/python seed_sensitivity.py
```

The *evaluation* scripts (`evaluate_networks.py`, `robustness_networks.py`, `tg_target_metric.py`) need the full refit outputs, including generated paths and per-panel diagnostic blocks (2.6 GB). These are not shipped and can be regenerated only by retraining (step 7). A complete clean rerun from raw data was **not** performed as a single job: the results were produced by the resumable drivers listed above, and several of them were restarted after machine and session interruptions. The submitted baselines are preserved separately. The restart-aware SB correction deliberately recomputed the affected networks under the separately documented correction rule, while retaining original draws and unaffected generators.

## Data redistribution
Binance and Kraken data are obtained from their official public archives under the providers' terms. The package therefore contains no raw or processed price data, only scripts to download them and a manifest (`outputs/tables/data_manifest_all.csv`) with URLs, retrieval dates, row counts and SHA-256/CRC-32 checksums for integrity checks.

## Superseded and audit code
`code/audit/` keeps superseded and audit code apart from the final pipeline:
- `tailgan_v21.py`, `pilot_tailgan_v21.py`: the initial Tail-GAN implementation (v2.1), superseded;
- `gens_tailgan_v3.py`, `tailgan_benchmark.py`, `pilot_tailgan_v3.py`: the author-aligned version and its bounded benchmark audit, which it failed;
- `run_followups_superseded.sh`: the original follow-up queue (its neural-simulation part was stopped before saving output).

They are the implementation-audit record described in the protocol (Change 5) and in Online Resource 3, and they are not part of the method comparison.

## Seeds
- Moving-block bootstrap reference band: `numpy.random.default_rng(20261014)`.
- FRM bootstrap band: `default_rng(777)`.
- Generators: training seed `s` ∈ {1, 2, 3}; sampling seed `1000 + s`.
- Benchmark portfolios: `default_rng(2024)`.
- Tail-GAN strategy set: `default_rng(12345)`.
- Paired bootstrap of realised losses: `default_rng(7)`.
- Tail-GAN benchmark: process parameters, training and validation samples from `default_rng(2026)`; independent evaluation and floor samples from `default_rng(777)`; training seeds 1–3; sampling seed 100 + seed (evaluation phase).
- Simulations: training sample seed `50000 + 7·rep + n` (design B adds 1,000,003); reference samples `10000`.

## Protocol
`docs/PROTOCOL.md` fixes the design. It was time-stamped and hashed before any test-period computation (`docs/protocol_freeze_log.txt`). That historical freeze record is preserved unchanged. The later reviewer correction is documented separately in docs/REVISION_20261107_BOUNDARY_CORRECTION.txt, with its code and result provenance under outputs/provenance/.

## Reviewer follow-up extension

The complete follow-up code, compact numerical results and red supplement
fragments are included. See [the follow-up reproduction guide](docs/REVIEW_FOLLOWUPS_README.md)
for saved-result rebuilding, omitted data/path inputs, and precise limitations.
