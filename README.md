# Do generated cryptocurrency scenarios preserve conditional tail networks?

This repository contains the replication code for the final accepted version of the article by Jiajing Sun, Ruting Wang and Junda Wu in *Management & Marketing*. The replication package cited in the article is archived as Online Resource 4. [GitHub release `paper-v1.0.0`](https://github.com/Jiajing-Sun/genai-tail-risk-networks/releases/tag/paper-v1.0.0)

The analysis compares stationary bootstrap, GJR-GARCH with a Student-t copula, and diffusion scenarios using marginal and risk diagnostics, conditional tail networks, and portfolio allocation. [Article DOI](https://doi.org/10.1007/s44491-026-00044-3)

## Start here

Use Python 3.14 and run the commands from the repository root. The pinned environment was tested with Python 3.14.6 on Apple Silicon.

```bash
git clone https://github.com/Jiajing-Sun/genai-tail-risk-networks.git
cd genai-tail-risk-networks
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s code -p 'test_*.py'
```

The tests exercise stationary-bootstrap restart handling, lag eligibility, and aggregation using synthetic inputs.

## Rebuild the paper results

The first command downloads the 86 MiB Online Resource 4 archive from this repository's fixed release, checks its SHA-256, and installs the saved numerical inputs. It keeps existing files. Use a fresh checkout when comparing against the published results. [Online Resource 4 release](https://github.com/Jiajing-Sun/genai-tail-risk-networks/releases/tag/paper-v1.0.0)

```bash
python code/fetch_replication_inputs.py
python code/rebuild_followup_summaries.py
REFITS_DIR="$PWD/outputs/compact_refits" MPLBACKEND=Agg \
  python code/make_tables_figures.py t2 rq figs rq3 sim robust dev audit supp
```

If you already downloaded the ZIP, use `python code/fetch_replication_inputs.py --archive /path/to/Online_Resource_4_Replication_package.zip`. The supplement rebuild checks 16 numerical tables and writes its report to `outputs/provenance/followup_compact_rebuild.json`. Tables and figures are written to `outputs/tables/` and `outputs/figures/`. The asset-summary table (`t1`) also needs the observed Binance return panel. [Supplementary analysis commands and input requirements](docs/SUPPLEMENTARY_ANALYSES.md)

## Refit from exchange data

The acquisition scripts retrieve public hourly data from Binance and Kraken. The repository and the release contain the recorded source URLs and checksums. Acquire and clean the data before running the refits. Full scenario estimation and simulation can take hours to days. Use a separate checkout if you also want to preserve the saved-result reconstruction. [Data sources and cleaning](docs/Data_manifest_and_cleaning_report.md)

```bash
python code/02_download_binance.py BTCUSDT ETHUSDT BNBUSDT DOGEUSDT XRPUSDT ADAUSDT \
  MATICUSDT LTCUSDT LINKUSDT EOSUSDT TRXUSDT XLMUSDT ETCUSDT POLUSDT AUSDT
python code/04_build_panel.py
python code/make_tables_figures.py t1

# Start with a single conventional refit.
python code/run_refit.py --date 2022-01-01 --gens SB,GARCH --workers 4

# Main and sensitivity refits. W sets the worker count.
bash code/run_all_classic.sh
bash code/run_all_neural.sh
MODE=seeds bash code/run_all_neural.sh
bash code/run_dev_panel.sh
```

The archived asset-inventory results are sufficient to identify the paper's fixed panels. To regenerate the liquidity-based selection from the exchange inventory, run `python code/01_inventory.py` before the panel download.

```bash
# Evaluate the generated networks and allocation rules.
python code/evaluate_networks.py --dates all
python code/evaluate_networks.py --panel dev --dates test
python code/evaluate_allocation.py
python code/evaluate_allocation.py --panel dev
python code/reference_uncertainty.py
python code/supplementary_analyses.py
python code/seed_sensitivity.py
bash code/run_robustness.sh

# Matched Kraken USD sensitivity analysis.
python code/03_kraken_extract.py XBTUSD ETHUSD XDGUSD XRPUSD ADAUSD LTCUSD LINKUSD \
  EOSUSD MATICUSD POLUSD BNBUSD TRXUSD XLMUSD ETCUSD AUSD
python code/05_kraken_panel.py
python code/kraken_robustness.py
```

If the Kraken host does not respond to range requests, use its complete archive and extract the relevant `*_60.csv` members into `data/raw/kraken_60/` before running `code/05_kraken_panel.py`. [Kraken OHLCVT archives](https://support.kraken.com/articles/360047124832-downloadable-historical-ohlcvt-open-high-low-close-volume-trades-data)

For the controlled experiments, the [simulation guide](docs/CORRECTED_SIMULATION_README.md) gives the four classical simulation runs and their sample sizes. The [protocol](docs/PROTOCOL.md) records the selected diffusion settings and simulation design. The compact release contains saved estimates and diagnostics. A full rerun regenerates the underlying scenario paths and model fits. Historical path checks and the diffusion clipping analysis have additional requirements documented in the [supplementary analysis guide](docs/SUPPLEMENTARY_ANALYSES.md).

## Article supplements

| Online Resource | Contents | Location |
| --- | --- | --- |
| 1 | Data manifest and cleaning report | [Data and cleaning guide](docs/Data_manifest_and_cleaning_report.md) and `outputs/tables/data_manifest_all.csv` in the release |
| 2 | Analysis protocol, change log and freeze record | [Protocol](docs/PROTOCOL.md) and [freeze log](docs/protocol_freeze_log.txt) |
| 3 | Supplementary results, the Tail-GAN implementation audit and computational details | [Supplementary analysis guide](docs/SUPPLEMENTARY_ANALYSES.md) and the corresponding scripts |
| 4 | Code, saved analytical inputs, checksums and copies of Resources 1–3 | [Download the fixed archive](https://github.com/Jiajing-Sun/genai-tail-risk-networks/releases/download/paper-v1.0.0/Online_Resource_4_Replication_package.zip) |

The archived PDFs are `manuscript/supplement_1.pdf` through `manuscript/supplement_3.pdf` within the ZIP's `replication_package/` directory.

Analysis drivers are in `code/`, and the study settings are in [configs/run_configs.json](configs/run_configs.json). The dated directories contain the code used for the supplementary analyses. Tail-GAN scripts under `code/audit/` reproduce the implementation audit reported in Online Resource 3. [Stationary-bootstrap correction record](docs/REVISION_20261107_BOUNDARY_CORRECTION.txt)
