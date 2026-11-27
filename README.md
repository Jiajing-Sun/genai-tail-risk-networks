# Do generated cryptocurrency scenarios preserve conditional tail networks?

Replication materials for the article by Jiajing Sun, Ruting Wang and Junda Wu (DOI [10.1007/s44491-026-00044-3](https://doi.org/10.1007/s44491-026-00044-3)).

## November 2026 revision

- [Online Resource 4 — full replication package](https://github.com/Jiajing-Sun/genai-tail-risk-networks/releases/tag/paper-v1.0.0)
- [Revised analysis code and package instructions](revised/)

| Online resource | Contents | Where to find it |
| --- | --- | --- |
| 1 | Data manifest and cleaning report | `manuscript/supplement_1.pdf` in the ZIP. The corresponding CSV is `outputs/tables/data_manifest_all.csv`. |
| 2 | Analysis protocol, change log and freeze record | `manuscript/supplement_2.pdf` in the ZIP, with the protocol and freeze log under `docs/`. |
| 3 | Supplementary analyses, Tail-GAN implementation audit and computational details | `manuscript/supplement_3.pdf` in the ZIP, with follow-up analyses under `Revision_20261107/`. |
| 4 | Revised replication package | Release asset `Online_Resource_4_Replication_package.zip` |

Paths inside the archive are relative to its `replication_package/` directory. The PDFs in the ZIP match the three author-supplied PDFs from the November revision. The ZIP includes the file-level data manifest with checksums and saved analytical outputs. The data acquisition scripts retrieve exchange data from Binance and Kraken.

The October 2026 source and its commands are retained below for reference.

## October 2026 source

Analysis code for **Can Generative AI Preserve Tail-Risk Networks? Evidence from Cryptocurrency Markets**, by Jiajing Sun, Ruting Wang, and Junda Wu.

The study compares distributional diagnostics, conditional lower-tail network preservation, and allocation outcomes using hourly cryptocurrency returns. The main comparison comprises the stationary bootstrap, GJR-GARCH-t with a Student-t copula, and DDPM. Tail-GAN implementations are retained as explicitly labelled audit material; they are not part of the main comparison.

## Layout

The October 2026 Python and shell scripts live in the repository root. Running the analyses creates `data/` and `outputs/`, whose subdirectories separate downloaded archives, processed panels, refits, tables, figures, and simulation results. These generated files are not tracked by Git.

This is a source-code repository. It does not include price data, trained models, saved estimates, manuscript files, editorial correspondence, or local execution logs. Public input data are downloaded by the supplied scripts. Existing numerical routines, sample definitions, and random seeds are retained; the public version reorganises paths, formats the code, adds explanatory comments, and makes the batch entry points portable.

## Installation

The original analyses used Python 3.14.6, NumPy 2.5.4, and PyTorch 2.14.1 on an Apple M2 Max. `requirements.txt` records the original pinned environment. Neural code selects MPS when available and otherwise uses CPU; this implementation does not automatically select CUDA. Full estimation is computationally intensive: the original complete refit schedule took roughly one to two days on the study machine, with additional simulation and audit runs.

```bash
git clone https://github.com/Jiajing-Sun/genai-tail-risk-networks.git
cd genai-tail-risk-networks
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run commands from the repository root. Shell drivers use the active `python`, or a supplied `PYTHON` executable, and stop on errors. `W` sets their worker count. Complete each stage before the next; batch scripts do not wait for background jobs.

## Files

### Data acquisition and construction

| File | Purpose |
| --- | --- |
| [`01_inventory.py`](01_inventory.py) | Identify eligible Binance USDT pairs and rank them using pre-2022 quote volume. |
| [`02_download_binance.py`](02_download_binance.py) | Download monthly Binance hourly archives, verify checksums, and save a file manifest. |
| [`03_kraken_extract.py`](03_kraken_extract.py) | Read selected hourly series from the multipart Kraken archive using HTTP range requests and CRC checks. |
| [`04_build_panel.py`](04_build_panel.py) | Build Binance hourly and four-hour panels, handling missing hours and documented token migrations. |
| [`05_kraken_panel.py`](05_kraken_panel.py) | Build the matched Kraken USD panel and report asset coverage. |

### Core estimation and model utilities

| File | Purpose |
| --- | --- |
| [`common.py`](common.py) | Define project paths, sample dates, download helpers, and Binance timestamp parsing. |
| [`netlib.py`](netlib.py) | Estimate conditional quantile networks, choose penalties by GACV, rank nodes, and compute the FRM index. |
| [`gens_classic.py`](gens_classic.py) | Fit and sample the joint stationary bootstrap and GJR-GARCH-t/Student-t-copula generators. |
| [`gens_neural.py`](gens_neural.py) | Fit and sample the DDPM; provide shared training-window and strategy-P&L utilities. |
| [`diagnostics.py`](diagnostics.py) | Compute distributional diagnostics, portfolio VaR/ES, energy distance, and network discrepancies. |
| [`backtest.py`](backtest.py) | Apply quarterly portfolio weights with execution lags, weight drift, transaction costs, and token migrations. |

### Analysis entry points

| File | Purpose |
| --- | --- |
| [`pilot_neural.py`](pilot_neural.py) | Compare neural configurations on the two validation refits using general diagnostics. |
| [`run_refit.py`](run_refit.py) | Fit one rolling window, generate scenario panels, and save reference networks, bootstrap bands, and diagnostics. |
| [`evaluate_networks.py`](evaluate_networks.py) | Aggregate saved refits into network-fidelity and distributional-diagnostic comparison tables. |
| [`evaluate_allocation.py`](evaluate_allocation.py) | Evaluate historical and synthetic network allocations, risk matching, execution variants, and paired uncertainty intervals. |
| [`reference_uncertainty.py`](reference_uncertainty.py) | Compare generated top-three sets with bootstrap selection frequencies and inclusion probabilities. |
| [`supplementary_analyses.py`](supplementary_analyses.py) | Evaluate ranking conventions and differences between historical and subsequent networks using saved results. |
| [`seed_sensitivity.py`](seed_sensitivity.py) | Compare network estimates across training seeds on four first-quarter test refits. |
| [`robustness_networks.py`](robustness_networks.py) | Evaluate alternative quantiles, four-hour returns, and a circular-shift negative control from saved paths. |
| [`kraken_robustness.py`](kraken_robustness.py) | Compare Binance and Kraken networks and reevaluate allocation outcomes on matched Kraken prices. |
| [`sim_study.py`](sim_study.py) | Generate controlled designs A/B, estimate population reference networks, and run generator replications. |
| [`sim_evaluate.py`](sim_evaluate.py) | Summarise simulation network recovery and expected-shortfall costs across stable and changed regimes. |
| [`tg_target_metric.py`](tg_target_metric.py) | Measure strategy VaR/ES discrepancies for each generator and the bootstrap reference. |
| [`make_tables_figures.py`](make_tables_figures.py) | Build manuscript and supplementary result tables and figures from saved analysis outputs. |
| [`export_compact_results.py`](export_compact_results.py) | Export a smaller set of refit results containing networks and summaries rather than generated paths. |

### Implementation-audit code

| File | Purpose |
| --- | --- |
| [`audit_tailgan_v21.py`](audit_tailgan_v21.py) | Preserve the superseded Tail-GAN v2.1 implementation for the documented implementation audit. |
| [`audit_gens_tailgan_v3.py`](audit_gens_tailgan_v3.py) | Implement the author-aligned Tail-GAN v3 candidate and its strategy-P&L calculations. |
| [`audit_pilot_tailgan_v21.py`](audit_pilot_tailgan_v21.py) | Run the extended validation-only pilot of the superseded Tail-GAN implementation. |
| [`audit_pilot_tailgan_v3.py`](audit_pilot_tailgan_v3.py) | Run the validation-only pilot of the author-aligned Tail-GAN candidate. |
| [`audit_tailgan_benchmark.py`](audit_tailgan_benchmark.py) | Run the synthetic Tail-GAN benchmark, independent evaluation, and recorded eligibility decision. |

### Batch scripts and supporting files

| File | Purpose |
| --- | --- |
| `run_all_classic.sh` | Run SB and GARCH on all 18 refit dates. |
| `run_all_neural.sh` | Run DDPM seed 1 on all refits, or seeds 2–3 on four test refits with `MODE=seeds`. Reads DDPM settings from `run_configs.json`. |
| `run_dev_panel.sh` | Run conventional generators on the alternative asset panel with 30 bootstrap draws. |
| `run_robustness.sh` | Evaluate saved SB/GARCH/DDPM paths under alternative network specifications and the negative control. |
| `run_configs.json` | Record sample dates, selected model settings, seeds, and evaluation definitions. Only the DDPM shell driver reads this file automatically; other scripts use their documented defaults or explicit arguments. |
| `PROTOCOL.md` | Preserve the study design and dated amendments, including the distinction between confirmatory comparisons and implementation audits. Historical paths in this record refer to the original research package. |
| `requirements.txt` | Pin the original Python environment. |
| `.gitignore` | Exclude generated data/results, virtual environments, caches, and local environment files. |
| `README.md` | Explain the files, dependencies, and execution sequence. |

## Data

Sources: [Binance Public Data](https://data.binance.vision/) and [Kraken OHLCVT archives](https://support.kraken.com/articles/360047124832-downloadable-historical-ohlcvt-open-high-low-close-volume-trades-data). The acquisition scripts record source URLs and integrity checks. The Kraken downloader uses the archive locations recorded in the study; provider changes may require updating those locations. Raw and processed exchange price data are not redistributed here.

The scripts handle Binance's change from millisecond to microsecond timestamps, missing hours, and MATIC/POL and EOS/A migrations. Eligibility uses information available before the test period.

```bash
python 01_inventory.py
python 02_download_binance.py BTCUSDT ETHUSDT BNBUSDT DOGEUSDT XRPUSDT ADAUSDT MATICUSDT LTCUSDT LINKUSDT EOSUSDT TRXUSDT XLMUSDT ETCUSDT POLUSDT AUSDT
python 04_build_panel.py
python 03_kraken_extract.py XBTUSD ETHUSD XDGUSD XRPUSD ADAUSD LTCUSD LINKUSD EOSUSD MATICUSD POLUSD BNBUSD TRXUSD XLMUSD ETCUSD AUSD
python 05_kraken_panel.py
```

## Main estimation and evaluation

Selected DDPM settings are already recorded in `run_configs.json`. The validation pilot is optional when reproducing that selected configuration:

```bash
# Optional: repeat the two DDPM validation candidates.
python pilot_neural.py DDPM-A DDPM-B

# Refit the main and alternative panels, then evaluate them.
bash run_all_classic.sh
bash run_all_neural.sh
bash run_dev_panel.sh
python evaluate_networks.py --dates all
python evaluate_networks.py --panel dev --dates test
python evaluate_allocation.py
python evaluate_allocation.py --panel dev
python tg_target_metric.py

# Reference uncertainty, ranking conventions, and robustness.
bash run_robustness.sh
python reference_uncertainty.py
python supplementary_analyses.py
MODE=seeds bash run_all_neural.sh
python seed_sensitivity.py
python kraken_robustness.py
```

For a single conventional refit:

```bash
python run_refit.py --date 2022-01-01 --gens SB,GARCH --workers 4
```

The default reference band uses 100 bootstrap draws, with 10 generated panels per refit. Main refits reuse saved results when present. To change model settings, use a separate checkout/output location or the script's tagging option where supported; changing a configuration does not invalidate existing cached results.

## Controlled simulations

```bash
# Conventional generators: 50 replications for each design and sample size.
for design in A B; do
  for n in 8760 17520; do
    python sim_study.py --design "$design" --n "$n" --gens SB,GARCH --reps 0-49 --workers 4
  done
done

# DDPM: four exploratory replications per design at the larger sample size.
for design in A B; do
  python sim_study.py --design "$design" --n 17520 --gens DDPM --reps 0-3 --R 5 --tag ddpm --cfg "{'DDPM': {'iters': 6000, 'batch': 128, 'lr': 0.0002, 'T': 200, 'ch': 96, 'transform': 'none'}}"
done
python sim_evaluate.py
```

Simulation runs first construct the large regime-specific reference samples. They are not quick smoke tests. DDPM simulation comparisons use four replications per design and remain exploratory.

## Tables and figures

After completing the preceding analyses, build the main output groups without running the historical audit:

```bash
python make_tables_figures.py t1 t2 rq figs rq3 sim robust dev
python export_compact_results.py
```

Tables are written to `outputs/tables/`, figures to `outputs/figures/`. Internal table filenames reflect analysis stages and need not match manuscript table numbers. Calling `make_tables_figures.py` without arguments also requests audit and supplementary output groups; the audit group requires the benchmark JSON files described below. Historical v2.1 supplementary quantities require v2.1 refits and are absent from a main-methods-only rerun.

`export_compact_results.py` removes large generated-path arrays from a copy of the saved refits. Set `REFITS_DIR=outputs/compact_refits` when using those exported summaries with compatible evaluation/table scripts. Distributional evaluation and robustness scripts still require the full generated paths; compact results cannot replace them.

## Tail-GAN audit

The five `audit_*.py` files preserve the implementation-audit analysis. The initial v2.1 implementation was superseded, and the author-aligned v3 candidate did not satisfy the recorded eligibility criterion. These results concern the implementations and computing budget used here, rather than establishing a general ranking of the published method.

The following commands reproduce the benchmark structure; they are separate from the main comparison and involve additional neural training:

```bash
# Validation benchmark: unscaled checks, then the scaled learning-rate grid.
python audit_tailgan_benchmark.py 3000 1e-4 1e-7
python audit_tailgan_benchmark.py 3000 1e-4 1e-5
for lr_d in 1e-5 1e-6 1e-7; do
  python audit_tailgan_benchmark.py 3000 1e-4 "$lr_d" 1 scaled
done

# Independent evaluation of the recorded selected configuration.
for seed in 1 2 3; do
  python audit_tailgan_benchmark.py eval 3000 1e-4 1e-5 "$seed" 1
done
for scale in 0.25 4; do
  python audit_tailgan_benchmark.py eval 3000 1e-4 1e-5 1 "$scale"
done
python audit_tailgan_benchmark.py decide
python make_tables_figures.py audit
```

The main drivers never invoke the superseded model. `run_refit.py` and `sim_study.py` retain explicit `TG` and `TG3` options for audit reproducibility. Do not mix new audit refits with the main-methods output directory when comparing the published analysis.

## Numerical conventions and reproducibility

Network entries `W[i, j]` describe the conditional association from conditioning asset `j` to response asset `i`. The primary ranking uses positive outgoing strength. Lags and diagnostics respect path boundaries. Reference uncertainty, generated-panel variability, and training-seed sensitivity are evaluated separately. Bootstrap bands are descriptive comparisons, not equivalence tests; the following-quarter network is an ex post diagnostic, not an allocation signal.

The original sample spans 2020–2025, with 16 test refits from January 2022 through October 2025. Random seeds and settings appear in `run_configs.json` and the relevant functions. Neural training can differ across hardware and software backends even with fixed seeds.

Public-code checks cover Python syntax, shell syntax, module imports, and deterministic small-sample comparisons with the original code. The public restructuring has not been validated by rerunning the full download/training/simulation sequence. No new research estimates were produced for this release.
