# Analysis protocol — "Can Generative AI Preserve Tail-Risk Networks?"

Version 1.0 — written 2026-10-14, before any test-period (2022-01-01 to 2025-12-31)
network, generator or allocation result was computed. Items marked **[PILOT]** are
fixed in Version 2.0 using development/validation data only (≤ 2021-12-31); every
change after Version 1.0 is listed in the change log at the end, with its reason.

## 1. Data and universe
* Source: Binance Public Data, spot, monthly 1h kline archives (USDT quote). Raw ZIPs
  kept unchanged; SHA-256 verified against the official `.CHECKSUM` files.
* Sample grid: 2020-01-01 00:00 UTC to 2025-12-31 23:00 UTC (52,608 hours).
* Eligibility (pre-test information only, `code/01_inventory.py`):
  E1 USDT quote; base not a stable/fiat/commodity-pegged or leveraged token;
  E2 hourly archive for every month 2020-01..2021-12 under one symbol;
  E3 top 10 by total USDT quote volume 2020-01..2021-12.
  Result (confirmatory panel): BTC, ETH, BNB, DOGE, XRP, ADA, MATIC, LTC, LINK, EOS.
  The proposal's development panel (BTC, ETH, BNB, XRP, LTC, ADA, TRX, LINK, XLM, ETC)
  is reported as a robustness panel.
* Token migrations in the test period (not deletions): MATICUSDT→POLUSDT (last MATIC
  bar 2024-09-10 02:00, first POL bar 2024-09-13 10:00) and EOSUSDT→AUSDT (last EOS
  bar 2025-05-26 02:00, first A bar 2025-05-28 08:00), treated as 1:1 conversions
  (holders' balances converted by the exchange). Primary rule: the asset stays in the
  universe through its successor. For portfolio accounting the holding return across
  the conversion gap (last predecessor close → first successor close) is booked at
  the successor's first hour. For network estimation and generator training no
  return is computed across the gap. Sensitivity: the asset is liquidated at its
  last predecessor close, held as USDT (zero return) and excluded from later
  quarters (universe shrinks to 9 assets).
* Returns: hourly log returns of consecutive closes; a return is missing if either
  close is missing. No zero-filling, no interpolation, extremes kept.
* A "complete hour" has valid returns for all assets. Lagged quantities never cross
  an incomplete hour (segment rule) or a generated path boundary.

## 2. Chronology and refits
* Development 2020-01..2021-06; validation 2021-07..2021-12; test 2022-01..2025-12.
* Refit dates: 2021-07-01 and 2021-10-01 (validation; 18 and 21 months of history),
  and every quarter start 2022-01-01 … 2025-10-01 (16 test refits; trailing 24 months).
* At refit date d, all estimation uses complete hours in [d − 24 months, d).
* Scaling: s_i = standard deviation of asset i's hourly return in the fitting window;
  x = r / s. The same s is used to scale observed and generated data in that window.

## 3. Network estimator (code/netlib.py)
* Quantile level τ = 0.05 (main). For asset i:
  Q_τ(x_{i,t}) = a_i + Σ_{j≠i} b_ij x_{j,t} + g_i'(x_{i,t−1}, m_{t−1}, v_{t−1}),
  m = equal-weight mean of scaled returns, v = RMS of m over hours t−24..t−1.
  Rows require 24 within-segment lags (burn-in 24 h per segment/path).
* Objective (1/n)Σρ_τ + λ‖(b, g)‖₁, intercept unpenalised; λ_i chosen by GACV
  over 20 log-spaced values from λ_max to 10⁻³λ_max. Exact solution by the
  Frisch–Newton interior-point algorithm (validated against HiGHS to 1e−11).
* W[i, j] = b_ij; edge j → i (association of j with i's lower conditional
  quantile; not causal). Positive and negative edges kept separately.
* Node score (primary): positive out-strength Σ_i max(b_ij, 0). Sensitivity:
  absolute out-strength. Ties: primary, then absolute out-strength, then pre-test
  liquidity order. Top-3 set = first three in this order.
* FRM index = mean_i λ_i, reported separately from connectivity (density, mean |b|).
* Variants: (a) common-penalty: synthetic networks re-estimated with the observed
  window's λ_i; (b) unpenalised quantile regression (λ = 0); (c) τ = 0.10 and
  τ = 0.01 (0.01 reported as fragile); (d) 4-hour aggregation.

## 4. Reference networks and uncertainty
* In-sample reference for refit d: network estimated on the observed fitting window.
* Ex post (never used for decisions): network on the following quarter's observed
  hours with the same estimator (noisier: ≈2,160 h).
* Observed-reference uncertainty: moving-block bootstrap of complete-hour segments
  with 168-hour blocks (B = 100 per refit; 672-hour blocks as sensitivity); each
  bootstrap panel has the same effective length; blocks are separate segments (no
  lag crosses a block join). Reported: edge selection frequencies, sign stability,
  top-3 set frequencies, distribution of distance/rank metrics between bootstrap
  networks and the point estimate ("reference noise band"). Descriptive only; no
  claim of bootstrap validity for individual non-smooth LASSO edges or ranks.
* Split-window stability: first vs second 12 months of each window.

## 5. Generators (same window, same scaled data x, 168-hour paths)
1. SB — joint stationary bootstrap of complete-hour rows within each path; mean block
   length from Politis–White (2004, with the Patton–Politis–White 2009 correction)
   applied to the squared equal-weight market return of the window.
2. GARCH-t — per asset constant-mean GJR-GARCH(1,1) with standardized Student-t
   innovations (arch package), constant-correlation Student-t copula on the PIT
   residuals (correlation by Kendall-tau inversion, ν by profile likelihood). Each
   path starts from the fitted conditional state at a uniformly drawn window hour.
3. Tail-GAN — clean-room reimplementation from Cont, Cucuringu, Xu & Zhang (2026):
   MLP generator, NeuralSort-based discriminator returning (VaR, ES) for each
   benchmark strategy, Fissler–Ziegel joint score with H1(v) = −(W/2)v², H2(e) = (α/2)e²,
   α = 0.05. Strategy set for 10 assets: 10 buy-and-hold, 30 random long–short static
   portfolios, 10 mean-reversion, 10 trend-following (terminal PnL over the path).
   [PILOT] learning rates, iterations, batch size, ensemble screening.
4. DDPM — denoising diffusion probabilistic model (Ho et al. 2020) on 168×10 windows,
   1-D convolutional residual denoiser, ε-prediction loss. [PILOT] depth, width,
   diffusion steps, training iterations, optional fixed marginal transform.
* Training data for neural generators: all overlapping 168-hour windows of complete
  hours in the fitting window. Configuration choice in the pilot uses only general
  diagnostics (marginal quantiles, ACF of squares, correlation matrix, benchmark
  VaR/ES) on validation data — never network metrics — so that RQ2 is not
  pre-empted by tuning on the network endpoint.
* Seeds: generator seed 1 is primary; seeds 2–3 for neural generators measure training
  sensitivity. Computational budgets (wall time, device, parameter counts) logged.
* Synthetic panel: K paths so that K × (168 − 24) ≥ observed effective sample, truncated
  to exactly the observed effective length; R = 10 panels per generator and refit.
  Aggregated synthetic network = element-wise mean of the R coefficient matrices.

## 6. Evaluation metrics (synthetic vs reference)
* General diagnostics: marginal quantiles (0.01, 0.05, 0.95, 0.99) error; Hill-type
  tail index not used (unstable); ACF of returns and squared returns (lags 1–24);
  correlation-matrix error; benchmark portfolio VaR/ES (95%, 99%) at 1 h, 24 h and
  168 h for equal-weight, BTC–ETH, and 20 fixed random long-only portfolios.
* Network: relative Frobenius error ‖W_s − W_o‖/‖W_o‖; three-way signed-edge agreement
  (−, 0, +); density; FRM index difference.
* Nodes: Spearman correlation of positive out-strength; top-3 overlap (0–3).
* Tolerance classification ("pass" = within the 95th percentile of the corresponding
  bootstrap reference noise band) is descriptive; failing to exceed a band is not
  evidence of equivalence.
* Primary endpoints: (i) top-3 overlap of the aggregated synthetic network with the
  in-sample reference, averaged over the 16 test refits; (ii) difference in realized
  daily 95% ES between synthetic-network and historical-network allocations.

## 7. Allocation exercise
* At each test refit date d (quarter start, 00:00 UTC) with information up to d:
  start at 1/N; halve the weights of the top-3 nodes; redistribute the released
  1.5/N equally (proportionally to the equal starting weights) across the other
  assets. Long-only, fully invested.
* Execution: at the close of the first hour after d (01:00 UTC); sensitivity: 24 h.
* Buy-and-hold within the quarter (weights drift with hourly holding returns).
* Strategies: HN (historical network), SN-g (aggregated synthetic network, each
  generator g; plus the distribution over single-panel networks), EW (equal weight),
  HV (halve the three highest trailing-24-month volatility assets), and as
  ex post diagnostic only, FN (future-quarter network; not implementable).
* Costs: proportional cost c ∈ {0, 10, 25} bp per unit of one-way turnover at each
  rebalance (including the initial purchase at the first rebalance).
* Outcomes over 2022-01-01..2025-12-31: daily (00:00 UTC) losses −log(V_t/V_{t−1}),
  95% ES (mean of losses ≥ empirical 95% quantile), mean return, volatility,
  maximum drawdown, turnover. Paired stationary block bootstrap (mean block 20 days,
  2,000 draws, same indices for all strategies) for differences vs HN.
* Ex ante risk-matched sensitivity: each strategy's weights scaled (cash at zero
  return / leverage at zero cost) so its ex ante volatility from the trailing
  90 days equals that of HN.
* Volatility states: a quarter is "high-volatility" if its realized equal-weight
  volatility exceeds the 75th percentile of quarterly realized volatility in 2020–2021.
* Event windows fixed now (UTC dates, inclusive): Terra/LUNA 2022-05-07..2022-05-20;
  FTX 2022-11-06..2022-11-14; USDC de-peg/bank stress 2023-03-09..2023-03-14;
  yen-carry unwind 2024-08-02..2024-08-07; October 2025 liquidation 2025-10-10..2025-10-12.
  Reported by cumulative loss and drawdown only (too few days for tail averages).

## 8. Controlled simulations (code/sim_*.py)
* DGP: 10 assets, GJR-type volatility clustering, Student-t(4) innovations with a
  common factor and a separate downside-only common shock whose loadings define
  which assets are tail hubs. Scenarios: S0 stable; S1 stronger common downside
  shocks after a break; S2 change in hub identity after a break. Negative control:
  circularly shift each observed series by a different offset (≥ 4 weeks), dropping
  wrap boundaries.
* High-precision reference: the network functional (unpenalised τ-quantile
  regression coefficients, i.e. the λ → 0 limit of the estimator) computed on an
  independent simulated sample of 500,000 hours per regime; population portfolio ES
  for decision loss computed from the same large sample.
* Training sample sizes 8,760 and 17,520 hours; replications as computing allows
  (logged), separately for cheap (SB, GARCH-t) and neural generators.

## Change log
(entries added below with date and reason)

### Change 1 — 2026-10-14 (pilot, validation data only; refit 2021-07-01)
* Finding: for the 24-month hourly window (n_eff ≈ 12,800–17,100, 12 regressors) the GACV
  curve is flat below ≈10⁻³λ_max; the selected λ lies at the lower grid boundary, the
  penalty is effectively inactive and the main network is numerically close to the
  unpenalised τ-quantile regression network. The mean selected λ in the main network is
  therefore a grid artefact and is NOT used as the FRM index.
* Change: the main coefficient network is unchanged (grid as in v1.0; unpenalised variant
  reported). The FRM index is computed on short sub-windows where the penalty is active:
  pairs of consecutive 168-hour paths (2 × 144 usable hours) for observed (non-overlapping
  168-hour blocks), bootstrap and generated panels alike; GACV over 30 log-spaced values in
  [10⁻⁴λ_max, λ_max]; FRM = mean selected λ over assets and sub-windows. In the pilot window
  the selected λ was at the lower boundary in 5% of fits. (Test: 2-, 3-, 9- and 13-week
  windows had boundary shares 0.05, 0.10, 0.27, 0.26.)
* Reason: keep the FRM index a penalty-based quantity, as defined in the FRM literature,
  rather than relabelling a grid boundary.

### Change 2 — 2026-10-14 (computing budget; no results inspected)
* The short-window FRM index (Change 1) took ≈12 min per observed window and ≈75 min per
  refit for the bootstrap band on the shared machine. To keep the confirmatory run feasible,
  each panel's FRM index now uses 20 evenly spaced sub-windows (instead of all ≈60), the GACV
  grid has 20 log-spaced values in [10⁻⁴λ_max, λ_max] (instead of 30), and the FRM bootstrap
  band uses 20 MBB panels (instead of 30). The same settings apply to observed, bootstrap and
  generated panels; FRM values computed earlier with the old settings were recomputed
  (FRM_VERSION = 2). Coefficient networks are unaffected.

## Version 2.0 — 2026-10-14 (neural configurations; validation data only)
* Pilot (`code/pilot_neural.py`, `outputs/tables/pilot_neural_diagnostics.csv`): candidates
  scored on the two validation refits by mean rank over D_quantile, D_acf, D_acf2, D_corr,
  D_VaR, D_ES (3 panels each); network metrics not computed.
* DDPM: DDPM-A (6,000 iterations, batch 128, lr 2e-4, 200 cosine steps, 96 channels, no
  marginal transform) beats DDPM-B (asinh transform) on 11 of 12 comparisons → selected.
  Fit time ≈ 20–23 min on the shared M2 Max GPU.
* Tail-GAN: TG-A (2,000 iterations, batch 500, lr 1e-4) ranks ahead of TG-B (4,000 iterations,
  lr 5e-5), but both fit the general diagnostics poorly and use ≈1–3% of the original paper's
  training iterations. Before freezing, one larger-budget candidate is added (TG-C: 10,000
  iterations, batch 500, lr 1e-4; wall time comparable to DDPM-A) and the Tail-GAN's own
  target (relative error of VaR/ES of the training strategy set) is recorded for TG-A and TG-C.
  The selection rule is unchanged (general diagnostics only). Recorded as Version 2.1.
* Training sensitivity: seeds 2 and 3 for both neural generators on the four Q1 test refits
  (2022-01-01, 2023-01-01, 2024-01-01, 2025-01-01) — reduced from "all refits" for computing
  time. Neural simulations: 8 replications per design at n = 17,520.

## Version 2.1 — 2026-10-14 (Tail-GAN configuration; validation data only)
* Extended pilot (`code/pilot_tailgan.py`, `outputs/tables/pilot_tailgan_extended.csv`):
  mean rank over the six general diagnostics TG-A 1.67, TG-C 1.33 → **TG-C selected**
  (10,000 iterations, batch 500, Adam lr 1e-4 for generator and discriminator, β = (0.5, 0.999)).
  Fit time ≈ 19–24 min on the shared GPU.
* Tail-GAN's own target (mean relative error of 5% VaR and ES of the 60 training strategies):
  TG-A 0.74 / 0.53, TG-C 0.56 / 0.61 on the two validation refits — far above the accuracy the
  original authors report with a much larger budget. Tail-GAN results in this study therefore
  describe a budget-constrained reimplementation; this is stated wherever they are reported.

### Change 3 — 2026-10-15 (robustness computing budget; recorded before robustness results were computed)
* Robustness variants (τ = 0.10, τ = 0.01, 4-hour aggregation) and the circular-shift negative
  control are computed on the 16 test refits with 20 MBB-168 panels for the bands and the first
  5 of the 10 generated panels per generator (seed 1); the aggregated comparison band is
  "mean of 5 bootstrap networks vs one". Reason: the shared machine ran at a load average of
  ≈450 from unrelated jobs, making the full 10-panel/30-band design infeasible in time.
* Development-panel robustness (BTC, ETH, BNB, XRP, LTC, ADA, TRX, LINK, XLM, ETC): classical
  generators only, 30 MBB panels per refit (computing budget).

### Change 4 — 2026-10-15 (computing budget; before any neural simulation was run)
* Neural-generator simulations reduced from 8 to 4 replications per design (n = 17,520, R = 5
  panels per replication); they are reported as illustrative, alongside the 50-replication
  classical simulations. Reason: neural fits took ≈25–30 min each on the shared machine.

### Change 5 — 2026-10-17 (Tail-GAN implementation audit; before any v3 test-period computation)
* Trigger: the v2.1 Tail-GAN showed unstable training (logged scores up to 10⁴–10⁷ against ≈10²
  at initialisation; seeds producing unrelated networks). Unstable scores are warning signs,
  not proof of failure, so the implementation was audited against the authors' public code
  (github.com/chaozhang-ox/Tail-GAN, commit bfbe950, read for comparison only).
* Deviations found in v2: (i) strategies were applied to standardised returns, giving PnL
  ≈14× and quadratic score terms ≈200× larger than in the reference implementation, where
  prices are 1 + cumulative increments and Cap = 10; (ii) no projection of (VaR, ES) onto the
  region where the quadratic score is well behaved; (iii) mean-reversion/trend-following
  rules without position hysteresis and with rolling-s.d. z-scores instead of the reference
  z-scores scaled by 0.01; (iv) 30 instead of 50 static portfolios; (v) batch 500 instead of
  1,000; (vi) final iterate instead of any model screening; (vii) no output clamp.
* Correction: Tail-GAN v3 (`code/gens_tailgan_v3.py`) aligns (i)–(vii) with the reference
  implementation (raw-return increments, Cap = 10, projection, hysteresis rules with 0.01-scaled
  z-scores, 50 static portfolios, batch 1,000, clamp to [−1, 1]) and selects the checkpoint
  with the lowest Tail-GAN target error on the *training* windows (evaluated every 500
  iterations), the analogue of the authors' screening on training loss. Remaining deviations:
  no 10-member ensemble and a much smaller iteration budget.
* Verification: v3 is run on the authors' synthetic benchmark design (re-implemented in
  `code/tailgan_benchmark.py`) and compared with historical simulation and the sampling floor.
* Tuning: two learning-rate candidates (lr_G/lr_D = 1e-4/1e-5 and 1e-4/1e-4; 5,000 iterations)
  on the two validation refits only, selected by the unchanged general-diagnostic rank rule
  (`code/pilot_tailgan_v3.py`).
* Reporting: v2.1 results are retained and reported alongside v3 ("Tail-GAN v2" and
  "Tail-GAN v3"); neither is dropped. The neural simulations started with v2.1 were stopped
  before completion (no outputs saved) and are rerun with v3 and DDPM.
* 2026-10-17, benchmark result 1 (`outputs/tables/tailgan_benchmark.json`): with lr_G/lr_D =
  1e-4/1e-5 and 3,000 iterations, v3's relative VaR/ES error on the synthetic benchmark was
  0.58 (historical simulation 0.014, sampling floor 0.015), with oscillating scores. The
  reference implementation uses lr_D = 1e-7, which keeps the discriminator close to its
  initialisation; larger lr_D lets the discriminator inflate the fake-data score. The v3 pilot
  with lr_D ∈ {1e-5, 1e-4} was therefore stopped (no result used) and learning rates are
  tuned on the synthetic benchmark (no study data): lr_D = 1e-7 with lr_G ∈ {1e-4, 1e-5}.
* 2026-10-17, benchmark results 2 (lr_D = 1e-7, lr_G ∈ {1e-4, 1e-5}, partial logs): scores
  stable but training-window target error 2–60, i.e. generated PnL scale far from the data;
  with a near-frozen discriminator the generator does not learn the increment scale (≈0.0025
  per step) within a few thousand iterations.
* **Bounded validation plan and pass/fail rule (fixed before running):**
  (a) one architectural adjustment — output scaling: the generator emits standardised
      increments (clamped at ±max|increment|/σ) multiplied by the per-asset training s.d. σ;
  (b) synthetic-benchmark grid, seed 1, 3,000 iterations, lr_G = 1e-4,
      lr_D ∈ {1e-7, 1e-6, 1e-5}; best configuration = lowest benchmark error;
  (c) the best configuration is rerun with seeds 2 and 3;
  (d) PASS if the mean benchmark error over the three seeds is ≤ 0.10 (about twice the 4.6%
      the original authors report with their full budget; historical simulation ≈ 0.014).
  If PASS: crypto validation on the two validation refits (diagnostics and Tail-GAN target),
  freeze as Version 3.0, rerun all Tail-GAN test refits, seeds and neural simulations with
  outputs written under a separate generator label (TG3) so that v2.1 and v3 outputs never mix.
  If FAIL: Tail-GAN is removed from the confirmatory comparison; v2.1 results are reported only
  as an implementation-audit comparison; the limitation is stated; no further tuning.
  Disclosure: this correction was made after test-period results of v2.1 had been inspected.
* **Benchmark audit — precise definitions (fixed 2026-10-17 before any evaluation-phase run).**
  - *Data:* the authors' five-asset, 100-step synthetic design (re-implemented). Training:
    50,000 paths. Selection (validation) sample: 10,000 paths from the same random stream
    (the "test" sample in `tailgan_benchmark.json`). Evaluation sample: 10,000 paths from an
    independent stream (seed 777), used only for the pass/fail decision.
  - *Target error (unit-free):* for the 65 benchmark strategies (5 buy-and-hold, 50 static
    long–short, 5 mean-reversion, 5 trend-following; terminal 100-step PnL, Cap = 10, prices
    starting at 1), compute 5% VaR and 5% ES from the generated paths (50,000) and from the
    reference sample; error = unweighted mean over the 130 quantities of
    |generated − reference| / |reference|.
  - *Comparators under matched information:* historical simulation = the 50,000 training paths
    themselves; sampling floor = a fresh 50,000-path sample from the true process.
  - *Threshold rationale:* 0.10 is a usability bound, not a statistical test: about twice the
    4.6% the original authors report for Tail-GAN with a far larger training budget, and an
    order of magnitude below the failed v3 run (0.58). Results are also reported as ratios to
    historical simulation.
  - *Pass requires all of:* (1) mean target error over seeds 1–3 on the evaluation sample ≤ 0.10; (2)
    mean marginal-quantile relative error (1, 5, 95, 99%) ≤ 0.10; (3) mean absolute
    correlation error ≤ 0.05 — (2) and (3) guard against output scaling masking errors in
    marginal tails or dependence; squared-increment ACF and AR(1) errors are reported.
  - *Selection:* among the scaled candidates (lr_G = 1e-4; lr_D = 1e-6 or 1e-5; 3,000
    iterations; lr_D = 1e-7 stopped at 1,000 iterations with training-window error 20.7,
    documented as screened out) the configuration with the lower validation-sample error is
    selected.
  - *Scale sensitivity:* the selected configuration (seed 1) is also trained and evaluated
    on the benchmark data multiplied by 0.25 and by 4.
  - *Crypto budget:* if PASS, crypto refits use the benchmarked budget (3,000 iterations).
* 2026-10-17, selection result (validation sample, seed 1, 3,000 iterations, output scaling):
  lr_D = 1e-5 → 0.121; lr_D = 1e-6 → 0.233 (historical simulation 0.014; floor 0.015) →
  lr_G = 1e-4, lr_D = 1e-5 selected. Evaluation phase launched: seeds 1–3 (scale 1) and
  seed 1 at data scales 0.25 and 4, independent evaluation sample.
* **2026-10-17, evaluation result and decision (stopping rule applied; no further tuning).**
  Independent evaluation sample, selected configuration (lr_G = 1e-4, lr_D = 1e-5, output scaling,
  3,000 iterations), seeds 1–3 at data scale 1: target error 0.118, 0.210, 0.051 (mean 0.126);
  historical simulation 0.009; sampling floor 0.010. Marginal-quantile error mean 0.26 (historical
  simulation 0.001); correlation error mean 0.25 (0.001); squared-increment ACF and AR(1) errors
  also large. Scale sensitivity (seed 1): 0.073 at ×0.25, 0.118 at ×1, 0.085 at ×4. All three pass
  criteria fail → **Tail-GAN FAILS the bounded reproduction audit**
  (`outputs/tables/tailgan_audit_decision.json`). Consequences: Tail-GAN is excluded from the
  method comparison; no crypto refits, seeds or simulations are run with v3; v2.1 results are
  retained only as the implementation-audit record; the result is reported as an unsuccessful
  reproduction in this project, not as evidence about the published method.
* 2026-10-17, DDPM simulations completed as specified in Change 4 (designs A and B, 4 replications
  each, n = 17,520, R = 5 panels; `outputs/simulation/sim_{A,B}_ddpm_n17520_reps0-3.pkl`). No
  Tail-GAN simulations were run (audit failed). Replication r uses the same simulated training
  sample as replication r of the classical runs, so `sim_evaluate.py` counts the historical-network
  rows once. Reported as exploratory.
* 2026-10-17, file locations (no change of content): the Tail-GAN implementations and benchmark
  scripts referred to above as `code/gens_tailgan_v3.py`, `code/tailgan_benchmark.py`,
  `code/pilot_tailgan_v3.py` and the v2.1 code were moved to `code/audit/` to keep audit and
  superseded code apart from the final pipeline.
