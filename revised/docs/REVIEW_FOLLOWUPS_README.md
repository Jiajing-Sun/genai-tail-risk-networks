# Reviewer follow-up analyses: anonymous compact archive

The nine `Revision_20261107/` directories contain the final analysis source,
frozen designs, compact result tables, fitted network matrices and red LaTeX
fragments. `Revision_20261102/boundary/` preserves the dated correction scripts,
CSV results and compact network matrices. The main package README documents the
original acquisition, fitting and corrected stationary-bootstrap pipeline.

## What can be reproduced without observed market data

From the package root, in the environment specified by `requirements.txt`, run:

    python code/rebuild_followup_summaries.py

This reconstructs diagnostic counts, overlap comparisons, the known-process
reference-band summaries, simulation Monte Carlo/reference/ablation tables, and
all new supplement fragments from distributed numerical inputs. It does not
refit empirical generators, recompute distances from omitted path arrays, or
reconstruct realized allocation losses from asset returns. The compact rebuild
report is `outputs/provenance/followup_compact_rebuild.json`.

The known-process reference calibration, energy sensitivity, fixed-marginal
copula control, and simulation innovation ablation are independently regenerable
without observed market data. Their `run.py`, `ablation_parallel.py` and
`reference_one.py` files state the seeds and simulation sizes. Deleting caches
in a separate working copy is necessary to force recomputation. These jobs can
take hours. The 21 supplemental reference pickles contain only fitted matrices
and simulated daily return sums, not full hourly simulation histories or any
empirical observations. Within each regime their three seeds are independent;
seeds are shared across regimes.

## Observed data and omitted inputs

No raw or processed exchange price/return panels are included. Obtain those
separately using the acquisition scripts and the documented source/checksum
records, then create `data/processed/` under the package root. Historical source
availability and revisions can affect a fresh download. The distributed files
cannot reconstruct the original asset returns from summary tables alone.

The package also omits full generated scenario paths, fitted empirical residual
objects (including FHS filters), neural checkpoints, all runtime logs and QA
renders. The 50 MB nearest-neighbour query-distance file is omitted; its pooled
and per-refit summaries, protocol, counts and source hashes are retained. This
does not permit independent recomputation of each query distance without the
original or regenerated paths and observed training histories.

With the observed data installed, `es_precision/analyze.py`,
`es_precision/allocation_maps.py`, `empirical_fhs/evaluate_allocation.py`,
`network_checks/analyze.py`, and `temporal_checks/run.py` can reconstruct their
respective empirical statistics using the compact fitted matrices. The scripts
write their results inside their own analysis directory. Back up the supplied
results or use a separate working copy first.

`empirical_fhs/parallel_networks.py` regenerates the FHS filters and weekly paths
from observed data if they are absent. Its subsequent `run.py` diagnostic
reduction also needs the original historical `stats_obs` block vectors, omitted
from compact refits. Regenerate the full reference objects using the main refit
pipeline, then set `REFITS_DIR` to that `outputs/refits` directory before this
full diagnostic reduction. The distributed FHS network caches can be retained
for saved-fit evaluation or removed in a working copy to force network refitting.
`validate_results.py` requires those regenerated filters/paths for its optional
bitwise path check. These prerequisites do not apply to rebuilding the supplied
FHS CSV-based supplement or to the allocation evaluation from compact matrices.

The nearest-neighbour diagnostic and clipping path comparisons require complete
legacy empirical refit directories, including original generated paths. Set
`FOLLOWUP_FULL_REFITS_DIR` to that external refit directory, or regenerate them
under `outputs/refits/`. These original-path comparisons must not silently use
compact matrices or newly different draws. The clipping training script retains
the documented MPS backend assertion; reproducing the recorded backend requires
an Apple MPS-capable environment. A different backend is not claimed to give
bitwise-identical weights/paths. Model checkpoints must be regenerated before
running `sample_evaluate.py`. Supplied validation CSVs support figure/fragment
rebuilding without that training.

The independent short-block audit, `simulation_followup/independent_shortblock_qc.py`,
includes an exact historical-path comparison. Running its complete seven-category
audit requires observed
returns plus complete original primary refits via `FOLLOWUP_FULL_REFITS_DIR`.
Its finite-state and synthetic checks do not require market data, but the script
deliberately does not silently skip the archival check. The saved passed report
retains the verified sampler source hashes. Compact summary rebuilding verifies
those hashes and the 200 processed / 199 estimable / one structural-failure
counts without rerunning the archival path comparison. The affected Design-B,
8,760-hour cell retains recovery denominator 50 and finite network/ES denominator
49. Conceptual empty-path waiting counts are not physically generated-path counts.

The November 2 `rerun.py`, `verify_baseline.py`, and `match_weeks.py` are historical
audits requiring complete original refits (and, for the equal-week audit,
unstripped diagnostic blocks). The baseline-summary script uses
`outputs/submitted_20261024/` and still needs observed returns for its holdings
and row accounting. These stronger prerequisites are separate from the compact
saved-result rebuild. The November 7 corrected queue remains the primary full
correction workflow documented in the main README.

## Input locations, provenance and limits

Distributed script copies use `code/revision_archive_paths.py`: corrected compact
refits default to `outputs/compact_refits`, submitted numerical baselines remain
under `outputs/submitted_20261024`, and corrected simulation records are in
`outputs/simulation`. `REFITS_DIR` can explicitly override the compact refit
location. All defaults stay inside this package. Only path/default adapters and
private-path redaction were applied to copied analysis code; numerical designs
and algorithms are unchanged. `followup_extension_manifest.json` records the
original and distributed hashes and transformations. Original result metadata
retains hashes from the actual study executions; those should not be mistaken
for hashes of the adapted distributed source. `SHA256SUMS.txt` records the final
distributed files, excluding itself.

These are post-review analyses. Bootstrap intervals condition on fitted
strategies; sixteen overlapping fitting histories do not become independent
observations. The detectable-shift experiment is an explicitly artificial
constant-loss translation under the chosen empirical resampling law, not full
retraining power or an economic equivalence test. Four matched neural/ablation
training histories support a limited mechanism comparison. FHS is a classical
filtered-resampling baseline, not a tail-objective neural model.
