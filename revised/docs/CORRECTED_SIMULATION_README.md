# Reproducing the corrected SB simulations

The distributed `code/sim_study.py` is the revised driver. Its SB branch records
internal restarts, matches eligible 24-hour-history rows, uses conditional
nonempty-path replenishment below mean block length eight, and explicitly records
the block-length-one failure. Do not substitute the unmodified October 2026
driver: it constructs the submitted, superseded boundary treatment.

## Rebuild tables from the supplied corrected results

From the package root, with its documented Python environment:

```bash
.venv/bin/python code/sim_evaluate.py
.venv/bin/python code/build_boundary_tables.py --phase simulation
.venv/bin/python code/rebuild_followup_summaries.py
```

These commands use saved numerical results. They do not refit generators or
require observed cryptocurrency returns. The follow-up rebuild also verifies
the saved sampler audit hashes and the explicit failure denominators.

## Fresh conventional simulations

Use a separate working copy: these commands replace the corresponding classical
simulation output files. All four cells are required. Limit numerical-library
threads to one per process and use two workers as shown:

```bash
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python code/sim_study.py --design A --n 17520 --gens SB,GARCH --reps 0-49 --R 5 --workers 2 --tag classic
.venv/bin/python code/sim_study.py --design A --n 8760 --gens SB,GARCH --reps 0-49 --R 5 --workers 2 --tag classic
.venv/bin/python code/sim_study.py --design B --n 17520 --gens SB,GARCH --reps 0-49 --R 5 --workers 2 --tag classic
.venv/bin/python code/sim_study.py --design B --n 8760 --gens SB,GARCH --reps 0-49 --R 5 --workers 2 --tag classic
```

This refits both SB and GARCH-t and can take hours. It does not retrain DDPM.
The driver reuses existing reference pickles; the supplied ones implement the
original fixed-reference comparison. It generates a missing reference using
the documented 500,000-hour process and seed. Complete new-reference and neural
experiments are separate from reproducing the supplied corrected SB tables.
No observed market data are needed for these synthetic experiments.

After all four cells, rerun the saved-result commands above. Expected accounting
is 200 processed SB training replications, 199 estimable replications with five
panel networks each (995 networks), and one explicit structural failure:
Design B, n=8760, zero-based replication 30. Recovery retains denominator 50;
network and ES means in that cell use 49 finite replications. Generated panels
are not independent training replications. A fresh run on another numerical
environment is not claimed to reproduce fitted coefficients bitwise.

## Migrate an original archive while preserving its other generators

`code/rerun_simulation_sb.py` is a different, resumable migration route. It
reconstructs SB from original training seeds and replaces only the archived SB
networks; it retains the original historical, GARCH-t and DDPM results. Its input
must be a separate legacy source project whose `outputs/simulation/` contains
the original five-panel SB records, including the case that later fails the
strict boundary rule. Set `TAILRISK_SOURCE_ROOT` to that legacy project and run
the revised driver in a separate working copy of this package:

```bash
TAILRISK_SOURCE_ROOT=/absolute/path/to/legacy_project .venv/bin/python code/rerun_simulation_sb.py --workers 2
```

Do not point this migration command at the already-corrected package as its own
input. The corrected failure has no networks and is not an original five-panel
record. The compact submitted records are preserved under
`outputs/submitted_20261024/simulation/`; a migration source must expose those
original files under its own `outputs/simulation/` path. Completed migration
checkpoints resume automatically. Use a fresh working copy to force refitting.
The separate full boundary queue also needs original empirical inputs and is
not required for a simulation-only or saved-result rebuild.
