"""Rebuild follow-up summaries/fragments using only distributed compact inputs.

No observed return files, model fitting or scenario sampling are used by this
command. Full-data analyses have separate commands documented in the README.
"""
import os,sys,subprocess,json,hashlib
from pathlib import Path
import pandas as pd
sys.dont_write_bytecode=True
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
ROOT=Path(__file__).resolve().parents[1]
os.environ["REFITS_DIR"]=str(ROOT/"outputs/compact_refits")
os.environ["TAILRISK_SOURCE_ROOT"]=str(ROOT)
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ[key]="1"
steps=[
 "network_checks/diagnostic_breakdown.py", "network_checks/build_supplement.py",
 "reference_calibration/summarize_fast.py", "reference_calibration/build_supplement.py",
 "energy_sensitivity/build_supplement.py", "empirical_fhs/build_fragment.py",
 "ddpm_memorisation/clipping_sensitivity/summarize_results.py", "ddpm_memorisation/build_supplement.py",
 "es_precision/build_fragment.py", "simulation_followup/summarize.py",
 "simulation_followup/validate_summary_results.py",
 "simulation_followup/summarize_ablation.py", "simulation_followup/build_fragment.py",
 "temporal_checks/build_supplement.py",
]
checked=[
 "network_checks/diagnostic_summary.csv", "network_checks/paired_primary_overlaps.csv",
 "reference_calibration/classifications.csv", "reference_calibration/summary.csv",
 "reference_calibration/cutoff_stability.csv",
 "ddpm_memorisation/clipping_sensitivity/validation_sensitivity_summary.csv",
 "ddpm_memorisation/clipping_sensitivity/validation_denoising_summary.csv",
 "simulation_followup/replication_outcomes.csv", "simulation_followup/monte_carlo_summary.csv",
 "simulation_followup/matched_four_paired.csv", "simulation_followup/reference_uncertainty.csv",
 "simulation_followup/reference_allocation_sensitivity.csv",
 "simulation_followup/ablation_outcomes.csv", "simulation_followup/ablation_summary.csv",
 "simulation_followup/ablation_paired_contrasts.csv", "simulation_followup/ablation_diagnostic_summary.csv",
]
before={f:pd.read_csv(ROOT/"Revision_20261107"/f) for f in checked}
results=[]
for item in steps:
    p=ROOT/"Revision_20261107"/item
    r=subprocess.run([sys.executable,str(p)],cwd=ROOT,text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    results.append(dict(script=str(p.relative_to(ROOT)),exit_code=r.returncode))
    print(item,"passed" if r.returncode==0 else "FAILED",flush=True)
    if r.returncode:
        print(r.stdout[-2000:]); print(r.stderr[-3000:]); break
# A study builder also writes an author-side QA wrapper. It is not part of the
# anonymous numerical archive and is removed after the saved-result check.
q=ROOT/"Revision_20261107/ddpm_memorisation/supplement_qa.tex"
if q.exists():q.unlink()
comparisons=[]
if len(results)==len(steps) and all(r["exit_code"]==0 for r in results):
    for name,original in before.items():
        repeated=pd.read_csv(ROOT/"Revision_20261107"/name)
        pd.testing.assert_frame_equal(original,repeated,check_exact=False,rtol=1e-11,atol=1e-12)
        comparisons.append(dict(file=name,rows=len(repeated),status="matched",rtol=1e-11,atol=1e-12))
report=dict(status="passed" if len(results)==len(steps) and all(r["exit_code"]==0 for r in results) else "failed",
            steps=results,numerical_comparisons=comparisons,observed_data_used=False,model_training_or_sampling=False)
out=ROOT/"outputs/provenance/followup_compact_rebuild.json"
out.write_text(json.dumps(report,indent=2)+"\n")
if report["status"]!="passed":raise SystemExit(1)
