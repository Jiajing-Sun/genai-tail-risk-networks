"""Resumable propagation queue: two default workers, explicit budget up to eight.

Status and per-stage logs remain under outputs/logs. Originals are never targets.
If interrupted, rerun; per-panel and per-replication scientific jobs checkpoint.
"""
import argparse
import datetime
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
SOURCE=Path(os.environ.get("TAILRISK_SOURCE_ROOT",str(ROOT)))
LOG=ROOT/"outputs/logs"
LOG.mkdir(parents=True,exist_ok=True)
TEST=[f"{y}-{m:02d}-01" for y in range(2022,2026) for m in (1,4,7,10)]
ALL=["2021-07-01","2021-10-01"]+TEST

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--wait-pid",type=int)
    a=p.parse_args()
    if a.wait_pid:
        while True:
            try:os.kill(a.wait_pid,0)
            except ProcessLookupError:break
            time.sleep(10)
    tabledir=ROOT/"outputs/tables"
    tabledir.mkdir(parents=True,exist_ok=True)
    for name in ("tg_target_metric_conf.csv","tailgan_audit_decision.json"):
        src=SOURCE/"outputs/tables"/name
        if src.exists():shutil.copy2(src,tabledir/name)
    stages=[
        ("01_primary_correction",["rerun_segmented_sb.py","--panel","conf","--dates",",".join(ALL),"--workers","2"]),
        ("02_primary_network_evaluation",["evaluate_networks.py","--panel","conf","--dates","all"]),
        ("03_primary_allocation",["evaluate_allocation.py","--panel","conf"]),
        ("04_primary_tables",["build_boundary_tables.py","--phase","primary"]),
        ("05_reference_rankings",["reference_uncertainty.py"]),
        ("06_ranking_conventions",["supplementary_analyses.py"]),
        ("07_secondary_specifications",["robustness_networks.py","--panel","conf","--workers","2"]),
        ("08_secondary_tables",["build_boundary_tables.py","--phase","robust"]),
        ("09_alternative_universe",["rerun_segmented_sb.py","--panel","dev","--dates",",".join(TEST),"--workers","2"]),
        ("10_alternative_network_evaluation",["evaluate_networks.py","--panel","dev","--dates","test"]),
        ("11_alternative_allocation",["evaluate_allocation.py","--panel","dev"]),
        ("12_alternative_tables",["build_boundary_tables.py","--phase","dev"]),
        ("13_simulation_correction",["rerun_simulation_sb.py","--workers","2"]),
        ("14_simulation_evaluation",["sim_evaluate.py"]),
        ("15_simulation_tables",["build_boundary_tables.py","--phase","simulation"]),
    ]
    env=dict(os.environ)
    for k in ("OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):env[k]="1"
    status=[]
    for name,args in stages:
        marker=LOG/f"{name}.complete.json"
        if marker.exists():
            status.append(json.loads(marker.read_text()));continue
        row=dict(stage=name,status="running",started=datetime.datetime.now().isoformat(),command=args)
        (LOG/"boundary_queue_status.json").write_text(json.dumps(status+[row],indent=2))
        print(name,"started",flush=True)
        start=time.monotonic()
        with (LOG/f"{name}.log").open("w") as log:
            result=subprocess.run([sys.executable,str(HERE/args[0]),*args[1:]],cwd=SOURCE,env=env,stdout=log,stderr=subprocess.STDOUT)
        row.update(status="complete" if result.returncode==0 else "failed",elapsed_seconds=time.monotonic()-start,
                   finished=datetime.datetime.now().isoformat(),exit_code=result.returncode)
        status.append(row)
        (LOG/"boundary_queue_status.json").write_text(json.dumps(status,indent=2))
        print(name,row["status"],round(row["elapsed_seconds"],1),flush=True)
        if result.returncode:raise SystemExit(result.returncode)
        marker.write_text(json.dumps(row,indent=2))

if __name__=="__main__":main()
