"""Validate original SB scenario paths from seeds + hashes, without storing paths.

Requires the documented processed return panels. The anonymous package carries
array hashes and original compact refits, not full generated path arrays.
"""
import hashlib
import json
import pickle
import numpy as np
from common import ROOT,OUT
from gens_classic import StationaryBootstrap,valid_runs
from run_refit import window

def main():
    manifest=json.loads((OUT/"provenance/legacy_sb_path_hashes.json").read_text())
    checks=[]
    for row in manifest["arrays"]:
        panel,d=row["universe"],row["date"]
        x,seg,*_=window(panel,d)
        G=StationaryBootstrap();G.x=x;G.seg=seg;G.run=valid_runs(seg);G.ok=np.flatnonzero(G.run>0);G.L=row["mean_block_length_h"]
        paths=G.sample(row["shape"][0],seed=row["sampling_seed"])
        digest=hashlib.sha256(paths.tobytes(order="C")).hexdigest()
        assert list(paths.shape)==row["shape"] and str(paths.dtype)==row["dtype"]
        assert digest==row["sha256_array_bytes"],(panel,d,"legacy path mismatch")
        checks.append(dict(universe=panel,date=d,passed=True))
    (OUT/"provenance/legacy_path_validation.json").write_text(json.dumps(dict(status="passed",checks=checks),indent=2))
    print(f"Reproduced all {len(checks)} original SB scenario arrays from documented seeds.")

if __name__=="__main__":main()
