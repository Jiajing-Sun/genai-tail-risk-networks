"""Record fitted SB block lengths before allocating replenishment resources."""
import os
for key in ("OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):os.environ[key]="1"
import numpy as np
import pandas as pd
import sim_study as S
from gens_classic import StationaryBootstrap
from common import TAB

rows=[]
for design in ('A','B'):
    for n in (8760,17520):
        for rep in range(50):
            x=S.simulate(S.TRAIN_REGIME[design],n,np.random.default_rng(50000+7*rep+n+(0 if design=='A' else 1000003)))
            G=StationaryBootstrap().fit(x/x.std(axis=0),np.zeros(n,dtype=int))
            rows.append(dict(design=design,n=n,rep=rep,mean_block_length=G.L,
                             approximate_eligible_rows_per_path=144*(1-1/G.L)**24))
        pd.DataFrame(rows).to_csv(TAB/'sim_sb_block_lengths.csv',index=False)
        print(design,n,'minimum',min(r['mean_block_length'] for r in rows if r['design']==design and r['n']==n),flush=True)
