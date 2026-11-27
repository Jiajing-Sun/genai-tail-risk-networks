"""Add explicit sampling-scheme metadata to pre-streaming scalar checkpoints.

The frozen block-length scan verifies all previously completed records use
L>=8. No network, target, seed or generated sample is changed.
"""
import csv
import json
import pickle
from common import OUT,TAB

def main():
    lengths={(r['design'],int(r['n']),int(r['rep'])):float(r['mean_block_length'])
             for r in csv.DictReader((TAB/'sim_sb_block_lengths.csv').open())}
    changes=[]
    for f in sorted((OUT/'simulation').glob('sim_*classic*.pkl'))+sorted((OUT/'simulation/boundary_checkpoints').glob('*.pkl')):
        obj=pickle.loads(f.read_bytes());rows=obj if isinstance(obj,list) else [obj]
        changed=[]
        for r in rows:
            sb=r['gens']['SB']
            if sb.get('boundary_version')!=1:continue
            if 'replenishment_scheme' not in sb:
                length=lengths[r['design'],r['n'],r['rep']]
                assert length>=8,(f,r['rep'],'Unexpected legacy short-block completion')
                sb.update(replenishment_scheme='scalar_path_v1',mean_block_length=length,
                          estimation_status='estimated',row_accounting=None,
                          metadata_annotation_source='sim_sb_block_lengths.csv')
                changed.append(r['rep'])
        if changed:
            tmp=f.with_suffix('.tmp');tmp.write_bytes(pickle.dumps(obj));tmp.replace(f)
            changes.append(dict(file=str(f.relative_to(OUT)),replications=changed))
    (OUT/'sim_sampling_metadata_annotation.json').write_text(json.dumps(dict(status='passed',changes=changes),indent=2))
    print(json.dumps(dict(status='passed',files_annotated=len(changes))))

if __name__=='__main__':main()
