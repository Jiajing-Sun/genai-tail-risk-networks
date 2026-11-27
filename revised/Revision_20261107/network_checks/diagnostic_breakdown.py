
# Anonymous-package adaptation: only input locations/defaults are changed.
import os as _archive_os
import sys as _archive_sys
from pathlib import Path as _ArchivePath
_archive_sys.dont_write_bytecode = True
_archive_root = next(p for p in _ArchivePath(__file__).resolve().parents
                     if (p / "code/revision_archive_paths.py").is_file())
_archive_sys.path.insert(0, str(_archive_root / "code"))
from revision_archive_paths import refits as _archive_refits, corrected_outputs as _archive_outputs, legacy_outputs as _archive_legacy, relative_source as _archive_relative
_archive_os.environ.setdefault("REFITS_DIR", str(_archive_refits()))
from pathlib import Path
import pandas as pd,pickle
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
base=_archive_root
d=pd.read_csv(base/'outputs/tables/rq2_panel_diagnostics_conf_all.csv')
d=d[(d.date>='2022-01-01')&(((d.gen!='MBB')&(d.seed==1))|((d.gen=='MBB')&(d.seed==0)))&d.gen.isin(['SB','GARCH','DDPM','MBB'])].copy()
extra=pickle.load(open(base/'outputs/eval_extra_conf_all.pkl','rb'))
keys=['D_quantile','D_acf','D_acf2','D_corr','D_VaR','D_ES']
for k in keys+['D_energy24']:
    d['pass_'+k]=[r[k]<=extra[r['date']]['bands']['stats_pairs'][k].quantile(.95) for r in d.to_dict('records')]
d['pass_six']=d[['pass_'+k for k in keys]].all(axis=1)
d['pass_network']=[r['N_fro']<=extra[r['date']]['bands']['pairs'].N_fro.quantile(.95) and r['N_spearman']>=extra[r['date']]['bands']['pairs'].N_spearman.quantile(.05) for r in d.to_dict('records')]
d.to_csv(HERE/'diagnostic_classifications.csv',index=False)
summary=d.groupby('gen')[['pass_'+k for k in keys+['D_energy24']]+['pass_six','pass_network']].sum()
summary['panels']=d.groupby('gen').size();summary.to_csv(HERE/'diagnostic_summary.csv')
print(summary.to_string())
