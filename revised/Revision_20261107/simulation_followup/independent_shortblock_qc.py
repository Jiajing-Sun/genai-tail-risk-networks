"""Independent audit of exact-law SB replenishment; never edits production code.

The finite toy oracle enumerates the original scalar path law, integrating only
after enumeration. It is independent of the production renewal recursion.
Large-history checks are bounded and do not fit quantile networks.
"""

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
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import sys,json,hashlib,pickle,math,time
from pathlib import Path
from collections import Counter,defaultdict
from decimal import Decimal,localcontext
from types import SimpleNamespace
import numpy as np
from scipy import stats
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
CODE=_archive_root/'code'
sys.path.insert(0,str(CODE))
import sb_streaming as SS
import gens_classic as GC
import segmented_paths as SP
import netlib as NL

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def runs_independent(labels):
    out=np.zeros(len(labels),int)
    for i in range(len(labels)):
        if labels[i]<0:continue
        j=i
        while j<len(labels) and labels[j]==labels[i]:j+=1
        out[i]=j-i
    return out

def generator(L=5.,n=600,dimensions=3,gaps=False,identity=False):
    rng=np.random.default_rng(1107)
    x=(np.column_stack((np.arange(n),np.arange(n)+.25)) if identity else rng.normal(size=(n,dimensions)))
    seg=np.zeros(n,dtype=int)
    if gaps:
        seg[90:94]=-1;seg[94:200]=1;seg[200:205]=-1;seg[205:]=2
    g=GC.StationaryBootstrap()
    g.x=x;g.seg=seg;g.run=runs_independent(seg);g.ok=np.flatnonzero(g.run);g.L=L
    g.info={'mean_block_length_h':L}
    np.testing.assert_array_equal(g.run,GC.valid_runs(seg))
    return g

def scalar_paths(g,n,rng,H=168):
    """Independent transcription of original interleaved scalar random calls."""
    paths=np.empty((n,H,g.x.shape[1]),np.float32)
    labels=np.empty((n,H),np.int32)
    for k in range(n):
        h=0;block=0
        while h<H:
            source=int(rng.choice(g.ok))
            geometric=int(rng.geometric(1/g.L))
            length=min(geometric,int(g.run[source]),H-h)
            paths[k,h:h+length]=g.x[source:source+length]
            labels[k,h:h+length]=block
            h+=length;block+=1
    return paths,labels

def own_parts(P,S,burn):
    out=[]
    for path,labels in zip(P,S):
        start=0
        for end in range(1,len(path)+1):
            if end==len(path) or labels[end]!=labels[start]:
                if end-start>burn:out.append(path[start:end])
                start=end
    return out

def encoded(parts):return tuple((int(p[0,0]),len(p)) for p in parts)

def exhaustive_law(g,H,burn):
    """Enumerate all truncated geometric/source transitions and retained tuples."""
    distributions=[{():1.}]
    kernels={}
    for h in range(1,H+1):
        law=defaultdict(float);lengths=np.zeros(h)
        for t in g.ok:
            maximum=min(int(g.run[t]),h)
            for length in range(1,maximum+1):
                # The censored terminal category integrates the geometric tail.
                probability=((1-1/g.L)**(length-1)/len(g.ok))
                if length<maximum:probability/=g.L
                lengths[length-1]+=probability
                prefix=((int(t),length),) if length>burn else ()
                for tail,p_tail in distributions[h-length].items():
                    law[prefix+tail]+=probability*p_tail
        distributions.append(dict(law));kernels[h]=lengths
        assert abs(sum(law.values())-1)<3e-14
    return distributions,kernels

def distribution_check(observed,law,n):
    # Use fixed theoretical bins; aggregate only cells with expected count <10.
    substantial=[k for k,p in law.items() if n*p>=10]
    counts=[observed[k] for k in substantial]
    expected=[n*law[k] for k in substantial]
    remainder=1-sum(law[k] for k in substantial)
    if remainder>1e-13:
        counts.append(n-sum(counts));expected.append(n*remainder)
    expected=np.asarray(expected);expected*=n/expected.sum()
    result=stats.chisquare(counts,expected)
    assert result.pvalue>1e-6,(result.pvalue,result.statistic)
    total_variation=.5*sum(abs(observed[k]/n-p) for k,p in law.items())
    return dict(draws=n,bins=len(expected),chi_square=float(result.statistic),p_value=float(result.pvalue),
                total_variation_from_exact_probabilities=total_variation)

def toy_check():
    oldH=SS.H
    try:
        SS.H=5;burn=1
        g=generator(2.3,n=6,identity=True);g.seg=np.array([0,0,0,0,1,1]);g.run=runs_independent(g.seg);g.ok=np.flatnonzero(g.run)
        oracle,kernels=exhaustive_law(g,SS.H,burn)
        production=SS.RetainedPathLaw(g,burn)
        errors=[];conditional_errors=[]
        for h in range(1,SS.H+1):
            np.testing.assert_allclose(production.probabilities[h],kernels[h],rtol=1e-14,atol=2e-15)
            success=sum(v for k,v in oracle[h].items() if k)
            errors.append(abs(production.success[h]-success))
            if h>burn:
                # Conditional weights obtained from enumerated tail laws.
                weights=np.array([kernels[h][l-1]*(1 if l>burn else sum(v for k,v in oracle[h-l].items() if k)) for l in range(1,h+1)])
                conditional_errors.append(float(np.max(np.abs(np.diff(np.r_[0,production.conditional_cdf[h]])-weights/success))))
        assert max(errors)<3e-14 and max(conditional_errors)<3e-14
        success=sum(v for k,v in oracle[SS.H].items() if k)
        law={k:v/success for k,v in oracle[SS.H].items() if k}
        rng=np.random.default_rng(20261108)
        observed=Counter(encoded(production.positive_path(rng)) for _ in range(60000))
        assert set(observed).issubset(law)
        conditional=distribution_check(observed,law,60000)
        rng=np.random.default_rng(20261109);raw=Counter();attempted=0
        while sum(raw.values())<10000:
            P,S=scalar_paths(g,1,rng,H=SS.H);attempted+=1
            parts=own_parts(P,S,burn)
            if parts:raw[encoded(parts)]+=1
        scalar=distribution_check(raw,law,10000)
        return dict(H=5,burn=burn,source_run_lengths=g.run.tolist(),distinct_nonempty_retained_outcomes=len(law),
                    exact_success_probability=success,maximum_DP_error=max(errors),
                    maximum_conditional_transition_error=max(conditional_errors),
                    conditional_sampler=conditional,independent_scalar_rejection=scalar,scalar_attempted_paths=attempted)
    finally:SS.H=oldH

def decimal_success(g,burn):
    # Independent high-precision recursion explicitly sums source/censor events.
    with localcontext() as context:
        context.prec=70
        p=Decimal(str(1/g.L));q=Decimal(1)-p;N=Decimal(len(g.ok))
        out=[Decimal(0)]*(169)
        for h in range(1,169):
            for length in range(1,h+1):
                if length==h:
                    mass=q**(length-1)*Decimal(int(np.sum(g.run[g.ok]>=length)))/N
                else:
                    mass=q**(length-1)*(p*Decimal(int(np.sum(g.run[g.ok]>length)))+Decimal(int(np.sum(g.run[g.ok]==length))))/N
                out[h]+=mass*(Decimal(1) if length>burn else out[h-length])
        return float(out[168])

def rare_probability_checks():
    results=[]
    for L in (1.24,2.784,5.,7.99):
        g=generator(L,n=700,gaps=True)
        law=SS.RetainedPathLaw(g,24);reference=decimal_success(g,24)
        error=abs(law.success[168]/reference-1)
        assert error<2e-12,(L,error)
        for h,cdf in law.conditional_cdf.items():
            assert np.min(np.diff(np.r_[0,cdf]))>-3e-14 and abs(cdf[-1]-1)<1e-15
        results.append(dict(L=L,production_success=float(law.success[168]),decimal_success=reference,relative_error=error))
    g=generator(1.24);law=SS.RetainedPathLaw(g,24);law.success[168]=1e-30
    waiting=law.waiting_paths(np.random.default_rng(80))
    assert isinstance(waiting,int) and waiting>np.iinfo(np.int64).max
    return dict(probabilities=results,large_waiting_count=str(waiting),waiting_count_is_Python_int=True)

def retained_design_check():
    g=generator(5,n=700,gaps=True)
    records,rows,P,S=SS.draw_batch(g,800,np.random.default_rng(880),24,full=True)
    parts=own_parts(P,S,24)
    described=[g.x[t:t+length].astype(np.float32) for _,_,t,length in records]
    assert len(parts)==len(described)
    for a,b in zip(parts,described):np.testing.assert_array_equal(a,b)
    for path,offset,t,length in records:
        assert length>24 and offset+length<=168 and length<=g.run[t]
        assert np.all(g.seg[t:t+length]==g.seg[t])
    full_x,full_s=SP.flatten_paths(P,S);compact_x,compact_s=SS.assemble(parts)
    full=NL.build_design(full_x,full_s);compact=NL.build_design(compact_x,compact_s)
    errors=[]
    for a,b in zip(full[:4],compact[:4]):
        errors.append(float(np.max(np.abs(a-b))))
        np.testing.assert_allclose(a,b,atol=2e-11,rtol=2e-11)
    assert len(full[0])==int(rows.sum())==sum(len(p)-24 for p in parts)
    # Each outer path remains a separate segment even with reused internal labels.
    plain=np.ones((3,168,3));labels=np.zeros((3,168),int)
    x,s=SP.flatten_paths(plain,labels)
    assert len(NL.build_design(x,s)[0])==3*(168-24)
    return dict(materialized_paths=800,eligible_rows=int(rows.sum()),retained_segments=len(parts),
                feature_maximum_differences=dict(zip(['Y','lag_asset','lag_market','market_RMS'],errors)),
                unique_outer_boundaries_verified=True,source_gap_boundaries_verified=True)

def ordinary_rejection_check():
    g=generator(7.5,n=700,gaps=True);law=SS.RetainedPathLaw(g,24)
    def summary(parts):return [sum(len(p)-24 for p in parts),len(parts),len(parts[0])]
    rng=np.random.default_rng(7401);conditional=np.array([summary(law.positive_path(rng)) for _ in range(2500)])
    rng=np.random.default_rng(7402);raw=[];attempted=0
    while len(raw)<2500:
        P,S=scalar_paths(g,1,rng);attempted+=1
        parts=own_parts(P,S,24)
        if parts:raw.append(summary(parts))
    raw=np.asarray(raw)
    se=np.sqrt(conditional.var(axis=0,ddof=1)/len(conditional)+raw.var(axis=0,ddof=1)/len(raw))
    z=(conditional.mean(axis=0)-raw.mean(axis=0))/se
    assert np.max(np.abs(z))<6,z
    ks=stats.ks_2samp(conditional[:,0],raw[:,0]);assert ks.pvalue>1e-6
    rate=2500/attempted
    # Stopping after a fixed success count gives a negative-binomial waiting sample.
    assert abs(rate-law.success[168])<6*np.sqrt(law.success[168]*(1-law.success[168])/attempted)
    return dict(L=7.5,positive_paths_per_method=2500,scalar_attempted_paths=attempted,
                production_success=float(law.success[168]),scalar_empirical_success=rate,
                conditional_means=conditional.mean(axis=0).tolist(),scalar_means=raw.mean(axis=0).tolist(),
                mean_difference_z=z.tolist(),eligible_row_KS_p=float(ks.pvalue))

def matched_accounting_checks():
    results=[]
    for L,target in ((1.24,32),(2.784,64),(7.5,128)):
        g=generator(L,n=700,gaps=True);seed=441;R=2;K=3
        original,labels=scalar_paths(g,R*K,np.random.default_rng(seed))
        direct,ds=g._sample_with_rng(R*K,np.random.default_rng(seed))
        np.testing.assert_array_equal(original,direct);np.testing.assert_array_equal(labels,ds)
        digest=hashlib.sha256(original.tobytes()).hexdigest()
        groups=SS.matched_designs(g,R,K,target,seed)
        for panel,group in enumerate(groups):
            prior=own_parts(original[panel*K:(panel+1)*K],labels[panel*K:(panel+1)*K],24)
            initial=sum(len(p)-24 for p in prior)
            assert initial==group['initial_eligible_rows']
            assert group['original_all_paths_sha256']==digest
            assert group['represented_paths']==K+group['empty_paths_skipped']+group['positive_paths_drawn']
            initial_positive=sum(bool(own_parts([p],[s],24)) for p,s in zip(original[panel*K:(panel+1)*K],labels[panel*K:(panel+1)*K]))
            assert group['retained_paths']==initial_positive+group['positive_paths_drawn']
            assert isinstance(group['represented_paths'],int)
            x,s=group['x'],group['segments'];design=NL.build_design(x,s)
            assert np.isfinite(x).all() and np.isfinite(np.concatenate([a.ravel() for a in design[:4]])).all()
            assert len(design[0])==group['eligible_rows']>=target
            assert len(np.unique(s))==group['retained_segments']
            # Every retained segment includes a 24-row prefix and no kept design
            # row borrows that prefix from its preceding stored segment.
            kept=design[-1]
            assert np.array_equal(s[kept],s[kept-24])
            assert all(len(a[:target])==target for a in design[:4])
            if prior:
                initial_x,initial_s=SS.assemble(prior)
                np.testing.assert_array_equal(x[:len(initial_x)],initial_x)
            results.append(dict(L=L,panel=panel,target=target,eligible_rows=group['eligible_rows'],
                trimmed_eligible_rows=group['eligible_rows']-target,initial_eligible_rows=initial,
                represented_paths=str(group['represented_paths']),empty_paths_skipped=str(group['empty_paths_skipped']),
                positive_paths_drawn=group['positive_paths_drawn'],retained_paths=group['retained_paths'],
                retained_segments=group['retained_segments'],stored_rows=len(x),finite_output=True))
    for bad in (generator(1.),generator(2.,n=20)):
        try:SS.matched_designs(bad,1,1,1,8)
        except ValueError:pass
        else:raise AssertionError('Structurally impossible sampler did not fail explicitly')
    return results

def original_archive_check():
    from run_refit import window
    date='2022-01-01';directory=_archive_refits(full=True)/'conf'/date
    x,seg,*_=window('conf',date)
    ref=pickle.loads((directory/'reference.pkl').read_bytes())
    archived=np.load(directory/'paths_SB_s1.npz')['P']
    g=GC.StationaryBootstrap().fit(x,seg)
    generated,labels=g._sample_with_rng(len(archived),np.random.default_rng(1001))
    np.testing.assert_array_equal(archived,generated)
    independently,independent_labels=scalar_paths(g,len(archived),np.random.default_rng(1001))
    np.testing.assert_array_equal(archived,independently);np.testing.assert_array_equal(labels,independent_labels)
    return dict(date=date,paths=len(archived),K=ref['K'],mean_block_length=g.L,
                maximum_absolute_difference=float(np.max(np.abs(archived-generated))),
                archived_array_sha256=hashlib.sha256(archived.tobytes()).hexdigest(),
                independent_scalar_and_production_bitwise_equal=True)

def actual_failure_check():
    import sim_study as S
    design='B';n=8760;rep=30
    rng=np.random.default_rng(50000+rep*7+n+1000003)
    x=S.simulate(S.TRAIN_REGIME[design],n,rng);x=x/x.std(axis=0)
    g=GC.StationaryBootstrap().fit(x,np.zeros(n,int));assert g.L==1.
    P,labels=g._sample_with_rng(2,np.random.default_rng(rep+1))
    assert SP.usable_rows(P,labels)==0
    return dict(design=design,n=n,rep=rep,fitted_mean_block_length=g.L,
                strict_eligible_rows_in_any_path=0,reason='All geometric blocks have length one; 24-hour within-segment history is impossible.')

def main():
    started=time.monotonic()
    names=['sb_streaming.py','gens_classic.py','segmented_paths.py','rerun_simulation_sb.py','netlib.py']
    sources={name:sha(CODE/name) for name in names}
    checks={}
    for name,function in [('toy_enumeration_and_sampling',toy_check),('rare_probability_and_integer_range',rare_probability_checks),
        ('retained_design_equivalence',retained_design_check),('ordinary_conditional_vs_scalar_rejection',ordinary_rejection_check),
        ('matched_counts_and_structural_failure',matched_accounting_checks),('archived_path_reproduction',original_archive_check),
        ('actual_L1_failure',actual_failure_check)]:
        checks[name]=function();print(name,'passed',flush=True)
    current={name:sha(CODE/name) for name in names}
    assert sources==current,'Production source changed during independent QC; rerun required.'
    report=dict(status='passed',source_sha256=sources,checks=checks,seconds=time.monotonic()-started,
        interpretation='Retained-path conditioning preserves the scalar SB probability law up to numerical arithmetic; replenishment PRNG mapping differs. Only initial archived paths are claimed bitwise reproduced.',
        counting='Skipped empty-path and represented-path counts are conceptual sampled waiting counts, not materialized or physically attempted paths.',
        limitations='Finite Monte Carlo checks supplement exact finite-state enumeration and recurrence checks; they are not proofs by themselves. No quantile networks are refitted by this audit.')
    (HERE/'independent_shortblock_qc.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(status='passed',seconds=report['seconds'],checks=len(checks)),indent=2))

if __name__=='__main__':main()
