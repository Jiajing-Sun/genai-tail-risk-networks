"""Memory-bounded SB replenishment by exact conditioning on nonempty paths.

Original R*K paths use the unchanged scalar sampler. Additional paths follow
the identical SB probability law, with geometric waiting counts for paths
having no eligible segment and exact renewal conditioning for positive paths.
This changes the PRNG mapping and is not bitwise scalar replenishment.
Full retained segments keep their own burn-in and distinct boundary labels.
The vectorized draw_batch helper is a separate materialized reference for QC.
"""
import hashlib
import numpy as np
from gens_classic import H

SCHEME="conditional_nonempty_paths_v1"
BATCH_PATHS=65536


def draw_batch(generator,n_paths,rng,burn=24,full=False):
    """Draw independent SB paths; retain descriptors (path,offset,source,length)."""
    left=np.full(n_paths,H,dtype=np.int32)
    records=[]
    P=np.empty((n_paths,H,generator.x.shape[1]),np.float32) if full else None
    S=np.empty((n_paths,H),np.int32) if full else None
    iteration=0
    while np.any(left):
        active=np.flatnonzero(left)
        source=rng.choice(generator.ok,size=len(active))
        length=np.minimum(rng.geometric(1./generator.L,size=len(active)),
                          np.minimum(generator.run[source],left[active]))
        offset=H-left[active]
        valid=length>burn
        if np.any(valid):
            records.append(np.column_stack((active[valid],offset[valid],source[valid],length[valid])))
        if full:
            for path,start,t,size in zip(active,offset,source,length):
                P[path,start:start+size]=generator.x[t:t+size]
                S[path,start:start+size]=iteration
        left[active]-=length
        iteration+=1
    record=np.concatenate(records) if records else np.empty((0,4),dtype=np.int64)
    if len(record):record=record[np.lexsort((record[:,1],record[:,0]))]
    rows=np.bincount(record[:,0],weights=record[:,3]-burn,minlength=n_paths).astype(np.int64)
    return record,rows,P,S


def original_parts(paths,segments,burn):
    parts=[]
    for P,S in zip(paths,segments):
        cuts=np.r_[0,np.flatnonzero(S[1:]!=S[:-1])+1,len(P)]
        parts.extend(P[a:b] for a,b in zip(cuts[:-1],cuts[1:]) if b-a>burn)
    return parts


def assemble(parts):
    if not parts:raise ValueError("No retained SB segments")
    return np.concatenate(parts).astype(np.float64),np.repeat(np.arange(len(parts)),[len(p) for p in parts])


def matched_designs_batched(generator,R,K,target,seed,burn=24,batch_paths=BATCH_PATHS):
    if generator.L<=1 or max(generator.run)<=burn:
        raise ValueError("This fitted SB law has no possible eligible regression rows")
    rng=np.random.default_rng(seed)
    original,labels=generator._sample_with_rng(R*K,rng)
    original_hash=hashlib.sha256(original.tobytes()).hexdigest()
    record=rows=None
    cursor=batch_paths
    batches=0
    outputs=[]
    for panel in range(R):
        parts=original_parts(original[panel*K:(panel+1)*K],labels[panel*K:(panel+1)*K],burn)
        count=sum(len(p)-burn for p in parts)
        initial=count
        paths=K
        retained_paths=sum(bool(original_parts([P],[S],burn)) for P,S in zip(original[panel*K:(panel+1)*K],labels[panel*K:(panel+1)*K]))
        while count<target:
            if cursor>=batch_paths:
                record,rows,_,_=draw_batch(generator,batch_paths,rng,burn)
                cursor=0
                batches+=1
            cumulative=np.cumsum(rows[cursor:])
            stop=min(batch_paths,cursor+int(np.searchsorted(cumulative,target-count))+1)
            selected=record[(record[:,0]>=cursor)&(record[:,0]<stop)]
            parts.extend(generator.x[t:t+length].astype(np.float32) for _,_,t,length in selected)
            count+=int(rows[cursor:stop].sum())
            retained_paths+=int(np.count_nonzero(rows[cursor:stop]))
            paths+=stop-cursor
            cursor=stop
        x,segments=assemble(parts)
        outputs.append(dict(x=x,segments=segments,paths=paths,eligible_rows=count,
                            initial_eligible_rows=initial,retained_segments=len(parts),
                            retained_paths=retained_paths,
                            original_paths=K,original_all_paths_sha256=original_hash,
                            target_rows=target,replenishment_scheme='vectorized_path_batches_reference',batch_paths=batch_paths))
    for group in outputs:
        group['total_generated_paths']=R*K+batches*batch_paths
        group['unassigned_trailing_paths']=batch_paths-cursor if batches else 0
    return outputs


class RetainedPathLaw:
    """Exact renewal law, conditioned on at least one eligible segment.

The probability of a clipped block of length l<h is
q^(l-1) * [p P(run>=l) + q P(run=l)].  For l=h it is
q^(h-1) P(run>=h).  Success probabilities are computed directly, avoiding
catastrophic subtraction of near-unit empty-path probabilities.
"""
    def __init__(self,generator,burn=24):
        self.G=generator;self.burn=burn
        if generator.L<=1:raise ValueError('No eligible segment possible when SB mean length is one')
        if not len(generator.ok) or max(generator.run[generator.ok])<=burn:
            raise ValueError('No source run can supply an eligible segment')
        p=1./generator.L;q=1.-p
        self.p=p
        run=generator.run[generator.ok]
        ell=np.arange(1,H+1)
        survival=np.array([(run>=l).mean() for l in ell])
        mass=np.array([(run==l).mean() for l in ell])
        base=q**(ell-1)*(p*survival+q*mass)
        self.success=np.zeros(H+1)
        self.probabilities={};self.cdf={};self.conditional_cdf={}
        self.equal={};self.greater={};self.atleast={}
        for h in range(1,H+1):
            prob=base[:h].copy();prob[-1]=q**(h-1)*survival[h-1]
            self.probabilities[h]=prob
            cdf=np.cumsum(prob);cdf[-1]=1.;self.cdf[h]=cdf
            if h>burn:
                self.success[h]=min(1.,q**burn*survival[burn]+sum(base[l-1]*self.success[h-l] for l in range(1,burn+1)))
                weights=prob*np.array([self.success[h-l] if l<=burn else 1. for l in range(1,h+1)])
                conditional=np.cumsum(weights/self.success[h]);conditional[-1]=1.
                self.conditional_cdf[h]=conditional
        if self.success[H]<=0:raise ValueError('No eligible segment possible under this SB law')

    def source(self,length,remaining,rng):
        G=self.G
        if length==remaining:
            if length not in self.atleast:self.atleast[length]=G.ok[G.run[G.ok]>=length]
            return int(rng.choice(self.atleast[length]))
        if length not in self.equal:
            self.equal[length]=G.ok[G.run[G.ok]==length]
            self.greater[length]=G.ok[G.run[G.ok]>length]
        equal,greater=self.equal[length],self.greater[length]
        equal_probability=len(equal)/(len(equal)+self.p*len(greater))
        candidates=equal if rng.random()<equal_probability else greater
        return int(rng.choice(candidates))

    def positive_path(self,rng):
        remaining=H;need_success=True;parts=[]
        while remaining:
            cdf=self.conditional_cdf[remaining] if need_success else self.cdf[remaining]
            length=int(np.searchsorted(cdf,rng.random(),side='right'))+1
            if length>self.burn:
                start=self.source(length,remaining,rng)
                parts.append(self.G.x[start:start+length].astype(np.float32))
                need_success=False
            remaining-=length
        assert parts
        return parts

    def waiting_paths(self,rng):
        # Python integers avoid overflow when represented path counts exceed 2^63.
        if self.success[H]>=1.:return 1
        ratio=np.log1p(-np.longdouble(rng.random()))/np.log1p(-np.longdouble(self.success[H]))
        return int(np.floor(ratio))+1


def matched_designs(generator,R,K,target,seed,burn=24):
    law=RetainedPathLaw(generator,burn)
    rng=np.random.default_rng(seed)
    original,labels=generator._sample_with_rng(R*K,rng)
    digest=hashlib.sha256(original.tobytes()).hexdigest()
    outputs=[]
    for panel in range(R):
        P=original[panel*K:(panel+1)*K];S=labels[panel*K:(panel+1)*K]
        parts=original_parts(P,S,burn)
        initial=count=sum(len(p)-burn for p in parts)
        retained=sum(bool(original_parts([p],[s],burn)) for p,s in zip(P,S))
        represented=K;positive=0;empty=0
        while count<target:
            waiting=law.waiting_paths(rng)
            extra=law.positive_path(rng)
            represented+=waiting;empty+=waiting-1;positive+=1
            count+=sum(len(p)-burn for p in extra)
            parts.extend(extra)
        x,segments=assemble(parts)
        outputs.append(dict(x=x,segments=segments,paths=represented,represented_paths=represented,
                            empty_paths_skipped=empty,positive_paths_drawn=positive,
                            retained_paths=retained+positive,retained_segments=len(parts),
                            original_paths=K,original_all_paths_sha256=digest,
                            initial_eligible_rows=initial,eligible_rows=count,target_rows=target,
                            positive_path_probability=float(law.success[H]),replenishment_scheme=SCHEME))
    return outputs
