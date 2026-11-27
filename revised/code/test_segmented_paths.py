"""Small scientific-contract checks; no generator training or large fits."""
import unittest
import numpy as np
import netlib as NL
from segmented_paths import flatten_paths, usable_rows, aggregate_paths
from gens_classic import StationaryBootstrap, valid_runs

class RestartRules(unittest.TestCase):
    def test_internal_and_outer_restarts(self):
        P=np.arange(2*168*2,dtype=float).reshape(2,168,2)
        labels=np.zeros((2,168),int)
        labels[0,20:]=1
        labels[1,80:]=1
        x,seg=flatten_paths(P,labels)
        keep=NL.build_design(x,seg)[-1]
        self.assertEqual(len(keep),max(20-24,0)+(148-24)+(80-24)+(88-24))
        self.assertTrue(np.all(seg[keep]==seg[keep-24]))
        self.assertFalse(any(168<=t<192 for t in keep))

    def test_reused_ids_never_join_paths(self):
        P=np.ones((2,168,2))
        self.assertEqual(usable_rows(P,np.zeros((2,168),int)),288)

    def test_requested_row_count_is_enforced(self):
        x,seg=flatten_paths(np.ones((1,168,2)))
        with self.assertRaisesRegex(ValueError,"Only 144 eligible rows"):
            NL.estimate_network(x,seg,n_max=145)

    def test_partial_four_hour_bar_is_excluded(self):
        P=np.ones((1,168,2))
        labels=np.zeros((1,168),int)
        labels[:,33:]=1
        Q,S=aggregate_paths(P,labels,4)
        self.assertEqual(S[0,8],-1)
        self.assertTrue(np.isnan(Q[0,8]).all())
        x,seg=flatten_paths(Q,S)
        keep=NL.build_design(x,seg,burn=6)[-1]
        self.assertTrue(np.all(seg[keep]==seg[keep-6]))
        self.assertFalse(any(8<=t<15 for t in keep))

    def test_sampling_preserves_original_paths(self):
        G=StationaryBootstrap()
        G.x=np.random.default_rng(1).normal(size=(600,3))
        G.seg=np.zeros(600,int)
        G.run=valid_runs(G.seg)
        G.ok=np.arange(600)
        G.L=50.
        original=G.sample(6,123)
        groups=G.sample_matched(2,3,400,123)
        for r,g in enumerate(groups):
            self.assertTrue(np.array_equal(original[r*3:(r+1)*3],g["P"][:3]))
            self.assertGreaterEqual(usable_rows(g["P"],g["segments"]),400)

    def short_generator(self,length):
        G=StationaryBootstrap()
        G.x=np.random.default_rng(42).normal(size=(2000,3))
        G.seg=np.zeros(2000,int);G.run=valid_runs(G.seg);G.ok=np.arange(2000);G.L=length
        return G

    def test_retaining_complete_segments_preserves_design(self):
        from sb_streaming import draw_batch,original_parts,assemble
        G=self.short_generator(2.784)
        _,_,P,S=draw_batch(G,64,np.random.default_rng(321),burn=2,full=True)
        xx,ss=flatten_paths(P,S)
        rx,rs=assemble(original_parts(P,S,2))
        reference=NL.build_design(xx,ss,burn=2)
        retained=NL.build_design(rx,rs,burn=2)
        for a,b in zip(reference[:-1],retained[:-1]):
            np.testing.assert_allclose(a,b,rtol=1e-10,atol=1e-11)

    def test_short_block_matching_keeps_original_draws_and_counts(self):
        import hashlib
        from sb_streaming import matched_designs
        for length in (2.7840184282204086,50.):
            for seed in (12,33):
                G=self.short_generator(length)
                groups=matched_designs(G,2,2,400,seed)
                digest=hashlib.sha256(G.sample(4,seed).tobytes()).hexdigest()
                for group in groups:
                    self.assertEqual(digest,group['original_all_paths_sha256'])
                    count=len(NL.build_design(group['x'],group['segments'])[-1])
                    self.assertEqual(count,group['eligible_rows'])
                    self.assertGreaterEqual(count,400)
                    self.assertEqual(group['paths'],2+group['empty_paths_skipped']+group['positive_paths_drawn'])
                    self.assertGreaterEqual(group['retained_paths'],group['positive_paths_drawn'])

    def test_rare_success_probability_is_positive_and_unit_blocks_fail(self):
        from sb_streaming import RetainedPathLaw
        law=RetainedPathLaw(self.short_generator(1.2388063565862892))
        self.assertGreater(law.success[168],0)
        self.assertLess(law.success[168],1e-14)
        for h in range(25,169):
            prob=law.probabilities[h]
            weights=prob*np.array([law.success[h-l] if l<=24 else 1. for l in range(1,h+1)])
            self.assertAlmostEqual(weights.sum()/law.success[h],1.,places=12)
        with self.assertRaisesRegex(ValueError,'length is one'):
            RetainedPathLaw(self.short_generator(1.))

    def test_conditional_path_law_matches_materialized_sampling(self):
        from sb_streaming import RetainedPathLaw,draw_batch
        G=self.short_generator(7.)
        law=RetainedPathLaw(G)
        _,counts,_,_=draw_batch(G,20000,np.random.default_rng(451))
        observed=(counts>0).mean();p=law.success[168]
        self.assertLess(abs(observed-p),6*np.sqrt(p*(1-p)/len(counts)))
        rng=np.random.default_rng(883)
        eligible=np.array([sum(len(p)-24 for p in law.positive_path(rng)) for _ in range(3000)])
        reference=counts[counts>0]
        se=np.sqrt(eligible.var()/len(eligible)+reference.var()/len(reference))
        self.assertLess(abs(eligible.mean()-reference.mean()),6*se)

    def test_represented_paths_can_exceed_int64(self):
        from sb_streaming import matched_designs
        group=matched_designs(self.short_generator(1.2388063565862892),1,2,12000,77)[0]
        self.assertIsInstance(group['paths'],int)
        self.assertGreater(group['paths'],2**63-1)
        self.assertEqual(group['paths'],2+group['empty_paths_skipped']+group['positive_paths_drawn'])

if __name__=="__main__":unittest.main()
