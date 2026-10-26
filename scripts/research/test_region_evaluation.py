"""Regression tests for statistical evaluation, no dataset access."""
import unittest
import numpy as np
from sklearn.metrics import roc_curve,roc_auc_score,average_precision_score
from evaluate_region_scan import rank_statistics,audit_scores
from region_scan import fit_readouts,score_readouts,conformal_p


class EvaluationTests(unittest.TestCase):
    def oracle(self,y,s):
        x,t,_=roc_curve(y,s,drop_intermediate=False)
        k=np.searchsorted(x,.05,side='right')
        return np.trapezoid(np.r_[t[:k],np.interp(.05,x[k-1:k+1],t[k-1:k+1])],np.r_[x[:k],.05])/.05

    def test_ties_and_endpoints(self):
        for y,s,expected in [([0,1],[0,1],1.),([0,1],[1,0],0.),([0,1],[1,1],.025)]:
            a,ap,p=rank_statistics(y,s)
            self.assertAlmostEqual(p[0],expected)
            self.assertAlmostEqual(a[0],roc_auc_score(y,s))
            self.assertAlmostEqual(ap[0],average_precision_score(y,s))

    def test_weighted_resampling_matches_expanded_samples(self):
        rng=np.random.default_rng(7)
        y=np.r_[np.zeros(20),np.ones(30)];s=rng.integers(0,12,len(y))
        w=rng.integers(0,4,(40,len(y)))
        auc,ap,pauc=rank_statistics(y,s,w)
        for i,v in enumerate(w):
            yy=np.repeat(y,v);ss=np.repeat(s,v)
            self.assertAlmostEqual(auc[i],roc_auc_score(yy,ss))
            self.assertAlmostEqual(ap[i],average_precision_score(yy,ss))
            self.assertAlmostEqual(pauc[i],self.oracle(yy,ss))

    def test_positive_affine_invariance(self):
        y=[0,1,0,1,1,0];s=np.array([.4,.5,.2,.2,.8,.3])
        for a,b in zip(rank_statistics(y,s),rank_statistics(y,s*4+3)):
            np.testing.assert_allclose(a,b)

    def test_degenerate_resample_stops(self):
        with self.assertRaises(ValueError):rank_statistics([0,1],[0,1],[[1,0]])

    def test_second_formula_and_witness_tampering(self):
        rows=[dict(region=[i+j for j in range(5)],shuffled=[2*i+j for j in range(5)],multitop=[3*i+j for j in range(5)],top2007=4*i,boxes=[[0,0,w,w] for w in (1,7,14,28,56)]) for i in range(50)]
        fit=fit_readouts(rows)
        d=dict(rows[35],boxes=[[0,0,w,w] for w in (1,7,14,28,56)],shuffled_boxes=[[0,0,w,w] for w in (1,7,14,28,56)])
        scores,witness=score_readouts(d,fit,7.)
        cal=[score_readouts(r,fit,float(i))[0] for i,r in enumerate(rows)]
        pv={a:conformal_p(scores[a],[v[a] for v in cal]) for a in scores}
        q=dict(d,scores=scores,witness=witness,p_values=pv,decisions={a:v<=.05 for a,v in pv.items()})
        audit_scores(q,dict(fit=fit,calibration_scores=cal))
        q['witness']['width']=7
        with self.assertRaises(ValueError):audit_scores(q,dict(fit=fit,calibration_scores=cal))

if __name__=='__main__':unittest.main()
