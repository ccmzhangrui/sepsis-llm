"""Aggregate discrimination, calibration and exploratory decision curves.
python curves.py PRIVATE_PARENT NEW_CURVES_JSON
Does not refit or export individual probabilities, ranks, cutpoints or IDs.
"""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve, average_precision_score

def summary(y, p):
    x,tpr,_=roc_curve(y,p,drop_intermediate=False)
    # Fixed FPR grid, maximum observed TPR within each budget on the FPR scale.
    grid=np.linspace(0,1,101)
    pos=np.searchsorted(x,grid+1e-12,side='right')-1
    xy=[[0.,0.]]+np.c_[grid,tpr[pos]].tolist()
    deciles=np.array_split(np.argsort(p),10)
    return dict(auc=float(roc_auc_score(y,p)),ap=float(average_precision_score(y,p)),
        roc=xy,calibration=[[float(p[ix].mean()),float(y[ix].mean())] for ix in deciles],
        n_per_bin=[int(len(ix)) for ix in deciles])

def main(root,output):
    data=pd.read_csv(root/'corrected/stays.csv',dtype={'stay_id':str,'patient_id':str}).set_index('stay_id').sort_index()
    scores=pd.read_csv(root/'increment/oof.csv',dtype={'stay_id':str}).set_index('stay_id')
    assert data.index.equals(scores.index) and data.index.is_unique
    assert len(data)==data.patient_id.nunique()==3909 and data.death_7d.sum()==445
    y=data.death_7d.to_numpy(int)
    p=scores.structured_2407.to_numpy(float)
    q=scores.full_2407.to_numpy(float)
    assert set(y)=={0,1} and np.all((p>0)&(p<1)&(q>0)&(q<1))
    results={'structured':summary(y,p),'full':summary(y,q),
        'notes':'MIMIC-III primary pooled out-of-fold predictions. AUROC and AP use full precision. ROC display at 1% FPR increments. Equal-count risk bins defined separately. Post hoc threshold analysis of a hypothetical review, distinct from top-k selection. Net benefit is per person. 2000 paired patient resamples of fixed predictions, pointwise percentile intervals for full minus structured. No refitting, no multiplicity correction, no clinically chosen threshold.',
        'dca':[]}
    pt=np.arange(5,31)/100
    gain=y[:,None]-(1-y[:,None])*pt/(1-pt)
    a=gain*(p[:,None]>=pt)
    b=gain*(q[:,None]>=pt)
    delta=b-a
    rng=np.random.default_rng(271215)
    n=len(y)
    # Identical subject indices for both models at every probability threshold.
    boot=np.zeros((2000,len(pt)))
    for i in range(len(boot)):
        counts=np.bincount(rng.integers(n,size=n),minlength=n)
        boot[i]=counts@delta/n
    ci=np.percentile(boot,[2.5,97.5],axis=0)
    for i,t in enumerate(pt):
        results['dca'].append(dict(threshold=float(t),structured=float(a[:,i].mean()),full=float(b[:,i].mean()),
            all=float(gain[:,i].mean()),none=0.,delta=float(delta[:,i].mean()),ci=ci[:,i].tolist(),
            reviews=int((q>=t).sum()),captured=int((y*(q>=t)).sum()),
            structured_reviews=int((p>=t).sum()),structured_captured=int((y*(p>=t)).sum())))
    with output.open('x') as f:json.dump(results,f,indent=2,allow_nan=False)
    print('Threshold 20%',results['dca'][15])
    print('Pointwise intervals excluding zero',sum(not v['ci'][0]<=0<=v['ci'][1] for v in results['dca']))

if __name__=='__main__':main(*map(Path,sys.argv[1:3]))
