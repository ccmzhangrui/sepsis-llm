"""Final MIMIC-only fitting. No external record or outcome is read in fit()."""
from pathlib import Path
import os,pickle,sys,json
os.umask(0o077)
import baseline
from baseline import old
import increment
from encode import digest,records,TOPICS,WEIGHT
from scipy.special import expit,logit
from sklearn.preprocessing import normalize
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent

def block_inputs(data):
    return ([(rules,np.ones(len(rules),bool)) for rules,x,valid,doc in data]
            +[(x,valid) for rules,x,valid,doc in data])

def design(centers,blocks):
    output=[]
    assert len(centers)==len(blocks)==6
    for center,(a,use) in zip(centers,blocks):
        z=np.zeros_like(a,dtype=float)
        z[use]=a[use]-center
        output.append(normalize(z))
    return np.column_stack(output)

def fit(mimic,cache):
    d,fields=baseline.inputs(mimic,json.loads((ROOT/'previous/results/final.json').read_text()))
    df,prev,inner,read,data=increment.load_data(mimic,cache)
    assert d.index.equals(df.index) and np.array_equal(d.death_7d,df.death_7d)
    y=d.death_7d.to_numpy(int)
    model=old.fitted(d[fields].to_numpy(float),y,2407)
    ids,_,rows=records(cache)
    rules=list(pd.DataFrame(rows).columns)
    prefixes=['rx_' if topic=='response' else topic+'_' for topic in TOPICS]
    keys=[[x for x in rules if x.startswith(p)] for p in prefixes]
    blocks=block_inputs(data)
    train=np.ones(read.sum(),bool)
    centers=[x[use].mean(axis=0) for x,use in blocks]
    matrix=design(centers,blocks)
    coeff=increment.adjust([matrix],train,prev.p_2407.to_numpy(float)[read],y[read],return_params=True)
    assert np.isfinite(coeff).all()
    # Check scorer against archived held-out text predictions on all primary test folds.
    base=prev.p_2407.to_numpy(float)
    archived=pd.read_csv(cache/'oof.csv',index_col='stay_id',dtype={'stay_id':str})
    assert archived.index.equals(d.index)
    expected=archived.full_2407.to_numpy(float)
    audit=base.copy()
    for k in range(5):
        test=prev.fold_2407.eq(k).to_numpy()
        tr=~test[read]
        sub=[x[use&tr].mean(axis=0) for x,use in blocks]
        M=design(sub,blocks)
        coef=increment.adjust([M],tr,inner['pred_2407'][k,~test&read],y[~test&read],return_params=True)
        audit[test&read]=expit(logit(base[test&read])+M[~tr]@coef)
    err=float(np.abs(expected-audit).max())
    assert err<1e-8
    return dict(model=model,columns=fields,centers=centers,keys=keys,topics=TOPICS,beta=coeff,
                gguf_sha256=WEIGHT,weights=old.WEIGHTS,seed=2407,primary_replay_max_error=err)

def score(bundle,frame,ids=(),blocks=None):
    """ids are row keys with eligible notes. blocks are [3 rule matrices, 3 embeddings],
    each paired with its Boolean presence mask. Other patients retain baseline scores."""
    assert frame.index.is_unique and set(frame)==set(bundle['columns'])
    x=frame[bundle['columns']].to_numpy(float)
    assert not np.isinf(x).any()
    base=bundle['weights'] @ old.predict(bundle['model'],x)
    combined=base.copy()
    if len(ids):
        assert blocks is not None
        index=frame.index.get_indexer(ids)
        assert (index>=0).all() and len(np.unique(index))==len(ids)
        z=design(bundle['centers'],blocks)
        assert len(z)==len(index) and np.isfinite(z).all()
        combined[index]=expit(logit(base[index])+z@bundle['beta'])
    else:assert blocks is None
    return base,combined

if __name__=='__main__':
    mimic,cache=map(Path,sys.argv[1:3])
    bundle=fit(mimic,cache)
    destination=cache/'mimic_only_local.pkl'
    with destination.open('wb') as f:pickle.dump(bundle,f,protocol=5)
    selected=bundle['model'][0]['use']
    print('Candidate columns',len(bundle['columns']),'retained',len(selected),'text coefficients',len(bundle['beta']))
    print('Replay max error',bundle['primary_replay_max_error'],'local SHA',digest(destination))
