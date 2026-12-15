"""Comparison with fixed structured offsets, evaluated in identical patient folds."""
import os
for name in ('OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
from pathlib import Path
import json,argparse,sys
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import minimize
from scipy.special import expit,logit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from sklearn.model_selection import StratifiedKFold
from encode import records,render,TOPICS,digest,WEIGHT
from baseline import SEEDS,K,old
PENALTY=16.
PRIMARY=('structured','rules','full','words','semantic')
PAIRS=[('full','structured'),('full','rules'),('full','words'),('semantic','structured'),
       ('rules','structured'),('words','rules'),('full','shuffled')]+[('full','without_'+k) for k in TOPICS]

def load_data(private,work):
    df=pd.read_csv(private/'stays.csv',dtype={'stay_id':str,'patient_id':str}).set_index('stay_id').sort_index()
    prev=pd.read_csv(work/'baseline.csv',dtype={'stay_id':str}).set_index('stay_id')
    inner=np.load(work/'inner.npz',allow_pickle=False)
    assert prev.index.equals(df.index) and np.array_equal(df.index,inner['stay_id'])
    assert len(df)==df.patient_id.nunique()==3909 and df.death_7d.sum()==445
    vec=np.load(work/'semantic.npz',allow_pickle=False)
    sig=json.loads((work/'state_batches/signature.json').read_text())
    assert sig['sites']==digest(work/'sites.jsonl') and sig['response']==digest(work/'response.jsonl')
    assert sig['code']==digest(Path(__file__).with_name('encode.py')) and sig['model']==WEIGHT
    assert digest(private/'notes.jsonl')==sig['notes']
    ids,rec,feat=records(work)
    index=df.index.get_indexer(ids)
    assert np.array_equal(vec['stay_id'],ids) and min(index)>=0 and len(index)==1655
    read=np.zeros(len(df),bool)
    read[index]=True
    assert np.array_equal(index,np.flatnonzero(read))
    mask=vec['token_counts']>0
    assert np.array_equal(mask,np.linalg.norm(vec['x'],axis=2)>0)
    raw=pd.DataFrame(feat)
    assert raw.isin([0,1]).all().all()
    data=[]
    for j,key in enumerate(TOPICS):
        prefix='rx_' if key=='response' else key+'_'
        cols=[v for v in raw.columns if v.startswith(prefix)]
        rules=raw[cols].to_numpy(float)
        assert rules.shape[1]>0
        doc=np.array([render(r[key],key) for r in rec])
        assert np.array_equal(mask[:,j],doc!='')
        data.append((rules,vec['x'][:,j].astype(float),mask[:,j],doc))
    return df,prev,inner,read,data

def center(x,train,valid):
    out=np.zeros_like(x,dtype=float)
    fit=train&valid
    if fit.sum()>1:
        out[valid]=x[valid]-x[fit].mean(axis=0)
    return normalize(out)

def components(data,train,seed):
    raw=[]
    vec=[]
    perm=[]
    tf=[]
    rng=np.random.default_rng(seed)
    for rules,x,valid,doc in data:
        raw.append(center(rules,train,np.ones(len(x),bool)))
        block=center(x,train,valid)
        vec.append(block)
        shuffled=block.copy()
        for choose in (valid&train,valid&~train):
            shuffled[choose]=rng.permutation(block[choose])
        perm.append(shuffled)
        terms=TfidfVectorizer(min_df=3,ngram_range=(1,2),max_features=2500,sublinear_tf=True)
        terms.fit(doc[train])
        tf.append(terms.transform(doc))
    arms={'rules':raw,'full':raw+vec,'words':raw+tf,'semantic':vec,'shuffled':raw+perm}
    for j,key in enumerate(TOPICS):
        arms['without_'+key]=raw+[v for i,v in enumerate(vec) if i!=j]
    return arms

def adjust(parts,train,offset,y,return_params=False):
    # Fitted only on inner out-of-fold structured probabilities, never outer test outcomes.
    assert train.sum()==len(offset)==len(y)
    assert np.isfinite(offset).all() and 0<min(offset)<=max(offset)<1
    z=logit(offset)
    X=sp.hstack(parts,format='csr') if any(sp.issparse(p) for p in parts) else np.column_stack(parts)
    A=X[train]
    def obj(v):
        s=z+A@v
        value=(np.logaddexp(0.,s)-y*s).sum()+.5*PENALTY*(v@v)
        grad=A.T@(expit(s)-y)+PENALTY*v
        return value,grad
    opt=minimize(obj,np.zeros(X.shape[1]),jac=True,method='L-BFGS-B',
                 options={'maxiter':180,'ftol':1e-11,'gtol':1e-7})
    if not opt.success:raise RuntimeError('Offset fit failed')
    if return_params:return opt.x
    return np.asarray(X[~train]@opt.x)

def crossfit(y,prev,inner,read,data,seed):
    base=prev[f'p_{seed}'].to_numpy(float)
    pred={'structured':base.copy()}
    lookup=inner[f'pred_{seed}']
    for k,(tr,te) in enumerate(StratifiedKFold(5,shuffle=True,random_state=seed).split(base,y)):
        held=prev[f'fold_{seed}'].eq(k).to_numpy()
        assert np.array_equal(np.flatnonzero(held),te) and np.array_equal(np.isnan(lookup[k]),held)
        train=~held[read]
        target=held&read
        arms=components(data,train,seed+123+k)
        for name,blocks in arms.items():
            inc=adjust(blocks,train,lookup[k,~held&read],y[~held&read])
            if name not in pred:pred[name]=base.copy()
            pred[name][target]=expit(logit(base[target])+inc)
    for p in pred.values():
        assert np.isfinite(p).all() and np.array_equal(p[~read],base[~read])
    return pred

def compare(y,p,q,w,v):
    delta=w-v
    return dict(net=float(delta@y),exchanged=float(np.maximum(delta,0).sum()),
                deaths_in=float(np.maximum(delta,0)@y),deaths_out=float(np.maximum(-delta,0)@y),
                delta_auc=old.auc(y,p)-old.auc(y,q))

def measure(y,pred,read,bootstrap):
    w={name:old.top(p,K) for name,p in pred.items()}
    quota=int(w['structured'][read].sum())
    fixed={m:old.top(p[read],quota) for m,p in pred.items()}
    out={'note_quota':quota,'groups':{}}
    for name,ix in [('all',np.ones(len(y),bool)),('with_notes',read),('no_notes',~read)]:
        out['groups'][name]={m:old.metrics(y[ix],p[ix],w[m][ix]) for m,p in pred.items()}
    out['groups']['fixed_notes']={m:old.metrics(y[read],p[read],fixed[m]) for m,p in pred.items()}
    for group,mask,ww in [('global',np.ones(len(y),bool),w),('fixed_notes',read,fixed)]:
        out[group]={f'{m}-{b}':compare(y[mask],pred[m][mask],pred[b][mask],ww[m],ww[b]) for m,b in PAIRS}
    if bootstrap:
        rng=np.random.default_rng(2408)
        for group,mask,n in [('global',np.ones(len(y),bool),K),('fixed_notes',read,quota)]:
            yy=y[mask]
            draws={k:np.zeros((1000,2)) for k in pred}
            s={k:p[mask] for k,p in pred.items()}
            for i in range(1000):
                ix=rng.integers(0,len(yy),len(yy))
                v=yy[ix]
                for m,p in s.items():
                    draws[m][i]=[old.auc(v,p[ix]),old.top(p[ix],n)@v]
            for m,b in PAIRS:
                a,d=np.percentile(draws[m]-draws[b],[2.5,97.5],axis=0).T
                out[group][f'{m}-{b}'].update(delta_auc_ci=a.tolist(),net_ci=d.tolist())
            for m in pred:
                a,d=np.percentile(draws[m],[2.5,97.5],axis=0).T
                out['groups']['all' if group=='global' else 'fixed_notes'][m].update(auc_ci=a.tolist(),captured_ci=d.tolist())
    return out

def main(private,work,out):
    if out.exists() or (work/'oof.csv').exists():raise FileExistsError('Choose a fresh path')
    df,prev,inner,read,data=load_data(private,work)
    y=df.death_7d.to_numpy(int)
    allpred={}
    report={}
    for seed in SEEDS:
        pred=crossfit(y,prev,inner,read,data,seed)
        for k,p in pred.items():allpred[k+'_'+str(seed)]=p
        report[seed]=measure(y,pred,read,seed==2407)
        print(seed,'overall',[(k,int(q['captured'])) for k,q in report[seed]['groups']['all'].items()],
              'fixed',[(k,int(q['captured'])) for k,q in report[seed]['groups']['fixed_notes'].items()][:4],flush=True)
    with (work/'oof.csv').open('x') as f:pd.DataFrame(allpred,index=df.index).to_csv(f)
    with out.open('x') as f:json.dump(report,f,indent=2,allow_nan=False)

if __name__=='__main__':
    os.umask(0o077)
    p=argparse.ArgumentParser()
    for key in ('private','work','output'):p.add_argument('--'+key,type=Path,required=True)
    args=p.parse_args()
    main(args.private,args.work,args.output)
