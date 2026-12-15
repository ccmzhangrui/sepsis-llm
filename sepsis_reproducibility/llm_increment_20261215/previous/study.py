"""Four-task, fixed-capacity, patient-level analysis. All predictions are out of fold."""
import os
for env in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[env]='1'
import argparse, sys, json, hashlib, time, platform, pickle, warnings
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'reference'))
from evaluate import assemble, ARMS, LAB, VITAL, AVAIL, SCORE, folds, SEED, crossfit, metrics, top, auc
from second_pass import TEMPORAL
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.exceptions import ConvergenceWarning
from scipy.special import logit
from scipy.optimize import minimize
warnings.simplefilter("error", ConvergenceWarning)
K=781
WEIGHTS=np.array([.45,.30,.25])
PAIRS=[('F','L'),('F','B'),('F','A'),('F','SL'),('F','noI'),('F','noP'),('F','noO'),('F','IPO'),
       ('F','noText'),('F','noLLM'),('F','noNewLLM'),('F','noIP'),('F','noChange'),('F','noTD'),('F','noOD'),
       ('I','B'),('IP','I'),('IPO','IP'),('sensitivity','SL'),('sensitivity','F')]
DISPLAY=['L','SL','B','I','IP','IPO','F','noText','sensitivity']


def sha(path):
    with path.open('rb') as fh:
        return hashlib.file_digest(fh,'sha256').hexdigest()


def base(private):
    df,sig=assemble(private)
    if len(df)!=3909 or df.death_7d.sum()!=445 or df.readable.sum()!=1655:
        raise ValueError('Unexpected cohort')
    with (private/'second.jsonl').open() as f:
        meta=json.loads(next(f))['metadata']
        if meta!=dict(sig,input_sha256=sha(private/'notes.jsonl'),temporal_sha256=TEMPORAL):
            raise ValueError('Incorrect previous read')
        data=[json.loads(line) for line in f]
    s=pd.DataFrame(data).set_index('stay_id')
    if not s.index.is_unique or set(s.index)!=set(df.index[df.readable.eq(1)]) or not s.status.eq('read').all():
        raise ValueError('Wrong previous semantic alignment')
    df['interpretation']=s.semantic_score.reindex(df.index).fillna(.5)
    y=df.death_7d.to_numpy(int)
    # Exact replay prior to use of any new data.
    old,_=crossfit(df,y,['A','L','SL'])
    ref=json.loads((ROOT/'reference/second_performance.json').read_text())['groups']['all']
    for name,p in old.items():
        if not np.isclose(roc_auc_score(y,p),ref[name]['auroc'],atol=1e-12,rtol=0) or top(p,K)@y!=ref[name]['captured']:
            raise ValueError('Baseline failed to reproduce')
    return df,old


def collect(private,df):
    cols={}
    for name in ('infection','organs','response','lab_trends'):
        table=pd.read_csv(private/'four'/(name+'.csv'),dtype={'stay_id':str}).set_index('stay_id').sort_index()
        if not df.index.equals(table.index) or set(table.columns)&set(df.columns):
            raise ValueError('Invalid join: '+name)
        if np.isinf(table.to_numpy(float)).any(): raise ValueError('Infinite value')
        cols[name]=list(table.columns)
        df=df.join(table,validate='one_to_one')
    i=[k for k in cols['infection'] if k.startswith('source_')]
    p=[k for k in cols['infection'] if k.startswith('pathogen_')]
    o=cols['organs']
    t=cols['response']
    if not all((i,p,o,t)): raise ValueError('Missing feature block')
    od=[c for c in o if 'delta' in c]
    td=[c for c in t if 'delta' in c]
    if not od or not td: raise ValueError('Missing trajectory data')
    b=ARMS['L']
    f=b+i+p+o+t
    arms=dict(B=b,I=b+i,IP=b+i+p,IPO=b+i+p+o,F=f,
              noI=b+p+o+t,noP=b+i+o+t,noO=b+i+p+t,
              noIP=b+o+t,noText=VITAL+AVAIL+o+t,
              noLLM=[c for c in f if c not in SCORE and not c.endswith(('_max_support','_tested_text'))],
              noNewLLM=[c for c in f if not c.endswith(('_max_support','_tested_text'))],
              noChange=[c for c in f if c not in od+td],noTD=[c for c in f if c not in td],
              noOD=[c for c in f if c not in od],sensitivity=f+LAB+cols['lab_trends'])
    assert all(len(v)==len(set(v)) and not set(v)&{'stay_id','patient_id','death_7d','anchor_time','document'} for v in arms.values())
    return df,arms


def preprocess(x):
    # Exclude poorly supported fields without looking at labels or the held-out fold.
    use=[]
    for j,a in enumerate(x.T):
        v=a[np.isfinite(a)]
        if len(v)>=20 and len(v)-np.unique(v,return_counts=True)[1].max()>=10:
            use.append(j)
    z=x[:,use]
    lo,hi=np.nanquantile(z,[.01,.99],axis=0)
    lo=np.where(lo<hi,lo,np.nanmin(z,axis=0))
    hi=np.where(lo<hi,hi,np.nanmax(z,axis=0))
    med=np.nanmedian(z,axis=0)
    flags=np.where((np.isnan(z).sum(axis=0)>=20)&(np.isfinite(z).sum(axis=0)>=20))[0]
    a=np.column_stack([np.clip(np.where(np.isnan(z),med,z),lo,hi),np.isnan(z[:,flags])])
    return dict(use=use,lo=lo,hi=hi,med=med,flags=flags,mean=a.mean(axis=0),sd=np.maximum(a.std(axis=0),1e-8))


def transform(x,pars):
    z=x[:,pars['use']]
    a=np.column_stack([np.clip(np.where(np.isnan(z),pars['med'],z),pars['lo'],pars['hi']),
                       np.isnan(z[:,pars['flags']])])
    return z,(a-pars['mean'])/pars['sd'],a


def fitted(x,y,seed):
    pars=preprocess(x)
    models=[
        HistGradientBoostingClassifier(max_iter=135,learning_rate=.045,max_leaf_nodes=7,
            min_samples_leaf=45,l2_regularization=5,max_features=.80,early_stopping=False,random_state=seed),
        LogisticRegression(C=.004,solver='lbfgs',max_iter=1000,tol=1e-7),
        ExtraTreesClassifier(n_estimators=240,max_features=.25,min_samples_leaf=10,
            random_state=seed,n_jobs=2)]
    for m,a in zip(models,transform(x,pars)):
        m.fit(a,y)
    return pars,models


def predict(model,x):
    pars,models=model
    return np.array([m.predict_proba(a)[:,1] for m,a in zip(models,transform(x,pars))])


def cv(df,y,arms,private):
    ids=np.full(len(df),-1,dtype=int)
    for k,(tr,te) in enumerate(folds(y)):
        assert not set(df.patient_id.iloc[tr])&set(df.patient_id.iloc[te])
        ids[te]=k
    assert min(ids)==0
    outputs={}
    counts=Counter()
    for m,fields in arms.items():
        started=time.monotonic()
        x=df[fields].to_numpy(float)
        res=np.full((3,len(x)),np.nan)
        for k,(tr,te) in enumerate(folds(y)):
            group=fitted(x[tr],y[tr],SEED+k)
            res[:,te]=predict(group,x[te])
            if m=='F':counts.update([fields[j] for j in group[0]['use']])
        if not np.isfinite(res).all():raise ValueError('Incomplete predictions')
        outputs[m]=WEIGHTS@res
        if m=='F':
            for key,scores in zip(('boost','ridge','trees'),res):
                outputs[key]=scores
        print(m,'finished',len(fields),round(time.monotonic()-started,1),'s',flush=True)
    return outputs,ids,dict((name,counts[name]) for name in arms['F'])


def calibration(y,p):
    a=np.column_stack([np.ones(len(p)),logit(np.clip(p,1e-6,1-1e-6))])
    opt=minimize(lambda b:np.sum(np.logaddexp(0,a@b)-y*(a@b)),[0.,1.],method='BFGS',tol=1e-5)
    return dict(intercept=float(opt.x[0]),slope=float(opt.x[1]),predicted=float(p.mean()),observed=float(y.mean()))


def inference(df,y,preds,foldid):
    w={m:top(p,K) for m,p in preds.items()}
    groups={'all':np.ones(len(y),bool),'notes':df.readable.eq(1).to_numpy(),
            'no_notes':df.readable.eq(0).to_numpy(),'original_late_lactate':df.lactate_latest.notna().to_numpy(),
            'original_no_late_lactate':df.lactate_latest.isna().to_numpy()}
    if 'mv_lactate_delta' in df:
        groups.update(paired_lactate=df.mv_lactate_delta.notna().to_numpy(),
                      no_paired_lactate=df.mv_lactate_delta.isna().to_numpy())
    for key in ('source','pathogen'):
        groups[key+'_support']=df[key+'_max_support'].ge(.5).to_numpy()
    outcomes={}
    for group,mask in groups.items():
        if mask.sum()<15 or y[mask].sum()<10: continue
        outcomes[group]={m:metrics(y[mask],p[mask],w[m][mask]) for m,p in preds.items()
                         if group=='all' or m in DISPLAY}
    for name,s in outcomes['all'].items():
        s['calibration']=calibration(y,preds[name])
    rng=np.random.default_rng(SEED+1)
    # Paired bootstrap of the fixed OOF predictions, using an equivalent sample weighted AUC.
    boots={m:np.zeros((1000,2)) for m in preds}
    for i in range(1000):
        idx=rng.integers(0,len(y),len(y))
        target=y[idx]
        for m,p in preds.items():
            raw=p[idx]
            boots[m][i]=(auc(target,raw),top(raw,K)@target)
    def ci(vals):
        a,b=np.percentile(vals,[2.5,97.5],axis=0).T
        return {'auc_ci':a.tolist(),'captured_ci':b.tolist()}
    for m in preds: outcomes['all'][m].update(ci(boots[m]))
    pairs={}
    for new,old in PAIRS:
        diff=w[new]-w[old]
        a,b=outcomes['all'][new],outcomes['all'][old]
        pairs[new+'-'+old]=dict(auc_delta=a['auroc']-b['auroc'],net=a['captured']-b['captured'],
            exchanged=float(np.maximum(diff,0).sum()),deaths_in=float(np.maximum(diff,0)@y),
            deaths_out=float(np.maximum(-diff,0)@y),**ci(boots[new]-boots[old]))
    splits=[]
    for k in range(5):
        mask=foldid==k
        splits.append({'fold':k+1,'n':int(mask.sum()),'deaths':int(y[mask].sum()),
                'auroc':{m:float(roc_auc_score(y[mask],preds[m][mask])) for m in DISPLAY}})
    return {'groups':outcomes,'paired':pairs,'folds':splits}


def run(private,out):
    if private.resolve().is_relative_to(ROOT): raise ValueError('Keep data outside the package')
    if out.exists(): raise FileExistsError(out)
    df,old=base(private)
    print('Prior models reproduced',flush=True)
    df,arms=collect(private,df)
    y=df.death_7d.to_numpy(int)
    new,ids,counts=cv(df,y,arms,private)
    preds=old|new
    work=private/'four'
    dest=work/'oof_four.csv'
    with dest.open('x') as f:
        pd.DataFrame(dict(fold=ids,**preds),index=df.index).to_csv(f)
    r=inference(df,y,preds,ids)
    r.update(definitions=arms,fold_inclusions=counts,n=len(df),events=int(y.sum()),quota=K,
        seed=SEED,weights=WEIGHTS.tolist(),versions={'python':platform.python_version(),
        'numpy':np.__version__,'pandas':pd.__version__,'sklearn':sklearn.__version__})
    # Final fit kept in the private directory. No apparent metrics are reported.
    x=df[arms['F']].to_numpy(float)
    local=fitted(x,y,SEED)
    bundle={'features':arms['F'],'model':local,'weights':WEIGHTS,'versions':r['versions']}
    with (work/'fitted_local.pkl').open('xb') as s:pickle.dump(bundle,s,protocol=5)
    # Verify pure numeric scoring after an in-memory serialization round trip.
    reload=pickle.loads(pickle.dumps(bundle,protocol=5))
    np.testing.assert_allclose(predict(reload['model'],x[:20]),predict(local,x[:20]),atol=1e-12)
    with out.open('x') as f: json.dump(r,f,indent=2,allow_nan=False)
    for m in DISPLAY:
        a=r['groups']['all'][m]
        print(m,round(a['auroc'],5),a['captured'],a['missed'])
    print(r['paired']['F-L'])


if __name__=='__main__':
    os.umask(0o077)
    p=argparse.ArgumentParser()
    p.add_argument('--private',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    run(args.private,args.output)
