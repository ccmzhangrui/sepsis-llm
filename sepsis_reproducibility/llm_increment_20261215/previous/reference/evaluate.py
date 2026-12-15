"""Patient-level, paired, out-of-fold evaluation. Never export per-person outputs."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key] = '1'
import argparse
import hashlib
import json
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from scipy.sparse import hstack
from scipy.stats import rankdata
from scipy.special import expit
import reader

SEED = 2407
VITAL = ['age','map_median_6h','hr_median_6h','rr_median_6h','spo2_median_6h','temp_c_median_6h',
         'map_min_24h','spo2_min_24h','hr_max_24h','rr_max_24h','temp_c_max_24h']
AVAIL = ['has_notes','log_notes','segments','hits','readable']
SCORE = ['interpretation']
LAB = ['lactate_latest','creatinine_max','bilirubin_max','platelets_min','ph_min','wbc_max','lactate_max']
ARMS = {'S':VITAL, 'A':VITAL+AVAIL, 'L':VITAL+AVAIL+SCORE, 'W':VITAL+AVAIL,
        'WL':VITAL+AVAIL+SCORE, 'SA':VITAL+LAB+AVAIL, 'SL':VITAL+LAB+AVAIL+SCORE}
PAIRS = [('L','A'),('L','S'),('WL','W'),('SL','SA'),('W','A')]
warnings.simplefilter('error', ConvergenceWarning)


def from_evidence(row):
    n, quotes = row['visible_notes'], row['evidence']
    ok = row['status']=='read'
    if ok and not (0 <= row['semantic_score'] <= 1 and row['label_mass']>=.5):
        raise ValueError('Invalid LLM readout')
    return dict(has_notes=int(n>0),log_notes=np.log1p(n),segments=len(quotes),
                hits=sum(q['hits'] for q in quotes),readable=int(ok),
                interpretation=row['semantic_score'] if ok else .5,
                document=' '.join(q['quote'] for q in quotes),status=row['status'])


def assemble(private):
    groups = reader.read_notes(private/'notes.jsonl')
    with (private/'notes.jsonl').open('rb') as f:
        source = hashlib.file_digest(f,'sha256').hexdigest()
    facts = {}
    with (private/'evidence.jsonl').open() as f:
        sig = json.loads(next(f))['metadata']
        if (sig['reader_sha256']!=reader.fingerprint() or sig['input_sha256']!=source or
                sig['model']!=reader.MODEL):
            raise ValueError('Wrong reader or evidence source')
        for line in f:
            row = json.loads(line)
            k = row['stay_id']
            if k not in groups or k in facts:
                raise ValueError('Bad join key')
            # Re-run the time and span checks from untouched notes, independent of outcomes.
            n, snippets = reader.retrieve(groups[k])
            if (n!=row['visible_notes'] or snippets!=row['evidence'] or
                (snippets and row['status'] not in ('read','abstained')) or
                (not snippets and row['status']!=('no_hit' if n else 'no_visible_note'))):
                raise ValueError('Evidence provenance failed')
            facts[k] = from_evidence(row)
    if set(facts)!=set(groups):
        raise ValueError('Partial inference run')
    def load(file):
        frame = pd.read_csv(private/file,dtype={'stay_id':str,'patient_id':str})
        if frame.stay_id.isna().any() or frame.stay_id.duplicated().any():
            raise ValueError('Nonunique or absent ICU identifier')
        return frame.set_index('stay_id').sort_index()
    cohort = load('stays.csv')
    if (cohort.patient_id.duplicated().any() or cohort.patient_id.isna().any()
        or not cohort.snapshot_hour.eq(24).all() or not cohort.death_7d.isin([0,1]).all()
        or not set(groups)<=set(cohort.index)):
        raise ValueError('Patient, window, or outcome mismatch')
    for file in ('vitals.csv','labs.csv'):
        table=load(file)
        if not cohort.index.equals(table.index):
            raise ValueError('Missing or extra measurements')
        cohort=cohort.join(table,validate='one_to_one')
    empty = from_evidence({'visible_notes':0,'evidence':[],'status':'no_visible_note'})
    df=cohort.join(pd.DataFrame([facts.get(k,empty) for k in cohort.index],index=cohort.index))
    return df, {k:v for k,v in sig.items() if k!='input_sha256'}


def scale(x, pars=None):
    if pars is None:
        med=np.nanmedian(x,axis=0)
        idx=np.where(np.isnan(x).any(axis=0))[0]
        if not np.isfinite(med).all():
            raise ValueError('Training fold entirely missing a field')
    else:
        med,idx=np.asarray(pars['impute']),np.asarray(pars['flag'],dtype=int)
    dense=np.column_stack((np.where(np.isnan(x),med,x),np.isnan(x[:,idx]).astype(float)))
    if pars is None:
        sd=dense.std(axis=0)
        pars=dict(impute=med.tolist(),flag=idx.tolist(),mean=dense.mean(axis=0).tolist(),
                  sd=np.where(sd<1e-10,1,sd).tolist())
    return (dense-pars['mean'])/pars['sd'],pars


def model():
    return LogisticRegression(solver='lbfgs',C=1.,max_iter=1000,tol=1e-7)


def prob(x,y,z):
    return model().fit(x,y).predict_proba(z)[:,1]


def folds(y):
    return list(StratifiedKFold(5,shuffle=True,random_state=SEED).split(np.zeros(len(y)),y))


def crossfit(df,y,arms,permute=0):
    preds={m:np.full(len(y),np.nan) for m in arms}
    null=np.full((permute,len(y)),np.nan)
    rng=np.random.default_rng(SEED)
    readable=df.readable.to_numpy()==1
    for tr,te in folds(y):
        if set(arms)&{'W','WL'}:
            words=TfidfVectorizer(ngram_range=(1,2),min_df=3,max_features=2000,sublinear_tf=True)
            a=words.fit_transform(df.document.iloc[tr])
            b=words.transform(df.document.iloc[te])
        for m in arms:
            cols=ARMS[m]
            raw=df[cols].to_numpy(dtype=float)
            x,pars=scale(raw[tr])
            z,_=scale(raw[te],pars)
            if m in ('W','WL'):
                x,z=hstack((x,a),format='csr'),hstack((z,b),format='csr')
            preds[m][te]=prob(x,y[tr],z)
            if m=='L' and permute:
                j=cols.index('interpretation')
                for k in range(permute):
                    u,v=x.copy(),z.copy()
                    for mat,ix in [(u,tr),(v,te)]:
                        use=readable[ix]
                        mat[use,j]=rng.permutation(mat[use,j])
                    null[k,te]=prob(u,y[tr],v)
    if not all(np.isfinite(p).all() for p in [*preds.values(),null]):
        raise ValueError('Incomplete fold')
    return preds,null


def top(p,k):
    if not 0<k<len(p) or not np.isfinite(p).all():
        raise ValueError('Bad quota or missing score')
    cut=np.partition(p,-k)[-k]
    w=(p>cut).astype(float)
    w[p==cut]=(k-w.sum())/(p==cut).sum()
    return w


def auc(y,p):
    n1=y.sum()
    return float((rankdata(p)[y==1].sum()-n1*(n1+1)/2)/(n1*(len(y)-n1)))


def metrics(y,p,w):
    k=w.sum()
    tp=float(w@y)
    n=int(y.sum())
    return dict(n=len(y),deaths=n,auroc=float(roc_auc_score(y,p)) if 0<n<len(y) else None,
                ap=float(average_precision_score(y,p)) if n else None,brier=float(np.mean((p-y)**2)),
                alerts=float(k),captured=tp,missed=n-tp,false_positive=float(k-tp),
                coverage=tp/n if n else None,ppv=tp/k if k else None)


def report(df,y,preds,boot):
    k=len(y)//5
    masks={'all':np.ones(len(y),bool),'readable':df.readable.eq(1).to_numpy(),
           'not_read':df.readable.eq(0).to_numpy(),
           'late_lactate':df.lactate_latest.notna().to_numpy(),
           'no_late_lactate':df.lactate_latest.isna().to_numpy()}
    weights={m:top(p,k) for m,p in preds.items()}
    groups={g:{m:metrics(y[ix],p[ix],weights[m][ix]) for m,p in preds.items()} for g,ix in masks.items()}
    comparisons={}
    for new,old in PAIRS:
        if new not in preds or old not in preds:
            continue
        diff=weights[new]-weights[old]
        a,b=groups['all'][new],groups['all'][old]
        comparisons[new+'-'+old]=dict(auroc=a['auroc']-b['auroc'],captured=a['captured']-b['captured'],
              entering=float(np.maximum(diff,0).sum()),deaths_in=float(np.maximum(diff,0)@y),
              deaths_out=float(np.maximum(-diff,0)@y))
    if boot:
        rng=np.random.default_rng(SEED+1)
        samples={m:[] for m in preds}
        for _ in range(boot):
            ix=rng.integers(0,len(y),len(y))
            target=y[ix]
            for m,p in preds.items():
                s=p[ix]
                samples[m].append([auc(target,s),float(top(s,k)@target)])
        def ci(arr):
            limits=np.percentile(arr,[2.5,97.5],axis=0)
            return dict(auroc_ci=limits[:,0].tolist(),captured_ci=limits[:,1].tolist())
        for m,vals in samples.items():
            groups['all'][m].update(ci(vals))
        for key,row in comparisons.items():
            new,old=key.split('-')
            row.update(ci(np.array(samples[new])-np.array(samples[old])))
    return {'groups':groups,'paired':comparisons}


def save_local_model(private,df,y,sig):
    cols=ARMS['L']
    x,scalepars=scale(df[cols].to_numpy(dtype=float))
    estimator=model().fit(x,y)
    params=dict(source=sig,features=cols,scaling=scalepars,coefficients=estimator.coef_[0].tolist(),
                intercept=float(estimator.intercept_[0]),purpose='Local research replay only')
    p=expit(params['intercept']+x@params['coefficients'])
    np.testing.assert_allclose(p,estimator.predict_proba(x)[:,1],atol=1e-12,rtol=0)
    path=private/'local_replay.json'
    with path.open('x') as f:
        json.dump(params,f,indent=2,allow_nan=False)


def main(private,out):
    if private.resolve().is_relative_to(Path(__file__).resolve().parent):
        raise ValueError('Use an isolated private folder')
    if out.exists() or (private/'local_replay.json').exists() or (private/'oof.csv').exists():
        raise FileExistsError('Use an unused destination for evaluation and private outputs')
    df,sig=assemble(private)
    y=df.death_7d.to_numpy(dtype=int)
    print('Evidence checked:',len(y),int(y.sum()),flush=True)
    preds,null=crossfit(df,y,ARMS,100)
    print('Paired fits completed', flush=True)
    result=report(df,y,preds,1000)
    baseline=auc(y,preds['A'])
    null_auc=np.array([auc(y,s)-baseline for s in null])
    null_tp=np.array([top(s,len(y)//5)@y-result['groups']['all']['A']['captured'] for s in null])
    rng=np.random.default_rng(SEED+2)
    label_control=[]
    for _ in range(100):
        shuffled=rng.permutation(y)
        fake,_=crossfit(df,shuffled,['L'])
        label_control.append(auc(shuffled,fake['L']))
    def dist(vals):
        return dict(mean=float(np.mean(vals)),quantiles_025_50_975=np.percentile(vals,[2.5,50,97.5]).tolist())
    result['controls']=dict(repeats=100,shuffled_semantics_delta_auroc=dist(null_auc),
                            shuffled_semantics_delta_captured=dist(null_tp),shuffled_label_auroc=dist(label_control))
    result['evidence']=dict(status=df.status.value_counts().to_dict(),snippets=int(df.segments.sum()),
                  yes=int(((df.readable==1)&(df.interpretation>=.5)).sum()),
                  score_quantiles=np.percentile(df.loc[df.readable.eq(1),'interpretation'],[5,25,50,75,95]).tolist())
    result['source']=sig
    result['versions']=dict(sklearn=sklearn.__version__,pandas=pd.__version__,numpy=np.__version__)
    result['design']=dict(seed=SEED,folds=5,bootstrap=1000,quota=len(df)//5,fields=ARMS)
    if (private/'iv_end.csv').exists():
        stricter=pd.read_csv(private/'iv_end.csv',dtype={'stay_id':str}).set_index('stay_id')
        if not df.index.equals(stricter.sort_index().index):
            raise ValueError('IV sensitivity join mismatch')
        ix=stricter.loc[df.index,'finished_before_24'].eq(1).to_numpy()
        sp,_=crossfit(df.loc[ix],y[ix],['A','L'])
        result['strict_iv_sensitivity']=report(df.loc[ix],y[ix],sp,0)['groups']['all']
    with (private/'oof.csv').open('x') as f:
        pd.DataFrame(preds,index=df.index).to_csv(f)
    save_local_model(private,df,y,sig)
    with out.open('x') as f:
        json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False)
    print('Done',result['paired'],flush=True)


if __name__=='__main__':
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--private',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    main(args.private,args.output)
