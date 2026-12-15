"""Score without Amsterdam labels, then evaluate against an ICU-exit proxy locally.
Use ONLY a local trusted pickle from frozen.py. Do not load third-party pickles.
"""
import os,sys,json,pickle
from pathlib import Path
os.umask(0o077)
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from frozen import score,old,digest
import organs
import numpy as np
import pandas as pd

def run(ams,cache,reports):
    meta=json.loads((reports/'ams_text.json').read_text())
    assert meta['freetextitems']['all_rows']==meta['freetextitems']['all_laboratory_rows']
    f=cache/'mimic_only_local.pkl'
    with f.open('rb') as fd:b=pickle.load(fd)
    frame=pd.read_csv(ams/'aligned.csv',index_col='stay_id').sort_index()
    assert frame.index.is_unique and len(frame)==meta['n_stays']
    available=set(frame.columns[frame.count()>0])
    fields=b['columns']
    retained=[fields[i] for i in b['model'][0]['use']]
    assert set(frame)==set(fields)
    base,full=score(b,frame)
    assert np.array_equal(base,full)
    predictions={'structured':base,'full':full}
    labs=[k for k in fields if k.startswith(tuple('mv_'+x+'_' for x in [*organs.LAB,'pf']))]
    meds=[k for k in fields if k.startswith(('abx_','pressor_','bolus_'))]
    lact=[k for k in fields if k.startswith('mv_lactate_')]
    masks={'no_labs':labs,'no_meds':meds,'no_lactate':lact}
    for name,columns in masks.items():
        x=frame.copy()
        x[columns]=np.nan
        predictions[name]=score(b,x)[1]
    pd.DataFrame(predictions,index=frame.index).to_csv(ams/'predictions.csv')
    # First access to target labels here.
    d=pd.read_csv(ams/'stays.csv',index_col='stay_id').sort_index()
    assert d.index.equals(frame.index) and d.patient_id.is_unique and d.death_7d.isin([0,1]).all()
    y=d.death_7d.to_numpy(int)
    k=len(y)//5
    report=dict(target='Death at index ICU exit (24,192] h. Hospital mortality after ICU discharge is unavailable.',
        frozen_sha256=digest(f),n_candidates=len(fields),n_retained=len(retained),
        excluded_during_mimic_training=[c for c in fields if c not in retained],
        ams_nonempty_retained=len(available.intersection(retained)),
        primary_replay_error=b['primary_replay_max_error'],n_text_adjusted=0,max_abs_difference=float(np.abs(base-full).max()),
        k=k,observed_proxy=float(y.mean()),mean_prediction_for_original_target=float(full.mean()),
        masks=masks)
    report['arms']={a:old.metrics(y,p,old.top(p,k)) for a,p in predictions.items()}
    report['capacity']={n:old.metrics(y,full,old.top(full,n)) for n in [len(y)//10,k,3*len(y)//10,4*len(y)//10,781] if n<len(y)}
    w=old.top(full,k)
    report['subgroups_original_list']={}
    for name,idx in [('lactate',frame.mv_lactate_last.notna()),('missing_lactate',frame.mv_lactate_last.isna()),
        *[(e,d.era==e) for e in sorted(d.era.unique())]]:
        idx=idx.to_numpy()
        report['subgroups_original_list'][name]=old.metrics(y[idx],full[idx],w[idx])
    for name in masks:
        v=old.top(predictions[name],k)
        report.setdefault('paired_to_full',{})[name]=dict(exchanged=int(np.sum(w>v)),
           deaths_gained=int(y[w>v].sum()),deaths_lost=int(y[w<v].sum()),net=int((w-v)@y))
    rng=np.random.default_rng(2891)
    draws=[]
    for _ in range(1000):
        i=rng.integers(0,len(y),len(y))
        a,p=y[i],full[i]
        c=old.top(p,k)@a
        draws.append([old.auc(a,p),c/a.sum(),c/k,*[c-old.top(predictions[name][i],k)@a for name in masks]])
    report['bootstrap_95']={key:v.tolist() for key,v in zip(['auroc','coverage','ppv',*('net_full_minus_'+s for s in masks)],np.percentile(draws,[2.5,97.5],axis=0).T)}
    (reports/'ams_results.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print(report['arms']['full'],report['bootstrap_95'],report['capacity'].get(781))

if __name__=='__main__':
    run(*map(Path,sys.argv[1:4]))
