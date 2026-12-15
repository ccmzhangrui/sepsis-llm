"""Post hoc checks. No Amsterdam data are used to train models.
Re-estimate an otherwise identical MIMIC-only comparator without the 3 lactate
inputs. Also test how sensitive the proxy evaluation is to ambiguous death dates.
"""
from pathlib import Path
import sys,json,os
os.umask(0o077)
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from baseline import old,inputs
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata

def run(private,ams,source,reports):
    d,fields=inputs(private,json.loads((ROOT/'previous/results/final.json').read_text()))
    reduced=[c for c in fields if not c.startswith('mv_lactate_')]
    assert len(reduced)==134
    y=d.death_7d.to_numpy(int)
    model=old.fitted(d[reduced].to_numpy(float),y,2407)
    x=pd.read_csv(ams/'aligned.csv',index_col='stay_id').sort_index()
    z=old.WEIGHTS @ old.predict(model,x[reduced].to_numpy(float))
    a=pd.read_csv(ams/'predictions.csv',index_col='stay_id').sort_index()
    assert x.index.equals(a.index) and np.array_equal(a.structured,a.full)
    p=a.full.to_numpy()
    k=len(a)//5
    a['reduced_refit']=z
    a.to_csv(ams/'posthoc.csv')
    # Check the outcome and landmark independently from admissions.
    u=pd.read_csv(ams/'stays.csv',index_col='stay_id').sort_index()
    admissions=pd.read_csv(source/'admissions.csv',index_col='admissionid',encoding='latin1')
    assert a.index.equals(u.index)
    raw=admissions.loc[u.index]
    assert (raw.patientid==u.patient_id).all() and (raw.location=='IC').all()
    cutoff=u.anchor_ms+86400000
    t=(raw.dischargedat-cutoff)/3600000
    assert t.gt(0).all()
    yy=u.death_7d.to_numpy(int)
    assert np.array_equal(yy,(t.le(168)&raw.destination.eq('Overleden')).astype(int).to_numpy())
    r=raw.dateofdeath
    uncertain=(raw.destination.eq('Overleden')&t.le(168)&(r.isna()|r.le(cutoff))).to_numpy()
    def exact(y,q,k):
        order=np.argsort(-q)
        assert q[order[k-1]]>q[order[k]]
        m=np.zeros(len(q),int)
        m[order[:k]]=1
        s=old.metrics(y,q,m)
        assert s['captured']==y[order[:k]].sum()
        assert abs(s['auroc']-old.auc(y,q))<1e-12
        return s,m
    results={}
    primary,w=exact(yy,p,k)
    info=json.loads((reports/'ams_results.json').read_text())
    for key in primary:assert abs(primary[key]-info['arms']['full'][key])<1e-12
    reduced_metrics,v=exact(yy,z,k)
    gain=int(yy[(w>v)].sum())
    loss=int(yy[(v>w)].sum())
    results['refit_excluding_lactate']=dict(features=reduced,metrics=reduced_metrics,
        swapped=int((w>v).sum()),deaths_in=gain,deaths_out=loss,net=gain-loss,delta_auc=primary['auroc']-reduced_metrics['auroc'])
    rng=np.random.default_rng(2845)
    draws=[]
    for _ in range(1000):
        i=rng.integers(0,len(yy),len(yy))
        draws.append([old.auc(yy[i],p[i])-old.auc(yy[i],z[i]),(old.top(p[i],k)-old.top(z[i],k))@yy[i]])
    results['refit_excluding_lactate'].update(zip(['delta_auc_ci','net_ci'],np.percentile(draws,[2.5,97.5],axis=0).T.tolist()))
    # Exclusion uses outcome information: a stress test only, never a replacement cohort.
    stable=~uncertain
    results['date_stress_test']={'n_excluded':int(uncertain.sum()),'original_list_events_excluded':int(w[uncertain].sum()),
       'description':'Exclude ICU death-exits with a missing death date or death date at/before the landmark. Outcome-dependent exclusion may bias estimates. This cannot establish exact time of death.',
       'fixed_list_remaining':old.metrics(yy[stable],p[stable],w[stable]),
       'reranked_one_fifth':exact(yy[stable],p[stable],stable.sum()//5)[0]}
    results['original_quintiles_low_to_high']=[dict(n=len(i),events=int(yy[i].sum()),observed_proxy=float(yy[i].mean()),mean_original_score=float(p[i].mean())) for i in np.array_split(np.argsort(p),5)]
    info2=json.loads((reports/'performance.json').read_text())
    oof=pd.read_csv(ams.parent/'increment'/'oof.csv',dtype={'stay_id':str}).set_index('stay_id').sort_index()
    assert oof.index.equals(d.index)
    results['independent_top_k_checks']={}
    for seed in info2:
        check={}
        for key,r in info2[seed]['groups']['all'].items():
            probs=oof[key+'_'+seed].to_numpy()
            sort=np.argsort(-probs)
            assert probs[sort[780]]>probs[sort[781]]
            assert y[sort[:781]].sum()==r['captured'] and abs(roc_auc_score(y,probs)-r['auroc'])<1e-12
            check[key]=int(y[sort[:781]].sum())
        results['independent_top_k_checks'][seed]=check
    (reports/'posthoc.json').write_text(json.dumps(results,indent=2,allow_nan=False))
    print({k:i for k,i in results['refit_excluding_lactate'].items() if k!='features'})
    print(results['date_stress_test'],results['original_quintiles_low_to_high'])

if __name__=='__main__':run(*map(Path,sys.argv[1:5]))
