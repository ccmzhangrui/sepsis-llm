"""Held-out, grouped permutation SHAP for the original combined model (seed 2407).
Run python grouped_shap.py PRIVATE_CORRECTED PRIVATE_INCREMENT NEW_AGGREGATE_JSON.
No clinical text, individual scores or attributions are exported.
"""
from pathlib import Path
import sys,os,time,json
for name in ('OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
import baseline, frozen, increment
from baseline import old
import numpy as np
import pandas as pd
from scipy.special import expit, logit

# An input and its model-derived missing flags change together. Keep paired
# measurements, time summaries and repeated extrema within the same group.
PREFIXES={
    'age':['age'],
    'hemodynamics':['map_', 'sbp_', 'dbp_', 'hr_'],
    'oxygenation_breathing':['rr_', 'spo2_', 'pao2_', 'paco2_', 'sf_', 'pf_', 'fio2_', 'peep_', 'peak_insp_', 'plateau_', 'tidal_set_', 'minute_vol_'],
    'temperature_wbc':['temp_c_', 'wbc_'],
    'consciousness':['gcs_'],
    'renal_urine':['urine_ml_', 'creatinine_', 'bun_'],
    'lactate':['lactate_'],
    'acid_base':['arterial_ph_', 'anion_gap_', 'hco3_', 'base_excess_'],
    'blood_coagulation':['hemoglobin_', 'platelets_', 'inr_', 'ptt_'],
    'hepatic_albumin':['alt_', 'ast_', 'albumin_', 'bilirubin_'],
    'metabolic':['sodium_', 'potassium_', 'glucose_'],
    'pressor':['pressor_'], 'bolus':['bolus_'], 'antimicrobial':['abx_']
}
TASKS=[kind+'_'+topic for kind in ('rule','embedding') for topic in ('source','pathogen','response')]
SEED=2407
N=32

def groups(fields):
    g={k:[s for s in fields if s.removeprefix('mv_').startswith(tuple(p))] for k,p in PREFIXES.items()}
    assert all(g.values()) and sorted(sum(g.values(),[]))==sorted(fields)
    return g

def pred(m,X):
    p=old.WEIGHTS @ old.predict(m,X)
    assert np.all((p>0)&(p<1))
    return logit(p)

def mc(m,x,bg,assign,rng):
    # A background draw supplies all absent groups jointly. Sample N unique
    # training backgrounds per fold. Each patient-background pair gets an
    # independent random group order plus its reverse (antithetic path).
    n=len(x)
    g=len(PREFIXES)
    f0=pred(m,bg)
    f1=pred(m,x)
    terms=np.zeros((N,n,g))
    for i,blank in enumerate(bg):
        order=np.argsort(rng.random((n,g)),axis=1)
        rank=np.argsort(order,axis=1)
        full=np.empty((2,n,g+1))
        full[:,:,0]=f0[i]
        full[:,:,-1]=f1
        seen=rank[:,assign][:,None,:]<np.arange(1,g)[None,:,None]
        for a,include in enumerate([seen,~seen[:,::-1,:]]):
            mixed=np.where(include,x[:,None,:],blank)
            full[a,:,1:-1]=pred(m,mixed.reshape(-1,x.shape[1])).reshape(n,g-1)
        diff=np.diff(full,axis=2)
        terms[i]=np.take_along_axis((diff[0]+diff[1,:,::-1])*.5,rank,axis=1)
    return f0.mean(),f1,terms

def summarize(keys,arr,mask):
    v=arr[mask]
    return {k:dict(mean_abs=float(np.mean(abs(col))),mean_signed=float(np.mean(col))) for k,col in zip(keys,v.T)}

def run(private,cache,out):
    start=time.monotonic()
    d,fields=baseline.inputs(private,json.loads((baseline.PREVIOUS/'results/final.json').read_text()))
    df,prev,inner,read,data=increment.load_data(private,cache)
    y=d.death_7d.to_numpy(int)
    x=d[fields].to_numpy(float)
    g=groups(fields)
    assign=np.array([next(k for k,v in enumerate(g.values()) if j in v) for j in fields])
    archived=pd.read_csv(cache/'oof.csv',index_col='stay_id',dtype={'stay_id':str})
    assert archived.index.equals(d.index) and df.index.equals(d.index)
    expected=archived.full_2407.to_numpy(float)
    blocks=frozen.block_inputs(data)
    lengths=np.cumsum([a.shape[1] for a,v in blocks])
    assert lengths.tolist()==[14,28,46,1582,3118,4654]
    terms=np.zeros((N,len(x),len(g)))
    text=np.zeros((len(x),6))
    ref=np.zeros(len(x))
    for k,(tr,te) in enumerate(baseline.split(x,y,SEED,5)):
        test=prev.fold_2407.eq(k).to_numpy()
        assert np.array_equal(np.flatnonzero(test),te)
        train=~test[read]
        centers=[a[use&train].mean(axis=0) for a,use in blocks]
        design=frozen.design(centers,blocks)
        coef=increment.adjust([design],train,inner['pred_2407'][k,~test&read],y[~test&read],return_params=True)
        pieces=design[~train]*coef
        text[read&test]=np.column_stack([t.sum(axis=1) for t in np.split(pieces,lengths[:-1],axis=1)])
        m=old.fitted(x[tr],y[tr],SEED+k)
        rng=np.random.default_rng(7927+k)
        bg=rng.choice(tr,size=N,replace=False)
        assert not np.intersect1d(te,bg).size
        ref[te],z,terms[:,te,:]=mc(m,x[te],x[bg],assign,rng)
        assert np.max(np.abs(expit(z)-prev.p_2407.to_numpy()[te]))<1e-10
        assert np.max(np.abs(expit(z+text[te].sum(1))-expected[te]))<1e-8
        print('fold',k,'seconds',round(time.monotonic()-start,1),'mean absolute for fold',dict(zip(g,np.mean(abs(terms[:,te].mean(0)),axis=0).round(4).tolist())),flush=True)
    matrix=np.column_stack([terms.mean(0),text])
    z=ref+matrix.sum(1)
    error=float(np.max(np.abs(logit(expected)-z)))
    assert error<1e-7 and not text[~read].any()
    keys=list(g)+TASKS
    all_rows=np.ones(len(d),bool)
    aggregates=np.column_stack([text[:,:3].sum(1),text[:,3:].sum(1),text.sum(1)])
    agg_keys=['combined_rules','combined_embeddings','all_text']
    result=dict(
      method='Grouped interventional permutation SHAP for logit of weighted probability. Each fold uses 32 randomly drawn training rows without replacement for the empirical background and a zero text adjustment (no note). For each held-out patient and each background row, average one independent random order and its reverse. 64 paths per patient. All preprocessing is inside the scoring function. The 6 already-encoded text blocks are additive on this scale, giving exact contributions versus no note. Their sum, plus the structural attributions and fold baseline, reconstructs the combined held-out logit.',
      limitations='Post hoc explanation of model behavior on MIMIC-III. Marginal substitutions may create rare combinations. Clinical groups differ in size. Values are log-odds, not probability changes, causal effects or criteria for selection. The two halves are a Monte Carlo sensitivity check, not confidence intervals. No feature contribution is shared for an individual.',
      model='Original combined model with 137 structured inputs, 46 text flags and three 1536-dimensional embeddings.',
      seed=SEED,background_seeds=list(range(7927,7932)),n_all=len(d),n_notes=int(read.sum()),
      structured_groups=g,dimensions={k:len(v) for k,v in g.items()}|dict(zip(TASKS,[14,14,18,1536,1536,1536])),
      max_logit_reconstruction_error=error,
      all_patients=summarize(keys,matrix,all_rows),patients_with_notes=summarize(keys,matrix,read),
      combined_text_all=summarize(agg_keys,aggregates,all_rows),combined_text_with_notes=summarize(agg_keys,aggregates,read),
      half_runs=[summarize(g,t.mean(0),all_rows) for t in np.split(terms,2,axis=0)])
    with out.open('x') as file:json.dump(result,file,indent=2,allow_nan=False)
    print('done',error,flush=True)

if __name__=='__main__':run(*map(Path,sys.argv[1:]))
