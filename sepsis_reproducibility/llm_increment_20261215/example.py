"""Trace one wholly fictional record. No hospital data are read.
Usage: python example.py TRUSTED_MODEL_FROM_FROZEN_PY LOCAL_GGUF NEW_JSON
"""
import os,sys,json,pickle
from pathlib import Path
import frozen,sites,response_text,encode
from baseline import old
import numpy as np
import pandas as pd
from scipy.special import logit,expit

NOTE=[
    (3,3.5,"Suspected pneumonia. No evidence of UTI."),
    (6,6.5,"MRSA screening pending."),
    (12,13,"Blood cultures growing gram positive cocci."),
    (19,20,"Increased oxygen requirement since this morning."),
    (23,25,"Oxygen requirement improved.")
]
VALUES=dict(age=65,map_median_6h=72,hr_median_6h=105,rr_median_6h=23,spo2_median_6h=94,
    temp_c_median_6h=37.8,map_min_24h=60,spo2_min_24h=90,hr_max_24h=122,rr_max_24h=29,
    temp_c_max_24h=38.7,mv_map_min=60,mv_spo2_min=90,mv_hr_max=122,mv_rr_max=29,
    mv_temp_c_max=38.7,mv_lactate_last=2.3,mv_lactate_max=3.6,mv_lactate_delta=-1.3,
    mv_creatinine_last=1.4,mv_creatinine_max=1.4,mv_platelets_last=138,mv_platelets_min=138,
    mv_wbc_last=14,mv_bun_last=30,mv_bun_max=30,mv_arterial_ph_last=7.36,mv_arterial_ph_min=7.32,
    mv_fio2_late=.4,mv_fio2_max=.5,mv_hr_late=103,mv_spo2_late=94,mv_rr_late=23,mv_map_late=72,
    abx_first_h=0,abx_items_n=1)
def run(model,weight,values=None,notes=None):
    values=VALUES if values is None else values
    notes=NOTE if notes is None else notes
    import llama_cpp
    assert encode.digest(weight)==encode.WEIGHT
    with model.open('rb') as file:b=pickle.load(file)
    assert b['gguf_sha256']==encode.WEIGHT and set(values)<=set(b['columns'])
    frame=pd.DataFrame([values],index=['synthetic']).reindex(columns=b['columns'])
    eligible=[dict(observed_hour=t,available_hour=a,note_id=str(i),text=v) for i,(t,a,v) in enumerate(notes) if 0<=t<=a<24]
    s=sites.extract(eligible)
    r=response_text.extract(eligible)
    flags=s['features']|r['features']
    docs=[encode.render((r if topic=='response' else s)[topic],topic) for topic in encode.TOPICS]
    assert len(flags)==46 and all(docs) and all("requirement improved" not in doc for doc in docs)
    # llama-cpp-python 0.3.38 can still initialize Metal with n_gpu_layers=0.
    # Use the native empty accelerator list for a CPU-only offline example.
    import ctypes
    from unittest.mock import patch
    from llama_cpp import llama_cpp as api
    defaults=api.llama_model_default_params
    no_accelerators=(ctypes.c_void_p * 1)(None)
    def cpu_params():
        params=defaults()
        params.devices=ctypes.cast(no_accelerators,ctypes.c_void_p)
        return params
    with patch.object(api,'llama_model_default_params',cpu_params):
        m=llama_cpp.Llama(model_path=str(weight),n_gpu_layers=0,offload_kqv=False,op_offload=False,
        n_ctx=1024,n_batch=1024,n_ubatch=1024,
        embedding=True,pooling_type=llama_cpp.LLAMA_POOLING_TYPE_MEAN,verbose=False,seed=2407)
    vectors=np.array(m.embed(docs,normalize=True,truncate=False),dtype='f4').astype(float)
    assert vectors.shape==(3,1536)
    parts=[np.array([[flags[name] for name in names]],float) for names in b['keys']]+[v[None,:] for v in vectors]
    blocks=[(x,np.ones(1,bool)) for x in parts]
    x=frozen.design(b['centers'],blocks)[0]
    terms=x*b['beta']
    offsets=np.split(terms,np.cumsum([part.shape[1] for part in parts])[:-1])
    keys=[m+'_'+t for m in ('rule','vector') for t in encode.TOPICS]
    change={k:float(v.sum()) for k,v in zip(keys,offsets)}
    base,full=frozen.score(b,frame,['synthetic'],blocks)
    assert np.isclose(full[0],expit(logit(base[0])+sum(change.values())))
    assert np.array_equal(base,frozen.score(b,frame)[1])
    return dict(backend='llama.cpp CPU only, 1024 token context',scope="Fictional inputs for a code trace only. No observed outcome. Not evidence of clinical performance.",
        values=values,missing_inputs=137-len(values),notes=notes,eligible=len(eligible),actual_input_text=docs,
        rule_flags_set=[k for k,v in flags.items() if v],dimensions=[len(v) for v in offsets],
        component_probs=old.predict(b['model'],frame.to_numpy(float))[:,0].tolist(),
        structured=float(base[0]),log_odds_adjustments=change,combined=float(full[0]))
if __name__=='__main__':
    model,weight,destination=map(Path,sys.argv[1:4])
    result=run(model,weight)
    with destination.open('x') as f:json.dump(result,f,indent=2,allow_nan=False)
    print(result['structured'],result['combined'])
