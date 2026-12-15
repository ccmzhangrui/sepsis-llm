"""Align the Amsterdam numerical inputs to MIMIC definitions without accessing outcomes."""
import os,sys,json
from pathlib import Path
os.umask(0o077)
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'previous'))
import pandas as pd
import numpy as np
import organs,response
from reference import build_vitals as vitals
H=3600000
DEFS={}
def bind(name,items,units,scale=1):
    for k in items:
        assert k not in DEFS
        DEFS[k]=(name,units.split('|'),scale)

bind('map',[6642,6679,8843],'mmHg')
bind('sbp',[6641,6678,8841],'mmHg')
bind('dbp',[6643,6680,8842],'mmHg')
bind('hr',[6640],'/min')
bind('rr',[8874,12266,8873],'/min|None')
bind('spo2',[6709],'%|None')
bind('temp_c',[8658,13952,16110,13058,13060,13062],'°C')
bind('fio2',[12282,6699],'Geen|%',.01)
bind('peep',[12284],'cmH2O')
bind('peep',[8862],'mbar',1.019716)
bind('peak_insp',[12281],'cmH2O')
bind('peak_insp',[8877],'mbar',1.019716)
bind('plateau',[8878],'mbar',1.019716)
bind('tidal_set',[12291],'ml')
bind('rr_set',[12283],'/min')
bind('minute_vol',[12273],'l/min')
bind('urine_ml',[8794,8796,8798,8800,8803,19921,19922],'ml')
bind('lactate',[10053],'mmol/l')
bind('arterial_ph',[12310,6848],'Geen|None')
bind('pao2',[9996,7433],'mmHg')
bind('paco2',[9990,6846],'mmHg')
bind('pao2',[21214],'kPa',7.50062)
bind('paco2',[21213],'kPa',7.50062)
bind('bun',[9943,6850],'mmol/l',1/.357)
bind('anion_gap',[9559],'mmol/l')
bind('platelets',[9964,6797],'10^9/l')
bind('creatinine',[9941,6836,14216],'µmol/l|µmol',1/88.4)
bind('bilirubin',[9945,6813],'µmol/l|µmol',1/17.1)
bind('albumin',[9937,6801],'g/l',.1)
bind('wbc',[9965,6779],'10^9/l')
bind('ast',[11990],'E/l')
bind('hco3',[9992,6810],'mmol/l')
bind('hemoglobin',[9960,6778],'mmol/l',1.6114)
bind('base_excess',[9994,6807],'mmol/l')
bind('sodium',[9924,6840],'mmol/l')
bind('potassium',[9927,6835],'mmol/l')
bind('glucose',[9947,6833],'mmol/l',18.0182)
bind('ptt',[11944,17982],'sec')
bind('alt',[11978],'E/l')

def read(work):
    age=pd.read_csv(work/'stays.csv',index_col='stay_id',usecols=['stay_id','anchor_ms','age']).sort_index()
    assert age.index.is_unique and age.notna().all().all()
    a=pd.read_csv(work/'numeric/projected.csv',encoding='latin1',keep_default_na=False)
    b=a.stay_id.map(age.anchor_ms)
    assert (a.t.ge(b)&a.t.lt(b+24*H)&a.s.ge(b)&a.s.lt(b+24*H)).all()
    time=(a.s>=a.t)&(a.updated>=a.s)&(a.updated<b+24*H)
    info=dict(projected=len(a),inverted=int((a.s<a.t).sum()),earlier_update=int((a.updated<a.s).sum()),
        update_at_or_after_landmark=int((a.updated>=b+24*H).sum()),retained_time=int(time.sum()))
    a=a.loc[time & a.itemid.isin(DEFS)].copy()
    gas=pd.read_csv(work/'arterial.csv').rename(columns={'t_ms':'t'})
    a=a.merge(gas,on=['stay_id','t'],how='left',validate='many_to_one')
    x=pd.to_numeric(a.x,errors='coerce')
    parts=[]
    audit={}
    for item,g in a.groupby('itemid'):
        name,units,scale=DEFS[item]
        target,lo,hi=organs.RULES[name]
        observed=g.unit.isin(units)
        g=g.copy()
        g['x']=x.loc[g.index]*scale
        g['name']=name
        ok=observed & g.x.between(lo,hi)
        if name in ['pao2','paco2','arterial_ph']:ok &=g.arterial.eq(1)
        audit[int(item)]={'name':name,'n':len(g),'unit_rejected':int((~observed).sum()),
            'accepted':int(ok.sum()),'unit':target,'scale':scale}
        parts.append(g.loc[ok].copy())
    f=pd.concat(parts,ignore_index=True)
    b=f.stay_id.map(age.anchor_ms)
    f['hour']=((f.t-b)//H).astype('int8')
    for col in ['t','s','updated']:f[col]=(f[col]-b)/1000.
    assert ((0<=f.t)&(f.t<=f.s)&(f.s<=f.updated)&(f.updated<86400)).all()
    info.update(accepted=len(f),items=audit,unique_stays=int(f.stay_id.nunique()))
    return age,f,info

def run(work):
    age,f,info=read(work)
    meta={k:dict(unit=v[0]) for k,v in organs.RULES.items()}
    feat,cols=organs.features(f,age,meta,allow_empty=True)
    neuro=pd.read_csv(work/'neuro.csv',index_col='stay_id')
    d=pd.read_csv(work/'drugs.csv',index_col='stay_id')
    for x in [neuro,d]: assert x.sort_index().index.equals(age.index)
    assert set(neuro)=={v for v in feat if v.startswith('mv_gcs_')}
    feat[neuro.columns]=neuro
    v=f.loc[f.name.isin(vitals.LIMITS)].copy()
    v['itemid']=v.name.map({name:code for code,(name,_) in vitals.ITEMS.items()})
    primary=vitals.aggregate(v.rename(columns={'x':'value'}),age)
    chart=v.loc[v.name.isin(response.UNITS)].rename(columns={'name':'sign','x':'value','t':'chart','updated':'stored'})
    for kind in ['pressor','bolus','abx']:
        first=(d[kind+'_first_h']*3600000).round()/1000
        before=response.medians(chart,first,-2,0,-24,0)
        if kind=='abx':
            early=response.medians(chart,first,0,2,0,4)
            late=response.medians(chart,first,4,8,4)
            for k in response.UNITS:
                d['abx_delta_pre_'+k]=late[k]-before[k]
                d['abx_delta_early_'+k]=late[k]-early[k]
        else:
            after=response.medians(chart,first,.5,2.5,0)
            for k in ['map','hr']:
                d[kind+'_baseline_'+k]=before[k]
                d[kind+'_delta_'+k]=after[k]-before[k]
    d['pressor_ne_log10_median']=np.nan
    x=age[['age']].join(primary).join(feat).join(d)
    assert len(x.columns)==137 and x.columns.is_unique and not np.isinf(x.to_numpy()).any()
    x.to_csv(work/'aligned.csv')
    info.update(non_missing=x.count().to_dict(),sf=meta['sf'],pf=meta['pf'],
                nonempty_columns=int(x.notna().any().sum()),per_patient_quantiles=x.count(axis=1).quantile([0,.25,.5,.75,1]).to_dict(),
                all_empty=list(x.columns[x.count()==0]),no_measurement=int((x.count(axis=1)==1).sum()))
    info['timing']='measuredat <= registeredat <= updatedat, all in [anchor,anchor+24h). Treatment deltas use updatedat as final availability proxy. Drug start times have no independent entry clock.'
    return info
if __name__=='__main__':
    data=run(Path(sys.argv[1]))
    Path(sys.argv[2]).write_text(json.dumps(data,indent=2,allow_nan=False))
    print(data['nonempty_columns'],data['per_patient_quantiles'],data['all_empty'])
