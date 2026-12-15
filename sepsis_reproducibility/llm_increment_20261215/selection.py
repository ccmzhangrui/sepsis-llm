"""Check which original variables and derived missingness flags were retained.
Run: python selection.py PATH_TO_PRIVATE_CORRECTED NEW_AGGREGATE_JSON
"""
from pathlib import Path
import json,sys
import baseline as b
import numpy as np

def audit(private):
    ref=json.loads((b.PREVIOUS/'results/final.json').read_text())
    d,fields=b.inputs(private,ref)
    X=d[fields].to_numpy(float)
    y=d.death_7d.to_numpy(int)
    def one(a):
        q=b.old.preprocess(a)
        keep=[fields[j] for j in q['use']]
        flags=[keep[k] for k in q['flags']]
        info={}
        for j,key in enumerate(fields):
            v=a[:,j]
            v=v[np.isfinite(v)]
            observed=len(v)
            uncommon=int(observed-np.unique(v,return_counts=True)[1].max()) if observed else 0
            assert (key in keep)==(observed>=20 and uncommon>=10)
            info[key]={'n':observed,'outside_mode':uncommon,'retained':key in keep,'missing_indicator':key in flags}
        return dict(n=len(a),retained=len(keep),extra_indicators=len(flags),excluded=[k for k in fields if k not in keep],
                    dimensions=[len(keep),len(keep)+len(flags),len(keep)+len(flags)],features=info)
    refit=one(X)
    summary={'full_mimic_fit':refit,'outer_folds':{},'model_order':['HistGradientBoosting','L2 logistic','ExtraTrees']}
    for seed in b.SEEDS:
        counts=[]
        for k,(train,test) in enumerate(b.split(X,y,seed,5)):
            a=one(X[train])
            if seed!=2407:del a['features']
            counts.append(a)
        summary['outer_folds'][str(seed)]=counts
    return summary

if __name__=='__main__':
    r=audit(Path(sys.argv[1]))
    with open(sys.argv[2],'x') as f:json.dump(r,f,indent=2,allow_nan=False)
    print('All development patients',r['full_mimic_fit']['dimensions'])
    for seed,folds in r['outer_folds'].items():print(seed,[(v['dimensions'],v['excluded']) for v in folds])
