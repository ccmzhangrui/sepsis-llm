"""Clean reproduction of the numeric component, without any previous four-task patient files."""
from pathlib import Path
import json,os,sys
os.umask(0o077)
import baseline as b
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
def run(private,work,workers):
    work.mkdir(mode=0o700,exist_ok=True,parents=True)
    if work.resolve().is_relative_to(b.ROOT):raise ValueError('Private path required')
    d,fields=b.inputs(private,json.loads((b.PREVIOUS/'results/final.json').read_text()))
    x=d[fields].to_numpy(float)
    y=d.death_7d.to_numpy(int)
    df=pd.DataFrame(index=d.index)
    arrays={'stay_id':d.index.to_numpy(dtype=str)}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        outer={s:pool.submit(b.crossfit,x,y,s,5) for s in b.SEEDS}
        jobs={}
        for s in b.SEEDS:
            fold,p=outer[s].result()
            df['fold_'+str(s)],df['p_'+str(s)]=fold,p
            for k in range(5):
                tr=fold!=k
                jobs[s,k]=pool.submit(b.inner_fit,x[tr],y[tr],s,k,fold)
        for s in b.SEEDS:
            arrays['pred_'+str(s)]=np.stack([jobs[s,k].result() for k in range(5)])
    df.to_csv(work/'baseline.csv',mode='x',index_label='stay_id')
    with (work/'inner.npz').open('xb') as fp:np.savez_compressed(fp,**arrays)
if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]) if len(sys.argv)>3 else 3)
