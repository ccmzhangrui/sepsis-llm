"""Post hoc redundancy and accuracy checks. No predictors selected on test outcomes.
Run python redundancy.py PRIVATE_PARENT NEW_REPORT_DIR
"""
from pathlib import Path
import os,sys,json,csv
os.umask(0o077)
import baseline as b,increment as inc
from baseline import old
from scipy.special import logit,expit
from sklearn.linear_model import LogisticRegression
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

def select(x,names):
    good=old.preprocess(x)['use']
    corr=pd.DataFrame(x).corr(method='spearman',min_periods=100).to_numpy()
    count=np.isfinite(x).sum(0)
    ix=sorted(good,key=lambda j:(-int(count[j]),j))
    kept=[];why={}
    for j in ix:
        match=[k for k in kept if abs(corr[k,j])>=.8-1e-12]
        if match:
            k=max(match,key=lambda k:abs(corr[j,k]))
            why[names[j]]=dict(with_field=names[k],rho=float(corr[j,k]),n=int((np.isfinite(x[:,j])&np.isfinite(x[:,k])).sum()))
        else:kept.append(j)
    return sorted(kept),why

def fit(x,y,z,names,seed):
    sel,why=select(x,names)
    model=old.fitted(x[:,sel],y,seed)
    return old.WEIGHTS@old.predict(model,z[:,sel]),why

def nested(X,y,fields,k):
    train,test=list(b.split(X,y,2407,5))[k]
    x,v=X[train],y[train]
    risk,why=fit(x,v,X[test],fields,2407+k)
    inner=np.zeros(len(v))
    for j,(tr,te) in enumerate(b.split(x,v,12407+10*k,3)):
        inner[te],_=fit(x[tr],v[tr],x[te],fields,12407+10*k+j)
    return train,test,inner,risk,why

def vif(X,fields,with_flags):
    pars=old.preprocess(X)
    a=old.transform(X,pars)[1]
    names=[fields[k] for k in pars['use']]
    if with_flags:names+=['missing_'+names[j] for j in pars['flags']]
    else:a=a[:,:len(names)]
    assert np.all(a.std(axis=0)>.9999)
    mat=a.T@a/len(a)
    s,v=np.linalg.eigh(mat)
    finite=s>1e-10
    scores=np.sum(v[:,finite]**2/s[finite],axis=1)
    scores[(v[:,~finite]**2).sum(axis=1)>1e-10]=np.inf
    table={k:float(z) if np.isfinite(z) else 'Inf' for k,z in zip(names,scores)}
    return dict(n=len(names),rank=int(finite.sum()),infinite=int(np.isinf(scores).sum()),ge5=int((scores>=5).sum()),ge10=int((scores>=10).sum()),max_finite=float(np.max(scores[np.isfinite(scores)])),by_input=table)

def assess(y,p,k):
    w=old.top(p,k); assert set(w)<={0,1}
    info=old.metrics(y,p,w)
    tp=int(info['captured']);fp=k-tp;fn=int(y.sum())-tp;tn=len(y)-k-fn
    m=LogisticRegression(C=np.inf,solver='lbfgs',tol=1e-10).fit(logit(p).reshape(-1,1),y)
    info.update(TP=tp,FP=fp,FN=fn,TN=tn,specificity=tn/(tn+fp),npv=tn/(tn+fn),accuracy=(tp+tn)/len(y),
        accuracy_all_negative=1-y.mean(),balanced_accuracy=(tn/(tn+fp)+tp/(tp+fn))/2,mean_prediction=p.mean(),
        observed=y.mean(),brier_null=y.mean()*(1-y.mean()),calibration_intercept=float(m.intercept_[0]),
        calibration_slope=float(m.coef_[0,0]),calibration_bins=[dict(n=len(ix),events=int(y[ix].sum()),predicted=p[ix].mean(),observed=y[ix].mean()) for ix in np.array_split(np.argsort(p),10)])
    return info

def diff(y,p,q,k):
    a=old.top(p,k);c=old.top(q,k)
    r=np.random.default_rng(241215)
    stats=[]
    for _ in range(1000):
        idx=r.integers(0,len(y),len(y));v=y[idx]
        stats.append([old.auc(v,p[idx])-old.auc(v,q[idx]),(old.top(p[idx],k)-old.top(q[idx],k))@v])
    return dict(entered=int((a>c).sum()),deaths_in=int(y[a>c].sum()),deaths_out=int(y[a<c].sum()),
                net=int((a-c)@y),delta_auc=old.auc(y,p)-old.auc(y,q),
                intervals_auc_net=np.percentile(stats,[2.5,97.5],axis=0).T.tolist())

def main(P,R):
    R.mkdir(exist_ok=True,parents=True)
    d,fields=b.inputs(P/'corrected',json.loads((b.PREVIOUS/'results/final.json').read_text()))
    x=d[fields].to_numpy(float);y=d.death_7d.to_numpy(int)
    scores=b.read(P/'increment/oof.csv');assert scores.index.equals(d.index)
    p=scores.structured_2407.to_numpy();f=scores.full_2407.to_numpy()
    a=b.read(P/'amsterdam/aligned.csv');e=b.read(P/'amsterdam/stays.csv')
    ap=b.read(P/'amsterdam/predictions.csv');assert a.index.equals(e.index) and a.index.equals(ap.index)
    ay=e.death_7d.to_numpy(int);q=ap.full.to_numpy()
    sel,why=select(x,fields)
    names=[fields[j] for j in sel]
    report=dict(method='Post hoc. Pairwise complete Spearman, n>=100 and absolute rho>=0.8. Higher training coverage first, ties in original field order. No external outcomes used to select columns.',
        original=assess(y,p,781),combined=assess(y,f,781),ams_proxy=assess(ay,q,158),
        selected=names,deleted=why,original_vif=vif(x,fields,False),selected_vif=vif(x[:,sel],names,False),
        full_design_vif=vif(x,fields,True),reduced_design_vif=vif(x[:,sel],names,True))
    (R/'diagnostics.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print('kept',len(sel),'deleted',list(why),flush=True)
    po=np.zeros(len(d));fo=po.copy();report['fold_exclusions']=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        tasks=[pool.submit(nested,x,y,fields,i) for i in range(5)]
        df,prev,inner,read,data=inc.load_data(P/'corrected',P/'increment')
        assert df.index.equals(d.index)
        for k,task in enumerate(tasks):
            tr,te,ip,pred,drop=task.result()
            report['fold_exclusions'].append(drop)
            po[te]=fo[te]=pred
            trmask=np.zeros(len(d),bool);trmask[tr]=True
            mask=trmask[read]
            blocks=inc.components(data,mask,2530+k)['full']
            offset=inc.adjust(blocks,mask,ip[read[tr]],y[tr][read[tr]])
            who=(~trmask)&read
            fo[who]=expit(logit(po[who])+offset)
            print(k,len(drop),flush=True)
    a2,_=fit(x,y,a[fields].to_numpy(float),fields,2407)
    report.update(pruned=assess(y,po,781),pruned_combined=assess(y,fo,781),pruned_ams=assess(ay,a2,158),
        reduced_vs_original=diff(y,po,p,781),reduced_combined_vs_original_combined=diff(y,fo,f,781),
        reduced_text_increment=diff(y,fo,po,781),reduced_vs_original_ams=diff(ay,a2,q,158))
    for name in ['original','combined','pruned','pruned_combined','ams_proxy','pruned_ams']:
        print(name,report[name]['auroc'],report[name]['captured'],flush=True)
    (R/'diagnostics.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    with (R/'vif.csv').open('w',newline='') as out:
        writer=csv.writer(out,lineterminator='\n')
        keys=['original_vif','selected_vif','full_design_vif','reduced_design_vif']
        writer.writerow(['feature',*keys])
        for key in report['full_design_vif']['by_input']:writer.writerow([key,*[report[k]['by_input'].get(key,'') for k in keys]])

if __name__=='__main__': main(*map(Path,sys.argv[1:3]))
