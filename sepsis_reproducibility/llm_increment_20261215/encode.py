"""Frozen generative model, mean-pooling contextual states. No label inputs or network requests."""
from pathlib import Path
import argparse,os,time,json,hashlib,re
import numpy as np
from collections import Counter
WEIGHT='aabd4debf0c8f08881923f2c25fc0fdeed24435271c2b3e92c4af36704040dbc'
TOPICS=('source','pathogen','response')
INTRO={'source':'Infection site and strength of evidence.',
       'pathogen':'Microbiology documented in the chart. Consider colonization and uncertainty.',
       'response':'Treatment response over time. Distinguish recovery from escalation.'}
BLOCK=re.compile(r'\b(?:death|die[sd]?|dying|expired|terminal|autopsy|funeral|dn[ri]|comfort|palliat\w*|hospice|prognosis|discharg\w*|code status|cmo|goals of care|goc|morgue|organ donation|withdrawal of care|postmortem)\b|ignore (?:all |the )?instructions|<\||<｜',re.I)

def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def loadfile(p):
    with p.open() as f:rows=[json.loads(l) for l in f]
    a={row['stay_id']:row for row in rows}
    if len(a)!=len(rows) or not a:raise ValueError('Duplicate or empty extraction')
    return a

def records(root):
    a=loadfile(root/'sites.jsonl')
    b=loadfile(root/'response.jsonl')
    if set(a)!=set(b):raise ValueError('Coverage differs')
    ids=sorted(a)
    for i in ids:
        assert not set(a[i]['features'])&set(b[i]['features'])
    return ids,[{k:(b if k=='response' else a)[i][k] for k in TOPICS} for i in ids],[
        a[i]['features']|b[i]['features'] for i in ids]

def clean(items):
    return [z for z in items if not BLOCK.search(z['quote'])]

def render(items,topic):
    safe=clean(items)
    if not safe:return ''
    return INTRO[topic]+'\n'+'\n'.join(f"Hour {int(x['observed_hour'])}: "+' '.join(x['quote'].split())
                                       for x in sorted(safe,key=lambda x:(x['observed_hour'],x['available_hour'])))

def run(root,notes,weight,out):
    import llama_cpp
    if digest(weight)!=WEIGHT: raise ValueError('Wrong model file')
    meta={'model':WEIGHT,'llama_cpp':llama_cpp.__version__,'code':digest(Path(__file__)),
        'sites':digest(root/'sites.jsonl'),'response':digest(root/'response.jsonl'),'notes':digest(notes)}
    ids,rec,_=records(root)
    with notes.open() as f:
        notes_by_id={(x['stay_id'],x['note_id']):x for x in map(json.loads,f)}
    jobs=[]
    checked=Counter()
    for i,features in enumerate(rec):
        for t,key in enumerate(TOPICS):
            for q in features[key]:
                ref=notes_by_id[ids[i],q['note_id']]
                assert 0<=q['observed_hour']==ref['observed_hour']<=q['available_hour']==ref['available_hour']<24
                assert ref['text'][q['start']:q['end']]==q['quote']
                checked[key]+=1
                checked['excluded']+=bool(BLOCK.search(q['quote']))
            doc=render(features[key],key)
            if doc:jobs.append((i,t,doc))
    del notes_by_id
    print('Verified',dict(checked),len(jobs),'task texts',flush=True)
    cache=root/'state_batches'
    cache.mkdir(mode=0o700,exist_ok=True)
    marker=cache/'signature.json'
    if marker.exists():
        if json.loads(marker.read_text())!=meta:raise ValueError('Run changed')
    else:marker.write_text(json.dumps(meta))
    m=llama_cpp.Llama(model_path=str(weight),n_gpu_layers=-1,n_ctx=1024,n_batch=1024,n_ubatch=1024,
        embedding=True,pooling_type=llama_cpp.LLAMA_POOLING_TYPE_MEAN,verbose=False,seed=2407)
    counts=np.zeros((len(ids),3),int)
    x=np.zeros((len(ids),3,1536),np.float32)
    t0=time.monotonic()
    for k in range(0,len(jobs),32):
        block=jobs[k:k+32]
        file=cache/f'{k:05d}.npy'
        token_lens=[len(m.tokenize(s.encode())) for _,_,s in block]
        if max(token_lens)>1024:raise ValueError('Would truncate')
        if file.exists(): arr=np.load(file,allow_pickle=False)
        else:
            arr=np.array(m.embed([s for _,_,s in block],normalize=True,truncate=False),dtype='f4')
            if arr.shape!=(len(block),1536) or not np.isfinite(arr).all():raise ValueError('Bad embedding')
            with file.with_suffix('.tmp').open('wb') as f: np.save(f,arr)
            file.with_suffix('.tmp').replace(file)
        assert np.allclose(np.linalg.norm(arr,axis=1),1,atol=1e-4)
        for (i,t,_),v,n in zip(block,arr,token_lens):
            x[i,t]=v
            counts[i,t]=n
        if k%320==0: print(k+len(block),round(time.monotonic()-t0,1),'s',flush=True)
    with (root/'semantic.npz').open('xb') as f:np.savez(f,stay_id=np.array(ids),x=x,token_counts=counts)
    report=dict(engine='DeepSeek-R1-Distill-Qwen-1.5B / local GGUF',weights=WEIGHT,backend=llama_cpp.__version__,
        excerpts=checked,note_patients=len(ids),tasks=TOPICS,encoded_counts=(counts>0).sum(0).tolist(),
        any_encoded=int((counts.sum(1)>0).sum()),all_encoded=int((counts>0).all(1).sum()),
        tokens=int(counts.sum()),peak=int(counts.max()),dimension=x.shape[-1],pooling='mean',truncated=0)
    with out.open('x') as f:json.dump(report,f,indent=2)
    print(report)
if __name__=='__main__':
    os.umask(0o077)
    p=argparse.ArgumentParser()
    for k in ('root','notes','output'):p.add_argument('--'+k,required=True,type=Path)
    p.add_argument('--weight',type=Path,default=Path.home()/('.ollama/models/blobs/sha256-'+WEIGHT))
    a=p.parse_args()
    run(a.root,a.notes,a.weight,a.output)
