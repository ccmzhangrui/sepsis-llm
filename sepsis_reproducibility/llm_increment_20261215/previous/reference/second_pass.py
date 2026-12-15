"""Post hoc second read, with an unchanged outcome, cohort, and evaluation framework."""
import argparse, hashlib, os, json
from collections import Counter
from pathlib import Path
import reader
import temporal_reader as v2

TEMPORAL='0f19ec13ce1e37ef3d93fd15feda15bb6770d4f346727b7f95256a1789e9c0e4'
FIXTURE='0cd2512191012d738ca73d658515d35a28b00fb2d7612246321a7e80a4d632d3'


def run_notes(private):
    if private.resolve().is_relative_to(Path(__file__).resolve().parent):
        raise ValueError('Use a private destination')
    local=reader.LocalReader()
    src=private/'notes.jsonl'
    with src.open('rb') as f:
        rawhash=hashlib.file_digest(f,'sha256').hexdigest()
    with (private/'evidence.jsonl').open() as f:
        meta=json.loads(f.readline())['metadata']
    if meta!={'reader_sha256':reader.fingerprint(),'input_sha256':rawhash,
              'model':reader.MODEL,'model_sha256':local.digest}:
        raise ValueError('Original study mismatch')
    groups=reader.read_notes(src)
    target=private/'second.jsonl'
    partial=private/'second.partial'
    meta['temporal_sha256']=v2.signature()
    seen=set()
    if target.exists():
        raise FileExistsError('Second pass exists')
    if partial.exists():
        with partial.open() as f:
            if json.loads(f.readline())!={'metadata':meta}:
                raise ValueError('Stale resume file')
            for line in f:
                sid=json.loads(line)['stay_id']
                if sid not in groups or sid in seen:
                    raise ValueError('Bad resume')
                seen.add(sid)
    else:
        with partial.open('x') as f:
            f.write(json.dumps({'metadata':meta})+'\n')
    with partial.open('a') as f:
        for sid,rows in groups.items():
            if sid in seen:
                continue
            rec=v2.classify(local,rows)
            # The references themselves stay in the private original evidence file.
            rec.pop('evidence')
            f.write(json.dumps({'stay_id':sid,**rec},allow_nan=False)+'\n')
            f.flush()
            seen.add(sid)
            if len(seen)%250==0:
                print('Second read:',len(seen),flush=True)
        os.fsync(f.fileno())
    if local.current_digest()!=local.digest or v2.signature()!=TEMPORAL:
        raise ValueError('Reader changed')
    os.link(partial,target)
    partial.unlink()
    print('Second read complete:',len(seen))


def test_fiction(fixture,output):
    if hashlib.sha256(fixture.read_bytes()).hexdigest()!=FIXTURE or output.exists():
        raise ValueError('Use the unmodified second synthetic set and fresh output')
    local=reader.LocalReader()
    cases=json.loads(fixture.read_text())
    summary={}
    for method,fn in [('original',reader.classify),('temporal',v2.classify)]:
        counts=Counter()
        correct=0
        for case in cases:
            rec=fn(local,case['notes'])
            rec.pop('evidence')
            observed=rec['status']
            if observed=='read':
                observed='Y' if rec['semantic_score']>=.5 else 'N'
            counts[case['expected']+'->'+observed]+=1
            correct+=int(observed==case['expected'])
            case[method]=rec|{'observed':observed}
        summary[method]=dict(correct=correct,total=len(cases),counts=dict(counts),
            two_raw_answers_same=sum(r[method].get('same_answer',False) for r in cases))
    print(summary)
    with output.open('x') as f:
        json.dump(dict(fixture_sha256=FIXTURE,reader_sha256=reader.fingerprint(),temporal_sha256=TEMPORAL,
                       model_sha256=local.digest,summary=summary,cases=cases),f,indent=2)


if __name__=='__main__':
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--private',type=Path)
    parser.add_argument('--fixture',type=Path)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if v2.signature()!=TEMPORAL:
        raise ValueError('Use locked secondary reader')
    if args.private:
        run_notes(args.private)
    elif args.fixture and args.output:
        test_fiction(args.fixture,args.output)
    else:
        parser.error('Choose either --private or --fixture with --output')
