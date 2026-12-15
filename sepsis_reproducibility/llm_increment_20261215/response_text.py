"""Local time-bounded treatment trajectories. Candidate evidence is not a treatment effect."""
from pathlib import Path
import re,os,json,argparse,sys
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent/'previous/reference'))
import reader
from temporal_reader import INSTRUCTION
def pat(s):
    return re.compile(r'\b(?:'+s+r')\b',re.I)
FAMILIES={
'pressors':pat(r'pressor\w*|vasopressor\w*|levophed|levo|norepi\w*|phenylephrine|neosynephrine|vasopressin|inotrope\w*|dobutamine|dopamine|epi drip'),
'fluids':pat(r'bolus\w*|resuscitat\w*|fluids?|ivf|ns bolus|crystalloid\w*|volume resuscitation|albumin bolus'),
'respiratory':pat(r'intubat\w*|extubat\w*|bipap|cpap|hfnc|oxygen|o2|peep|fio2|ventilator|vent(?:ilation)?|sbt|trach mask|respiratory support'),
'infection':pat(r'anti[- ]?(?:biotics?|microbials?)|abx|broad[- ]spectrum|culture[- ]directed|drainage|debrid\w*|source control|infected line|washout|coverage|zosyn|vancomycin|cefepime')}
DANGER=pat(r'death|die[sd]?|dying|died|expired|extubated to comfort|terminal|cm[o]|dn[ri]|palliat\w*|hospice|comfort|withdrawal of care|goc|goals of care|prognosis|code status|discharg\w*|postmortem|autopsy|donor|brain dead|family meeting')
PLAN=pat(r'will|plan(?:ned)?|consider\w*|might|would|if|possible|should|may|tomorrow|goal|expect\w*|anticipat\w*|as needed|prn|ordered|hx|history|prior admission|yesterday|prophyl\w*|protocol|bundle|checklist')
FAIL=pat(r'no (?:significant |sustained |further |good |real )?(?:response|improvement|effect|change|benefit)|non[- ]?respon\w*|unresponsive to|not (?:improv\w*|respond\w*|tolerat\w*)|without (?:response|effect|improvement)|despite|persist\w*|fail\w*|unable to (?:wean|tolerate)|refractory|resistant to|minimal (?:response|effect)|poor (?:response|effect)|reintubat\w*')
UP=pat(r'up[- ]?titrat\w*|increas\w*|worsen\w*|escalat\w*|higher|requir\w* more|restarted|back on|additional|broaden\w*|more (?:oxygen|o2|pressor\w*)|new requirement|rising|up to')
DOWN=pat(r'wean\w*|off|stopp\w*|decreas\w*|less|lower|reduc\w*|discontinu\w*|taper\w*|down to|titrated down|de[- ]escalat\w*|extubated|narrowed|room air|no longer requir\w*')
GOOD=pat(r'good (?:response|effect)|respond\w* (?:well|to)|success\w*|improv\w*|resolv\w*|better|stabili[sz]\w*|tolerat\w*|effective|adequate response|positive response|normaliz\w*|cleared|brisk response|with effect|responded|responsive to')
NEG=pat(r'no|not|never|without|denies|unable to|cannot|failed to|offered')
ONGOING=pat(r'requir\w*|still|remains on|maintained on|continues? (?:on|to need)|dependent|ongoing')
SEP=re.compile(r'[\r\n]+|(?<=[.!?])\s+')
def clean_signal(p,quote):
    return any(not NEG.search(quote[max(0,m.start()-22):m.start()]) for m in p.finditer(quote))
def extract(rows):
    found=[]
    for r in rows:
        t,a=r['observed_hour'],r['available_hour']
        body=r['text']
        if not 0<=t<=a<24 or not body.strip() or reader.EXCLUDE.search(body): continue
        start=0
        for sep in [*SEP.finditer(body),None]:
            stop=sep.start() if sep else len(body)
            l=start
            start=sep.end() if sep else stop
            s=body[l:stop]
            if len(s)<12 or DANGER.search(s) or INSTRUCTION.search(s):continue
            matched=[(k,p.search(s)) for k,p in FAMILIES.items() if p.search(s)]
            if not matched:continue
            for fam,hit in matched:
                b=l+max(0,min(len(s)-160,hit.start()-65))
                e=min(stop,b+160)
                q=body[b:e]
                if PLAN.search(q):continue
                fail=bool(FAIL.search(q))
                up=clean_signal(UP,q)
                down=clean_signal(DOWN,q)
                good=clean_signal(GOOD,q)
                persistent=bool(ONGOING.search(q) and not NEG.search(q))
                if fail: state='refractory'
                elif up and (down or good): state='mixed'
                elif up:state='escalating'
                elif good or down:state='improving'
                elif persistent:state='ongoing'
                else:continue
                found.append(dict(observed_hour=t,available_hour=a,note_id=r['note_id'],start=b,end=e,quote=q,
                                  category=fam,state=state))
    keys=['improving','escalating','refractory','ongoing','mixed']
    f={'rx_'+k:0 for k in keys}
    f.update({'rx_last_'+k:0 for k in keys})
    f.update({'rx_'+k:0 for k in FAMILIES})
    f.update({'rx_late':0,'rx_up_then_down':0,'rx_down_then_up':0,'rx_persistent_worse':0})
    seen=set()
    snaps=[]
    for item in sorted(found,key=lambda z:(z['observed_hour'],z['available_hour'],z['note_id'],z['start']),reverse=True):
        code=' '.join(item['quote'].lower().split())
        if code not in seen:
            seen.add(code)
            snaps.append(item)
    if snaps:
        f['rx_last_'+snaps[0]['state']]=1
        f['rx_late']=int(snaps[0]['observed_hour']>=12)
    for it in snaps:
        f['rx_'+it['state']]=1
        f['rx_'+it['category']]=1
    for fam in FAMILIES:
        seq=[it for it in snaps if it['category']==fam and it['state'] in ('refractory','escalating','improving')]
        if not seq: continue
        other=[it for it in seq[1:] if it['observed_hour']<seq[0]['observed_hour']]
        worse=seq[0]['state']!='improving'
        if worse and any(it['state']=='improving' for it in other):f['rx_down_then_up']=1
        if worse and any(it['state']!='improving' for it in other):f['rx_persistent_worse']=1
        if not worse and any(it['state']!='improving' for it in other):f['rx_up_then_down']=1
    chosen=[]
    if snaps:
        chosen.append(snaps[0])
        for strategy in [lambda x:x['state'] not in ('ongoing',snaps[0]['state']) and x['category']==snaps[0]['category'],
                         lambda x:x['state'] in ('escalating','refractory','improving'),
                         lambda x:x['category']!=snaps[0]['category'],lambda x:True]:
            if len(chosen)>=3:break
            candidate=next((x for x in snaps if x not in chosen and strategy(x)),None)
            if candidate:chosen.append(candidate)
    chosen.sort(key=lambda x:(x['observed_hour'],x['available_hour'],x['note_id'],x['start']))
    return dict(features=f,response=chosen)

def run(notes,dest,summary):
    groups=reader.read_notes(notes)
    counts=Counter()
    with dest.open('x') as f:
        for sid,rows in groups.items():
            obj=extract(rows)
            counts.update(obj['features'])
            counts['eligible']+=bool(obj['response'])
            counts['excerpts']+=len(obj['response'])
            f.write(json.dumps({'stay_id':sid,**obj})+'\n')
    print(counts)
    with summary.open('x') as f:json.dump(dict(n=len(groups),counts=dict(counts)),f,indent=2)

if __name__=='__main__':
    os.umask(0o077)
    p=argparse.ArgumentParser()
    for a in ('notes','dest','summary'):p.add_argument('--'+a,type=Path,required=True)
    x=p.parse_args()
    run(x.notes,x.dest,x.summary)
