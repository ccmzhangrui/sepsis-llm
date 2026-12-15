"""Regression probes only, not an estimate of clinical NLP accuracy."""
from pathlib import Path
import json
from collections import Counter
import sites,response_text
ROOT=Path(__file__).resolve().parent
PROBES=[
('refractory',[(3,4,'Hypotension persisted despite fluids and pressors.')]),
('improving',[(6,6.5,'Improved oxygenation as PEEP was decreased.')]),
('escalating',[(5,6,'We restarted vasopressors for recurrent hypotension.')]),
('ongoing',[(20,20.5,'Patient remains on pressors for low blood pressure.')]),
('improving',[(3,4,'Increased pressors for shock.'),(19,20,'Weaned off pressors. Blood pressure stable.')]),
('refractory',[(3,21,'Off norepinephrine this morning.'),(17,18,'Persistent shock despite higher pressors.')]),
('improving',[(17,18,'Stable after extubation, on room air.'),(23,27,'Reintubated for worsening hypoxemia.')]),
('none',[(18,19,'If hypotension recurs, consider restarting pressors.')]),
('none',[(3,3,'Routine ventilator prevention bundle completed.')]),
('none',[(5,5.5,'Family meeting to discuss withdrawal of ventilator support.')]),
('none',[(22,24,'Antibiotics broadened for recurrent fever.')]),
('none',[(4,5,'No increase in oxygen requirement today.')]),
('refractory',[(9,9.4,'Source control failed after drainage of the infected collection.')]),
('improving',[(11,12,'Patient improved after antibiotic therapy.')]),
('escalating',[(4,4,'Increased oxygen requirement since this morning.')]),
('none',[(0,0,'Will discontinue antibiotics if cultures remain negative.')]),
('none',[(4,4,'No pressors required since admission.')]),
('ongoing',[(12,12,'Remains on BiPAP overnight despite no further desaturation.')])
]
def rows(notes):
    return [dict(note_id=str(j),observed_hour=h,available_hour=a,text=s) for j,(h,a,s) in enumerate(notes)]
def run():
    seen=[]
    for case,issue,s,p,notes in json.loads((ROOT/'earlier_probes.json').read_text()):
        res=sites.extract(rows(notes))
        x={'id':case,'issue':issue}
        for task,expected in [('source',s),('pathogen',p)]:
            actual=[k for k in sites.CATEGORIES[task] if res['features'][task+'_'+k]]
            x[task]=dict(correct=set(expected)==set(actual),expected=expected,observed=actual)
        seen.append(x)
    therapy=[]
    for expected,notes in PROBES:
        d=response_text.extract(rows(notes))
        actual=next((k[8:] for k,v in d['features'].items() if k.startswith('rx_last_') and v),'none')
        therapy.append(dict(expected=expected,observed=actual,notes=notes,correct=expected==actual))
    result={'scope':'Reused fictional cases for regression testing. Treatment examples were written after rule design. No independent evaluation.',
       'earlier_cases':len(seen),'exact':{k:sum(r[k]['correct'] for r in seen) for k in sites.CATEGORIES},
       'therapy_cases':len(therapy),'therapy_correct':sum(x['correct'] for x in therapy),
       'infection':seen,'therapy':therapy}
    print(result['exact'],result['therapy_correct'])
    print([(k,x['observed']) for k,x in enumerate(therapy) if not x['correct']])
    with (ROOT/'results/probes.json').open('x') as f:json.dump(result,f,indent=2)
if __name__=='__main__':run()
