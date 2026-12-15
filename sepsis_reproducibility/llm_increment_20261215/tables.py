"""Produce aggregate CSVs. No note contents or individual scores in either output."""
import csv, json,sys
from pathlib import Path
import pandas as pd
from amsterdam.derive import DEFS
ROOT=Path(__file__).resolve().parent

def write(name,rows):
    with (ROOT/name).open('w',encoding='utf-8-sig',newline='') as f:csv.writer(f).writerows(rows)

def tables(private):
    read=lambda k:json.loads((ROOT/'results'/(k+'.json')).read_text())
    orig=lambda k:json.loads((ROOT/'previous/results'/(k+'.json')).read_text())
    m,a,b=read('performance'),read('ams_results'),read('posthoc')
    rows=[['Dataset','Endpoint','Analysis','Model','N','Events','Reviews','Captured','Missed','Reviews without event','Coverage','PPV','AUROC','Average precision','Brier against indicated endpoint']]
    def add(which,analysis,model,q):
        rows.append([['MIMIC-III','MIMIC-III','AmsterdamUMCdb'][which],
          ['In hospital','Index ICU by exit','Index ICU by exit'][which],analysis,model,
          *[int(q[k]) for k in ['n','deaths','alerts','captured','missed','false_positive']],
          *[round(q[k],6) for k in ('coverage','ppv','auroc','ap' if 'ap' in q else 'average_precision','brier')]])
    for seed in m:
        for group in ('all','fixed_notes'):
            for arm,metrics in m[seed]['groups'][group].items():add(0,seed+' '+group,arm,metrics)
    for arm in ['structured','full']:add(1,'2407 original lists',arm,read('mimic_icu_sensitivity')['icu_exit_clock'][arm])
    for k,q in a['arms'].items():add(2,'Fixed score function',k,q)
    for k,q in a['capacity'].items():add(2,'Capacity '+k,'full (no notes)',q)
    for k,q in a['subgroups_original_list'].items():add(2,'Original list, '+k,'full (no notes)',q)
    add(2,'Post hoc MIMIC refit','134 without lactate',b['refit_excluding_lactate']['metrics'])
    add(2,'Date stress test','full (no notes)',b['date_stress_test']['reranked_one_fifth'])
    write('results/comparison.csv',rows)
    v=orig('organs')
    t=orig('response')
    d=read('ams_alignment')['non_missing']
    fields=read('baseline')['fields']
    c={'age':3909,**pd.read_csv(private/'vitals.csv').count().to_dict(),**v['non_missing'],**t['non_missing']}
    col=[['Feature','MIMIC definition','Target unit','Amsterdam mapped item IDs or method','MIMIC available of 3909','Amsterdam available of 792','Amsterdam missing of 792']]
    for k in fields:
        if k=='age':definition,unit,sources='At ICU admission, capped at 90','years','Age band midpoints, 80+ mapped to 85'
        elif k in t['features']:
            definition=t['features'][k]
            unit='In definition'
            sources='Drug events and paired vital signs, see amsterdam/drugs.py and derive.py'
            if k=='pressor_ne_log10_median':sources='Unavailable on comparable dose scale'
        else:
            if k in v['columns']:
                info=v['columns'][k]
                z=info['measure']
                unit=info['unit']
                definition=info['statistic']
                if k.endswith('_delta'):
                    definition+=' Urine totals need 4 distinct hours in each half.' if z=='urine_ml' else (
                       ' Use last hourly median in each half.' if 'dictionary_only' in v['measurements'][z] else
                       ' Median of hourly medians per half, at least '+('2 hours.' if z in ['map','sbp','dbp','hr','rr','spo2'] else '1 hour.'))
            else:
                z=k.split('_median')[0].split('_max')[0].split('_min')[0]
                unit=v['measurements'][z]['unit']
                definition='Median of hourly medians in [18,24), at least two hours.' if '6h' in k else ('Max' if '_max' in k else 'Min')+' of hourly medians in [0,24).'
            sources={'gcs_eye':'6732','gcs_motor':'6734','gcs_verbal':'6735','inr':'No validated INR mapping',
                'pf':'Arterial PaO2 / FiO2, preceding ≤60 min','sf':'SpO2 ≤97 / FiO2, preceding ≤60 min'}.get(z,' / '.join(str(i) for i,(name,_,_) in DEFS.items() if name==z))
            if z in ['arterial_ph','pao2','paco2']:sources+=' and arterial flag 11646'
        assert sources and c[k]<=3909 and d[k]<=792
        col.append([k,definition,unit,sources,c[k],d[k],792-d[k]])
    assert len(col)==138
    write('results/feature_coverage.csv',col)
if __name__=='__main__':tables(Path(sys.argv[1]))
