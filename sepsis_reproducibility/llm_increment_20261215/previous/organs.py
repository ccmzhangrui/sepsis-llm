#!/usr/bin/env python3
"""Exploratory organ trajectories at 24 h. No outcome access or SOFA scores.

The sole study inputs from stays.csv are stay_id and anchor_time.
Run from the study root. Set --data-dir to the directory of a MIMIC-III
MetaVision export. Both the full CHARTEVENTS file and OUTPUTEVENTS are
scanned. No single-clock LABEVENTS values or outcomes are used.
"""
import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
import pandas as pd

ROOT = Path('work/sepsis_agent_lab/private')
SOURCE = Path.home() / 'Documents/sofa2.0/mimic-iii'
DAY = 24 * 3600
MAP = {
    'map': [220052, 225312, 220181], 'sbp': [220050, 225309, 220179],
    'dbp': [220051, 225310, 220180], 'hr': [220045], 'rr': [220210, 224690],
    'spo2': [220277], 'temp_c': [223761, 223762], 'fio2': [223835], 'peep': [220339],
    'peak_insp': [224695], 'plateau': [224696], 'tidal_set': [224684],
    'rr_set': [224688], 'minute_vol': [224687], 'gcs_eye': [220739],
    'gcs_motor': [223901], 'gcs_verbal': [223900],
    'urine_ml': [226559, 226560, 226561, 226564, 226565, 226567],
}
# Name, chart item and dictionary cross-reference. D_LABITEMS is metadata only.
LAB = {
    'lactate': (225668, 50813), 'arterial_ph': (223830, 50820),
    'pao2': (220224, 50821), 'paco2': (220235, 50818), 'bun': (225624, 51006),
    'anion_gap': (227073, 50868), 'inr': (227467, 51237), 'platelets': (227457, 51265),
    'creatinine': (220615, 50912), 'bilirubin': (225690, 50885), 'albumin': (227456, 50862),
    'wbc': (220546, 51301), 'ast': (220587, 50878), 'hco3': (227443, 50882),
    'hemoglobin': (220228, 51222), 'base_excess': (224828, 50802),
    'sodium': (220645, 50983), 'potassium': (227442, 50971), 'glucose': (220621, 50931),
    'ptt': (227466, 51275), 'alt': (220644, 50861)
}
MAP.update({name: [c] for name, (c, _) in LAB.items()})
NAMES = {item: name for name, items in MAP.items() for item in items}

# Filter the leading integer CSV fields of this large export in a single
# linear pass. Read all lines, including all partitions. No sharding based on
# guessed item ranges. pandas subsequently parses and rechecks candidate rows.
# The only retained types are numeric results and short categorical GCS values.
SELECT = r"""
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>
static char keys[1000000], items[1000000];
static int field(char **p) {
    int quote=(**p=='"');
    *p+=quote;
    int result=0, digits=0;
    while (**p>='0' && **p<='9') {
        result=result*10+*(*p)++-'0';
        if (++digits>9) return -2;
    }
    if (quote && *(*p)++!='"') return -2;
    if (*(*p)++!=',') return -2;
    return digits?result:-1;
}
int main(int argc, char **argv) {
    if (argc!=3) return 4;
    FILE *f=fopen(argv[1],"rb");
    if (!f) return 5;
    int kind=atoi(argv[2]), n;
    while (scanf("%d",&n)==1 && n!=-1) {
        if (n<0 || n>=1000000) return 6;
        keys[n]=1;
    }
    while (scanf("%d",&n)==1) {
        if (n<0 || n>=1000000) return 7;
        items[n]=1;
    }
    char *line=NULL;
    size_t cap=0;
    ssize_t len;
    while ((len=getline(&line,&cap,f))!=-1) {
        char *p=line;
        if (field(&p)<0 || field(&p)<0) continue;
        if (field(&p)==-2) continue;
        int id=field(&p);
        if (id<0 || id>=1000000 || !keys[id]) continue;
        if (kind==1) {
            p=strchr(p,','); if (!p) continue; p++;
        }
        int item=field(&p);
        if (item>=0 && item<1000000 && items[item])
            if (fwrite(line,1,len,stdout)!=(size_t)len) return 8;
    }
    int failed=ferror(f)||fflush(stdout);
    free(line); fclose(f);
    return failed?9:0;
}
"""

TABLES = ['chartevents', 'outputevents']
EXPECTED = [['row_id','subject_id','hadm_id','icustay_id','itemid','charttime','storetime','cgid',
             'value','valuenum','valueuom','warning','error','resultstatus','stopped'],
            ['row_id','subject_id','hadm_id','icustay_id','charttime','itemid','value',
             'valueuom','storetime','cgid','stopped','newbottle','iserror']]


def scan(directory, kind, keys, items, columns):
    path = directory / (TABLES[kind]+'.csv')
    with path.open(encoding='latin-1', newline='') as stream:
        header = [v.lower() for v in next(csv.reader(stream))]
    if header != EXPECTED[kind]:
        raise ValueError(f'Expected standard MIMIC-III columns in {path.name}')
    options = dict(names=header, usecols=columns, encoding='latin-1', dtype=str,
                   chunksize=200000, keep_default_na=False)
    cc = shutil.which('cc')
    if cc is None:
        # Portable fallback, slower. Keep CSV parsing in chunks.
        for part in pd.read_csv(path, header=0, **options):
            which = 'icustay_id'
            ok = pd.to_numeric(part[which], errors='coerce').isin(keys)
            ok &= pd.to_numeric(part['itemid'], errors='coerce').isin(items)
            if ok.any():
                yield part.loc[ok].copy()
        return
    with tempfile.TemporaryDirectory() as tmp:
        program = str(Path(tmp)/'scan')
        subprocess.run([cc,'-x','c','-O3','-','-o',program], input=SELECT.encode(), check=True)
        selection = ' '.join(map(str, [*keys, -1, *items])).encode()
        with subprocess.Popen([program, str(path), str(kind)],stdin=subprocess.PIPE,stdout=subprocess.PIPE) as proc:
            proc.stdin.write(selection)
            proc.stdin.close()
            if proc.stdout.peek(1):
                yield from pd.read_csv(proc.stdout,header=None,**options)
            if proc.wait():
                raise RuntimeError(f'Failed to scan {path.name}')


def anchors(path):
    st = pd.read_csv(path, usecols=['stay_id','anchor_time'], dtype={'stay_id':'int64'}).set_index('stay_id')
    base = pd.to_datetime(st.anchor_time, errors='raise', format='mixed')
    if not len(st) or base.isna().any() or not st.index.is_unique:
        raise ValueError('Expected one valid anchor per ICU stay.')
    return pd.Series(base.to_numpy('datetime64[s]').astype('int64'), index=st.index)


def seconds(s):
    return pd.to_datetime(s, format='mixed', errors='coerce').to_numpy('datetime64[s]').astype('int64')


def events(directory, stays, kind, audit):
    items = set(MAP['urine_ml']) if kind==1 else set(NAMES)-set(MAP['urine_ml'])
    cols = ['icustay_id','itemid','charttime','storetime','value','valueuom']
    cols += ['iserror'] if kind==1 else ['error','valuenum']
    parts, counts = [], Counter()
    for raw in scan(directory,kind,stays.index,items,cols):
        raw = raw.rename(columns={'icustay_id':'stay_id','iserror':'error','valueuom':'unit'})
        for k in ('itemid','stay_id'):
            raw[k] = raw[k].astype('int64')
        if not raw.itemid.isin(items).all() or not raw.stay_id.isin(stays.index).all():
            raise ValueError('Source projection mismatch')
        counts['matched_rows'] += len(raw)
        raw['x'] = pd.to_numeric(raw.value if kind==1 else raw.valuenum, errors='coerce')
        raw = raw.loc[raw.error.isin(['','0']) & np.isfinite(raw.x)].copy()
        counts['unflagged_numeric'] += len(raw)
        start = raw.stay_id.map(stays)
        raw['t'] = seconds(raw.charttime)
        raw['s'] = seconds(raw.storetime)
        valid = raw.t.ge(start) & raw.t.lt(start+DAY)
        counts['chart_in_window'] += int(valid.sum())
        valid &= raw.s.ge(start) & raw.s.lt(start+DAY)
        counts['both_in_window'] += int(valid.sum())
        counts['stored_before_chart'] += int((valid & raw.s.lt(raw.t)).sum())
        # Preserve only short categorical GCS text, for handling intubation.
        raw['gcs'] = raw.value.where(raw.itemid.isin([220739,223901,223900]), '')
        part = raw.loc[valid,['stay_id','itemid','t','s','x','unit','gcs']].copy()
        part['name'] = part.itemid.map(NAMES)
        part['hour'] = ((part.t-part.stay_id.map(stays))//3600).astype('int8')
        parts.append(part)
    audit[TABLES[kind]] = dict(counts)
    if not parts:
        raise RuntimeError(f'No matching data in {TABLES[kind]}')
    return pd.concat(parts,ignore_index=True)


# Inclusive study plausibility filters. No cutoffs here define disease.
# Empty native units are allowed only for GCS points, INR and the
# mixed-scale 223835 FiO2 field (see normalization and public MIMIC code).
RULES = {
 'map': ('mmHg',20,180), 'sbp': ('mmHg',30,300), 'dbp': ('mmHg',10,200),
 'hr': ('bpm',20,300), 'rr': ('insp/min',3,100), 'spo2': ('%',40,100),
 'temp_c': ('C',25,45), 'fio2': ('fraction',.21,1), 'peep': ('cmH2O',0,40),
 'peak_insp': ('cmH2O',1,100), 'plateau': ('cmH2O',1,90), 'tidal_set': ('mL',50,2000),
 'rr_set': ('insp/min',1,80), 'minute_vol': ('L/min',.1,60),
 'gcs_eye': ('points',1,4), 'gcs_motor': ('points',1,6), 'gcs_verbal': ('points',1,5),
 'urine_ml': ('mL',0,5000), 'lactate': ('mmol/L',.1,40), 'arterial_ph': ('units',6.5,8),
 'pao2': ('mmHg',1,800), 'paco2': ('mmHg',1,300), 'bun': ('mg/dL',0,500),
 'anion_gap': ('mEq/L',-30,100), 'inr': ('ratio',.1,50), 'platelets': ('K/uL',0,10000),
 'creatinine': ('mg/dL',.1,50), 'bilirubin': ('mg/dL',0,150), 'albumin': ('g/dL',.1,10),
 'wbc': ('K/uL',0,1000), 'ast': ('IU/L',0,100000), 'hco3': ('mEq/L',1,80),
 'hemoglobin': ('g/dL',.1,30), 'base_excess': ('mEq/L',-60,60),
 'sodium': ('mEq/L',80,200), 'potassium': ('mEq/L',.5,15), 'glucose': ('mg/dL',1,2000),
 'ptt': ('sec',1,500), 'alt': ('IU/L',0,100000)
}
# Bundle names, physical units and source item ids with the aggregate report.
def definitions(directory):
    if set(RULES)!=set(MAP):
        raise ValueError('Every study variable needs a QC rule')
    def dictionary(filename):
        with (directory / filename).open(encoding='latin-1',newline='') as f:
            return {int(r['itemid']): r for r in csv.DictReader(f)}
    items = dictionary('d_items.csv')
    labels = dictionary('d_labitems.csv')
    out = {}
    for name, ids in MAP.items():
        unit,low,high = RULES[name]
        table = 'outputevents' if name=='urine_ml' else 'chartevents'
        if not all(items[k]['dbsource'].lower()=='metavision' and
                   items[k]['linksto'].lower()==table for k in ids):
            raise ValueError(f'Source table or system mismatch for {name}')
        out[name] = {'source':table, 'items':{k:items[k]['label'] for k in ids},
                     'unit':unit, 'qc_inclusive':[low,high]}
        if name in LAB:
            code = LAB[name][1]
            if labels[code]['fluid']!='Blood' or items[ids[0]]['category']!='Labs':
                raise ValueError(f'Unexpected laboratory dictionary mapping: {name}')
            out[name]['dictionary_only'] = {code:labels[code]['label']}
    return out


def clean(raw, meta):
    result = []
    for name, g in raw.groupby('name',sort=False):
        g = g.copy()
        unit,low,high = RULES[name]
        u = g.unit.str.strip().str.lower()
        x = g.x.astype('float64')
        accept = u.eq(unit.lower())
        if name=='temp_c':
            converted = g.itemid.eq(223761)
            accept = (converted & u.isin(['?f','°f','f'])) | (~converted & u.isin(['?c','°c','c']))
            x = x.mask(converted,(x-32)/1.8)
        elif name=='fio2':
            # See MIT-LCP MIMIC-III first-day arterial blood gas SQL.
            accept = u.isin(['','%'])
            x = x.mask(x.between(21,100),x/100)
            accept &= ~((g.x<=1) & u.eq('%'))
        elif name.startswith('gcs_'):
            accept = u.isin(['','points']) & x.mod(1).eq(0)
        elif name=='inr':
            accept = u.isin(['','ratio'])
        bad_verbal = (g.itemid.eq(223900) &
                      g.gcs.str.contains('ETT|Trach|Intubat|Unable|Cannot',case=False))
        ordered = g.s.ge(g.t)
        ok = ordered & accept & x.between(low,high) & ~bad_verbal
        g['x'] = x
        meta[name].update(both_in_window=len(g), inverted_timestamps=int((~ordered).sum()),
                          invalid_unit_after_time=int((ordered & ~accept).sum()),
                          invalid_value_after_unit=int((ordered & accept & ~x.between(low,high)).sum()),
                          untestable_verbal_after_qc=int((ordered & accept & x.between(low,high) & bad_verbal).sum()),
                          accepted_rows=int(ok.sum()), observed_stays=int(g.loc[ok,'stay_id'].nunique()))
        result.append(g.loc[ok,['stay_id','itemid','name','t','s','hour','x']])
    return pd.concat(result,ignore_index=True)


def pairs(frame, meta):
    # Only contemporaneous or preceding FiO2. The 1 h limit is a research
    # choice. Do not assign room air when oxygen delivery is undocumented.
    same_time = (frame.loc[frame.name.isin(['fio2','spo2','pao2'])]
                 .groupby(['stay_id','name','hour','t'],as_index=False).x.median()
                 .sort_values('t'))
    oxygen = same_time.loc[same_time.name.eq('fio2'),['stay_id','t','x']].rename(columns={'x':'denom'})
    result = []
    for name,parent,unit in [('sf','spo2','SpO2 % / FiO2 fraction'),('pf','pao2','mmHg')]:
        source = same_time.loc[same_time.name.eq(parent)]
        if name=='sf':
            source = source.loc[source.x.le(97)]
        joined = pd.merge_asof(source,oxygen,on='t',by='stay_id',direction='backward',
                               tolerance=3600).dropna(subset=['denom'])
        joined['name'] = name
        joined['x'] = joined.x/joined.denom
        meta[name] = {'derived_from':[parent,'fio2'], 'unit':unit,
                      'eligible_numerators':len(source), 'accepted_rows':len(joined),
                      'observed_stays':int(joined.stay_id.nunique())}
        result.append(joined[['stay_id','name','hour','x']])
    return pd.concat(result,ignore_index=True)


# Several correlated measures remain because this is an exploratory feature
# table. Fixed directional extrema do not imply prognostic significance.
TREND = {
 'map','sbp','dbp','hr','rr','spo2','temp_c','fio2','sf','pf','peep','peak_insp',
 'gcs_eye','gcs_motor','gcs_verbal','urine_ml','lactate','arterial_ph','pao2',
 'paco2','creatinine','platelets','bilirubin','bun','hco3','anion_gap','base_excess',
 'inr','wbc','hemoglobin','ast'
}
MINIMUM = {'map','sbp','dbp','spo2','sf','pf','gcs_eye','gcs_motor','gcs_verbal',
           'platelets','arterial_ph','hco3','base_excess','hemoglobin','temp_c'}
MAXIMUM = {'hr','rr','temp_c','fio2','peep','peak_insp','lactate','creatinine','bilirubin',
           'bun','paco2','inr','ast','anion_gap'}


def features(frame, stays, meta, allow_empty=False):
    ratios = pairs(frame,meta)
    obs = pd.concat([frame.loc[frame.name.ne('urine_ml'),['stay_id','name','hour','x']],
                     ratios],ignore_index=True)
    hourly = obs.groupby(['name','stay_id','hour'],as_index=False).x.median()
    urine = frame.loc[frame.name.eq('urine_ml')].copy()
    # Avoid counting exact repeat documentation twice. If the same device at
    # the same time was corrected, the latest stored entry takes precedence.
    urine = (urine.sort_values(['s','t'],kind='stable')
             .drop_duplicates(['stay_id','itemid','t'],keep='last'))
    recorded = urine.groupby(['stay_id','hour'],as_index=False).x.sum(min_count=1)
    meta['urine_ml']['unique_source_times'] = len(urine)
    out,columns = {},{}
    def add(name,stat,series,meaning):
        col = f'mv_{name}_{stat}'
        out[col] = series.reindex(stays.index)
        columns[col] = {'measure':name,'unit':meta[name]['unit'],'statistic':meaning,
                        'n_non_missing':int(out[col].count())}

    for name in list(MAP)+['sf','pf']:
        x = recorded if name=='urine_ml' else hourly.loc[hourly.name.eq(name)]
        x = x.sort_values(['stay_id','hour'])
        early = x.loc[x.hour.lt(12)].groupby('stay_id').x
        late = x.loc[x.hour.ge(12)].groupby('stay_id').x
        all_day = x.groupby('stay_id').x
        if name=='urine_ml':
            first = early.sum(min_count=4)
            last = late.sum(min_count=4)
            add(name,'late',last,'Recorded volume [12,24), at least 4 distinct chart hours.')
            add(name,'total',last+first,'Total recorded volume [0,24), at least 4 hours per half.')
        elif name in LAB:
            first,last = early.last(),late.last()
            add(name,'last',all_day.last(),'Last observed hourly median in [0,24).')
        else:
            required = 2 if name in {'map','sbp','dbp','hr','rr','spo2'} else 1
            first = early.median().where(early.count().ge(required))
            last = late.median().where(late.count().ge(required))
            add(name,'late',last,f'Median of hourly medians in [12,24), >= {required} hours.')
        if name in TREND:
            add(name,'delta',last-first,'[12,24) minus [0,12). See change definition for this measure.')
        if name in MINIMUM:
            add(name,'min',all_day.min(),'Minimum hourly median [0,24).')
        if name in MAXIMUM:
            add(name,'max',all_day.max(),'Maximum hourly median [0,24).')
    feat = pd.DataFrame(out,index=stays.index)
    if not feat.index.equals(stays.index) or not feat.columns.is_unique or np.isinf(feat.to_numpy()).any():
        raise ValueError('Invalid feature structure')
    if not allow_empty and not all(feat.count().gt(0)):
        raise ValueError('No evaluable values in at least one planned feature')
    return feat, columns


def run(directory, stay_path):
    stays = anchors(stay_path)
    meta = definitions(directory)
    audit = {}
    frames = []
    for kind in (0,1):
        raw = events(directory,stays,kind,audit)
        print(TABLES[kind],audit[TABLES[kind]],flush=True)
        parsed = clean(raw,meta)
        begin = parsed.stay_id.map(stays)
        if not ((begin<=parsed.t) & (parsed.t<=parsed.s) & (parsed.s<begin+DAY)).all():
            raise ValueError('Time boundary failed')
        frames.append(parsed)
        del raw
    frame = pd.concat(frames,ignore_index=True)
    feat, columns = features(frame,stays,meta)
    report = {
      'scope':'Exploratory MIMIC-III MetaVision organ features. No SOFA or SOFA-2 score, outcomes or LABEVENTS values.',
      'n_stays':len(feat),'n_features':len(feat.columns),'scan':audit,
      'time':'anchor_time <= charttime <= storetime < anchor_time + 24 h. Hours use elapsed charttime. '
             'A first-half result entered in the second half can contribute to retrospective change at the 24 h landmark only.',
      'quality':'Unflagged numeric entries, unit check and inclusive study QC bounds. No zero filling, imputation or carry-forward.',
      'aggregation':'Pool invasive and cuff readings for each pressure. Pool measured and total respiratory rates. '
                    'Except urine, take medians within elapsed-hour bins before all summaries. '
                    'GCS components exclude untestable verbal responses, without correction for sedation.',
      'change':'Subtract the first 12 h from the second, and leave missing if either half is not evaluable. '
               'Laboratory changes use the final available hourly median in each half. Other measures use medians '
               'across measured hours with the minimum number stated for each late level. Urine uses documented sums.',
      'urine':'Foley, void, condom catheter, right/left nephrostomy and straight catheter only. Latest stored record per device and time. '
              'Irrigant or mixed output excluded. A documented zero counts. Missing hours remain unobserved. '
              'Recorded totals are neither complete balances nor weight-normalized rates.',
      'ratios':'223835: 21 to 100 divided by 100 or 0.21 to 1 retained. Exclude other values. For S/F use SpO2 <=97%; '
               'for P/F use chart item labelled arterial. Divide each by the most recent FiO2 at or before the numerator '
               'within 60 min in the same stay. Median at tied times. Source labels do not establish specimen provenance. '
               'No verification of an unchanged oxygen setting between readings.',
      'units':'223761 converted from F to C. GCS is a point scale and INR a unitless ratio. '
              'Only these scales and item 223835 admit blank native units. Physical units otherwise required.',
      'references':{
        'fio2_conversion':'https://github.com/MIT-LCP/mimic-code/blob/main/mimic-iii/concepts/firstday/blood_gas_first_day_arterial.sql',
        'gcs_item_mapping':'https://github.com/MIT-LCP/mimic-code/blob/main/mimic-iii/concepts/firstday/gcs_first_day.sql'
      },
      'measurements':meta,'columns':columns,'non_missing':feat.count().to_dict()
    }
    return feat,report


def save(path, writer):
    path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,mode='w',encoding='utf8') as stream:
        writer(stream)
        stream.flush()
        os.link(stream.name,path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,default=SOURCE)
    parser.add_argument('--stays',type=Path,default=ROOT/'stays.csv')
    parser.add_argument('--output',type=Path,default=ROOT/'four/organs.csv')
    parser.add_argument('--report',type=Path,default=Path(__file__).resolve().parent/'results/organs.json')
    args = parser.parse_args()
    os.umask(0o077)
    if args.output.exists() or args.report.exists() or args.output.resolve()==args.report.resolve():
        parser.error('Choose two distinct unused output paths.')
    feat,report = run(args.data_dir,args.stays)
    text = json.dumps(report,indent=2,allow_nan=False)
    save(args.output,lambda f: feat.to_csv(f,index_label='stay_id'))
    save(args.report,lambda f:f.write(text+'\n'))
    print(f'ICU stays {len(feat)}, variables {len(feat.columns)}')
    print(report['non_missing'])


if __name__=='__main__':
    main()
