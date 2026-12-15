"""Aggregate redundancy audit for pre-imputation structured records and binary text rules.

Examples (private inputs, aggregate outputs only):
  python correlations.py --mimic MIMIC_EXTRACT --amsterdam AMS_EXTRACT \
      --increment TEXT_EXTRACT --output correlations.json --pairs correlations_pairs.csv
No labels, diagnoses, raw snippets or embeddings enter correlation calculations.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import tempfile
from itertools import combinations

import numpy as np
import pandas as pd

LACTATE = ("mv_lactate_last", "mv_lactate_max", "mv_lactate_delta")
ORGANS = ("mv_map_late", "mv_map_min", "mv_hr_late", "mv_rr_late",
          "mv_pf_late", "mv_platelets_last", "mv_bilirubin_last", "mv_creatinine_last",
          "mv_urine_ml_total", "mv_gcs_motor_late", "mv_arterial_ph_last",
          "mv_base_excess_last", "mv_anion_gap_last", "mv_hco3_last", "mv_bun_last")
TASKS = ("source", "pathogen", "response")
FORBIDDEN = {"stay_id", "patient_id", "subject_id", "death_7d", "anchor_time", "anchor_ms"}


def numeric(path, columns=None):
    data = pd.read_csv(path, usecols=columns, dtype={"stay_id": str}).set_index("stay_id").sort_index()
    if data.index.hasnans or not data.index.is_unique or not data.columns.is_unique:
        raise ValueError("Unique patient-stay keys and columns are required.")
    if FORBIDDEN.intersection(data.columns):
        raise ValueError("Unexpected identifier or label.")
    if np.isinf(data.to_numpy(float)).any():
        raise ValueError("Nonfinite input apart from ordinary missing values.")
    return data.astype(float)


def structured(mimic, amsterdam):
    m = numeric(mimic / "stays.csv", ["stay_id","age"])
    for file in ("vitals.csv", "four/organs.csv", "four/response.csv"):
        d = numeric(mimic / file)
        if not m.index.equals(d.index):
            raise ValueError("MIMIC-III join mismatch.")
        m = m.join(d, validate="one_to_one")
    a = numeric(amsterdam / "aligned.csv")
    if set(a) != set(m) or m.shape != (3909,137) or a.shape != (792,137):
        raise ValueError("Expected the complete common 137-field schema and both fixed cohorts.")
    return m, a[m.columns]


def rules(increment, eligible):
    # Extract only numeric features and whether each topic has an eligible excerpt.
    # Do not retain patient text. The third flag is derived and not added to the 46.
    frames, indicators = [], {}
    for name in ("sites", "response"):
        records = {}
        with (increment / (name + ".jsonl")).open(encoding="utf-8") as stream:
            for row in map(json.loads, stream):
                key = row["stay_id"]
                if key in records or key not in eligible:
                    raise ValueError("Unexpected or duplicate text record.")
                records[key] = row["features"]
                for topic in (TASKS[:2] if name == "sites" else TASKS[2:]):
                    indicators.setdefault(key, {})[topic] = int(bool(row[topic]))
        frames.append(pd.DataFrame.from_dict(records,orient="index").sort_index())
    if not frames[0].index.equals(frames[1].index):
        raise ValueError("Mismatched text cohorts.")
    data = frames[0].join(frames[1], validate="one_to_one")
    if data.shape != (1655,46) or not data.isin([0,1]).all().all():
        raise ValueError("Expected 46 binary rule indicators for 1655 note-bearing stays.")
    if FORBIDDEN.intersection(data.columns):
        raise ValueError("Unexpected identifier or label in text data.")
    raw = pd.DataFrame.from_dict(indicators, orient="index").loc[data.index,list(TASKS)]
    for name in ("source","pathogen"):
        if not np.array_equal(data[name + "_available"], raw[name]):
            raise ValueError("Availability indicator does not match retrieved evidence.")
    with np.load(increment / "semantic.npz", allow_pickle=False) as z:
        if not np.array_equal(z["stay_id"], data.index) or z["token_counts"].shape != (1655,3):
            raise ValueError("Mismatched encoded-task order.")
        encoded = pd.DataFrame((z["token_counts"] > 0).astype(int), index=data.index, columns=list(TASKS))
    if not (encoded <= raw).all().all():
        raise ValueError("An encoded topic lacks a source excerpt.")
    return data.astype(float), raw, encoded


def availability(flags):
    rows = []
    for left,right in combinations(TASKS,2):
        x = flags[[left,right]].dropna().to_numpy(int)
        a,b = x[:,0],x[:,1]
        both = int((a*b).sum())
        first,second = int(a.sum()),int(b.sum())
        n = len(x)
        denom = np.sqrt(first*(n-first)*second*(n-second))
        phi = (n*both-first*second)/denom if denom > 0 else None
        rows.append({"a":left, "b":right, "n":n, "both":both, "a_only":first-both,
                     "b_only":second-both, "neither":n-first-second+both, "phi":phi})
    return dict(n=len(flags), positive=flags.sum().to_dict(), pairs=rows)


def audit(data, method):
    x = data.to_numpy(dtype=float)
    observed = np.isfinite(x).astype("int64")
    n = observed.T @ observed
    coefficients = data.corr(method=method, min_periods=2).to_numpy()
    names = list(data)
    detail = []
    for i,j in combinations(range(len(names)),2):
        c = coefficients[i,j]
        exact = bool(np.array_equal(x[:,i],x[:,j], equal_nan=True))
        same = "both_empty" if exact and n[i,j]==0 else "identical" if exact else ""
        detail.append({"a":names[i], "b":names[j], "n":int(n[i,j]),
                       "coefficient":float(c) if np.isfinite(c) else None, "exact":same})
    finite = sorted((p for p in detail if p["coefficient"] is not None),
                    key=lambda p:-abs(p["coefficient"]))
    counts = {}
    for minimum in (2,30,100):
        subset = [p for p in finite if p["n"]>=minimum]
        counts[str(minimum)] = {
            "enough_joint_observations":sum(p["n"]>=minimum for p in detail),
            "estimable":len(subset), "abs_ge_0.8":sum(abs(p["coefficient"])>=0.8-1e-12 for p in subset),
            "abs_ge_0.9":sum(abs(p["coefficient"])>=0.9-1e-12 for p in subset)}
    out = {
        "n":len(data), "columns":len(data.columns), "possible_pairs":len(detail),
        "observations_per_column":data.count().to_dict(),
        "empty_columns":list(data.columns[data.count().eq(0)]),
        "constant_nonempty_columns":list(data.columns[data.nunique().eq(1)]),
        "no_joint_observations":sum(p["n"]==0 for p in detail),
        "one_joint_observation":sum(p["n"]==1 for p in detail),
        "constant_within_pair_despite_n_ge_2":sum(p["n"]>=2 and p["coefficient"] is None for p in detail),
        "pair_n_min_q25_median_q75_max_among_estimable":np.percentile([p["n"] for p in finite],[0,25,50,75,100]).tolist(),
        "by_minimum_pair_n":counts,
        "duplicate_columns_including_matching_missing_positions":[p for p in detail if p["exact"]=="identical"],
        "identical_because_both_empty":[p for p in detail if p["exact"]=="both_empty"],
        "high_correlations_n_ge_30":[p for p in finite if p["n"]>=30 and abs(p["coefficient"])>=.8-1e-12],
        "largest_n_ge_100":[p for p in finite if p["n"]>=100][:12],
    }
    if method=="spearman":
        lookup = {frozenset((p["a"],p["b"])):p for p in detail}
        def extract(a,b):
            p = lookup[frozenset((a,b))]
            return {"a":a,"b":b,"n":p["n"],"rho":p["coefficient"]}
        out["lactate_pairs"]=[extract(a,b) for a,b in combinations(LACTATE,2)]
        out["lactate_and_selected_organ_variables"]=[extract(a,b) for a in LACTATE for b in ORGANS]
        out["lactate_observed_all_three"]=int(data[list(LACTATE)].notna().all(axis=1).sum())
    else:
        out["positive_counts"]=data.astype(int).sum().to_dict()
    return out,detail


def write_new(path, writer):
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,mode="w",encoding="utf-8",newline="") as stream:
        writer(stream)
        stream.flush()
        os.link(stream.name,path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("mimic","amsterdam","increment","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--pairs",type=Path,help="Optional aggregate listing, one row per feature pair.")
    args = parser.parse_args()
    if args.output.exists() or (args.pairs and (args.pairs.exists() or args.pairs.resolve()==args.output.resolve())):
        parser.error("Choose fresh output files.")
    m,a = structured(args.mimic,args.amsterdam)
    flags,raw,encoded = rules(args.increment,m.index)
    result = {
        "scope":"Descriptive analysis of candidate predictors. No outcomes or model refitting.",
        "structured_method":"Pairwise Spearman using ranks within each jointly observed subset and average ties. "
            "No imputation, scaling, winsorization or substitution. Constants and n < 2 are undefined. "
            "Report all estimable pairs and secondary minimum-pair sizes of 30 and 100. Very small n can yield extreme coefficients.",
        "flags_method":"Pairwise phi (Pearson correlation of binary flags) restricted to the 1655 MIMIC-III stays with eligible "
            "notes. A zero indicates that a rule did not fire, not confirmed absence of infection. Availability is "
            "shown both before text filtering and after actual encoding. Raw response availability is derived from a "
            "nonempty response excerpt list and is not a 47th predictor.",
        "duplicates":"Exact equality of numeric values and missing positions on all rows. All-empty fields are listed separately.",
        "thresholds":"Use absolute correlation, inclusive boundaries with 1e-12 numerical tolerance. Count each unordered pair once.",
        "software":{"pandas":pd.__version__,"numpy":np.__version__},
        "availability_before_filtering":availability(raw),
        "availability_as_encoded":availability(encoded),
    }
    datasets=[("mimic_iii",m,"spearman"),("amsterdam",a,"spearman"),("text_rules",flags,"pearson")]
    pair_data=[]
    for label,frame,method in datasets:
        result[label], info=audit(frame,method)
        print(label,result[label]["by_minimum_pair_n"],flush=True)
        pair_data.extend([dict(dataset=label,metric="rho" if method=="spearman" else "phi",**p) for p in info])
    if args.pairs:
        def dump(stream):
            table=csv.DictWriter(stream,fieldnames=list(pair_data[0]))
            table.writeheader()
            table.writerows(pair_data)
        write_new(args.pairs,dump)
    write_new(args.output,lambda f:f.write(json.dumps(result,indent=2,allow_nan=False)+"\n"))


if __name__=="__main__":
    main()
