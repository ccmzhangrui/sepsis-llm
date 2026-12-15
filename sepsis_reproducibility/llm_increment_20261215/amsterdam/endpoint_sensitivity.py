"""Re-score frozen MIMIC-III OOF lists against an ICU-exit-clock sensitivity endpoint.

This changes evaluation labels only and never refits or retunes a predictor.
Index-stay membership is checked in ICUSTAYS and corroborated in TRANSFERS.
No case-level output is written.
"""
import argparse
from collections import defaultdict
import csv
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import tempfile

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score

DAY = timedelta(hours=24)
K = 781


def clock(v):
    if not v:
        return None
    return datetime(*map(int, v.replace("/", " ").replace("-", " ").replace(":", " ").split()))


def rows(path):
    with path.open(encoding="latin1", newline="") as f:
        yield from csv.DictReader(f)


def index(records, field):
    out = {}
    for row in records:
        key = row[field]
        if not key or key in out:
            raise ValueError("Nonunique or missing join key.")
        out[key] = row
    return out


def assemble(source, stays, oof):
    cohort = index(rows(stays), "stay_id")
    predictions = index(rows(oof), "stay_id")
    if (set(cohort) != set(predictions) or len(cohort) != 3909
            or len({r["patient_id"] for r in cohort.values()}) != len(cohort)):
        raise ValueError("Expected 3909 distinct participants and frozen OOF predictions.")
    icu = index((r for r in rows(source / "icustays.csv") if r["icustay_id"] in cohort), "icustay_id")
    encounters = {r["hadm_id"] for r in icu.values()}
    hosp = index((r for r in rows(source / "admissions.csv") if r["hadm_id"] in encounters), "hadm_id")
    segments = defaultdict(list)
    for r in rows(source / "transfers.csv"):
        key = r["icustay_id"]
        if key not in cohort or not r["curr_careunit"]:
            continue
        if r["subject_id"] != cohort[key]["patient_id"] or r["hadm_id"] != icu[key]["hadm_id"]:
            raise ValueError("ICU segment join failed.")
        a, b = clock(r["intime"]), clock(r["outtime"])
        if a is None or b is None or b < a:
            raise ValueError("Unusable transfer time.")
        segments[key].append((a, b))

    entries, lag = [], []
    for key, r in sorted(cohort.items()):
        unit = icu[key]
        hospital = hosp[unit["hadm_id"]]
        entered, left = clock(unit["intime"]), clock(unit["outtime"])
        anchor = clock(r["anchor_time"])
        cutoff, end = anchor + DAY, anchor + 8 * DAY
        death = clock(hospital["deathtime"])
        expired = hospital["hospital_expire_flag"] == "1"
        parts = segments[key]
        if (unit["subject_id"] != r["patient_id"] or hospital["subject_id"] != r["patient_id"]
                or not entered <= anchor < cutoff < left or expired != (death is not None)
                or (expired and death <= cutoff) or not parts or max(b for a,b in parts) != left):
            raise ValueError("Patient, landmark or exit clock discrepancy.")
        original = expired and cutoff < death <= end
        if int(original) != int(r["death_7d"]):
            raise ValueError("Original hospital endpoint could not be reproduced.")
        occupied = any(a <= cutoff < b for a,b in parts)
        after_exit = original and death > left
        match = original and death <= left and any(a <= death <= b for a,b in parts)
        unmatched = original and not after_exit and not match
        event = match and cutoff < left <= end
        if event:
            lag.append((left - death).total_seconds()/3600)
        scores = [float(predictions[key][col]) for col in ("structured_2407", "full_2407")]
        entries.append([original, match, event, occupied, after_exit, unmatched, *scores])
    a = np.asarray(entries, dtype=float)
    if a[:,0].sum() != 445 or not np.isfinite(a).all() or np.any((a < 0) | (a > 1)):
        raise ValueError("Event count or probabilities out of bounds.")
    labels = a[:, :6].astype(int)
    old, match, target, active, late, absent = labels.T
    if not np.array_equal(old, match + late + absent):
        raise ValueError("Unreconciled event flow.")
    audit = dict(n=len(old), hospital_deaths_7d=int(old.sum()),
                 death_after_index_ICU_exit=int(late.sum()),
                 death_before_exit_but_no_matching_transfer=int(absent.sum()),
                 death_in_index_ICU_by_death_clock=int(match.sum()),
                 index_ICU_exit_beyond_7d_despite_death_in_window=int((match-target).sum()),
                 index_ICU_deaths_by_exit_clock=int(target.sum()),
                 last_ICU_transfer_outtime_matches_icustays_outtime=len(entries),
                 in_index_ICU_segment_at_landmark=int(active.sum()),
                 between_ICU_segments_at_landmark=int((1-active).sum()),
                 exit_clock_events_after_intersegment_landmarks=int(target @ (1-active)),
                 death_to_exit_hours_q25_median_q75=np.percentile(lag, [25,50,75]).tolist(),
                 death_to_exit_over_24h=int(np.sum(np.asarray(lag) > 24)))
    return old, match, target, active.astype(bool), a[:,6:], audit


def top(p):
    cut = np.partition(p,-K)[-K]
    w = (p > cut).astype(float)
    w[p == cut] = (K - w.sum()) / (p == cut).sum()
    return w


def stats(y, p, w):
    n, k, captured = int(y.sum()), float(w.sum()), float(w @ y)
    return dict(n=len(y), deaths=n, alerts=k, captured=captured, missed=n-captured,
                false_positive=k-captured, coverage=captured/n, ppv=captured/k,
                auroc=float(roc_auc_score(y,p)), average_precision=float(average_precision_score(y,p)),
                brier=float(np.mean((y-p)**2)))


def contrast(y, scores, lists, mask):
    a,b = [stats(y[mask], p[mask], w[mask]) for p,w in zip(scores.T,lists.T)]
    d = (lists[:,1]-lists[:,0])[mask]
    return dict(structured=a,full=b,
                full_minus_structured=dict(auroc=b["auroc"]-a["auroc"],net=b["captured"]-a["captured"],
                 entered=float(np.maximum(d,0).sum()),left=float(np.maximum(-d,0).sum()),
                 deaths_in=float(np.maximum(d,0) @ y[mask]),deaths_out=float(np.maximum(-d,0) @ y[mask])))


def bootstrap(y, scores):
    rng = np.random.default_rng(2408)
    draw = np.empty((1000,2))
    for i in range(len(draw)):
        ix = rng.integers(0,len(y),len(y))
        a,b = scores[ix].T
        positive = y[ix] == 1
        n = int(positive.sum())
        draw[i] = ((rankdata(b)-rankdata(a))[positive].sum() / (n*(len(y)-n)),
                   (top(b)-top(a)) @ y[ix])
    a,b = np.percentile(draw,[2.5,97.5],axis=0).T
    return {"auroc_delta_95":a.tolist(),"net_deaths_95":b.tolist(),
            "method":"Paired percentile intervals, seed 2408, 1000 resamples with reranking. Fixed OOF scores, no refit."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("data-dir","stays","oof"):
        parser.add_argument("--"+arg, type=Path, required=True)
    parser.add_argument("--report",type=Path,default=Path(__file__).resolve().parents[1]/"results/mimic_icu_sensitivity.json")
    args = parser.parse_args()
    if args.report.exists():
        parser.error("Choose a fresh report destination.")
    y0,yd,y,active,scores,audit = assemble(args.data_dir,args.stays,args.oof)
    lists = np.column_stack([top(p) for p in scores.T])
    everyone = np.ones(len(y),bool)
    if not np.allclose(lists.sum(axis=0),K):
        raise ValueError("Inconsistent alert budget.")
    result = {
        "scope":"Post hoc MIMIC-III endpoint sensitivity only. No new model, relabeling for fit, or external validation.",
        "predictions":"Use structured_2407 and full_2407 OOF risks from increment/oof.csv. Both originally target "
                      "index-hospital death. Freeze their separate global top-781 lists for every endpoint. "
                      "full is the current semantic correction, not the earlier four-task F.",
        "linkage":"Join selected stay to ICUSTAYS on ICU and patient IDs. Join ADMISSIONS on hospital admission "
                  "and patient. Verify nonempty TRANSFERS current care unit in the same ICU stay, patient and admission. "
                  "The final ICU transfer OUTTIME must equal ICUSTAYS.OUTTIME.",
        "primary_sensitivity":"HOSPITAL_EXPIRE_FLAG=1 with recorded DEATHTIME inside an index ICU care segment "
              "(inclusive) and after the landmark. Count as event only if ICUSTAYS.OUTTIME also falls in "
              "(anchor+24 h,anchor+192 h]. No positive time tolerance after ICU exit. The original denominator remains 3909.",
        "limitation":"This is an inferred ICU-exit proxy. There is no directly recorded Amsterdam-style Overleden "
                     "indicator in ICUSTAYS. ICU transfers and recorded death times may not coincide. ICU identifiers "
                     "can span intervals without an active ICU transfer segment. The restricted audit retains the "
                     "original lists without replacing excluded individuals. Brier values describe a different target.",
        "flow":audit,
        "hospital_reference":contrast(y0,scores,lists,everyone),
        "icu_death_clock":contrast(yd,scores,lists,everyone),
        "icu_exit_clock":contrast(y,scores,lists,everyone),
        "icu_exit_clock_paired":bootstrap(y,scores),
        "active_segment_at_landmark_fixed_lists":contrast(y,scores,lists,active)
    }
    args.report.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.NamedTemporaryFile(mode="w",dir=args.report.parent,encoding="utf-8") as tmp:
        json.dump(result,tmp,indent=2,allow_nan=False)
        tmp.write("\n")
        tmp.flush()
        os.link(tmp.name,args.report)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
