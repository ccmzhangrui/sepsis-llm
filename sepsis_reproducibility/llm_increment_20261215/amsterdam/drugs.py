#!/usr/bin/env python3
"""AmsterdamUMCdb legacy administration-event proxies at the 24 h landmark.

Run from the project root with work/venv/bin/python -B
outputs/SepsisLLM_increment/amsterdam/drugs.py. Only stay_id and anchor_ms
are read from the cohort. The output is private and contains no outcomes.

These are retrospective event-time approximations to the MIMIC-III
INPUTEVENTS_MV categories. There is no separate drug registration timestamp.
A recorded start can be a continuation. The first pressor time is the first
qualifying pump event in the window, not necessarily first exposure. A count
of hours with such events reflects charting intensity, not hours treated.
No record means missing. This module never asserts that therapy was absent.

Legacy field definitions: https://github.com/AmsterdamUMC/AmsterdamUMCdb/wiki/drugitems
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

HOUR = 3_600_000
END = 24 * HOUR
ROOT = Path("work/sepsis_agent_lab/private/amsterdam")
SOURCE = Path.home() / "Documents/sofa2.0/AmsterdamUBD"
CATEGORIES = {65:"2. Spuitpompen", 55:"Infuus - Crystalloid", 15:"Injecties Antimicrobiele middelen"}
PRESSORS = {
    6818: "Adrenaline (Epinefrine)", 7179: "Dopamine (Inotropin)",
    7229: "Noradrenaline (Norepinefrine)", 19929: "Fenylefrine",
}
# Terlipressin is not vasopressin. Phenylephrine eye drops and injected
# epinephrine outside the continuous pump category do not qualify.
CRYSTALLOIDS = {7293: "NaCl 0,9 %", 7316: "Ri-Lac (Ringers lactaat)"}
# Verified category 15 names: antibacterial, antifungal, antiviral or
# antiparasitic agents. Exclude non-IV category 21, unspecified 7504,
# immunoglobulins 8375/9602 and blinded research products 16367/16368.
ANTIMICROBIALS = {
    6811,6834,6847,6871,6917,6919,6948,6953,6958,7044,7064,7123,7185,
    7187,7208,7227,7231,7232,7233,7235,7243,7450,8127,8229,8374,8394,
    8547,9029,9030,9047,9075,9128,9133,9151,9152,9458,9542,12398,
    12772,15739,18675,19137,19764,19773,20175,
}
COLUMNS = (
    "admissionid ordercategoryid ordercategory itemid item isadditive isconditional "
    "iscontinuous rate rateunit dose doseunit doserateunit administered administeredunit "
    "action start stop"
).split()
FIELDS = (
    "pressor_first_h pressor_agents_n pressor_chart_hours_n bolus_first_h "
    "bolus_starts_n abx_first_h abx_items_n"
).split()


def get_anchors(path):
    df = pd.read_csv(path, usecols=["stay_id", "anchor_ms"],
                     dtype={"stay_id":"int64", "anchor_ms":"int64"}).set_index("stay_id")
    if df.empty or not df.index.is_unique or df.anchor_ms.isna().any():
        raise ValueError("Require a unique ICU admission and a valid millisecond anchor.")
    return df.anchor_ms


def select(raw, anchors):
    """Select event records using only pre-landmark information, in milliseconds."""
    keep = raw.admissionid.isin(anchors.index) & raw.ordercategoryid.isin(CATEGORIES)
    r = raw.loc[keep].rename(columns={"admissionid":"stay_id"}).copy()
    if not r.ordercategory.eq(r.ordercategoryid.map(CATEGORIES)).all():
        raise ValueError("Check AmsterdamUMCdb order category labels.")
    names = r.itemid.map({**PRESSORS, **CRYSTALLOIDS})
    if (names.notna() & names.ne(r["item"])).any():
        raise ValueError("Check AmsterdamUMCdb item dictionary.")
    for column in ("start","stop","dose","rate","administered"):
        r[column] = pd.to_numeric(r[column], errors="coerce")
    r["ms"] = r.start - r.stay_id.map(anchors)
    base = (r.ms.between(0, END, inclusive="left") & r.ms.mod(1).eq(0)
            & r.isadditive.eq(0) & r.isconditional.eq(0) & r.dose.gt(0) & np.isfinite(r.dose))
    r = r.loc[base].copy()
    # For continuous infusions use the positive setting at the recorded
    # start. Never condition on future stop, total dose or eventual duration.
    pressor = (r.ordercategoryid.eq(65) & r.itemid.isin(PRESSORS)
               & r.action.isin(["Nieuwe spuit", "Snelheid veranderd", "Herstart"])
               & r.iscontinuous.eq(1) & r.rate.gt(0) & np.isfinite(r.rate)
               & r.rateunit.eq("ml/uur") & r.doseunit.isin(["mg","µg"])
               & r.doserateunit.isin(["uur","min"]))
    # Discrete therapies use actual administered amount only when the
    # administration has already finished strictly before the landmark.
    completed = (r.iscontinuous.eq(0) & r.stop.ge(r.start)
                 & r.stop.lt(r.stay_id.map(anchors) + END)
                 & r.administered.gt(0) & np.isfinite(r.administered))
    # There is no explicit MIMIC 'IV Fluid Bolus' code. The study proxy
    # is a single new intermittent saline/LR bag, 250–1,000 mL in >0 to
    # 30 minutes. This does not establish the clinical intent or response.
    ml = r.administered * r.administeredunit.map({"ml":1.0,"l":1000.0})
    bolus = (completed & r.ordercategoryid.eq(55) & r.itemid.isin(CRYSTALLOIDS)
             & r.action.eq("Nieuwe zak") & ml.between(250,1000)
             & (r.stop-r.start).between(1,HOUR//2))
    # Injection category is an antimicrobial proxy, not proof of IV
    # route, infection treatment rather than prophylaxis, or adequacy.
    abx = (completed & r.ordercategoryid.eq(15) & r.itemid.isin(ANTIMICROBIALS)
           & r.action.eq("Nieuwe toediening"))
    r["kind"] = np.select([pressor,bolus,abx], ["pressor","bolus","abx"], default="")
    return r.loc[r.kind.ne(""), ["stay_id","itemid","ms","kind"]]


def summarize(records, anchors):
    out = pd.DataFrame(index=anchors.index)
    for kind in ("pressor","bolus","abx"):
        data = records.loc[records.kind.eq(kind)]
        group = data.groupby("stay_id")
        out[kind+"_first_h"] = group.ms.min()/HOUR
        if kind=="pressor":
            out["pressor_agents_n"] = group.itemid.nunique()
            out["pressor_chart_hours_n"] = (
                data.assign(hour=data.ms//HOUR).groupby("stay_id").hour.nunique())
        elif kind=="bolus":
            out["bolus_starts_n"] = group.ms.nunique()
        else:
            out["abx_items_n"] = group.itemid.nunique()
        defined = out[kind+"_first_h"].notna()
        related = out.filter(regex=f"^{kind}_")
        if not related.notna().eq(defined,axis=0).all().all():
            raise ValueError("Inconsistent missingness for therapy events.")
    if list(out.columns)!=FIELDS or not out.index.equals(anchors.index):
        raise ValueError("Unexpected output schema or admission order.")
    for name in FIELDS:
        valid = out[name].dropna()
        if name.endswith("_h"):
            if not valid.between(0,24,inclusive="left").all():
                raise ValueError("Event outside the landmark window.")
        else:
            if not valid.ge(1).all():
                raise ValueError("Counts should be missing or positive.")
            out[name] = out[name].astype("Int64")
    return out


def run(directory, stays):
    anchors = get_anchors(stays)
    blocks = []
    counts = Counter()
    for raw in pd.read_csv(directory/"drugitems.csv", encoding="latin-1",
                           usecols=COLUMNS, chunksize=200_000, low_memory=False):
        counts["source_rows"] += len(raw)
        block = select(raw,anchors)
        if len(block):
            blocks.append(block)
    if not blocks:
        raise ValueError("No eligible records. Verify the source and millisecond clock.")
    valid = pd.concat(blocks, ignore_index=True)
    out = summarize(valid,anchors)
    counts.update({"stays":len(out)})
    for key in ("pressor","bolus","abx"):
        counts[key+"_event_rows"] = int(valid.kind.eq(key).sum())
        counts[key+"_stays"] = int(out[key+"_first_h"].notna().sum())
        counts[key+"_at_anchor"] = int(out[key+"_first_h"].eq(0).sum())
    return out,dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir",type=Path,default=SOURCE)
    parser.add_argument("--stays",type=Path,default=ROOT/"stays.csv")
    parser.add_argument("--output",type=Path,default=ROOT/"drugs.csv")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Provide a new private --output path.")
    os.umask(0o077)
    out, counts = run(args.data_dir,args.stays)
    args.output.parent.mkdir(parents=True,mode=0o700,exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w",dir=args.output.parent) as stream:
        out.to_csv(stream,index_label="stay_id")
        stream.flush()
        os.link(stream.name,args.output)
    print(json.dumps(counts,sort_keys=True))


if __name__=="__main__":
    main()
