#!/usr/bin/env python3
"""Record-aligned cardiovascular and antimicrobial trajectories at the 24 h landmark.

Run with --data-dir <MIMIC-III> --private-dir <folder containing stays.csv>.
Only stay_id and anchor_time are read from the fixed cohort. Only the aggregate
JSON can be shared. No post-landmark data, clinical labels or outcomes are used.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from reference import build_vitals as vitals

HOUR = 3600
WINDOW = 24 * HOUR
PRESSORS = {221906: "Norepinephrine", 221289: "Epinephrine", 221749: "Phenylephrine",
            222315: "Vasopressin", 221662: "Dopamine"}
FLUIDS = {225158: "NaCl 0.9%", 225828: "LR"}
CATEGORIES = {"pressor": ("01-Drips", "Continuous Med"),
              "bolus": ("03-IV Fluid Bolus", "Bolus"),
              "abx": ("08-Antibiotics (IV)", "Drug Push")}
UNITS = {"map": "mmHg", "hr": "beats/min", "rr": "breaths/min", "temp_c": "degrees Celsius"}
INPUTS = ("icustay_id itemid starttime storetime ordercategoryname ordercategorydescription "
          "ordercomponenttypedescription originalrate rateuom").split()


def anchors(path):
    cohort = pd.read_csv(path, usecols=["stay_id", "anchor_time"],
                         dtype={"stay_id": "int64"}).set_index("stay_id")
    times = pd.to_datetime(cohort.anchor_time, format="mixed", errors="raise")
    if not len(times) or not times.index.is_unique or times.isna().any():
        raise ValueError("Expected one anchor per ICU stay.")
    return pd.Series(times.to_numpy("datetime64[s]").astype("int64"), index=times.index)


def check_directory(source):
    vitals.check_dictionary(source)
    with (source / "d_items.csv").open(encoding="latin-1", newline="") as stream:
        entries = {int(row["itemid"]): row for row in csv.DictReader(stream)}
    for code, label in {**PRESSORS, **FLUIDS}.items():
        row = entries[code]
        if (row["dbsource"].lower(), row["linksto"].lower(), row["label"].strip()) != (
                "metavision", "inputevents_mv", label):
            raise ValueError(f"Recheck dictionary for {code}.")


def input_records(source, anchor):
    chunks = []
    for raw in pd.read_csv(source / "inputevents_mv.csv", encoding="latin-1", usecols=INPUTS,
                           chunksize=200_000, low_memory=False):
        select = raw.icustay_id.isin(anchor.index) & raw.ordercomponenttypedescription.eq("Main order parameter")
        raw = raw.loc[select].rename(columns={"icustay_id": "stay_id"}).copy()
        raw["kind"] = ""
        for kind, (name, desc) in CATEGORIES.items():
            take = raw.ordercategoryname.eq(name) & raw.ordercategorydescription.eq(desc)
            if kind == "pressor":
                take &= raw.itemid.isin(PRESSORS)
            if kind == "bolus":
                take &= raw.itemid.isin(FLUIDS)
            raw.loc[take, "kind"] = kind
        raw = raw.loc[raw.kind.ne("")].copy()
        if raw.empty:
            continue
        start = raw.stay_id.map(anchor)
        for field in ("starttime", "storetime"):
            stamp = pd.to_datetime(raw[field], errors="coerce", format="mixed")
            # Convert valid clocks only. No rounding before comparing with the landmark.
            raw[field] = (stamp - pd.to_datetime(start, unit="s")).dt.total_seconds()
        take = (raw.starttime.between(0, WINDOW, inclusive="left") &
                raw.storetime.between(0, WINDOW, inclusive="left"))
        raw = raw.loc[take, ["stay_id", "kind", "itemid", "starttime", "storetime",
                             "originalrate", "rateuom"]].copy()
        raw["stay_id"] = raw.stay_id.astype("int64")
        raw["originalrate"] = pd.to_numeric(raw.originalrate, errors="coerce")
        expected = np.where(raw.itemid.eq(222315), "units/hour", "mcg/kg/min")
        valid = (raw.rateuom.eq(expected) & raw.originalrate.gt(0) & np.isfinite(raw.originalrate))
        chunks.append(raw.loc[~raw.kind.eq("pressor") | valid])
    if not chunks:
        raise ValueError("No input records. Check the source schema.")
    return pd.concat(chunks, ignore_index=True)


def observations(source, cache_dir, anchor):
    cache_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    selected = []
    names = {item: sign for item, (sign, _) in vitals.ITEMS.items() if sign in UNITS}
    for path in vitals.chart_paths(source):
        for array in vitals.events(path, cache_dir):
            frame = pd.DataFrame(array)
            base = frame.stay_id.map(anchor)
            chart, stored = frame.chart - base, frame.stored - base
            keep = (frame.itemid.isin(names) & chart.between(0, WINDOW, inclusive="left")
                    & stored.between(0, WINDOW, inclusive="left"))
            if keep.any():
                selected.append(pd.DataFrame({"stay_id": frame.stay_id[keep],
                    "sign": frame.itemid[keep].map(names), "chart": chart[keep],
                    "stored": stored[keep], "value": frame.value[keep]}))
    if not selected:
        raise ValueError("No dual-time observations in the 24 h window.")
    return pd.concat(selected, ignore_index=True)


def medians(frame, event, low, high, saved_low, saved_high=None):
    """Clock windows relative to an event. Pre-event windows may clip at t0.

    Post-event windows must fit in full before 24 h. Chart and storage clocks
    have already been filtered independently to [0,24) relative to t0.
    """
    time = frame.stay_id.map(event)
    elapsed = (frame.chart - time) / HOUR
    saved = (frame.stored - time) / HOUR
    keep = (elapsed.ge(low) & elapsed.lt(high) & saved.ge(saved_low)
            & (time + high * HOUR).le(WINDOW))
    if saved_high is not None:
        keep &= saved.lt(saved_high)
    single = frame.loc[keep].groupby(["stay_id", "sign", "chart"], sort=False).value.median()
    return single.groupby(level=[0, 1]).median().unstack("sign").reindex(
        index=event.index, columns=list(UNITS))


def features(index, raw, chart):
    out = pd.DataFrame(index=index)
    definitions, counts = {}, {}

    def add(name, series, definition):
        out[name] = series
        definitions[name] = definition

    for kind in CATEGORIES:
        subset = raw.loc[raw.kind.eq(kind)].copy()
        first = subset.groupby("stay_id").starttime.min()
        if first.empty:
            raise ValueError(f"No {kind} records. Check the item and category mappings.")
        counts[kind] = {"stays": int(len(first)), "at_anchor": int(first.eq(0).sum()),
                        "records": int(len(subset)), "stored_before_start": int((subset.storetime < subset.starttime).sum())}
        add(kind + "_first_h", first / HOUR, "First qualifying recorded start in hours from anchor.")
        if kind == "pressor":
            add("pressor_agents_n", subset.groupby("stay_id").itemid.nunique(),
                "Distinct pressor items recorded anywhere in the window, not concurrent agents.")
            by_hour = subset.assign(hour=subset.starttime // HOUR).groupby("stay_id").hour.nunique()
            add("pressor_chart_hours_n", by_hour, "Distinct anchor-relative hour bins with a pressor "
                "start or rate entry. A recording intensity proxy, not hours on therapy.")
            ne = subset.loc[subset.itemid.eq(221906)]
            group = ["stay_id", "starttime"]
            ne = ne.loc[ne.storetime.eq(ne.groupby(group).storetime.transform("max"))]
            grouped = ne.groupby(group).originalrate
            conflict = grouped.nunique().gt(1)
            counts[kind]["ne_conflicting_latest_times_skipped"] = int(conflict.sum())
            typical = grouped.first().loc[~conflict].groupby(level=0).median()
            add("pressor_ne_log10_median", np.log10(typical), "Log10 of median positive original "
                "norepinephrine setting in mcg/kg/min across distinct starts. Keep the latest saved "
                "setting per start and omit unresolved ties. No rate conversions or cumulative dose.")
        elif kind == "bolus":
            add("bolus_starts_n", subset.groupby("stay_id").starttime.nunique(),
                "Distinct start times of recorded saline or LR boluses. No volume criterion.")
        else:
            add("abx_items_n", subset.groupby("stay_id").itemid.nunique(),
                "Distinct IV antimicrobial item codes within the window, not the number of doses.")
        before = medians(chart, first, -2, 0, -24, 0)
        if kind in ("pressor", "bolus"):
            after = medians(chart, first, 0.5, 2.5, 0)
            for sign in ("map", "hr"):
                add(f"{kind}_baseline_{sign}", before[sign],
                    f"Pre-event median {sign} in [-2,0) h, {UNITS[sign]}.")
                add(f"{kind}_delta_{sign}", after[sign] - before[sign],
                    f"Median {sign} in [0.5,2.5) h minus [-2,0) h, {UNITS[sign]}.")
        else:
            early = medians(chart, first, 0, 2, 0, 4)
            late = medians(chart, first, 4, 8, 4)
            for sign in UNITS:
                add(f"abx_delta_pre_{sign}", late[sign] - before[sign],
                    f"Median {sign} in [4,8) h minus [-2,0) h, {UNITS[sign]}.")
                add(f"abx_delta_early_{sign}", late[sign] - early[sign],
                    f"Median {sign} in [4,8) h minus [0,2) h, {UNITS[sign]}. Both post-start.")
        changes = [c for c in out if c.startswith(kind + "_delta_")]
        counts[kind]["stays_with_any_paired_change"] = int(out[changes].notna().any(axis=1).sum())
        if kind == "abx":
            for window in ("pre", "early"):
                subset_cols = [c for c in changes if c.startswith(f"abx_delta_{window}_")]
                counts[kind][f"stays_with_{window}_to_late_change"] = int(
                    out[subset_cols].notna().any(axis=1).sum())
    if not out.index.is_unique or len(out.columns) > 30 or np.isinf(out.to_numpy()).any():
        raise ValueError("Feature integrity check failed.")
    return out, definitions, counts


def report(out, definitions, counts):
    deltas = [col for col in out if "_delta_" in col]
    return {
        "scope": "Exploratory event-aligned vital trajectories. No causal or treatment-effect interpretation.",
        "n_stays": len(out), "n_features": len(out.columns),
        "inputs_from_stays": ["stay_id", "anchor_time"],
        "clock": "Seconds from anchor. INPUTEVENTS_MV STARTTIME and STORETIME, and CHARTEVENTS "
                 "CHARTTIME and STORETIME, must each be in [0,24) h. Entry before chart/start is "
                 "allowed within that window. Event alignment uses earliest eligible STARTTIME per type.",
        "treatment": "Main order parameter only. Require ORDERCATEGORYNAME and ORDERCATEGORYDESCRIPTION "
                     "as listed. Pressors require positive finite ORIGINALRATE in mcg/kg/min or units/hour "
                     "for vasopressin. Bolus and antimicrobial presence use category and timing only.",
        "category_pairs": CATEGORIES, "pressors": PRESSORS, "boluses": FLUIDS,
        "vital_items": {item: sign for item, (sign, _) in vitals.ITEMS.items() if sign in UNITS},
        "vital_limits_inclusive": {sign: vitals.LIMITS[sign] for sign in UNITS},
        "observations": "Use reference/build_vitals.py checks, Fahrenheit conversion and error exclusion. "
                        "Median at a shared chart time across accepted sources, then median across times "
                        "in each window. Require at least one observation in each component of a change.",
        "event_windows": "Relative to first recorded start, not admission. Baseline chart time [-2,0) h "
                         "clipped at anchor, saved before event. Post-event windows must fit in [0,24) h. "
                         "Pressor/bolus follow-up saved at or after start. Early antimicrobial observations "
                         "saved in [0,4) h, later ones saved from +4 h until landmark.",
        "missing": "Blank means no qualifying records, insufficient time or absent measurement. "
                   "No interpolation, presumed normality or coding absent treatment as zero.",
        "limitations": [
            "First visible record may be a rate change, a restart or a corrected entry. No future end, "
            "final status, cancellation reason, delivered rate, amount or total dose is read. Rewritten "
            "or undelivered entries may remain. A documented setting is not verified delivery.",
            "These are in-window records. An antimicrobial stored before anchor can define the underlying "
            "cohort yet be absent here. A start at anchor has no usable baseline.",
            "Higher monitoring frequency, severity, multiple concurrent treatments and regression to "
            "the mean can explain apparent response. A bolus designation does not prove a fluid challenge.",
            "Short windows and early anchor clipping select for sufficient monitoring. Vital changes "
            "after antimicrobials do not establish drug efficacy, pathogen coverage or susceptibility.",
            "Original norepinephrine settings can contain entry errors. Median and log transform attenuate "
            "extreme values without assuring valid doses. Different pressors are not pooled as equivalent.",
        ],
        "dictionary_source": "https://mimic.mit.edu/docs/iii/tables/inputevents_mv.html",
        "counts_by_type": counts,
        "n_stays_with_any_paired_change": int(out[deltas].notna().any(axis=1).sum()),
        "change_features": deltas, "non_missing": out.count().to_dict(),
        "coverage_pct": (out.notna().mean() * 100).round(2).to_dict(), "features": definitions,
    }


def save_new(path, write):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent) as tmp:
        write(tmp)
        tmp.flush()
        os.link(tmp.name, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--private-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, default=Path(__file__).resolve().parent / "results/response.json")
    args = parser.parse_args()
    os.umask(0o077)
    if args.private_dir.resolve().is_relative_to(Path(__file__).resolve().parent):
        parser.error("Keep private records outside the release package.")
    dest = args.private_dir / "four/response.csv"
    if dest.exists() or args.report.exists() or args.report.resolve() == dest.resolve():
        parser.error("Choose fresh, distinct destinations.")
    check_directory(args.data_dir)
    anchor = anchors(args.private_dir / "stays.csv")
    raw = input_records(args.data_dir, anchor)
    chart = observations(args.data_dir, args.private_dir / "vital_cache", anchor)
    out, definitions, counts = features(anchor.index, raw, chart)
    meta = report(out, definitions, counts)
    save_new(dest, lambda f: out.to_csv(f, index_label="stay_id"))
    save_new(args.report, lambda f: json.dump(meta, f, indent=2, allow_nan=False))
    print(json.dumps({"n_stays": len(out), "n_features": len(out.columns), "counts_by_type": counts,
                      "non_missing": meta["non_missing"]}, indent=2))


if __name__ == "__main__":
    main()
