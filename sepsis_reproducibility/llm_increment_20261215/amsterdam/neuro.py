"""Audit AmsterdamUMCdb text fields and harmonize serial bedside GCS components.

The input cohort contributes only stay_id and anchor_ms. No outcome is read.
All row-level output stays private. Laboratory source is a specimen flag, not a
clinical note or an outcome. Data dictionary checks use the supplied export.
"""
from collections import Counter
import argparse
import json
import os
from pathlib import Path
import tempfile

import pandas as pd


HOUR = 3_600_000
DAY = 24 * HOUR
SOURCE = Path.home() / "Documents/sofa2.0/AmsterdamUBD"
PRIVATE = Path("work/sepsis_agent_lab/private/amsterdam")
REPORT = Path(__file__).resolve().parents[1] / "results/ams_text.json"
GCS = {
    6732: ("eye", "Actief openen van de ogen", {
        1: ("Spontane reactie", 4), 2: ("Reactie op verbale prikkel", 3),
        3: ("Reactie op pijnprikkel", 2), 4: ("Geen reactie", 1)}),
    6734: ("motor", "Beste motore reactie van de armen", {
        1: ("Volgt verbale commando's op", 6), 2: ("Localiseert pijn", 5),
        3: ("Spastische reactie (terugtrekken)", 4),
        4: ("Decortatie reflex (abnormaal buigen)", 3), 5: ("Strekken", 2),
        6: ("Geen reactie", 1)}),
    6735: ("verbal", "Beste verbale reactie", {
        1: ("Helder en adequaat (communicatie mogelijk)", 5),
        2: ("Verwarde conversatie", 4),
        3: ("Onduidelijke woorden (pogingen tot communicatie, maar onduidelijk)", 3),
        4: ("Onbegrijpelijke geluiden", 2),
        5: ("Geen reactie (geen zichtbare poging tot praten)", 1),
        8: ("Geïntubeerd", None)}),
}
COMMON = ["admissionid", "itemid", "item", "value", "measuredat",
          "registeredat", "updatedat", "islabresult"]


def save(path, writer):
    path.parent.mkdir(exist_ok=True, parents=True, mode=0o700)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf8", dir=path.parent) as f:
        writer(f)
        f.flush()
        os.link(f.name, path)


def clock(data, anchors):
    anchor = data.admissionid.map(anchors)
    t, s, u = data.measuredat, data.registeredat, data.updatedat
    dual = t.ge(anchor) & s.ge(t) & s.lt(anchor + DAY)
    final = dual & u.ge(s) & u.lt(anchor + DAY)
    return dual, final


def specimen_flags(directory, anchors):
    df = pd.read_csv(directory / "freetextitems.csv", usecols=COMMON + ["comment"],
                     encoding="latin-1", keep_default_na=False)
    for col in ["registeredat", "updatedat"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    dual, final = clock(df, anchors)
    audit = {
        "all_rows": len(df), "all_item_types": int(df.itemid.nunique()),
        "all_laboratory_rows": int(df.islabresult.eq(1).sum()),
        "window_dual_rows": int(dual.sum()), "window_final_rows": int(final.sum()),
        "window_final_stays": int(df.loc[final, "admissionid"].nunique()),
        "window_final_laboratory_rows": int((final & df.islabresult.eq(1)).sum()),
        "window_final_nonlab_rows": int((final & ~df.islabresult.eq(1)).sum()),
        "all_max_length_value": int(df.value.str.len().max()),
        "all_max_length_comment": int(df.comment.str.len().max()),
        "all_source_item_rows": int(df.itemid.eq(11646).sum()),
        "all_source_registration_matches_measurement":
            int((df.itemid.eq(11646) & df.registeredat.eq(df.measuredat)).sum()),
    }
    mask = df.itemid.eq(11646) & dual
    subset = df.loc[mask, ["admissionid", "measuredat", "value", "item"]].copy()
    if subset.empty or not subset.item.eq("Afname (bloed)").all():
        raise ValueError("Unexpected specimen item mapping")
    # No post-landmark value is inspected. Any unverifiable row at the same
    # sampled instant blocks arterial assignment, even with another ART. row.
    subset["arterial"] = False
    valid = final & mask
    subset.loc[valid[valid].index, "arterial"] = (
        df.loc[valid, "value"].str.strip().str.upper().eq("ART."))
    agg = (subset.groupby(["admissionid", "measuredat"]).arterial
           .agg(["all", "any"]).reset_index()
           .rename(columns={"admissionid": "stay_id", "measuredat": "t_ms"}))
    agg["arterial"] = agg["all"].astype(int)
    audit["specimen"] = {
        "definition": "Item 11646 Afname (bloed). Same admission and exact measuredat in ms. "
                      "1 only if every matching dual-clock entry has a valid pre-landmark update "
                      "and is ART. after trimming and uppercasing. 0 includes mixed, unverifiable "
                      "and nonarterial entries. A missing join does not establish arterial origin.",
        "dual_rows": len(subset), "final_rows": int(valid.sum()), "unique_times": len(agg),
        "arterial_times": int(agg.arterial.sum()),
        "mixed_or_unverified_times_with_an_arterial_entry": int((agg["any"] & ~agg["all"]).sum()),
        "arterial_stays": int(agg.loc[agg.arterial.eq(1), "stay_id"].nunique()),
    }
    return agg[["stay_id", "t_ms", "arterial"]], audit


def list_scan(directory, anchors):
    counts, item_types, gcs_rows, categories = Counter(), set(), [], set()
    source = pd.read_csv(directory / "listitems.csv", usecols=COMMON + ["valueid"],
                         chunksize=400_000, encoding="latin-1", keep_default_na=False,
                         na_values={"registeredat": [""], "updatedat": [""], "valueid": [""]})
    for df in source:
        counts["all_rows"] += len(df)
        counts["all_with_valueid"] += int(df.valueid.notna().sum())
        item_types.update(df.itemid.unique())
        matched = df.loc[df.admissionid.isin(anchors.index)]
        if matched.empty:
            continue
        dual, final = clock(matched, anchors)
        counts["window_dual_rows"] += int(dual.sum())
        counts["window_final_rows"] += int(final.sum())
        counts["window_final_with_valueid"] += int((final & matched.valueid.notna()).sum())
        # Test that listitems encodes a bounded dictionary, without exporting its text.
        coded = matched.loc[final, ["itemid", "valueid", "value"]].drop_duplicates()
        categories.update(coded.itertuples(index=False, name=None))
        selected = matched.itemid.isin(GCS)
        counts["bedside_gcs_dual_rows"] += int((selected & dual).sum())
        counts["bedside_gcs_final_rows"] += int((selected & final).sum())
        counts["cpap_specific_peep_15142_final_rows"] += int((matched.itemid.eq(15142) & final).sum())
        counts["vent_mode_12290_final_rows"] += int((matched.itemid.eq(12290) & final).sum())
        if (selected & final).any():
            gcs_rows.append(matched.loc[selected & final].copy())
    counts["all_item_types"] = len(item_types)
    counts["window_final_item_value_codes"] = len({(i, v) for i, v, _ in categories})
    counts["window_final_item_value_labels"] = len(categories)
    if not gcs_rows:
        raise ValueError("No qualifying bedside GCS")
    source_frame = pd.concat(gcs_rows, ignore_index=True)
    return source_frame, dict(counts)


def encode_gcs(data, anchors):
    out = pd.DataFrame(index=anchors.index)
    mapping = {}
    for itemid, (name, item, labels) in GCS.items():
        d = data.loc[data.itemid.eq(itemid)].copy()
        expected = d.valueid.map({k: label for k, (label, _) in labels.items()})
        if not d.item.eq(item).all() or not expected.eq(d.value).all():
            raise ValueError(f"Unexpected GCS dictionary for {itemid}")
        d["x"] = d.valueid.map({k: score for k, (_, score) in labels.items()})
        mapping[name] = {"itemid": itemid, "item": item, "valueid_label_score": labels,
                         "rows": len(d), "untestable": int(d.x.isna().sum()),
                         "valid_rows": int(d.x.notna().sum())}
        d = d.dropna(subset=["x"])
        d["hour"] = ((d.measuredat - d.admissionid.map(anchors)) // HOUR).astype(int)
        if not d.hour.between(0, 23).all():
            raise ValueError("Elapsed hour outside study window")
        hourly = d.groupby(["admissionid", "hour"]).x.median()
        late = hourly.index.get_level_values("hour") >= 12
        before = hourly[~late].groupby(level=0).median()
        after = hourly[late].groupby(level=0).median()
        out[f"mv_gcs_{name}_late"] = after
        out[f"mv_gcs_{name}_delta"] = after - before
        out[f"mv_gcs_{name}_min"] = hourly.groupby(level=0).min()
    return out, mapping


def run(directory, stays, neuro, arterial, report):
    if len({p.resolve() for p in [neuro, arterial, report]}) < 3 or any(
            p.exists() for p in [neuro, arterial, report]):
        raise FileExistsError("Use three separate new output paths")
    anchors = pd.read_csv(stays, usecols=["stay_id", "anchor_ms"], dtype="int64").set_index("stay_id").anchor_ms
    if anchors.empty or not anchors.index.is_unique:
        raise ValueError("Expected one anchor per unique admissionid")
    blood, free = specimen_flags(directory, anchors)
    save(arterial, lambda f: blood.to_csv(f, index=False))
    print("Blood source:", free["specimen"], flush=True)
    rows, categories = list_scan(directory, anchors)
    features, mapping = encode_gcs(rows, anchors)
    audit = {
        "n_stays": len(anchors),
        "window": "Anchor <= measuredat <= registeredat < anchor + 24 h. For retained values "
                  "also require registeredat <= updatedat < anchor + 24 h. Source times in ms.",
        "freetextitems": free, "listitems": categories,
        "interpretation": "The supplied freetextitems are laboratory entries. Listitems are coded "
                          "observations. No longitudinal ICU narrative equivalent to the MIMIC note "
                          "input was identified. Neither field was converted into synthetic progress notes.",
        "gcs_definition": "Serial bedside components only. No admission scoring forms, retrospective "
                          "24 h summaries, sedation correction or combined total. Intubated verbal "
                          "code 8 is untestable and remains missing. Median within each elapsed hour. "
                          "Late is the median of observed hourly medians in [12,24), delta subtracts "
                          "the corresponding median in [0,12), min is the lowest hourly median in [0,24).",
        "gcs_mapping": mapping, "non_missing": features.count().to_dict(),
        "respiratory": "Ventilator modes are categories, not pressure values. CPAP-specific 15142 "
                       "was not pooled with quantitative PEEP from numericitems.",
    }
    save(neuro, lambda f: features.to_csv(f, index_label="stay_id"))
    save(report, lambda f: json.dump(audit, f, ensure_ascii=False, allow_nan=False, indent=2))
    print("Text fields:", free, categories, flush=True)
    print("GCS coverage:", audit["non_missing"], flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name, default in [("directory", SOURCE), ("stays", PRIVATE / "stays.csv"),
                          ("neuro", PRIVATE / "neuro.csv"), ("arterial", PRIVATE / "arterial.csv"),
                          ("report", REPORT)]:
        parser.add_argument("--" + name, type=Path, default=default)
    run(**vars(parser.parse_args()))
