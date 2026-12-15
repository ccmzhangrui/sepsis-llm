"""AmsterdamUMCdb adaptation of a 24-hour suspected-infection landmark.

Only admissions, drugitems and procedureorderitems are needed. An order for a
blood culture is not a specimen. The endpoint is death on the index ICU stay,
using the ICU exit clock. Hospital-wide outcomes are not established here.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import numpy as np
import pandas as pd

HOUR = 3_600_000
DAY = 24 * HOUR
AGE = {"18-39": 28.5, "40-49": 44.5, "50-59": 54.5, "60-69": 64.5, "70-79": 74.5, "80+": 85.0}
SURGICAL = {"Cardiochirurgie", "Neurochirurgie", "Vaatchirurgie", "Heelkunde Gastro-enterologie",
            "Heelkunde Oncologie", "Heelkunde Longen/Oncologie", "Orthopedie",
            "Plastische chirurgie", "Urologie", "Mondheelkunde", "Oogheelkunde",
            "Keel, Neus & Oorarts", "Gynaecologie"}
NON_SPECIFIC = {7504: "unspecified", 8375: "immunoglobulin", 9602: "tetanus immunoglobulin",
                16367: "research drug/placebo", 16368: "research drug/placebo",
                9047: "chloramphenicol formulation, route uncertain"}


def load(root):
    adm = pd.read_csv(root/"admissions.csv", encoding="latin1", usecols=(
        "patientid admissionid location admittedat dischargedat destination admissionyeargroup "
        "agegroup urgency specialty dateofdeath").split()).set_index("admissionid")
    if not adm.index.is_unique or adm.patientid.isna().any():
        raise ValueError("Invalid admission identifiers.")
    cols = "admissionid ordercategoryid ordercategory itemid isconditional action start dose".split()
    batches = []
    for d in pd.read_csv(root/"drugitems.csv", encoding="latin1", usecols=cols, chunksize=250_000):
        inject = d.ordercategoryid.eq(15) & d.ordercategory.eq("Injecties Antimicrobiele middelen")
        batches.append(d.loc[inject].copy())
    drugs = pd.concat(batches, ignore_index=True)
    orders = pd.read_csv(root/"procedureorderitems.csv", encoding="latin1",
                         usecols=["admissionid","itemid","item","registeredat"])
    blood = orders.loc[orders.itemid.eq(9189)].copy()
    if not len(blood) or not blood["item"].eq("Bloedkweken afnemen").all() or drugs.empty:
        raise ValueError("Recheck Dutch source codes.")
    return adm, drugs, blood


def build(adm, drugs, blood, locations):
    flow = {"all_admissions": len(adm)}
    a = adm.loc[adm.location.isin(locations) & adm.agegroup.isin(AGE)
                & (adm.dischargedat > adm.admittedat)].copy()
    flow["adult_with_valid_unit_times"] = len(a)
    d = drugs.join(a[["admittedat","dischargedat","urgency","specialty"]], on="admissionid", how="inner")
    d = d.loc[d.start.ge(d.admittedat) & d.start.lt(d.dischargedat)
              & d.action.eq("Nieuwe toediening") & d.isconditional.eq(0)
              & d.dose.gt(0) & np.isfinite(d.dose)].copy()
    flow["injectable_antimicrobial_record"] = int(d.admissionid.nunique())
    elapsed = d.start - d.admittedat
    reasons = {
        "unknown_or_non_specific": d.itemid.isin(NON_SPECIFIC),
        "cefazolin": d.itemid.eq(9152),
        "cefotaxime_first_96h": d.itemid.eq(6919) & elapsed.lt(4 * DAY),
        "cardiac_surgery_vancomycin": d.itemid.eq(7064) & d.specialty.eq("Cardiochirurgie"),
        "erythromycin_all": d.itemid.eq(7208),
        "elective_surgical_service_first_24h": (d.urgency.eq(0) & d.specialty.isin(SURGICAL)
                                                   & elapsed.lt(DAY)),
    }
    excluded = pd.DataFrame(reasons)
    flow["excluded_drug_rows_by_reason_overlapping"] = {c:int(v.sum()) for c,v in reasons.items()}
    first = d.loc[~excluded.any(axis=1)].groupby("admissionid").start.min().rename("abx")
    flow["first_qualifying_antimicrobial"] = len(first)
    b = blood.join(a[["admittedat","dischargedat"]], on="admissionid",how="inner")
    b = b.loc[b.registeredat.ge(b.admittedat) & b.registeredat.lt(b.dischargedat)]
    flow["blood_order_in_unit_independent_of_drug"] = int(b.admissionid.nunique())
    pair = b.join(first,on="admissionid",how="inner")
    pair = pair.loc[pair.registeredat.ge(pair.abx - 3 * DAY) & pair.registeredat.le(pair.abx + DAY)].copy()
    flow["same_admission_initial_pair_window"] = int(pair.admissionid.nunique())
    pair["anchor_ms"] = pair[["abx","registeredat"]].min(axis=1)
    pair = pair.loc[pair[["abx","registeredat"]].max(axis=1).lt(pair.anchor_ms + DAY)]
    pair = pair.sort_values(["admissionid","anchor_ms","registeredat"]).drop_duplicates("admissionid")
    flow["both_event_clocks_before_24h"] = len(pair)
    chosen = a.join(pair.set_index("admissionid")[["anchor_ms","registeredat","abx"]],how="inner")
    chosen["landmark"] = chosen.anchor_ms + DAY
    chosen["horizon"] = chosen.landmark + 7*DAY
    chosen = chosen.loc[chosen.dischargedat.gt(chosen.landmark)].copy()
    flow["still_in_unit_at_24h_by_exit_clock"] = len(chosen)
    chosen = (chosen.reset_index().sort_values(["patientid","anchor_ms","admissionid"])
              .drop_duplicates("patientid").copy())
    flow["first_eligible_per_patient"] = len(chosen)
    # No destination before the horizon leaves the endpoint unknown. Do not
    # replace such a first admission by a subsequent one with a known status.
    unknown = chosen.destination.isna() & chosen.dischargedat.le(chosen.horizon)
    flow["unknown_destination_at_or_before_horizon"] = int(unknown.sum())
    chosen = chosen.loc[~unknown].copy()
    died = chosen.destination.eq("Overleden")
    event = died & chosen.dischargedat.le(chosen.horizon)
    chosen["death_7d"] = event.astype(int)
    chosen["age"] = chosen.agegroup.map(AGE)
    chosen["anchor_ms"] = chosen.anchor_ms.astype("int64")
    chosen = chosen.rename(columns={"admissionid":"stay_id","patientid":"patient_id","admissionyeargroup":"era"})
    if not ((chosen.admittedat <= chosen.anchor_ms) & (chosen.anchor_ms <= chosen.abx)
            & (chosen.anchor_ms <= chosen.registeredat) & (chosen.abx < chosen.landmark)
            & (chosen.registeredat < chosen.landmark) & (chosen.landmark < chosen.dischargedat)).all():
        raise ValueError("Out-of-window event.")
    if chosen.empty or not chosen.patient_id.is_unique or not chosen.stay_id.is_unique:
        raise ValueError("Expected one stay per patient.")
    flow.update(analysis_n=len(chosen), icu_exit_deaths=int(event.sum()),
                discharge_alive_by_horizon=int((~died & chosen.dischargedat.le(chosen.horizon)).sum()),
                remaining_in_unit_at_horizon=int(chosen.dischargedat.gt(chosen.horizon).sum()),
                drug_at_anchor=int(chosen.abx.eq(chosen.anchor_ms).sum()),
                order_before_drug=int(chosen.registeredat.lt(chosen.abx).sum()))
    flow["era"] = {str(e):{"n":len(g),"deaths":int(g.death_7d.sum())}
                   for e,g in chosen.groupby("era")}
    # These fields describe agreement only. They never select admissions or supply features.
    recorded = chosen.dateofdeath.gt(chosen.landmark) & chosen.dateofdeath.le(chosen.horizon)
    flow["date_of_death_audit"] = {
        "recorded_date_in_window_any_destination":int(recorded.sum()),
        "overleden_with_exit_and_recorded_date_both_in_window":int((event & recorded).sum()),
        "icu_exit_events_missing_recorded_date":int((event & chosen.dateofdeath.isna()).sum()),
        "icu_exit_events_date_at_or_before_landmark":int((event & chosen.dateofdeath.le(chosen.landmark)).sum()),
        "non_overleden_with_date_in_window":int((recorded & ~died).sum()),
    }
    out = chosen[["stay_id","patient_id","age","anchor_ms","death_7d","era"]].copy()
    if out.isna().any().any():
        raise ValueError("Unexpected missing cohort field.")
    return out, flow


def save(path, write):
    path.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
    with NamedTemporaryFile(mode="w",encoding="utf8",dir=path.parent) as f:
        write(f)
        f.flush()
        os.link(f.name,path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--report",type=Path,default=Path(__file__).resolve().parents[1]/"results/ams_flow.json")
    args=parser.parse_args()
    os.umask(0o077)
    if args.output.resolve().is_relative_to(Path(__file__).resolve().parents[1]):
        parser.error("Keep individual data outside the release.")
    if args.output.exists() or args.report.exists() or args.output.resolve()==args.report.resolve():
        parser.error("Choose fresh distinct paths.")
    tables=load(args.data_dir)
    cohort, counts=build(*tables,locations=["IC"])
    _,mixed=build(*tables,locations=["IC","IC&MC","MC&IC"])
    report={
        "scope":"AmsterdamUMCdb, IC-only stays. Mixed ICU/medium care locations lack unit-specific clocks. "
                "Expanded locations are descriptive sensitivity counts only.",
        "counts":counts, "including_mixed_unit_stays":mixed,
        "age_midpoints":AGE, "age_note":"80+ is represented by 85 as an approximation.",
        "times":"Use the original patient-relative milliseconds. Within [admittedat,dischargedat), pair the first "
                "eligible injection with a 9189 Bloedkweken afnemen order by registeredat. If drug first, "
                "order within 24 h. If order first, drug within 72 h. Use the earliest qualifying pair, requiring "
                "both times strictly before the earlier event plus 24 h, so the actual separation is <24 h. "
                "Require exit strictly after the landmark and take the first eligible stay per person.",
        "drug":"Order category 15 Injecties Antimicrobiele middelen, Nieuwe toediening, nonconditional, positive "
               "finite dose. Do not use a stop time, cumulative administered quantity or future course length. "
               "Injection category proxies IV. Start proxies availability, as drugitems has no entry clock. "
               "A blood culture order is not a confirmed collection or culture result.",
        "filters":"To reduce prophylactic exposure exclude cefazolin 9152, cefotaxime 6919 within 96 h, "
                  "vancomycin 7064 on cardiac surgery service, all erythromycin 7208 because low-dose prokinetic "
                  "use cannot reliably be separated, and injections in the first 24 h for urgency=0 surgical "
                  "services. These are local adaptations using admission specialty as a proxy, not proven indications.",
        "other_excluded_items":NON_SPECIFIC,"surgery_proxy":sorted(SURGICAL),
        "filter_reference":"https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0304133",
        "endpoint":"Destination Overleden and ICU exit within (anchor +24 h, anchor +192 h]. Use dischargedat as "
                   "a proxy clock, not the exact time of death. Earlier live exit is a non-event. Exclude missing "
                   "destination on exit through the horizon. Date of death is date-level and can predate the "
                   "landmark despite later ICU exit. It is used only for an aggregate timing audit. Hospital deaths "
                   "after ICU discharge are not captured. This is not the MIMIC-III in-hospital endpoint.",
    }
    save(args.output,lambda f:cohort.to_csv(f,index=False))
    save(args.report,lambda f:json.dump(report,f,indent=2,allow_nan=False))
    print(json.dumps(counts,indent=2),flush=True)


if __name__=="__main__":
    main()
