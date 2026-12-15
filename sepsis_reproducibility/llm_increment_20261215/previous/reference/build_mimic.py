"""Build a private MIMIC-III MetaVision text pilot and release only its aggregate flow.

The paired exposure uses a documented IV antimicrobial administration and a
time-stamped blood culture specimen. Specimen collection time proxies the
availability of the sampling event. No organism or final result enters the model.
The endpoint is in-hospital death within seven days after the 24-hour landmark.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

HOUR = timedelta(hours=1)
DAY = timedelta(days=1)
CATEGORIES = {"Physician", "Consult", "Nursing", "Nursing/other", "Respiratory"}
COLUMNS = ("stay_id", "patient_id", "age", "anchor_time", "snapshot_hour", "death_7d")


def timestamp(raw):
    if not raw:
        return None
    # The local export has unpadded YYYY/M/D and the usual release uses YYYY-MM-DD.
    return datetime(*map(int, raw.replace("/", " ").replace("-", " ").replace(":", " ").split()))


def records(source, stem, columns):
    path = source / (stem + ".csv")
    if not path.is_file():
        path = source / (stem.upper() + ".csv")
    with path.open(encoding="utf-8-sig", errors="replace", newline="") as stream:
        reader = csv.reader(stream)
        names = [key.lower() for key in next(reader)]
        indices = [names.index(key) for key in columns.split()]
        for record in reader:
            if record:
                yield tuple(record[i] for i in indices)


def get_stays(source, flow):
    dob = {s: timestamp(d) for s, d in records(source, "patients", "subject_id dob")}
    adm = {}
    for s, a, discharge, death, flag in records(
        source, "admissions", "subject_id hadm_id dischtime deathtime hospital_expire_flag"
    ):
        if discharge and ((flag == "1" and death) or (flag == "0" and not death)):
            adm[s, a] = timestamp(discharge), timestamp(death)
    stays = {}
    for s, a, stay, system, start, end in records(
        source, "icustays", "subject_id hadm_id icustay_id dbsource intime outtime"
    ):
        flow["all_icu_stays"] += 1
        if system.lower() != "metavision":
            continue
        flow["metavision_only"] += 1
        if not start or not end or not dob.get(s) or (s, a) not in adm:
            continue
        enter, leave = timestamp(start), timestamp(end)
        age = enter.year - dob[s].year - ((enter.month, enter.day) < (dob[s].month, dob[s].day))
        if age >= 18 and leave > enter:
            stays[stay] = (s, a, enter, leave, min(age, 90), *adm[s, a])
    flow["adult_with_times_and_outcome_fields"] = len(stays)
    return stays


def first_iv(source, stays, flow):
    first = {}
    cols = ("subject_id hadm_id icustay_id starttime endtime storetime amount ordercategoryname "
            "ordercomponenttypedescription statusdescription cancelreason")
    for s, a, stay, start, end, stored, amount, cat, role, status, cancel in records(source, "inputevents_mv", cols):
        if stay not in stays or cat != "08-Antibiotics (IV)" or role != "Main order parameter":
            continue
        if status != "FinishedRunning" or cancel not in ("0", "") or not amount or not start or not end:
            continue
        dose = float(amount)
        if not math.isfinite(dose) or dose <= 0:
            continue
        subject, admission, enter, leave = stays[stay][:4]
        start = timestamp(start)
        if (s, a) != (subject, admission) or not enter <= start < leave or timestamp(end) <= start:
            continue
        # Preserve the first administration even when its documentation time is unavailable.
        candidate = (start, timestamp(stored) or datetime.max)
        if stay not in first or candidate < first[stay]:
            first[stay] = candidate
    flow["first_valid_iv_in_icu"] = len(first)
    return first


def cohort(source, flow):
    stays = get_stays(source, flow)
    first = first_iv(source, stays, flow)
    specimens = defaultdict(set)
    for s, a, t, kind in records(source, "microbiologyevents", "subject_id hadm_id charttime spec_type_desc"):
        if kind == "BLOOD CULTURE" and t:
            specimens[s, a].add(timestamp(t))
    earliest = {}
    for stay, (abx, stored) in first.items():
        s, a, enter, leave, age, discharged, died = stays[stay]
        cultures = [t for t in specimens[s, a] if enter <= t < leave and abx - 3 * DAY <= t <= abx + DAY]
        if not cultures:
            continue
        flow["blood_culture_in_pair_window"] += 1
        # Both events and drug documentation must precede the landmark. Ties favor earlier samples.
        eligible = [(min(t, abx), t) for t in cultures if max(t, abx, stored) < min(t, abx) + DAY]
        if not eligible:
            continue
        flow["both_events_available_before_24h"] += 1
        anchor, _ = min(eligible)
        cutoff = anchor + DAY
        if leave <= cutoff or discharged <= cutoff or (died is not None and died <= cutoff):
            continue
        flow["alive_in_icu_at_landmark"] += 1
        if s not in earliest or (anchor, stay) < earliest[s][:2]:
            earliest[s] = (anchor, stay, a, age, discharged, died)
    rows, windows = [], {}
    for s, (anchor, stay, a, age, discharged, died) in sorted(earliest.items()):
        cutoff = anchor + DAY
        event = int(died is not None and cutoff < died <= cutoff + 7 * DAY)
        flow["death_7d_in_hospital"] += event
        flow["live_discharge_before_7d"] += int(died is None and discharged < cutoff + 7 * DAY)
        rows.append((stay, s, age, anchor.isoformat(sep=" "), 24, event))
        windows[s, a] = (stay, anchor, cutoff)
    flow["first_eligible_per_patient"] = len(rows)
    if not rows:
        raise ValueError("Cohort is empty. Check timestamps, labels and table versions.")
    return rows, windows


def extract_notes(source, windows, path, flow):
    used, categories = set(), Counter()
    cols = "row_id subject_id hadm_id charttime storetime category iserror text"
    with path.open("x", encoding="utf-8") as sink:
        for note, s, a, when, stored, category, error, text in records(source, "noteevents", cols):
            if (s, a) not in windows or category.strip() not in CATEGORIES or error not in ("", "0"):
                continue
            stay, anchor, cutoff = windows[s, a]
            at, available = timestamp(when), timestamp(stored)
            if at is None or not anchor <= at < cutoff or not text.strip():
                continue
            if available is None or available < at:
                flow["notes_without_valid_storage_time"] += 1
                continue
            if available >= cutoff:
                flow["notes_stored_too_late"] += 1
                continue
            payload = {"stay_id": stay, "note_id": note, "observed_hour": (at - anchor) / HOUR,
                       "available_hour": (available - anchor) / HOUR, "text": text}
            sink.write(json.dumps(payload, ensure_ascii=False) + "\n")
            used.add(stay)
            categories[category.strip()] += 1
    flow["stays_with_eligible_note"] = len(used)
    flow["stays_without_eligible_note"] = len(windows) - len(used)
    flow["eligible_notes"] = sum(categories.values())
    return dict(categories)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--private-dir", type=Path, required=True)
    parser.add_argument("--flow", type=Path, required=True)
    args = parser.parse_args()
    csv.field_size_limit(50_000_000)
    if args.private_dir.resolve().is_relative_to(Path(__file__).resolve().parent):
        parser.error("Keep private records outside the code package.")
    args.private_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    args.flow.parent.mkdir(parents=True, exist_ok=True)
    files = [args.private_dir / "stays.csv", args.private_dir / "notes.jsonl", args.flow]
    if any(p.exists() for p in files):
        parser.error("Choose fresh destinations to avoid overwriting an existing run.")
    flow = Counter()
    with TemporaryDirectory(dir=args.private_dir) as temp:
        stage = Path(temp)
        stays, windows = cohort(args.source, flow)
        print("Eligible stays", len(stays), flush=True)
        with (stage / "stays.csv").open("x", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(COLUMNS)
            writer.writerows(stays)
        categories = extract_notes(args.source, windows, stage / "notes.jsonl", flow)
        report = {"cohort": "MIMIC-III MetaVision, first eligible ICU stay per adult",
                  "anchor": "Earlier of first IV antimicrobial and earliest qualifying timed blood specimen within ICU",
                  "availability": "Blood specimen collection proxies availability of sampling. No culture result used.",
                  "endpoint": "In-hospital death in (24,192] hours. Earlier live discharge counts as no in-hospital death.",
                  "counts": dict(flow), "eligible_note_counts_by_type": categories}
        (stage / args.flow.name).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        created = []
        try:
            for destination in files:
                origin = stage / destination.name
                origin.chmod(0o600)
                os.link(origin, destination)
                created.append(destination)
        except OSError:
            for destination in created:
                destination.unlink()
            raise
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
