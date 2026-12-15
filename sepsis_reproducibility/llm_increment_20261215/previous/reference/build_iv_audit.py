"""Audit the end time of the first qualifying IV administration in a fixed cohort.

This is a sensitivity flag for existing cohort members. It does not re-anchor
the episode or attempt to recover admissions excluded by retrospective order
status. The output is private and must not be included with aggregate reports.
"""
from __future__ import annotations

import argparse
import csv
import math
import os
from collections import Counter
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from build_mimic import DAY, get_stays, records, timestamp


def audit(source, cohort):
    stays = get_stays(source, Counter())
    earliest, ends = {}, {}
    cols = ("subject_id hadm_id icustay_id starttime endtime storetime amount ordercategoryname "
            "ordercomponenttypedescription statusdescription cancelreason")
    for s, a, stay, start, end, stored, amount, cat, role, status, cancel in records(source, "inputevents_mv", cols):
        if stay not in cohort or cat != "08-Antibiotics (IV)" or role != "Main order parameter":
            continue
        if status != "FinishedRunning" or cancel not in ("0", "") or not amount or not start or not end:
            continue
        dose = float(amount)
        if not math.isfinite(dose) or dose <= 0:
            continue
        subject, admission, enter, leave = stays[stay][:4]
        start, end = timestamp(start), timestamp(end)
        if (s, a) != (subject, admission) or not enter <= start < leave or end <= start:
            continue
        # Match build_mimic.first_iv exactly, retaining ties for boundary checks.
        key = (start, timestamp(stored) or datetime.max)
        if stay not in earliest or key < earliest[stay]:
            earliest[stay], ends[stay] = key, {end}
        elif key == earliest[stay]:
            ends[stay].add(end)
    if earliest.keys() != cohort.keys():
        raise ValueError("Missing a qualifying IV administration for a cohort member.")
    rows, counts = [], Counter(before=0, equal=0, after=0)
    for stay, (patient, anchor) in cohort.items():
        start, stored = earliest[stay]
        cutoff = anchor + DAY
        if patient != stays[stay][0] or not anchor <= start < cutoff or stored >= cutoff:
            raise ValueError("The source does not match the selected cohort or the landmark.")
        # If tied records disagree on whether the dose finished, avoid an arbitrary choice.
        if len({end < cutoff for end in ends[stay]}) > 1:
            raise ValueError("Tied first IV administrations disagree on completion status.")
        end = min(ends[stay])
        counts["before" if end < cutoff else "equal" if end == cutoff else "after"] += 1
        rows.append((stay, int(end < cutoff)))
    return rows, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--private-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.private_dir.resolve().is_relative_to(Path(__file__).resolve().parent):
        parser.error("Keep private records outside the code package.")
    path = args.private_dir / "iv_end.csv"
    if path.exists():
        parser.error("Refusing to overwrite the existing private IV audit.")
    cohort = {}
    with (args.private_dir / "stays.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["stay_id"] in cohort or row["snapshot_hour"] != "24":
                raise ValueError("Expected unique stays with a 24-hour landmark.")
            cohort[row["stay_id"]] = (row["patient_id"], timestamp(row["anchor_time"]))
    if not cohort:
        parser.error("Empty private cohort.")
    rows, counts = audit(args.source, cohort)
    with TemporaryDirectory(dir=args.private_dir) as directory:
        staged = Path(directory) / path.name
        with staged.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("stay_id", "finished_before_24"))
            writer.writerows(rows)
        staged.chmod(0o600)
        os.link(staged, path)
    print("First IV end time relative to the landmark", dict(counts))


if __name__ == "__main__":
    main()
