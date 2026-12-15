"""Build a research comparator from MIMIC-III MetaVision vital signs.

Pass --data-dir, --stays and --output. This export has 17 item-partitioned
CHARTEVENTS files. Restrict the scan to partitions 12, 13, 15 and 16 for
this layout, or pass --charts with one or more files for a different export.
A private, optional --cache-dir contains only study numeric items, timestamps
and ICU stay keys. Do not distribute the cache or patient-level outputs.
"""
import argparse
import csv
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
import pandas as pd


# Only measured and total RR are eligible. Exclude ventilator settings,
# spontaneous-only RR, alarm limits, and retrospective APACHE summaries.
ITEMS = {
    220052: ("map", "Arterial Blood Pressure mean"),
    225312: ("map", "ART BP mean"),
    220181: ("map", "Non Invasive Blood Pressure mean"),
    220045: ("hr", "Heart Rate"),
    220210: ("rr", "Respiratory Rate"),
    224690: ("rr", "Respiratory Rate (Total)"),
    220277: ("spo2", "O2 saturation pulseoxymetry"),
    223761: ("temp_c", "Temperature Fahrenheit"),
    223762: ("temp_c", "Temperature Celsius"),
}
# Analysis filters are inclusive and apply after converting Fahrenheit.
LIMITS = {"map": (20, 180), "hr": (20, 300), "rr": (3, 100),
          "spo2": (40, 100), "temp_c": (25, 45)}
EXTREMES = {"map": "min", "spo2": "min", "hr": "max", "rr": "max", "temp_c": "max"}
COLUMNS = ["icustay_id", "itemid", "charttime", "storetime", "valuenum", "error"]
CACHE_LIMIT = 900_000_000
CHUNK = 300_000
HOUR = 3600
WINDOW = 24 * HOUR


def check_dictionary(directory):
    with (directory / "d_items.csv").open(encoding="latin-1", newline="") as raw:
        entries = {int(row["itemid"]): row for row in csv.DictReader(raw)}
    for item, (_, label) in ITEMS.items():
        row = entries[item]
        if (row["dbsource"].lower() != "metavision" or row["linksto"].lower() != "chartevents"
                or row["label"].strip().casefold() != label.casefold()):
            raise ValueError(f"Check the local dictionary mapping for item {item}")


def chart_paths(directory):
    shards = [directory / f"chartevents_{n}.csv.clean" for n in (12, 13, 15, 16)]
    if all(path.exists() for path in shards):
        return shards
    return [directory / "chartevents.csv"]


def read_chunks(path):
    # rg accelerates the local quoted numeric export. Always check the parsed
    # item again, as a numeric code could occur in another column.
    with path.open(encoding="latin-1", newline="") as handle:
        names = [field.lower() for field in next(csv.reader(handle))]
    rg = shutil.which("rg")
    if not rg:
        yield from pd.read_csv(path, header=0, names=names, encoding="latin-1",
                               usecols=COLUMNS, chunksize=CHUNK)
        return
    codes = "|".join(str(item) for item in ITEMS)
    pattern = rf',"?({codes})"?,'
    cmd = [rg, "--no-config", "--text", "--no-filename", "--no-line-number",
           "--color", "never", pattern, str(path)]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as scan:
        try:
            if scan.stdout.peek(1):
                yield from pd.read_csv(scan.stdout, header=None, names=names, encoding="latin-1",
                                       usecols=COLUMNS, chunksize=CHUNK)
        finally:
            scan.stdout.close()
        if scan.wait() not in (0, 1):
            raise RuntimeError(f"Chart scan failed for {path.name}")


def normalize(raw):
    code = pd.to_numeric(raw.itemid, errors="coerce")
    flagged = pd.to_numeric(raw.error, errors="coerce").eq(1)
    data = raw.loc[code.isin(ITEMS) & ~flagged].copy()
    for key in ("icustay_id", "itemid", "valuenum"):
        data[key] = pd.to_numeric(data[key], errors="coerce")
    data["valuenum"] = data.valuenum.astype(float)
    for key in ("charttime", "storetime"):
        data[key] = pd.to_datetime(data[key], errors="coerce", format="mixed")
    data = data.dropna(subset=["icustay_id", "valuenum", "charttime", "storetime"])
    fahrenheit = data.itemid.eq(223761)
    data.loc[fahrenheit, "valuenum"] = (data.loc[fahrenheit, "valuenum"] - 32) / 1.8
    valid = np.zeros(len(data), dtype=bool)
    for item, (name, _) in ITEMS.items():
        valid |= (data.itemid.eq(item) & data.valuenum.between(*LIMITS[name])).to_numpy()
    data = data.loc[valid]
    # MIMIC-III chart and store timestamps have second resolution.
    return np.rec.fromarrays(
        [data.icustay_id.to_numpy(), data.itemid.to_numpy(),
         data.charttime.to_numpy("datetime64[s]").astype("int64"),
         data.storetime.to_numpy("datetime64[s]").astype("int64"), data.valuenum.to_numpy()],
        names=["stay_id", "itemid", "chart", "stored", "value"],
        formats=["i4", "i4", "i8", "i8", "f8"],
    )


def events(path, cache_dir):
    if cache_dir is None:
        for raw in read_chunks(path):
            yield normalize(raw)
        return
    stamp = (path.resolve(), path.stat().st_size, path.stat().st_mtime_ns,
             ITEMS, LIMITS, "vitals-v2")
    key = hashlib.sha256(repr(stamp).encode()).hexdigest()[:20]
    target = cache_dir / key
    if target.is_dir():
        for part in sorted(target.glob("*.npy")):
            yield np.load(part, allow_pickle=False)
        return
    used = sum(p.stat().st_size for p in cache_dir.rglob("*.npy"))
    with tempfile.TemporaryDirectory(dir=cache_dir) as temp:
        folder = Path(temp)
        complete = True
        for index, chunk in enumerate(read_chunks(path)):
            values = normalize(chunk)
            used += values.nbytes + 512
            if used <= CACHE_LIMIT:
                np.save(folder / f"{index:05d}.npy", values, allow_pickle=False)
            else:
                complete = False
            yield values
        if complete:
            folder.rename(target)


def collect(paths, cache_dir, anchors):
    selected = []
    for path in paths:
        n_rows = 0
        for values in events(path, cache_dir):
            n_rows += len(values)
            if anchors is None or not len(values):
                continue
            chart = pd.DataFrame(values)
            start = chart.stay_id.map(anchors)
            chart_delta = chart.chart - start
            stored_delta = chart.stored - start
            take = (chart_delta.between(0, WINDOW, inclusive="left") &
                    stored_delta.between(0, WINDOW, inclusive="left"))
            if take.any():
                subset = chart.loc[take, ["stay_id", "itemid", "value"]].copy()
                subset["hour"] = (chart_delta[take] // HOUR).astype("int8")
                selected.append(subset)
        print(f"{path.name}: {n_rows:,} eligible numeric records before anchoring", flush=True)
    if not selected:
        return pd.DataFrame(columns=["stay_id", "itemid", "value", "hour"])
    return pd.concat(selected, ignore_index=True)


def aggregate(raw, stays):
    out = pd.DataFrame(index=stays.index)
    # Pool valid observations from either MAP stream. For RR pool measured
    # and total rate. Each eligible hour contributes once per vital sign.
    raw["sign"] = raw.itemid.map({code: name for code, (name, _) in ITEMS.items()})
    hourly = raw.groupby(["stay_id", "sign", "hour"], sort=False).value.median().reset_index()
    for name in LIMITS:
        late = hourly.loc[hourly.sign.eq(name) & hourly.hour.ge(18)].groupby("stay_id").value
        out[f"{name}_median_6h"] = late.median().where(late.count().ge(2))
    for name, statistic in EXTREMES.items():
        by_stay = hourly.loc[hourly.sign.eq(name)].groupby("stay_id").value
        out[f"{name}_{statistic}_24h"] = by_stay.agg(statistic)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--charts", type=Path, nargs="+")
    parser.add_argument("--stays", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--cache-only", action="store_true")
    args = parser.parse_args()
    if args.cache_only and not args.cache_dir:
        parser.error("--cache-only requires --cache-dir")
    if not args.cache_only and not (args.stays and args.output):
        parser.error("Provide --stays and --output")
    os.umask(0o077)
    check_dictionary(args.data_dir)
    if args.cache_dir:
        args.cache_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    paths = args.charts or chart_paths(args.data_dir)
    if args.cache_only:
        collect(paths, args.cache_dir, None)
        return
    stays = pd.read_csv(args.stays, usecols=["stay_id", "anchor_time"],
                        dtype={"stay_id": "int64"}).set_index("stay_id")
    if not stays.index.is_unique:
        raise ValueError("Provide a single anchor per ICU stay.")
    timestamps = pd.to_datetime(stays.anchor_time, format="mixed", errors="raise")
    if timestamps.isna().any() or not len(timestamps):
        raise ValueError("The cohort must have valid anchors.")
    anchors = pd.Series(timestamps.to_numpy("datetime64[s]").astype("int64"), index=stays.index)
    raw = collect(paths, args.cache_dir, anchors)
    features = aggregate(raw, stays)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=args.output.parent, delete=False) as f:
        features.to_csv(f, index_label="stay_id")
        tmp = Path(f.name)
    tmp.replace(args.output)
    print(f"Stays: {len(features):,}. Nonmissing features: {features.count().to_dict()}")


if __name__ == "__main__":
    main()
