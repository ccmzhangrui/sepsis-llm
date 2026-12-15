"""Exact structured comparator and nested cross-fitted risk for residual analysis.

No note or text-availability information is used for the comparator. Only
aggregate comparisons are written to the release. Cross-fitted probabilities
and outer/inner assignments are private and must remain outside the package.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
PREVIOUS = ROOT / "previous"
sys.path.insert(0, str(PREVIOUS))
import study as old
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

for module in ("study", "evaluate", "reader", "second_pass", "temporal_reader"):
    if not Path(sys.modules[module].__file__).resolve().is_relative_to(PREVIOUS):
        raise ImportError("Expected model code from the bundled previous directory.")

SEEDS = (2407, 1987, 4242, 7511)
K = 781


def read(path, columns=None):
    frame = pd.read_csv(path, dtype={"stay_id": str, "patient_id": str},
                        usecols=columns).set_index("stay_id").sort_index()
    if frame.index.hasnans or not frame.index.is_unique:
        raise ValueError("Missing or duplicate stay ID.")
    return frame


def inputs(private, reference):
    data = read(private / "stays.csv", ["stay_id", "patient_id", "age", "death_7d"])
    if (not data.patient_id.is_unique or data.patient_id.isna().any()
            or not data.death_7d.isin([0, 1]).all() or len(data) != 3909 or data.death_7d.sum() != 445):
        raise ValueError("Incorrect patient cohort.")
    for name in ("vitals.csv", "four/organs.csv", "four/response.csv"):
        source = read(private / name)
        if not source.index.equals(data.index):
            raise ValueError("Structured input keys do not match.")
        data = data.join(source, validate="one_to_one")
    # checks.py builds this exact ordered list. Do not use the old noText
    # arm itself, as that includes note availability and retrieval counts.
    fields = old.VITAL + [v for v in reference["definitions"]["noText"]
                          if v not in old.VITAL + old.AVAIL]
    if fields != [v for v in data if v not in ("patient_id", "death_7d")]:
        raise ValueError("Structured feature names or order changed.")
    if len(fields) != 137 or np.isinf(data[fields].to_numpy(float)).any():
        raise ValueError("Invalid feature matrix.")
    return data, fields


def split(x, y, seed, n):
    return StratifiedKFold(n, shuffle=True, random_state=seed).split(x, y)


def crossfit(x, y, seed, n):
    fold = np.full(len(y), -1, dtype=int)
    p = np.full(len(y), np.nan)
    for k, (tr, te) in enumerate(split(x, y, seed, n)):
        if np.any(fold[te] != -1) or np.intersect1d(tr, te).size:
            raise ValueError("Non-disjoint training and test indices.")
        group = old.fitted(x[tr], y[tr], seed + k)
        p[te] = old.WEIGHTS @ old.predict(group, x[te])
        fold[te] = k
    if not (np.isfinite(p).all() and np.all((0 <= p) & (p <= 1)) and np.all(fold >= 0)):
        raise ValueError("Incomplete predictions.")
    return fold, p


def inner_fit(x_training, y_training, seed, k, outer):
    """Only outer-training rows and labels are transferred to the inner worker."""
    tr = np.flatnonzero(outer != k)
    if len(x_training) != len(tr) or len(y_training) != len(tr):
        raise ValueError("Inner training subset has an incorrect size.")
    row = np.full(len(outer), np.nan)
    _, row[tr] = crossfit(x_training, y_training, seed + 10000 + 10 * k, 3)
    if not np.array_equal(np.isnan(row), outer == k):
        raise ValueError("Unexpected nested validation mask.")
    return row


def save(path, callback):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="wb", dir=path.parent) as f:
        callback(f)
        f.flush()
        os.fsync(f.fileno())
        os.link(f.name, path)


def compare(y, p, f, mask):
    baseline = old.top(p, K)
    complete = old.top(f, K)
    entered, exited = np.maximum(complete - baseline, 0), np.maximum(baseline - complete, 0)
    a = old.metrics(y[mask], p[mask], baseline[mask])
    b = old.metrics(y[mask], f[mask], complete[mask])
    return {"structured": a, "previous_F": b,
            "alerts_entering_F": float(entered[mask].sum()), "alerts_leaving_F": float(exited[mask].sum()),
            "deaths_entering_F": float(entered[mask] @ y[mask]),
            "deaths_leaving_F": float(exited[mask] @ y[mask]),
            "net_deaths": float(b["captured"] - a["captured"]),
            "auroc_delta": (b["auroc"] - a["auroc"]) if 0 < a["deaths"] < a["n"] else None}


def paired_interval(y, p, f):
    """Resample patients in pairs and re-apply the common quota after each draw."""
    rng = np.random.default_rng(2408)
    values = np.empty((1000, 2))
    for b in range(len(values)):
        i = rng.integers(0, len(y), len(y))
        values[b] = (old.auc(y[i], f[i]) - old.auc(y[i], p[i]),
                     (old.top(f[i], K) - old.top(p[i], K)) @ y[i])
    auc, captured = np.percentile(values, [2.5, 97.5], axis=0).T
    return {"seed": 2408, "replicates": len(values),
            "procedure": "Paired patient bootstrap of fixed OOF predictions. Re-rank per resample. "
                         "95% percentile intervals exclude model refitting uncertainty.",
            "auroc_delta_95": auc.tolist(), "net_deaths_95": captured.tolist()}


def comparisons(private, data, y, f, p):
    # Retrospective strata only. Read after the structured OOF risk is locked.
    with (private / "evidence.jsonl").open() as stream:
        next(stream)
        notes = {row["stay_id"] for row in map(json.loads, stream) if row["status"] == "read"}
    if len(notes) != 1655 or not notes.issubset(data.index):
        raise ValueError("Note availability mismatch.")
    labs = read(private / "labs.csv", ["stay_id", "lactate_latest"])
    if not labs.index.equals(data.index):
        raise ValueError("Lab keys do not match.")
    groups = {"all": np.ones(len(data), dtype=bool)}
    for key, mask in (("notes", data.index.isin(notes)),
                      ("original_late_lactate", labs.lactate_latest.notna().to_numpy()),
                      ("paired_chart_lactate", data.mv_lactate_delta.notna().to_numpy())):
        groups[key] = mask
        groups["no_" + key] = ~mask
    values = {key: compare(y, p, f, mask) for key, mask in groups.items()}
    print("Prior F minus structured at 781 slots:", json.dumps(values), flush=True)
    return values


def seed_note_counts(private, data, fields, table):
    """Rebuild prior F for reporting only, after comparator probabilities are frozen."""
    original, _ = old.base(private)
    original, arms = old.collect(private, original)
    expected = old.VITAL + [c for c in arms["noText"] if c not in old.VITAL + old.AVAIL]
    if fields != expected:
        raise ValueError("Unexpected structured field ordering.")
    pd.testing.assert_frame_equal(data[fields], original[fields], check_exact=True)
    pd.testing.assert_index_equal(data.index, table.index)
    matrix = original[arms["F"]].to_numpy(float)
    targets = original.death_7d.to_numpy(int)
    notes = original.readable.eq(1).to_numpy()
    ref = json.loads((PREVIOUS / "results/final.json").read_text())["groups"]["all"]["F"]
    prior = json.loads((PREVIOUS / "results/checks.json").read_text())["reshuffled_folds"]
    result = {}
    for seed in SEEDS:
        folds, risk = crossfit(matrix, targets, seed, 5)
        np.testing.assert_array_equal(folds, table[f"fold_{seed}"].to_numpy())
        expected_metrics = ref if seed == SEEDS[0] else prior[str(seed)]
        metrics = old.metrics(targets, risk, old.top(risk, K))
        for name, number in metrics.items():
            np.testing.assert_allclose(number, expected_metrics[name], rtol=0, atol=1e-12)
        if seed == SEEDS[0]:
            archived = read(private / "four/oof_four.csv", ["stay_id", "F"])
            pd.testing.assert_index_equal(archived.index, data.index)
            np.testing.assert_allclose(risk, archived.F.to_numpy(), rtol=0, atol=1e-12)
        result[str(seed)] = {}
        for key, mask in {"all": np.ones(len(data), bool), "notes": notes, "no_notes": ~notes}.items():
            m = compare(targets, table[f"p_{seed}"].to_numpy(), risk, mask)
            result[str(seed)][key] = {
                "n": m["structured"]["n"], "deaths": m["structured"]["deaths"],
                "structured_alerts": m["structured"]["alerts"],
                "structured_captured": m["structured"]["captured"],
                "previous_F_alerts": m["previous_F"]["alerts"],
                "previous_F_captured": m["previous_F"]["captured"],
                "deaths_entering_F": m["deaths_entering_F"],
                "deaths_leaving_F": m["deaths_leaving_F"],
                "net_deaths": m["net_deaths"],
            }
    return result


def run(args):
    dest = args.output_dir
    paths = [dest / "baseline.csv", dest / "inner.npz", args.report]
    if any(path.exists() for path in paths) or len(set(path.resolve() for path in paths)) != 3:
        raise FileExistsError("Choose fresh, distinct destinations.")
    if dest.resolve().is_relative_to(ROOT):
        raise ValueError("Keep per-patient outputs outside the release directory.")
    ref = json.loads((PREVIOUS / "results/final.json").read_text())
    prior = json.loads((PREVIOUS / "results/checks.json").read_text())["additional"]["all_structured"]
    if K != old.K or SEEDS[0] != old.SEED or ref["weights"] != old.WEIGHTS.tolist():
        raise ValueError("Study parameters changed.")
    data, fields = inputs(args.private, ref)
    x = data[fields].to_numpy(dtype=float)
    y = data.death_7d.to_numpy(int)
    ids = data.index.to_numpy(dtype=str)
    original = read(args.private / "four/oof_four.csv", ["stay_id", "fold", "F"])
    if not original.index.equals(data.index):
        raise ValueError("Original prediction order mismatch.")
    table = pd.DataFrame(index=data.index)
    performance = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        tasks = {s: pool.submit(crossfit, x, y, s, 5) for s in SEEDS}
        for s in SEEDS:
            fold, p = tasks[s].result()
            table[f"fold_{s}"], table[f"p_{s}"] = fold, p
            perf = old.metrics(y, p, old.top(p, K))
            performance[str(s)] = perf
            print("Outer", s, perf["auroc"], perf["captured"], flush=True)
            if s == SEEDS[0]:
                np.testing.assert_array_equal(fold, original.fold.to_numpy())
                for name, number in prior.items():
                    np.testing.assert_allclose(perf[name], number, atol=1e-12, rtol=0)
        save(paths[0], lambda f: table.to_csv(f, index_label="stay_id"))
        print("baseline.csv saved", flush=True)
        inner = {}
        for s in SEEDS:
            outer = table[f"fold_{s}"].to_numpy()
            for k in range(5):
                training = outer != k
                inner[s,k] = pool.submit(inner_fit, x[training], y[training], s, k, outer)
        comparisons_by_group = comparisons(args.private, data, y, original.F.to_numpy(),
                                            table.p_2407.to_numpy())
        for name in prior:
            np.testing.assert_allclose(comparisons_by_group["all"]["previous_F"][name],
                                       ref["groups"]["all"]["F"][name], atol=1e-12, rtol=0)
        arrays = {"stay_id": ids}
        for s in SEEDS:
            arrays[f"pred_{s}"] = np.stack([inner[s, k].result() for k in range(5)])
            print("Inner", s, "complete", flush=True)
    save(paths[1], lambda f: np.savez_compressed(f, **arrays))
    with np.load(paths[1], allow_pickle=False) as ff:
        np.testing.assert_array_equal(ff["stay_id"], ids)
        for s in SEEDS:
            folds = table[f"fold_{s}"].to_numpy()
            mask = np.arange(5)[:,None] == folds[None,:]
            np.testing.assert_array_equal(np.isnan(ff[f"pred_{s}"]), mask)
            np.testing.assert_array_equal(ff[f"pred_{s}"], arrays[f"pred_{s}"])
    report = {
        "scope": "Reconstruction of previous checks.all_structured. One person per stay, ordered by string stay ID.",
        "private_outputs": "Outer risks use 5 held-out folds. Each nested row is 3-fold cross-fitted "
                           "only in its outer training set. Outer test positions are NaN.",
        "outer_seeds": list(SEEDS), "outer_fit_seed": "seed+k",
        "inner_split_seed": "seed+10000+10*k", "inner_fit_seed": "seed+10000+10*k+j",
        "fold_indexing": "zero-based k (outer) and j (inner)",
        "n_features_before_training_fold_filter": len(fields), "fields": fields,
        "structured_performance_by_seed": performance,
        "global_781_by_seed_and_note_status": seed_note_counts(args.private, data, fields, table),
        "previous_F_minus_structured_seed_2407": comparisons_by_group,
        "paired_interval_F_minus_structured_seed_2407": paired_interval(
            y, table.p_2407.to_numpy(), original.F.to_numpy()),
        "strata": "F uses previous corrected OOF predictions. Alerts are always selected globally, "
                  "then counted within strata. Notes = previously readable notes. Original late lactate "
                  "uses LABEVENTS without result availability purely for stratification. Paired chart lactate "
                  "requires an eligible value in both 12 h halves. F differs by multiple text features, "
                  "so this contrast cannot isolate a causal or LLM-specific effect.",
        "same_fold_and_structured_metrics_as_previous_check": True,
        "weights": old.WEIGHTS.tolist(), "quota": K,
    }
    save(paths[2], lambda f: f.write((json.dumps(report, indent=2, allow_nan=False) + "\n").encode()))
    print("inner.npz and aggregate report verified", flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, default=ROOT/"results/baseline.json")
    parser.add_argument("--workers", type=int, default=3)
    run(parser.parse_args())
