"""Export a locally fitted, trusted frozen.py pickle for offline structured scoring.

Usage: python export_model.py /private/increment/mimic_only_local.pkl /private/browser/model.json --check
The JSON contains fitted parameters. Keep it outside a public directory. The
text correction is not part of this export and must be handled separately.
"""
import argparse
import json
import os
from pathlib import Path
import pickle
import subprocess
import tempfile

import numpy as np


def export(bundle):
    p, (boost, ridge, extra) = bundle["model"]
    cols = list(bundle["columns"])
    scale = {k: np.asarray(p[k]).tolist() for k in ("use", "lo", "hi", "med", "flags", "mean", "sd")}
    dim = len(p["use"])
    if not (len(cols) == len(set(cols)) == 137 and dim > 0 and
            boost.n_features_in_ == dim and
            extra.n_features_in_ == ridge.n_features_in_ == dim + len(p["flags"]) and
            np.all(p["sd"] > 0) and np.all(p["lo"] <= p["hi"]) and
            len(bundle["weights"]) == 3 and np.isclose(np.sum(bundle["weights"]), 1)):
        raise ValueError("Unexpected model dimensions or transformations.")
    if any(list(m.classes_) != [0, 1] for m in (boost, ridge, extra)):
        raise ValueError("Expected binary models with positive class 1.")
    htrees = []
    for group in boost._predictors:
        if len(group) != 1 or np.any(group[0].nodes["is_categorical"]):
            raise ValueError("Expected one continuous tree per boosting step.")
        tree = []
        for n in group[0].nodes:
            if n["is_leaf"]:
                tree.append([float(n["value"])])
            else:
                if not np.isfinite(n["num_threshold"]):
                    raise ValueError("Export requires finite histogram split thresholds.")
                tree.append([int(n["feature_idx"]), float(n["num_threshold"]), int(n["left"]),
                             int(n["right"]), int(n["missing_go_to_left"])])
        htrees.append(tree)
    forest = []
    for estimator in extra.estimators_:
        t = estimator.tree_
        tree = []
        for j in range(t.node_count):
            left, right = int(t.children_left[j]), int(t.children_right[j])
            if left == -1:
                y = t.value[j, 0, :]
                tree.append([float(y[1] / y.sum())])
            else:
                tree.append([int(t.feature[j]), float(t.threshold[j]), left, right])
        forest.append(tree)
    return {"schema": "sepsis-structured-24h-v1", "columns": cols, "transform": scale,
            "weights": np.asarray(bundle["weights"]).tolist(),
            "boost": {"intercept": float(boost._baseline_prediction.item()), "trees": htrees},
            "ridge": {"intercept": float(ridge.intercept_.item()), "coef": ridge.coef_[0].tolist()},
            "forest": forest}


def check(bundle, path, X=None, engine=None):
    """Compare Python with local Node via pipes. Only aggregate errors are printed."""
    p, classifiers = bundle["model"]
    fields = bundle["columns"]
    if X is None:
        rng = np.random.default_rng(20261215)
        # Exercise complete, partial, all-missing and clipped inputs plus all
        # ordinary finite histogram thresholds and neighboring float values.
        X = np.full((512, len(fields)), np.nan)
        u = rng.uniform(-0.25, 1.25, (512, len(p["use"])))
        X[:, p["use"]] = p["lo"] + u * (p["hi"] - p["lo"])
        X[rng.uniform(size=X.shape) < np.linspace(0, 1, len(X))[:, None]] = np.nan
        X[1, p["use"]] = p["med"]
        X[2, p["use"]] = p["lo"]
        X[3, p["use"]] = p["hi"]
        tests = []
        for group in classifiers[0]._predictors:
            for n in group[0].nodes:
                if n["is_leaf"]:
                    continue
                threshold = float(n["num_threshold"])
                for v in [np.nextafter(threshold, -np.inf), threshold, np.nextafter(threshold, np.inf)]:
                    row = X[1].copy()
                    row[p["use"][int(n["feature_idx"])]] = v
                    tests.append(row)
        if tests:
            X = np.vstack([X, tests])
    z = X[:, p["use"]]
    a = np.column_stack((np.clip(np.where(np.isnan(z), p["med"], z), p["lo"], p["hi"]),
                         np.isnan(z[:, p["flags"]])))
    expected = np.column_stack([m.predict_proba(x)[:, 1] for m, x in
                                zip(classifiers, [z, (a - p["mean"]) / p["sd"], a])])
    expected = np.column_stack([expected, expected @ bundle["weights"]])
    program = """
const fs = require('node:fs');
const {predict} = require(process.argv[1]);
const model = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
const rows = JSON.parse(fs.readFileSync(0, 'utf8'));
const output = rows.map(r => {
  const result = predict(model, r);
  return result.components.concat(result.risk);
});
process.stdout.write(JSON.stringify(output));
"""
    rows = [{k: float(v) for k, v in zip(fields, row) if np.isfinite(v)} for row in X]
    js = Path(engine) if engine else Path(__file__).with_name("engine.js")
    res = subprocess.run(["node", "-e", program, str(js.resolve()), str(path.resolve())],
                         input=json.dumps(rows, allow_nan=False), capture_output=True,
                         check=True, text=True)
    actual = np.asarray(json.loads(res.stdout), float)
    err = np.max(np.abs(expected - actual), axis=0)
    print(json.dumps({"n": len(X), "max_absolute_component_and_final_errors": err.tolist()}))
    if np.any(~np.isfinite(err)) or np.any(err > 1e-12):
        raise ValueError("Browser and Python scores differ")


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trusted_pickle", type=Path)
    parser.add_argument("private_output", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    target = args.private_output.resolve()
    if target.is_relative_to(Path(__file__).resolve().parent):
        parser.error("Export to a separate private directory.")
    if target.exists():
        parser.error("Use a fresh private output path.")
    with args.trusted_pickle.open("rb") as src:
        bundle = pickle.load(src)
    target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    data = export(bundle)
    with tempfile.NamedTemporaryFile("w", dir=target.parent) as fp:
        json.dump(data, fp, separators=(",", ":"), allow_nan=False)
        fp.flush()
        if args.check:
            check(bundle, Path(fp.name))
        os.link(fp.name, target)
    print("Exported", len(data["columns"]), "structured inputs.")


if __name__ == "__main__":
    main()
