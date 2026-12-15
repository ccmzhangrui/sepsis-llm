// Structured scoring only. The caller must supply the local model and the
// already aggregated, unit-harmonized features. No external calls or storage.
function predict(model, values) {
  "use strict";
  if (!model || model.schema !== "sepsis-structured-24h-v1")
    throw new TypeError("Expected a compatible local model.");
  if (!values || typeof values !== "object" || Array.isArray(values))
    throw new TypeError("Expected an object of structured inputs.");
  const p = model.transform;
  const raw = p.use.map(index => {
    const key = model.columns[index];
    if (!Object.prototype.hasOwnProperty.call(values, key)) return NaN;
    const x = values[key];
    if (x == null || (typeof x === "string" && x.trim() === "")) return NaN;
    if (typeof x !== "number" && typeof x !== "string")
      throw new TypeError("Invalid numeric value for " + key);
    const n = Number(x);
    if (!Number.isFinite(n)) throw new TypeError("Non-finite input for " + key);
    return n;
  });
  const encoded = raw.map((x, j) => Math.max(p.lo[j], Math.min(p.hi[j],
    Number.isNaN(x) ? p.med[j] : x)));
  for (const j of p.flags) encoded.push(Number(Number.isNaN(raw[j])));
  const sigmoid = z => z >= 0 ? 1 / (1 + Math.exp(-z)) : Math.exp(z) / (1 + Math.exp(z));
  const evaluate = (tree, x) => {
    let i = 0;
    for (let step = 0; step < tree.length; step++) {
      const n = tree[i];
      if (n.length === 1) return n[0];
      const v = x[n[0]];
      const goLeft = Number.isNaN(v) ? n[4] === 1 : v <= n[1];
      i = goLeft ? n[2] : n[3];
    }
    throw new Error("Invalid decision tree.");
  };
  // Histogram boosting handles raw missing values on its own branches.
  let boost = model.boost.intercept;
  for (const tree of model.boost.trees) boost += evaluate(tree, raw);
  // The ridge regression uses clipped and standardized numeric/flag inputs.
  let ridge = model.ridge.intercept;
  for (let i = 0; i < encoded.length; i++)
    ridge += model.ridge.coef[i] * ((encoded[i] - p.mean[i]) / p.sd[i]);
  // sklearn's ExtraTrees casts the input to float32 before comparing to
  // double-precision split thresholds. The trained leaf values are class risks.
  const cast = Float32Array.from(encoded);
  let forest = 0;
  for (const tree of model.forest) forest += evaluate(tree, cast);
  const components = [sigmoid(boost), sigmoid(ridge), forest / model.forest.length];
  const risk = components.reduce((sum, probability, j) => sum + model.weights[j] * probability, 0);
  if (!components.every(v => v >= 0 && v <= 1) || !(risk >= 0 && risk <= 1))
    throw new Error("Invalid model output.");
  return {components, risk};
}
if (typeof module !== "undefined" && module.exports) module.exports = {predict};
