# Does clinical text improve a 24-hour mortality review list?

[中文研究说明](README.zh-CN.md) · [Reproduction script](reproduce.sh) · [Feature definitions](results/feature_coverage.csv) · [Aggregate results](results/comparison.csv) · [Correlations](results/correlations_n30.csv)

This study concerns **adults with suspected infection in intensive care**. We score once, 24 hours after the earlier qualifying antimicrobial or blood culture event. We ask whether the highest-ranked fifth of the cohort includes more patients who subsequently die when a language model helps interpret the clinical notes. Rankings are retrospective, with no bedside alarm or treatment recommendation.

## What the language model does

1. A structured ensemble uses 137 candidate inputs. It averages probabilities from histogram gradient boosting (45%), L2-regularized logistic regression (30%) and extremely randomized trees (25%).
2. Rules in [sites.py](sites.py) and [response_text.py](response_text.py) retrieve time-stamped excerpts about suspected infection source, documented organisms and response to treatment. Mentions do not establish infection or a causal response.
3. [encode.py](encode.py) uses a frozen local DeepSeek-R1-Distill-Qwen-1.5B model to produce one 1,536-dimensional mean-pooled vector per available topic. [increment.py](increment.py) fits a penalized adjustment to the structured log odds using the vectors and 46 binary rule features. The backbone weights stay frozen. There is no generative mortality decision.
4. With no eligible note, the person retains the structured score. [frozen.py](frozen.py) fits the transfer model on MIMIC-III only and checks the primary cross-fitted text predictions.

The earlier Amsterdam seven-variable ridge model with AUROC 0.724 is a separate analysis. The 137-input ensemble and the text adjustment here have different populations, targets and evaluation procedures.

## Findings

| Evaluation | Patients | Reviews | Deaths on list / total | Missed | AUROC |
|---|---:|---:|---:|---:|---:|
| MIMIC-III, structured | 3,909 | 781 | 290/445 | 155 | 0.8511 |
| MIMIC-III, structured plus rules and embeddings | 3,909 | 781 | 291/445 | 154 | 0.8507 |
| AmsterdamUMCdb, structured fallback | 792 | 158 | 72/130 | 58 | 0.7875 |

**MIMIC-III** uses death during the same hospitalization in the seven days after scoring. Five-fold out-of-fold predictions were pooled for ranking. The primary comparison exchanged 34 people in each direction, adding five deaths and losing four. The net change across four partitions was +1, +2, +1 and −2. Both rule features and embeddings change in the main comparison. The rules-only and same-excerpt TF-IDF controls each captured 289 deaths in the primary partition. The data do not establish a reproducible incremental benefit from the language model.

**AmsterdamUMCdb** uses culture orders and death at discharge from the index ICU as proxies. The extract had laboratory text only, so no patient received a language-model adjustment. This transfer check cannot establish external validity of the text module. No scores were fitted or recalibrated on Amsterdam patients. Both databases have been explored previously. See [the Amsterdam analysis plan](AMSTERDAM_PLAN.md) and [post hoc checks](results/posthoc.json) for the date and lactate sensitivity analyses.

## Redundancy audit

[correlations.py](correlations.py) computes pairwise Spearman correlations before imputation. For binary rule flags it uses phi among the 1,655 MIMIC-III patients with eligible notes. The [public table](results/correlations_n30.csv) reports only estimable pairs with at least 30 joint observations. These are descriptive checks, with no post hoc predictor deletion.

| Cohort | Estimable structured pairs | Absolute correlation ≥0.80 | Absolute correlation ≥0.90 | Last vs. maximum lactate |
|---|---:|---:|---:|---:|
| MIMIC-III | 9,316 | 44 | 18 | 0.846 (n=2,481) |
| AmsterdamUMCdb | 8,340 | 44 | 17 | 0.895 (n=369) |

In Amsterdam, five pairs of 24-hour extremes were identical, including missing positions. These are minimum mean arterial pressure, minimum oxygen saturation, maximum heart rate, maximum respiratory rate and maximum temperature in two feature blocks. The original MIMIC-III clocks and filters differ between blocks. No MIMIC-III pair was exactly identical. Joint availability of the three embedded topics had phi coefficients of 0.144 (source and pathogen), 0.110 (source and response) and 0.065 (pathogen and response). Availability is different from semantic similarity.

## Reproduce locally

Use a dedicated environment with Python 3.12, a C compiler and the dependencies below. Use absolute paths to locally authorized MIMIC-III CSVs, the legacy AmsterdamUMCdb export including its nested numericitems.zip, a new private output path outside the repository, and a local GGUF matching the hash in [results/encode.json](results/encode.json). The original run used Metal. The exported layout, source filenames, dictionary IDs, sample counts and frozen feature order are checked against this study.

```bash
python3 -m pip install -r requirements.txt
PYTHON="$(command -v python3)" bash reproduce.sh /absolute/mimic-iii /absolute/AmsterdamUBD /absolute/new-private-run /absolute/model.gguf
```

Run from this directory. The main replay uses [replay_baseline.py](replay_baseline.py) and does not need archived patient-level predictions from earlier studies. The historical comparison entry point in baseline.py requires the earlier private run. The previous directory holds the reference implementation and its aggregate checks. The prior runs are not additional test sets.

Patient records, clinical text, individual scores, embedding caches, fitted estimators and model weights are excluded. Keep all generated patient-level artifacts private. Only open locally generated, trusted pickle files. Reproduction of the historical study is distinct from clinical validation at a new hospital.

## Feature selection, performance and the research demonstration

- [Live synthetic demonstration](https://ccmzhangrui.github.io/sepsis-llm/twin-24h/) · [Interactive report in Chinese](report.zh.html)
- The [selection audit](results/selection.json) checks the training-only requirements of at least 20 observed values and at least 10 observations outside the mode. All 137 survived across four partitions of five folds. The full-data refit adds 112 missingness flags for logistic regression and ExtraTrees. See [all inputs](results/structured_zh.csv) and [all 46 rules](results/rules_zh.csv).
- [Post hoc analysis](results/diagnostics.json) and [VIF](results/vif.csv) compare the unchanged original with fold-specific, outcome-blind removal of high correlations. With at least 100 paired values and absolute Spearman correlation ≥0.80, retain the more frequently observed feature, breaking ties in original order. This leaves 101 features in the full refit and 101–102 within each outer fold. Among numerical columns VIF ≥10 falls from 38 to 1. Including missingness flags the counts are 125/249 and 61/185, respectively. The pruned combined model covered 288/445 deaths, three fewer than the original at 781 reviews (paired resampling interval for the difference −11 to +7). No reliable winner was established. The original remains the primary analysis.
- [Grouped permutation SHAP](results/grouped_shap.json) approximates the 14 structured groups on the log-odds scale with 32 training backgrounds per fold and 64 permutations for each prediction. Six additive text blocks are decomposed exactly. These are model attributions, not treatment effects.
- For the original joint score: sensitivity 65.39%, specificity 85.85%, PPV 37.26%, NPV 95.08% and accuracy 83.53% at 781 reviews. Predicting no events gives 88.62% accuracy with zero sensitivity. Calibration slope 1.229 and intercept 0.401 were estimated jointly on pooled out-of-fold predictions. We have no independent external test of the narrative component.

The final part of reproduce.sh runs the audits. The study was checked module by module. The complete shell chain has not been independently rerun end to end. tables.py, variable_dictionary.py and report.py format the released snapshots, independently of the private run. See [Riley et al., BMJ](https://www.bmj.com/content/384/bmj-2023-074820) for model evaluation and [VIF documentation](https://www.statsmodels.org/stable/generated/statsmodels.stats.outliers_influence.variance_inflation_factor.html) for the linear diagnostic.

### Rebuild the demo after a private refit

Use a trusted, self-generated bundle only. Set RUN to the private directory created above and GGUF to the local checked weights. Record your own independently verified bundle hash as TRUSTED_SHA256. Do not serve private artifacts over the network.

```bash
BUNDLE="$RUN/increment/mimic_only_local.pkl"
python3 scenarios.py "$BUNDLE" "$GGUF" "$RUN/scenarios.json"
python3 website.py "$RUN/scenarios.json" "$RUN/synthetic.html"
python3 export_model.py "$BUNDLE" "$RUN/model.json" --check
python3 website.py "$RUN/scenarios.json" "$RUN/local.html" --private-model "$RUN/model.json"
python3 notes_server.py --html "$RUN/local.html" --bundle "$BUNDLE" --bundle-sha256 "$TRUSTED_SHA256" --gguf "$GGUF" --port 8767
```

The public version contains 6 fictional cases × 540 precomputed combinations of five inputs, with linked lactate summaries and synthetic text adjustments. Local HTML embeds a fitted structured ensemble for all 137 inputs. Use the loopback address printed by the optional server to edit fictional English notes. No real clinical data should be entered. The case display is a one-time input sensitivity exercise. No longitudinal simulation, causal inference, clinical alert or treatment response prediction is validated here.

### Discrimination, calibration and exploratory net benefit

[Curve data](results/curves.json) and [analysis](curves.py) compare the two primary models on the same 3,909 out-of-fold predictions. The interactive demo and Chinese report have a threshold slider. At a hypothetical 20% risk cut-off the combined model flags 641 admissions (262 events) and the structured model flags 634 (261 events). These are different workloads from the top 781. Per 100 patients the estimated net benefits are 4.279 and 4.291. The paired difference is −0.013 (pointwise 95% interval −0.147 to +0.128). All 26 pointwise difference intervals for thresholds 5%–30% include zero. This post hoc exercise uses 2,000 paired resamples holding predictions fixed. It does not establish a treatment benefit, clinical utility at a chosen site or a recommended threshold. [Methods](https://www.bmj.com/content/384/bmj-2023-074820). Node.js is required for the optional JavaScript export check.
