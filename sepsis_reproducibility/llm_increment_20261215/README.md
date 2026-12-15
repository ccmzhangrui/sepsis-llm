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
