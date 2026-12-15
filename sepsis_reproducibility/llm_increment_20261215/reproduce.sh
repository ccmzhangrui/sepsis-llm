#!/bin/bash
# Usage: bash reproduce.sh MIMIC_III_DIR AMSTERDAM_DIR NEW_PRIVATE_DIR GGUF
set -euo pipefail
umask 077
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
P="${PYTHON:-python3}"
M="$1"; A="$2"; DIR="$3"; WEIGHT="$4"
cd "$(dirname "$0")"
case "$DIR" in /*) ;; *) echo "Use absolute data, GGUF, and private paths." >&2; exit 2;; esac
if [[ -e "$DIR" || "$DIR" == "$PWD"* ]]; then echo "Choose a new private directory outside the release." >&2;exit 1;fi
D="$DIR/corrected"; W="$DIR/increment"; U="$DIR/amsterdam"; R="$DIR/reports"
mkdir -p "$D/four" "$W" "$U" "$R"
"$P" previous/reference/build_mimic.py --source "$M" --private-dir "$D" --flow "$R/flow.json"
"$P" previous/reference/build_iv_audit.py --source "$M" --private-dir "$D"
"$P" previous/reference/build_vitals.py --data-dir "$M" --stays "$D/stays.csv" --output "$D/vitals.csv" --cache-dir "$D/vital_cache"
"$P" previous/organs.py --data-dir "$M" --stays "$D/stays.csv" --output "$D/four/organs.csv" --report "$R/organs.json"
"$P" previous/response.py --data-dir "$M" --private-dir "$D" --report "$R/response.json"
"$P" replay_baseline.py "$D" "$W" 3
"$P" sites.py --notes "$D/notes.jsonl" --output "$W/sites.jsonl" --report "$R/sites.json"
"$P" response_text.py --notes "$D/notes.jsonl" --dest "$W/response.jsonl" --summary "$R/response_text.json"
"$P" encode.py --root "$W" --notes "$D/notes.jsonl" --weight "$WEIGHT" --output "$R/encode.json"
"$P" increment.py --private "$D" --work "$W" --output "$R/performance.json"
"$P" frozen.py "$D" "$W"
"$P" amsterdam/endpoint_sensitivity.py --data-dir "$M" --stays "$D/stays.csv" --oof "$W/oof.csv" --report "$R/mimic_icu_sensitivity.json"
"$P" amsterdam/cohort.py --data-dir "$A" --output "$U/stays.csv" --report "$R/ams_flow.json"
"$P" amsterdam/drugs.py --data-dir "$A" --stays "$U/stays.csv" --output "$U/drugs.csv" > "$R/ams_drugs.json"
"$P" amsterdam/neuro.py --directory "$A" --stays "$U/stays.csv" --neuro "$U/neuro.csv" --arterial "$U/arterial.csv" --report "$R/ams_text.json"
"$P" amsterdam/stream.py "$A" "$U" "$R/ams_enrolled_stream.json"
"$P" amsterdam/derive.py "$U" "$R/ams_alignment.json"
"$P" amsterdam/score.py "$U" "$W" "$R"
"$P" amsterdam/check.py "$D" "$U" "$A" "$R"

"$P" correlations.py --mimic "$D" --amsterdam "$U" --increment "$W" --output "$R/correlations.json" --pairs "$R/correlation_pairs.csv"
"$P" selection.py "$D" "$R/selection.json"
"$P" redundancy.py "$DIR" "$R"
"$P" grouped_shap.py "$D" "$W" "$R/grouped_shap.json"
"$P" example.py "$W/mimic_only_local.pkl" "$WEIGHT" "$R/synthetic_trace.json"
"$P" curves.py "$DIR" "$R/curves.json"
