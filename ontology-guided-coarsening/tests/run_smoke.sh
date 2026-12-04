#!/usr/bin/env bash
# Smoke test: runs every experiment script once, quickly, on SYNTHETIC MeSH data.
# Usage (from the repository root):  bash tests/run_smoke.sh
# It checks that the code runs end to end; the numbers mean nothing.
set -euo pipefail
PY=${PYTHON:-python}
PYG=data/pyg
RAW=tests/synthetic_raw
DATA=tests/synthetic_processed
OUT=tests/out
GNN=third_party/STPGC/GNN
mkdir -p "$OUT" tests/logs

echo "== 1/6 synthetic raw files + build_data.py"
$PY tests/make_synthetic_data.py --pyg_root $PYG --raw_dir $RAW
$PY src/build_data.py --raw_dir $RAW --out_dir $DATA --pyg_root $PYG

echo "== 2/6 STPGC setup (clone + patch)"
[ -d "$GNN" ] || $PY src/stpgc_setup.py third_party/STPGC

echo "== 3/6 STPGC on Cora (reproduction path), 1 run"
$PY src/stpgc_protocols.py --stpgc_dir $GNN --pyg_root $PYG --dataset cora --protocols code,strict \
    --ratios 0.5 --runs 1 --out_dir $OUT/cora

echo "== 4/6 Attempt 1: STPGC strict + ontology/control guides on PubMed, 1 split"
$PY src/stpgc_protocols.py --stpgc_dir $GNN --pyg_root $PYG --dataset pubmed --data_dir $DATA \
    --protocols strict --guides none,mesh,mesh_shuffled,tfidf,random --edge_q 0.3 \
    --ratios 0.1 --rates 0.005 --seeds 1 --theta1 10 --full_graph --out_dir $OUT/attempt1

echo "== 5/6 diagnostics (experiments 1-4), 2 splits"
$PY src/validate_direction.py --data_dir $DATA --pyg_root $PYG --out_dir $OUT/diagnostics \
    --seeds 2 --rates 0.005 --keep_ratio 0.3

echo "== 6/6 Attempt 2: ontology inside supernodes (all removal levels, both feature settings), 1 split"
$PY src/exp5_ontology_supernodes.py --data_dir $DATA --stpgc_dir $GNN --pyg_root $PYG --out_dir $OUT/attempt2 \
    --ratio 0.1 --mesh_levels dm,dm_org,dm_org_metab --settings full,weak --rates 0.005 --seeds 2
$PY src/exp5_ontology_supernodes.py --out_dir $OUT/attempt2 --summary

echo "SMOKE TEST PASSED"
