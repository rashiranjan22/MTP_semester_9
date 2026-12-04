#!/usr/bin/env bash
# Every run behind the numbers in the thesis, in order. Run from the repository root
# after building data/processed (see README, "Data"). A GPU is strongly recommended
# (the thesis used free Colab / Kaggle T4 GPUs); total time is roughly 4-6 GPU hours.
# Each block can be run on its own; results are written as CSV files under results/runs/.
set -euo pipefail
PY=${PYTHON:-python}
PYG=data/pyg
DATA=data/processed
GNN=third_party/STPGC/GNN
OUT=results/runs
mkdir -p "$OUT"

# ---- 0. official STPGC code, cloned and patched ------------------------------------------
[ -d "$GNN" ] || $PY src/stpgc_setup.py third_party/STPGC

# ---- 1. reproduction of the published STPGC numbers on Cora (thesis Table 5.1) -----------
$PY src/stpgc_protocols.py --stpgc_dir $GNN --pyg_root $PYG --dataset cora \
    --protocols code --ratios 0.5,0.3 --runs 10 --full_graph --out_dir $OUT/cora

# ---- 2. degree threshold theta1 chosen on validation papers (Table 5.2) --------------------
$PY src/stpgc_protocols.py --stpgc_dir $GNN --pyg_root $PYG --dataset pubmed --data_dir $DATA \
    --protocols strict --ratios 0.3,0.1 --rates 0.01 --seeds 3 --theta1 10,15,20,25 --out_dir $OUT/theta1

# ---- 3. Attempt 1: edge-similarity quantile chosen on validation for every guide ----------
$PY src/stpgc_protocols.py --stpgc_dir $GNN --pyg_root $PYG --dataset pubmed --data_dir $DATA \
    --protocols strict --guides none,mesh,mesh_shuffled,tfidf,random --edge_q 0.1,0.2,0.3,0.5 \
    --ratios 0.3,0.1 --rates 0.01 --seeds 3 --theta1 10 --out_dir $OUT/edge_q

# ---- 4. baseline + Attempt 1, final runs: 10 splits, 3 label rates (Figures 5.1, 5.2) -----
Q30='mesh=0.3,mesh_shuffled=0.1,random=0.3,tfidf=0.1'      # chosen in step 3 (30 % of papers kept)
Q10='mesh=0.3,mesh_shuffled=0.5,random=0.1,tfidf=0.5'      # chosen in step 3 (10 % of papers kept)
for r in 0.005 0.01 0.02; do
  $PY src/stpgc_protocols.py --stpgc_dir $GNN --pyg_root $PYG --dataset pubmed --data_dir $DATA \
      --protocols strict --guides none,mesh,mesh_shuffled,tfidf,random --edge_q $Q30 \
      --ratios 0.3 --rates $r --seeds 10 --theta1 10 --full_graph --out_dir $OUT/attempt1
  $PY src/stpgc_protocols.py --stpgc_dir $GNN --pyg_root $PYG --dataset pubmed --data_dir $DATA \
      --protocols strict --guides none,mesh,mesh_shuffled,tfidf,random --edge_q $Q10 \
      --ratios 0.1 --rates $r --seeds 10 --theta1 10 --out_dir $OUT/attempt1
done

# ---- 5. diagnostics (Tables 3.3, 3.4, 5.4, 5.5) --------------------------------------------
#   experiment 2 = edge separability, experiment 3 = ontology alone + leakage table
$PY src/validate_direction.py --data_dir $DATA --pyg_root $PYG --out_dir $OUT/diag_exp2_exp3 --seeds 10 --skip 1,4
#   experiment 1 = headroom from class-pure merging (simple matching coarsener, 30 % kept)
$PY src/validate_direction.py --data_dir $DATA --pyg_root $PYG --out_dir $OUT/diag_exp1 --seeds 10 --skip 2,3,4 --keep_ratio 0.3
#   experiment 4 = early pseudo-labelling check (not reported separately in the thesis)
$PY src/validate_direction.py --data_dir $DATA --pyg_root $PYG --out_dir $OUT/diag_exp4 --seeds 10 --skip 1,2,3

# ---- 6. Attempt 2, main run: 10 % kept, normal and weak word features (Tables 5.6, 5.7, 5.10)
for r in 0.005 0.01 0.02; do
  $PY src/exp5_ontology_supernodes.py --data_dir $DATA --stpgc_dir $GNN --pyg_root $PYG \
      --out_dir $OUT/attempt2_main --ratio 0.1 --settings full,weak --mesh_levels dm --rates $r --seeds 10
done
$PY src/exp5_ontology_supernodes.py --out_dir $OUT/attempt2_main --summary

# ---- 7. Attempt 2, robustness to answer-revealing concepts (Table 5.8, Figure 5.5) --------
for r in 0.005 0.01 0.02; do
  $PY src/exp5_ontology_supernodes.py --data_dir $DATA --stpgc_dir $GNN --pyg_root $PYG \
      --out_dir $OUT/attempt2_robust --ratio 0.1 --settings full --mesh_levels dm,dm_org,dm_org_metab --rates $r --seeds 10
done
$PY src/exp5_ontology_supernodes.py --out_dir $OUT/attempt2_robust --summary

# ---- 8. Attempt 2 with 30 % of papers kept (Table 5.9, Figure 5.6) ------------------------
for r in 0.005 0.01 0.02; do
  $PY src/exp5_ontology_supernodes.py --data_dir $DATA --stpgc_dir $GNN --pyg_root $PYG \
      --out_dir $OUT/attempt2_keep30 --ratio 0.3 --settings full --mesh_levels dm --rates $r --seeds 10
done
$PY src/exp5_ontology_supernodes.py --out_dir $OUT/attempt2_keep30 --summary
