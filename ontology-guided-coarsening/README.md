# Ontology-Guided Graph Coarsening

Code for the Master of Technology thesis **"Ontology-Guided Graph Coarsening for Node Classification with Very Few Labels"** by **[Your name]**, supervised by **[Guide's name]**, [Department], [Institute], [Year].

**Research question.** When only 0.5–2 % of the nodes are labelled, does adding ontology knowledge to graph coarsening improve node classification, beyond what any extra information would give?

**Setting.**
- Data: the PubMed Diabetes citation graph (17,754 verified papers, 3 classes).
- Ontology: the Medical Subject Headings (MeSH).
- Coarsening method: STPGC (Wu et al., *Scalable Topology-Preserving Graph Coarsening*, ICML 2026; [official code](https://github.com/BITNEO/STPGC)).
- Model: a two-layer graph convolutional network trained on the coarse graph and evaluated on the original graph.

**Main findings.**
- Using the ontology to decide *which papers merge* (Attempt 1) gives no gain.
- Using it *inside each supernode* (Attempt 2) gives large, significant gains. It is used in two ways there: as extra features, and to predict labels for supernodes that contain no training paper.

| Graph reduced to 10 % of papers | 0.5 % labels | 1 % labels | 2 % labels |
|---|---|---|---|
| Full graph, no coarsening (word features) | 78.7 ± 1.7 | 81.5 ± 1.4 | 83.0 ± 1.0 |
| STPGC baseline | 72.0 ± 3.5 | 77.2 ± 2.9 | 78.7 ± 1.4 |
| STPGC + shuffled ontology tags (control) | 75.2 ± 4.1 | 80.2 ± 1.7 | 81.6 ± 1.4 |
| **STPGC + ontology tags in supernodes (ours)** | **81.7 ± 2.1** | **84.2 ± 1.3** | **85.7 ± 0.8** |

Test accuracy in %, mean ± standard deviation over 10 random splits. The ontology's own share of the gain (over the same pseudo-labelling done with words only) is +5.4, +2.7 and +3.3 points, significant at every label rate after Holm correction.

---

## Repository layout

```
src/
  fetch_mesh.py                 download each paper's MeSH descriptors from NCBI E-utilities
  build_data.py                 match papers, add MeSH ancestors -> data/processed/{verified_idx.npy, mesh.npz, mesh_vocab.tsv}
  stpgc_setup.py                clone the official STPGC code and apply 3 compatibility patches
  stpgc_protocols.py            STPGC baseline, full-graph reference, Cora reproduction, Attempt 1 (ontology-guided merging)
  validate_direction.py         diagnostics: leakage table, ontology alone, edge separability, headroom experiment
  exp5_ontology_supernodes.py   Attempt 2 (ontology inside supernodes), robustness, 30 % ratio, weak features, summaries
scripts/
  run_thesis_experiments.sh     every run behind the thesis numbers, in order
tests/
  make_synthetic_data.py        synthetic stand-ins for the raw inputs (no internet needed)
  run_smoke.sh                  runs every script once, quickly, on the synthetic data
notebooks/run_on_kaggle_or_colab.ipynb   the same commands as a notebook
results/thesis_logs/            summary output of the thesis runs (as printed on Kaggle / Colab)
data/                           raw and processed data go here (not included, see "Data")
```

## Which script produces which result

| Thesis (report / slides) | Script and options |
|---|---|
| Matching papers to PubMed identifiers (Sec. 3.2; slide 8) | `build_data.py` |
| Leakage: every paper carries its own class concept (Table 3.3; slide 9) | `validate_direction.py` (printed at start) |
| Ontology alone, no graph (Table 3.4, Fig. 3.2; slide 10) | `validate_direction.py --skip 1,4` (experiment 3) |
| Reproduction of STPGC on Cora (Table 5.1; slide 17) | `stpgc_protocols.py --dataset cora --protocols code` |
| Choice of θ₁ (Table 5.2) | `stpgc_protocols.py --theta1 10,15,20,25` |
| Baseline and full graph (Table 5.3, Fig. 5.1; slide 18) | `stpgc_protocols.py --protocols strict --guides none --full_graph` |
| Attempt 1, ontology-guided merging (Fig. 5.2; slides 20–21) | `stpgc_protocols.py --guides none,mesh,mesh_shuffled,tfidf,random` |
| Edge separability, 0.58 (Table 5.4; slide 22) | `validate_direction.py --skip 1,4` (experiment 2) |
| Coarse-graph homophily, 80 → 81 % (slide 22) | `coarse_homophily` column of `stpgc_protocols.py` |
| Headroom from class-pure merging (Table 5.5; slide 22) | `validate_direction.py --skip 2,3,4 --keep_ratio 0.3` (experiment 1) |
| Attempt 2, main result and decomposition (Tables 5.6–5.7, Figs. 5.3–5.4; slides 23–25) | `exp5_ontology_supernodes.py --ratio 0.1 --mesh_levels dm` |
| Robustness to revealing concepts (Table 5.8, Fig. 5.5; slide 26) | `exp5_ontology_supernodes.py --mesh_levels dm,dm_org,dm_org_metab` |
| 30 % of papers kept (Table 5.9, Fig. 5.6; slide 27) | `exp5_ontology_supernodes.py --ratio 0.3` |
| Weak word features (Table 5.10) | `exp5_ontology_supernodes.py --settings full,weak` (the `weak` setting) |

The exact command lines are in `scripts/run_thesis_experiments.sh`.

### Variant names used in the Attempt 2 output

| Name in the CSV / summary | Meaning |
|---|---|
| `base` | plain STPGC |
| `feat+MeSH`, `feat+MeSH_shuffled`, `feat+random` | tags (or shuffled tags, or 64 random numbers) added to the supernode features only |
| `pseudo:X` | predicted labels for unlabelled supernodes, from word features only |
| `pseudo:X+MeSH`, `pseudo:X+MeSH_shuffled` | predicted labels from words + tags (or + shuffled tags) |
| `feat+pseudo:MeSH` | **ours**: tags in the features and in the label predictor |
| `feat+pseudo:MeSH_shuf` | the same with shuffled tags (main control) |
| `full:X`, `full:X+MeSH`, `full:X+MeSH_shuffled` | no coarsening; network trained on the full graph |

Removal levels (`--mesh_levels`):
- `dm`: the Diabetes Mellitus branch (tree numbers `C18.452.394.750`, `C19.246`).
- `dm_org`: additionally Organisms (`B`), Persons (`M01`) and check tags such as *Humans*, *Male* and *Rats*.
- `dm_org_metab`: additionally all of `C18` and `C19`.

## Installation

```bash
# Python 3.10+; install PyTorch for your machine first (https://pytorch.org)
pip install -r requirements.txt
python src/stpgc_setup.py third_party/STPGC     # clones github.com/BITNEO/STPGC and patches it
```

The three patches in `stpgc_setup.py` only make the official code run with current libraries:
- one for how NumPy ≥ 2 saves files;
- two that make the `torch_sparse` and `gcn_lib` imports optional, since those packages are only needed for OGB datasets.

None of them changes the algorithm. The thesis used STPGC commit `9f73ec9`.

## Data

Three raw inputs go in `data/raw/`:

| File | Source |
|---|---|
| `pubmed-diabetes/data/Pubmed-Diabetes.NODE.paper.tab` | LINQS PubMed Diabetes archive (PMIDs, labels, 500 word features) |
| `desc2026.xml` | MeSH 2026 descriptor file, U.S. National Library of Medicine |
| `pmid_mesh.csv` | MeSH descriptors of every paper, made by `fetch_mesh.py` |

```bash
# 1. download the LINQS archive and desc2026.xml (internet needed)
python src/build_data.py --raw_dir data/raw --download_only
# 2. fetch MeSH descriptors from NCBI (about 100 requests; an NCBI API key makes it faster)
python src/fetch_mesh.py --node_tab data/raw/pubmed-diabetes/data/Pubmed-Diabetes.NODE.paper.tab --out data/raw/pmid_mesh.csv
# 3. build the processed files
python src/build_data.py --raw_dir data/raw --out_dir data/processed --pyg_root data/pyg
```

On the real data, `build_data.py` should report:
- 17,754 one-to-one matches, 7 ambiguous papers and 1,956 papers with no match;
- 17,754 verified papers;
- about 10,053 concepts, with about 72.7 concepts per paper.

**Exact reproduction.** PubMed indexing can change over time, so a fresh `fetch_mesh.py` run may differ slightly from the annotations used in the thesis. [To be added by the author: the `pmid_mesh.csv` used for the thesis, and the three processed files, in `data/`.] With those files you can skip steps 1–3.

The Planetoid PubMed and Cora graphs are downloaded automatically by PyTorch Geometric into `data/pyg/`.

## Running

**Quick check that everything runs (no internet, CPU is fine).** This uses synthetic MeSH data, so the numbers mean nothing:

```bash
bash tests/run_smoke.sh          # set PYTHON=python3 if needed
```

**All thesis experiments:**

```bash
bash scripts/run_thesis_experiments.sh
```

A GPU is strongly recommended; the thesis runs were done on free Colab and Kaggle T4 GPUs. One Attempt 2 run (one split, one label rate, all variants) takes a few minutes on a T4.

Each script appends its results to a CSV file after every split, so an interrupted run can be resumed by rerunning the same command. To print the tables again from saved CSVs:

```bash
python src/exp5_ontology_supernodes.py --out_dir results/runs/attempt2_main --summary
```

### On Kaggle or Colab

1. Upload this folder, plus `data/processed`, as a dataset or to Drive.
2. Turn on a GPU.
3. Run:
   ```
   !pip install -q torch_geometric ogb
   !python src/stpgc_setup.py third_party/STPGC
   ```
4. Run the commands from `scripts/run_thesis_experiments.sh` one block at a time, prefixed with `!`.

## Experimental protocol

- **Splits.** Each of 10 seeds uses 2,000 test papers and 500 validation papers. The training set holds 0.5 / 1 / 2 % of all papers (89 / 178 / 355), drawn in proportion to the class sizes. Every method uses the same splits.
- **Label visibility (`--protocols strict`, used for all PubMed results).** Only the labels of training papers are used anywhere in coarsening and training. Validation labels are used only for model selection and for choosing thresholds. Test labels are used only for the final accuracy. `--protocols code` runs the official STPGC label handling unchanged; it is used only to reproduce the published Cora numbers.
- **Network.** A two-layer graph convolutional network with 256 hidden units and dropout 0.5, trained with Adam (learning rate 0.01, weight decay 5e-4) for up to 200 epochs. After epoch 100 it stops early on validation loss.
- **STPGC settings.** θ₁ = 10, chosen on validation; θ₂ = 1 % of nodes; DropEdge 0.1.
- **Tag vectors.** Concepts are encoded as binary → inverse document frequency → L2 normalisation → truncated SVD to 64 dimensions → L2 normalisation. In Attempt 2 the tag block is scaled so that its average norm equals the word block's.
- **Predicted labels.** A logistic regression is trained on the training papers only. Its class probabilities are averaged per supernode, and a supernode without training papers gets the top class if its probability is at least τ ∈ {0, 0.6, 0.8}, chosen on validation.
- **Statistics.** Comparisons use paired t-tests over the 10 splits, with Holm correction within each ratio, removal level and label rate.

## What was tested

`tests/run_smoke.sh` was run end to end on CPU (Python 3.13, PyTorch 2.15, PyTorch Geometric 2.8.1). It covered:
- synthetic data generation and `build_data.py`;
- cloning and patching STPGC;
- the Cora reproduction path;
- Attempt 1 with all guides;
- diagnostic experiments 1–4;
- Attempt 2 with all removal levels and both feature settings, plus the summary.

On Cora, the official-code path gave 82.6 % at 50 % kept, matching the published 82.8 ± 0.4. Live downloads from LINQS, NCBI and the National Library of Medicine could not be tested in that environment. `fetch_mesh.py`'s XML parsing was tested on a sample response. The thesis numbers themselves come from the GPU runs logged in `results/thesis_logs/`.

## References

- X. Wu, R.-H. Li, X. Li, K. Zhao, H. Qin, G. Wang. *Scalable Topology-Preserving Graph Coarsening: Concepts and Algorithms.* ICML 2026, PMLR 306.
- G. Namata, B. London, L. Getoor, B. Huang. *Query-driven Active Surveying for Collective Classification.* MLG workshop, 2012 (PubMed Diabetes).
- Z. Yang, W. Cohen, R. Salakhutdinov. *Revisiting Semi-Supervised Learning with Graph Embeddings.* ICML 2016 (Planetoid).
- U.S. National Library of Medicine. *Medical Subject Headings (MeSH).*
