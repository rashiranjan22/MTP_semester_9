"""
exp5_ontology_supernodes.py   (thesis: ATTEMPT 2, Sections 4.7-4.9 and 5.6-5.10)
Experiment 5: does MeSH help when it is used INSIDE the coarsened graph as
(a) supernode features and/or (b) supervision for unlabelled supernodes?

Coarsening: STPGC (Wu et al., ICML 2026), strict protocol (training labels only),
done ONCE per split; every variant below is trained on the same coarse graph,
so differences come only from how MeSH is used.

MeSH = MeSH with the Diabetes Mellitus subtree removed (no label leakage),
IDF-weighted, SVD-64, rows L2-normalised (built by stpgc_protocols.build_guides).

Variants (trained with STPGC's own GCN trainer):
  base                    supernode features X, supernode labels from training nodes
  feat+MeSH               supernode features [X, MeSH]           (MeSH averaged per supernode)
  feat+MeSH_shuffled      [X, shuffled MeSH]                     control
  feat+random             [X, random block]                      control
  pseudo:X                + predicted labels for unlabelled supernodes from a classifier on X
  pseudo:X+MeSH           ... classifier on [X, MeSH]
  pseudo:X+MeSH_shuffled  ... classifier on [X, shuffled MeSH]   control
  feat+pseudo:MeSH        feat+MeSH and pseudo:X+MeSH together
  feat+pseudo:MeSH_shuf   the same with shuffled MeSH            control
  full:X / full:X+MeSH / full:X+MeSH_shuffled   uncoarsened references (same trainer)
Every classifier is trained on TRAINING labels only. The confidence threshold
for predicted labels is chosen by VALIDATION accuracy. Appended blocks are scaled
to the average row norm of X so no block dominates by magnitude.

Feature settings: 'full' = the 500 TF-IDF features; 'weak' = TF-IDF compressed
to --weak_dim dimensions with an unsupervised SVD (simulates weak node features).

MeSH removal levels (--mesh_levels, robustness check): dm (default), dm_org (also organisms,
age groups and check tags such as Rats/Mice/Humans), dm_org_metab (also all metabolic and endocrine
disease terms). Variants without MeSH are computed once per split and copied to every level.

Results are appended to CSV after every split (a disconnect loses at most one split).

  python exp5_ontology_supernodes.py --data_dir DATA --stpgc_dir GNN --out_dir OUT --rates 0.005 --seeds 10
  python exp5_ontology_supernodes.py --out_dir OUT --summary          # tables from all CSVs in OUT
"""
import argparse, glob, os, sys, time
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from scipy import stats
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, normalize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stpgc_protocols as S                                        # noqa: E402

ORDER = ["full:X", "full:X+MeSH", "full:X+MeSH_shuffled", "base", "feat+MeSH", "feat+MeSH_shuffled",
         "feat+random", "pseudo:X", "pseudo:X+MeSH", "pseudo:X+MeSH_shuffled", "feat+pseudo:MeSH",
         "feat+pseudo:MeSH_shuf"]


CHECK_TAGS = {"humans", "animals", "male", "female", "pregnancy", "infant", "infant, newborn", "child",
              "child, preschool", "adolescent", "adult", "young adult", "middle aged", "aged",
              "aged, 80 and over", "rats", "mice", "rats, wistar", "rats, sprague-dawley", "mice, inbred strains",
              "cattle", "dogs", "rabbits", "swine", "cats", "guinea pigs", "cricetinae", "chick embryo"}
LEVELS = {
    "dm": "Diabetes Mellitus subtree removed (default; removes the label-naming terms)",
    "dm_org": "dm + all Organisms terms (MeSH tree B), Persons/age groups (M01) and check tags (Humans, Rats, Male, ...)",
    "dm_org_metab": "dm_org + every Nutritional/Metabolic (C18) and Endocrine (C19) disease term",
}


def mesh_guide(data_dir, level, n, svd_dim=64):
    """Row-normalised MeSH embedding (binary -> IDF -> L2 -> SVD-64 -> L2) after removing a set of
    concepts. Same pipeline as stpgc_protocols.build_guides for level 'dm'. Returns (embedding, n_dropped)."""
    M = sp.load_npz(os.path.join(data_dir, "mesh.npz")).tocsr().astype(np.float64)
    M.data[:] = 1.0
    vocab = pd.read_csv(os.path.join(data_dir, "mesh_vocab.tsv"), sep="\t")
    names = vocab["name"].astype(str).str.strip().str.lower().tolist()
    trees = [[t.strip() for t in str(tn).split(";") if t.strip()] for tn in vocab["tree_numbers"].fillna("")]
    roots = [t for nm, tr in zip(names, trees) if nm == "diabetes mellitus" for t in tr]
    assert roots, "Diabetes Mellitus not found in mesh_vocab.tsv"
    prefixes = list(roots)
    if level in ("dm_org", "dm_org_metab"):
        prefixes += ["B", "M01"]
    if level == "dm_org_metab":
        prefixes += ["C18", "C19"]
    elif level not in LEVELS:
        raise ValueError(level)

    def hit(t, p):
        return t == p or t.startswith(p + ".") or (len(p) <= 3 and t.startswith(p))

    drop = [int(c) for c, nm, tr in zip(vocab["col"], names, trees)
            if any(hit(t, p) for t in tr for p in prefixes) or (level != "dm" and nm in CHECK_TAGS)]
    keep = np.setdiff1d(np.arange(M.shape[1]), drop)
    M = M[:, keep]
    df = np.asarray(M.sum(0)).ravel()
    M = normalize(M @ sp.diags(np.log((1 + n) / (1 + df)) + 1.0))
    return normalize(TruncatedSVD(svd_dim, random_state=0).fit_transform(M)), len(drop)


def scaled(block, ref):
    """Scale a block so its mean row norm equals that of ref."""
    r = np.linalg.norm(ref, axis=1).mean() / (np.linalg.norm(block, axis=1).mean() + 1e-12)
    return (block * r).astype(np.float32)


def run(a):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(a.out_dir, exist_ok=True)
    x_t, y_t, ei, _ = S.load_dataset("pubmed", a.pyg_root, a.data_dir)
    n, K = len(y_t), int(y_t.max()) + 1
    y = y_t.numpy()
    print(f"device={dev} nodes={n} directed_edges={ei.shape[1]} (expect 17754 / 72736 for the verified subgraph)")
    levels = a.mesh_levels.split(",")
    perm = np.random.default_rng(0).permutation(n)              # same shuffle as stpgc_protocols.build_guides
    G = {}
    for lv in levels:
        emb, nd = mesh_guide(a.data_dir, lv, n)
        G[lv] = (emb, emb[perm])
        print(f"  MeSH level '{lv}': dropped {nd} concepts, kept {sp.load_npz(os.path.join(a.data_dir, 'mesh.npz')).shape[1] - nd}  ({LEVELS[lv]})")
    rng = np.random.default_rng(0)
    X_full = x_t.numpy().astype(np.float32)
    settings = {}
    for s_ in a.settings.split(","):
        if s_ == "full":
            settings[s_] = X_full
        elif s_ == "weak":
            settings[s_] = TruncatedSVD(a.weak_dim, random_state=0).fit_transform(X_full).astype(np.float32)
        else:
            raise ValueError(s_)
    mod = S.load_stpgc(a.stpgc_dir, True)
    from torch_geometric.utils import add_self_loops
    eid = ei.to(dev)
    taus = [float(t) for t in a.taus.split(",")]
    out_csv = os.path.join(a.out_dir, f"exp5_{time.strftime('%Y%m%d_%H%M%S')}.csv")
    t0 = time.time()

    for rate in [float(r) for r in a.rates.split(",")]:
        for seed in range(a.seed_start, a.seed_start + a.seeds):
            masks = S.make_split(y, rate, seed)
            train, val, test = masks
            res, o2n, ctime = S.run_stpgc(mod, x_t, y_t, ei, masks, "strict", a.ratio, a.theta1, a.drop_edge)
            k = res["new_x"].shape[0]
            nodes = np.fromiter(o2n.keys(), dtype=np.int64)
            sup = np.fromiter(o2n.values(), dtype=np.int64)
            Pm = sp.csr_matrix((np.ones(len(nodes)), (sup, nodes)), shape=(k, n))
            Pm = sp.diags(1.0 / np.maximum(np.asarray(Pm.sum(1)).ravel(), 1)) @ Pm     # mean over members
            tl, tm, vl, vm, allc = S.supernode_labels(o2n, y_t, masks, "strict", k, K)
            cei = add_self_loops(res["new_edge_index"], num_nodes=k)[0].to(dev)
            rows = []

            def fit(F_node, labels, mask, tag, setting, extra=None):
                cx = torch.tensor(np.asarray(Pm @ F_node), dtype=torch.float32, device=dev)
                xf = torch.tensor(F_node, dtype=torch.float32, device=dev)
                acc, vacc = S.train_eval(cx, cei, labels, mask, vl, vm, xf, eid, y_t, val, test, seed, dev)
                rows.append(dict(setting=setting, rate=rate, seed=seed, variant=tag, acc=acc, val_acc=vacc,
                                 kept=k / n, train_supernodes=int(mask.sum()), **(extra or {})))
                return vacc

            def pseudo(F_node, F_src, tag, setting):
                Z = StandardScaler().fit_transform(F_src)
                prob = LogisticRegression(max_iter=3000).fit(Z[train], y[train]).predict_proba(Z)
                Ps = np.asarray(Pm @ prob)
                conf, lab = Ps.max(1), Ps.argmax(1)
                sup_true = allc.argmax(1)
                best = None
                for tau in taus:
                    add = (~tm) & (conf >= tau)
                    labels = np.where(tm, tl, lab)
                    cx = torch.tensor(np.asarray(Pm @ F_node), dtype=torch.float32, device=dev)
                    xf = torch.tensor(F_node, dtype=torch.float32, device=dev)
                    acc, vacc = S.train_eval(cx, cei, labels, tm | add, vl, vm, xf, eid, y_t, val, test, seed, dev)
                    if best is None or vacc > best["val_acc"]:
                        best = dict(acc=acc, val_acc=vacc, tau=tau, n_pseudo=int(add.sum()),
                                    pseudo_acc=float((lab[add] == sup_true[add]).mean()) if add.any() else np.nan,
                                    train_supernodes=int((tm | add).sum()))
                rows.append(dict(setting=setting, rate=rate, seed=seed, variant=tag, kept=k / n, **best))

            NO_MESH = ("full:X", "base", "feat+random", "pseudo:X")
            for fs, X in settings.items():
                R = scaled(rng.standard_normal((n, 64)), X)
                XR = np.hstack([X, R])
                first = None
                for lv in levels:
                    setting = fs if lv == "dm" else f"{fs}|{lv}"
                    M, Msh = scaled(G[lv][0], X), scaled(G[lv][1], X)
                    XM, XMs = np.hstack([X, M]), np.hstack([X, Msh])
                    if first is None:                           # variants without MeSH: compute once
                        start = len(rows)
                        if not a.skip_full:
                            xf = torch.tensor(X, dtype=torch.float32, device=dev)
                            acc, vacc = S.train_eval(xf, eid, y, train, y, val, xf, eid, y_t, val, test, seed, dev)
                            rows.append(dict(setting=setting, rate=rate, seed=seed, variant="full:X", acc=acc,
                                             val_acc=vacc, kept=1.0, train_supernodes=int(train.sum())))
                        fit(X, tl, tm, "base", setting)
                        fit(XR, tl, tm, "feat+random", setting)
                        pseudo(X, X, "pseudo:X", setting)
                        first = [dict(r) for r in rows[start:]]
                    else:                                       # identical models: copy, marked as copies
                        rows.extend(dict(r, setting=setting, copied=True) for r in first)
                    if not a.skip_full:
                        for tag, F_ in (("full:X+MeSH", XM), ("full:X+MeSH_shuffled", XMs)):
                            xf = torch.tensor(F_, dtype=torch.float32, device=dev)
                            acc, vacc = S.train_eval(xf, eid, y, train, y, val, xf, eid, y_t, val, test, seed, dev)
                            rows.append(dict(setting=setting, rate=rate, seed=seed, variant=tag, acc=acc,
                                             val_acc=vacc, kept=1.0, train_supernodes=int(train.sum())))
                    fit(XM, tl, tm, "feat+MeSH", setting)
                    fit(XMs, tl, tm, "feat+MeSH_shuffled", setting)
                    pseudo(X, XM, "pseudo:X+MeSH", setting)
                    pseudo(X, XMs, "pseudo:X+MeSH_shuffled", setting)
                    pseudo(XM, XM, "feat+pseudo:MeSH", setting)
                    pseudo(XMs, XMs, "feat+pseudo:MeSH_shuf", setting)

            df = pd.DataFrame(rows)
            df.to_csv(out_csv, mode="a", header=not os.path.exists(out_csv), index=False)
            msg = "  ".join(f"{r['setting']}:{r['variant']}={r['acc']:.3f}" for r in rows
                            if r["variant"] in ("base", "feat+pseudo:MeSH") and not r.get("copied"))
            print(f"rate={rate} seed={seed} ratio={a.ratio} kept={k / n:.3f} ({time.time() - t0:.0f}s)  {msg}", flush=True)
    print(f"\nSaved {out_csv}")
    summary(a.out_dir)


def summary(out_dir):
    files = sorted(glob.glob(os.path.join(out_dir, "exp5_*.csv")))
    if not files:
        print("no exp5 CSV files in", out_dir); return
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df = df.drop_duplicates(subset=["setting", "rate", "seed", "variant"], keep="last")
    pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)
    df["variant"] = pd.Categorical(df["variant"], [v for v in ORDER if v in set(df["variant"])], ordered=True)
    g = df.groupby(["setting", "variant", "rate"], observed=True)["acc"]
    cell = g.apply(lambda s: f"{100 * s.mean():.1f} ± {100 * s.std():.1f}" if len(s) > 1 else f"{100 * s.mean():.1f}")
    print(f"\n=== Test accuracy (%), mean ± std over seeds  [files: {len(files)}, seeds per cell: "
          f"{int(g.size().min())}-{int(g.size().max())}] ===")
    print(cell.unstack("rate").to_string())

    contrasts = [("base", "feat+MeSH"), ("feat+MeSH_shuffled", "feat+MeSH"), ("feat+random", "feat+MeSH"),
                 ("pseudo:X", "pseudo:X+MeSH"), ("pseudo:X+MeSH_shuffled", "pseudo:X+MeSH"),
                 ("base", "pseudo:X"),
                 ("base", "feat+pseudo:MeSH"), ("feat+pseudo:MeSH_shuf", "feat+pseudo:MeSH"),
                 ("full:X", "feat+pseudo:MeSH"), ("full:X", "full:X+MeSH"), ("full:X+MeSH", "feat+pseudo:MeSH"),
                 ("pseudo:X", "feat+pseudo:MeSH")]          # ontology-specific gain on top of pseudo-labelling
    out = []
    piv = df.pivot_table(index=["setting", "rate", "seed"], columns="variant", values="acc", observed=True)
    for (setting, rate), sub in piv.groupby(level=["setting", "rate"]):
        for a_, b_ in contrasts:
            if a_ in sub and b_ in sub:
                d = (sub[b_] - sub[a_]).dropna()
                p = stats.ttest_1samp(d, 0).pvalue if len(d) > 1 else np.nan
                out.append(dict(setting=setting, rate=rate, contrast=f"{b_}  vs  {a_}",
                                diff_points=100 * d.mean(), std=100 * d.std(), n=len(d), p=p))
    od = pd.DataFrame(out)
    if len(od):
        od["p_holm"] = od.groupby(["setting", "rate"])["p"].transform(lambda s: S.holm(s.values))
        od["verdict"] = np.where((od.p_holm < 0.05) & (od.diff_points > 0), "BETTER",
                                 np.where((od.p_holm < 0.05) & (od.diff_points < 0), "worse", "no clear difference"))
        print("\n=== Key comparisons (accuracy points; paired over seeds; Holm within setting/rate) ===")
        print(od.round(3).to_string(index=False))
        od.to_csv(os.path.join(out_dir, "exp5_comparisons.csv"), index=False)
    print("\nHow to read: MeSH helps only if 'X vs MeSH' rows are BETTER *and* MeSH also beats its shuffled/random controls.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="")
    ap.add_argument("--stpgc_dir", default="/content/STPGC/GNN")
    ap.add_argument("--pyg_root", default="/content/pyg_data")
    ap.add_argument("--out_dir", default="./exp5_results")
    ap.add_argument("--rates", default="0.005,0.01,0.02")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--seed_start", type=int, default=0)
    ap.add_argument("--ratio", type=float, default=0.1, help="fraction of nodes kept by STPGC")
    ap.add_argument("--theta1", type=int, default=10)
    ap.add_argument("--drop_edge", type=float, default=0.1)
    ap.add_argument("--settings", default="full,weak")
    ap.add_argument("--weak_dim", type=int, default=16)
    ap.add_argument("--mesh_levels", default="dm", help="comma list of " + ",".join(LEVELS) + " (robustness check)")
    ap.add_argument("--taus", default="0,0.6,0.8", help="confidence thresholds for predicted labels")
    ap.add_argument("--skip_full", action="store_true", help="skip the uncoarsened references")
    ap.add_argument("--summary", action="store_true", help="only print tables from existing CSVs")
    a = ap.parse_args()
    if a.summary:
        summary(a.out_dir)
    else:
        if not a.data_dir:
            sys.exit("--data_dir is required (folder with verified_idx.npy, mesh.npz, mesh_vocab.tsv)")
        run(a)


if __name__ == "__main__":
    main()
