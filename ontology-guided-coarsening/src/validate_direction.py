"""
validate_direction.py   (thesis: DIAGNOSTICS, Sections 3.5-3.6 and 5.5)
Four diagnostic experiments on PubMed Diabetes + MeSH (run before the STPGC variants).

  Exp 1  Headroom (oracle) test: does making merges more class-pure improve
         node-classification accuracy at low label rates? Uses a simple,
         transparent greedy-matching coarsener (NOT STPGC or GBNC) and trains a
         GCN on the coarse graph, evaluating on the original graph.
  Exp 2  Edge test: does MeSH similarity tell same-class edges from cross-class
         edges BEYOND what TF-IDF similarity already tells?
  Exp 3  Label-proxy probe: how well does MeSH ALONE predict the class, and does
         that survive removing the diabetes terms?
  Exp 4  Ontology for supervision: after coarsening, label the supernodes that
         contain no training node using a classifier trained on training labels
         only (MeSH without the diabetes subtree vs TF-IDF vs self-training vs
         shuffled/random controls). Thresholds are chosen on validation only.

INPUT FILES (put them in --data_dir):
  verified_idx.npy  int array, length N (17,754): for each verified node, its
                    index in the PyTorch Geometric Planetoid PubMed node order.
  mesh.npz          scipy.sparse matrix, shape (N, C), saved with
                    scipy.sparse.save_npz. Row i must belong to the node
                    verified_idx[i]. Direct descriptors + ancestors. Any
                    weighting is fine; the script binarises it and applies its
                    own IDF.
  mesh_vocab.tsv    OPTIONAL but strongly recommended. Tab-separated, header
                    row, one row per matrix column, columns:
                      col  ui  name  tree_numbers
                    tree_numbers separated by ';' (e.g. C18.452.394.750;C19.246)
                    Needed for the "diabetes removed" controls.

Usage (from the repository root):
  python src/validate_direction.py --data_dir data/processed --pyg_root data/pyg --seeds 10 --skip 1,4
Test the pipeline without the MeSH files (synthetic MeSH, real graph):
  python src/validate_direction.py --demo --pyg_root data/pyg
"""
import argparse, os, time
import numpy as np
import scipy.sparse as sp
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import stats
from sklearn.preprocessing import normalize, StandardScaler
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, f1_score
from sklearn.model_selection import StratifiedKFold


# ----------------------------------------------------------------- data ----
def load_pubmed(root):
    from torch_geometric.datasets import Planetoid
    d = Planetoid(root, "PubMed")[0]
    return d.x.numpy().astype(np.float32), d.y.numpy(), d.edge_index.numpy()


def induced_edges(edge_index, idx, n_full):
    pos = -np.ones(n_full, dtype=np.int64)
    pos[idx] = np.arange(len(idx))
    u, v = pos[edge_index[0]], pos[edge_index[1]]
    keep = (u >= 0) & (v >= 0) & (u != v)
    a, b = np.minimum(u[keep], v[keep]), np.maximum(u[keep], v[keep])
    return np.unique(np.stack([a, b], 1), axis=0)          # (m, 2), u < v


def adjacency(edges, n):
    A = sp.coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n, n))
    return (A + A.T).tocsr()


def idf_rows(M):
    M = M.tocsr().astype(np.float64)
    M.data[:] = 1.0
    df = np.asarray(M.sum(0)).ravel()
    idf = np.log((1 + M.shape[0]) / (1 + df)) + 1.0
    return normalize(M @ sp.diags(idf), norm="l2").tocsr()


def svd_embed(M, dim, seed=0):
    return TruncatedSVD(dim, random_state=seed).fit_transform(M).astype(np.float32)


def diabetes_columns(vocab):
    """Two removal levels: the MeSH subtree under 'Diabetes Mellitus', and any
    concept whose name contains 'diabet' (broader, includes complications)."""
    names = vocab["name"].astype(str)
    substring = set(vocab.loc[names.str.lower().str.contains("diabet"), "col"].astype(int))
    roots = vocab.loc[names.str.strip().str.lower() == "diabetes mellitus", "tree_numbers"]
    prefixes = [t.strip() for s in roots.dropna() for t in str(s).split(";") if t.strip()]
    subtree = set()
    if prefixes:
        for c, tn in zip(vocab["col"].astype(int), vocab["tree_numbers"].fillna("")):
            for t in str(tn).split(";"):
                t = t.strip()
                if any(t == p or t.startswith(p + ".") for p in prefixes):
                    subtree.add(c)
                    break
    return sorted(subtree), sorted(substring), prefixes


def drop_cols(M, cols):
    keep = np.setdiff1d(np.arange(M.shape[1]), np.array(cols, dtype=np.int64))
    return M[:, keep]


def make_demo(y, rng, C=2000, signal=0.35):
    """Synthetic MeSH: random concepts + class-name concepts for a fraction of
    nodes. Only for checking that the pipeline runs."""
    n, K = len(y), int(y.max()) + 1
    rows, cols = [], []
    for i in range(n):
        c = rng.choice(np.arange(K + 1, C), size=rng.poisson(30) + 1, replace=False)
        rows += [i] * len(c); cols += list(c)
        rows.append(i); cols.append(0)                      # "Diabetes Mellitus"
        if rng.random() < signal:
            rows.append(i); cols.append(1 + y[i])           # class-name concept
    M = sp.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, C)).tocsr()
    names = ["Diabetes Mellitus"] + [f"Diabetes Mellitus, demo class {k}" for k in range(K)]
    names += [f"concept_{j}" for j in range(K + 1, C)]
    trees = ["C18.452.394.750"] + [f"C18.452.394.750.{k:03d}" for k in range(K)]
    trees += [f"Z01.{j:05d}" for j in range(K + 1, C)]
    vocab = pd.DataFrame({"col": np.arange(C), "ui": [f"D{j:06d}" for j in range(C)],
                          "name": names, "tree_numbers": trees})
    return M, vocab


# --------------------------------------------------------------- splits ----
def make_split(y, rate, seed, n_val=500, n_test=2000):
    """Fixed-size val/test; stratified train of size rate*N from the rest;
    everything else is the unlabelled pool."""
    rng = np.random.default_rng(seed)
    n, K = len(y), int(y.max()) + 1
    perm = rng.permutation(n)
    test, val, rest = perm[:n_test], perm[n_test:n_test + n_val], perm[n_test + n_val:]
    n_train = max(int(round(rate * n)), K)
    frac = np.bincount(y[rest], minlength=K) / len(rest)
    train = []
    for c in range(K):
        cand = rest[y[rest] == c]
        k = max(1, int(round(n_train * frac[c])))
        train.append(rng.choice(cand, size=min(k, len(cand)), replace=False))
    train = np.concatenate(train)
    return train, val, test


def ci95(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return float("nan")
    return float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))


# ------------------------------------------------ Exp 3: label proxy -------
def exp3_probe(blocks, y, rates, seeds):
    rows = []
    for rate in rates:
        for seed in seeds:
            tr, _, te = make_split(y, rate, seed)
            for name, Z in blocks.items():
                clf = LogisticRegression(max_iter=3000)
                clf.fit(Z[tr], y[tr])
                p = clf.predict(Z[te])
                rows.append(dict(rate=rate, seed=seed, block=name,
                                 acc=(p == y[te]).mean(),
                                 macro_f1=f1_score(y[te], p, average="macro")))
    return pd.DataFrame(rows)


def class_name_table(Mbin, y, vocab):
    """Share of each class whose MeSH set contains each diabetes-type concept."""
    if vocab is None:
        return None
    names = vocab["name"].astype(str)
    sel = vocab[names.str.lower().str.startswith("diabetes mellitus")]
    K = int(y.max()) + 1
    out = {}
    for c, nm in zip(sel["col"].astype(int), sel["name"]):
        has = np.asarray(Mbin[:, c].todense()).ravel() > 0
        out[nm] = [has[y == k].mean() for k in range(K)]
    return pd.DataFrame(out, index=[f"class {k}" for k in range(K)]).T.round(3)


# ------------------------------------------------ Exp 2: edge test ---------
def row_cos(Z, e):
    if sp.issparse(Z):
        return np.asarray(Z[e[:, 0]].multiply(Z[e[:, 1]]).sum(1)).ravel()
    Zn = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)
    return (Zn[e[:, 0]] * Zn[e[:, 1]]).sum(1)


def exp2_edges(signals, edges, y, seed=0):
    same = (y[edges[:, 0]] == y[edges[:, 1]]).astype(int)
    single = {k: roc_auc_score(same, s) for k, s in signals.items()}
    base = "TF-IDF cosine"
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)

    def cv_auc(F_):
        F_ = StandardScaler().fit_transform(F_)
        aucs = []
        for tr, te in skf.split(F_, same):
            m = LogisticRegression(max_iter=2000).fit(F_[tr], same[tr])
            aucs.append(roc_auc_score(same[te], m.predict_proba(F_[te])[:, 1]))
        return np.mean(aucs), np.std(aucs)

    b_mean, b_sd = cv_auc(signals[base][:, None])
    rows = [dict(model=f"{base} only", cv_auc=b_mean, sd=b_sd, gain_over_tfidf=0.0)]
    for k, s in signals.items():
        if k == base:
            continue
        m_, sd_ = cv_auc(np.stack([signals[base], s], 1))
        rows.append(dict(model=f"{base} + {k}", cv_auc=m_, sd=sd_, gain_over_tfidf=m_ - b_mean))
    return same.mean(), single, pd.DataFrame(rows)


# ------------------------------------------------ Exp 1: headroom ----------
def coarsen_matching(A, n_target, known, constrained, rng, max_rounds=200):
    """Greedy normalised heavy-edge matching, repeated until n_target clusters.
    known[i] = class label the constraint may use, or -1.
    If constrained, merges between clusters with DIFFERENT known labels are only
    used as a last resort (soft constraint), so every mode reaches the same size."""
    n = A.shape[0]
    assign = np.arange(n)
    clab = known.astype(np.int64).copy()
    T = sp.triu(A, 1).tocoo()
    u0, v0, w0 = T.row, T.col, T.data
    k = n
    for _ in range(max_rounds):
        if k <= n_target:
            break
        cu, cv = assign[u0], assign[v0]
        m = cu != cv
        a, b = np.minimum(cu[m], cv[m]), np.maximum(cu[m], cv[m])
        W = sp.coo_matrix((w0[m], (a, b)), shape=(k, k)).tocsr().tocoo()
        a, b, w = W.row, W.col, W.data
        if len(w) == 0:
            break
        deg = np.bincount(a, w, k) + np.bincount(b, w, k)
        score = w / np.sqrt(deg[a] * deg[b]) + 1e-9 * rng.random(len(w))
        if constrained:
            conflict = (clab[a] >= 0) & (clab[b] >= 0) & (clab[a] != clab[b])
            score = score - 10.0 * conflict                 # conflicting merges go last
        need = k - n_target
        matched = np.zeros(k, bool)
        rep = np.arange(k)
        merges = 0
        for i in np.argsort(-score):
            x, z = a[i], b[i]
            if matched[x] or matched[z]:
                continue
            matched[x] = matched[z] = True
            rep[z] = x
            merges += 1
            if merges >= need:
                break
        if merges == 0:
            break
        _, newid = np.unique(rep, return_inverse=True)
        k_new = newid.max() + 1
        has = clab >= 0
        lo = np.full(k_new, np.iinfo(np.int64).max); hi = np.full(k_new, -1, dtype=np.int64)
        np.minimum.at(lo, newid[has], clab[has]); np.maximum.at(hi, newid[has], clab[has])
        clab = np.where((hi >= 0) & (lo == hi), hi, -1)     # mixed or unknown -> -1
        assign = newid[assign]
        k = k_new
    return assign, k


def build_coarse(A, X, y, assign, K):
    """Coarse adjacency/features plus two diagnostics that use ALL true labels
    (analysis only): supernode purity and coarse-graph homophily."""
    n = len(y)
    k = assign.max() + 1
    P = sp.csr_matrix((np.ones(n), (np.arange(n), assign)), shape=(n, k))
    size = np.asarray(P.sum(0)).ravel()
    Xc = (P.T @ X) / size[:, None]
    Ac = (P.T @ A @ P).tolil(); Ac.setdiag(0); Ac = Ac.tocsr(); Ac.eliminate_zeros()
    allc = np.zeros((k, K)); np.add.at(allc, (assign, y), 1)
    purity = allc.max(1).sum() / n
    maj = allc.argmax(1)
    Tc = sp.triu(Ac, 1).tocoo()
    homo = (Tc.data * (maj[Tc.row] == maj[Tc.col])).sum() / Tc.data.sum() if Tc.nnz else float("nan")
    return P, size, Ac, Xc.astype(np.float32), allc, purity, homo


def to_torch_norm(A):
    A = sp.csr_matrix(A) + sp.eye(A.shape[0])
    d = np.asarray(A.sum(1)).ravel()
    Dm = sp.diags(1.0 / np.sqrt(d))
    A = (Dm @ A @ Dm).tocoo()
    i = torch.tensor(np.vstack([A.row, A.col]), dtype=torch.long)
    return torch.sparse_coo_tensor(i, torch.tensor(A.data, dtype=torch.float32), tuple(A.shape)).coalesce()


class GCN(torch.nn.Module):
    def __init__(self, i, h, o, p=0.5):
        super().__init__()
        self.l1, self.l2, self.p = torch.nn.Linear(i, h), torch.nn.Linear(h, o), p

    def forward(self, A, X):
        X = F.dropout(X, self.p, self.training)
        H = F.relu(torch.sparse.mm(A, self.l1(X)))
        H = F.dropout(H, self.p, self.training)
        return torch.sparse.mm(A, self.l2(H))


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_eval(A_tr, X_tr, y_tr, m_tr, A_full, X_full, y, val, test, seed, epochs=200, eval_every=10):
    """Train a 2-layer GCN on (A_tr, X_tr) using nodes in m_tr; pick the epoch with the
    best validation accuracy on the ORIGINAL graph; report test accuracy there.
    Returns (val_acc, test_acc, test_macro_f1, class probabilities on the original graph)."""
    torch.manual_seed(seed)
    K = int(y.max()) + 1
    model = GCN(X_tr.shape[1], 64, K).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    yt = torch.tensor(y_tr, device=DEVICE)
    mt = torch.tensor(m_tr, device=DEVICE)
    best_val, best_prob = -1, None
    for ep in range(1, epochs + 1):
        model.train(); opt.zero_grad()
        loss = F.cross_entropy(model(A_tr, X_tr)[mt], yt[mt])
        loss.backward(); opt.step()
        if ep % eval_every and ep != epochs:
            continue
        model.eval()
        with torch.no_grad():
            prob = torch.softmax(model(A_full, X_full), 1).cpu().numpy()
        v = (prob[val].argmax(1) == y[val]).mean()
        if v > best_val:
            best_val, best_prob = v, prob
    pred = best_prob.argmax(1)
    return best_val, (pred[test] == y[test]).mean(), f1_score(y[test], pred[test], average="macro"), best_prob


def exp1_headroom(A, X, y, rates, seeds, keep_ratio):
    n, K = len(y), int(y.max()) + 1
    A_full, X_full = to_torch_norm(A).to(DEVICE), torch.tensor(X).to(DEVICE)
    n_target = int(round(keep_ratio * n))
    rows = []
    for rate in rates:
        for seed in seeds:
            tr, val, te = make_split(y, rate, seed)
            nontest = np.setdiff1d(np.arange(n), te)
            m = np.zeros(n, bool); m[tr] = True
            _, acc, f1, _ = train_eval(A_full, X_full, y, m, A_full, X_full, y, val, te, seed)
            rows.append(dict(rate=rate, seed=seed, mode="full graph", acc=acc, macro_f1=f1,
                             kept=1.0, purity=float("nan"), coarse_homophily=float("nan")))
            known_train = -np.ones(n, np.int64); known_train[tr] = y[tr]
            known_oracle = -np.ones(n, np.int64); known_oracle[nontest] = y[nontest]
            modes = {
                "A unconstrained":              (known_train, False, tr),
                "B train-label preferred":      (known_train, True, tr),
                "C oracle-preferred merges":    (known_oracle, True, tr),
                "D oracle + non-test labels":   (known_oracle, True, nontest),
            }
            for mode, (known, constrained, label_src) in modes.items():
                rng = np.random.default_rng(seed)
                assign, k = coarsen_matching(A, n_target, known, constrained, rng)
                _, _, Ac, Xc, allc, purity, homo = build_coarse(A, X, y, assign, K)
                cnt = np.zeros((k, K)); np.add.at(cnt, (assign[label_src], y[label_src]), 1)
                _, acc, f1, _ = train_eval(to_torch_norm(Ac).to(DEVICE), torch.tensor(Xc).to(DEVICE),
                                           cnt.argmax(1), cnt.sum(1) > 0, A_full, X_full, y, val, te, seed)
                rows.append(dict(rate=rate, seed=seed, mode=mode, acc=acc, macro_f1=f1,
                                 kept=k / n, purity=purity, coarse_homophily=homo))
            print(f"  exp1 rate={rate} seed={seed} done", flush=True)
    return pd.DataFrame(rows)


def exp4_supervision(A, X, y, rates, seeds, keep_ratio, sources, taus):
    """Coarsen with mode B (realistic: training labels only). Supernodes with no
    training member normally get no label. Here they receive pseudo-labels:
    a node-level classifier is trained on TRAINING labels only, its class
    probabilities are averaged over each supernode's members, and supernodes
    whose top probability >= tau are labelled. tau is chosen per run by
    VALIDATION accuracy. Test labels are never used for any choice."""
    n, K = len(y), int(y.max()) + 1
    A_full, X_full = to_torch_norm(A).to(DEVICE), torch.tensor(X).to(DEVICE)
    n_target = int(round(keep_ratio * n))
    rows = []
    for rate in rates:
        for seed in seeds:
            tr, val, te = make_split(y, rate, seed)
            nontest = np.setdiff1d(np.arange(n), te)
            known = -np.ones(n, np.int64); known[tr] = y[tr]
            assign, k = coarsen_matching(A, n_target, known, True, np.random.default_rng(seed))
            P, size, Ac, Xc, allc, purity, homo = build_coarse(A, X, y, assign, K)
            A_c, X_c = to_torch_norm(Ac).to(DEVICE), torch.tensor(Xc).to(DEVICE)
            sup_true = allc.argmax(1)                         # diagnostic only
            cnt = np.zeros((k, K)); np.add.at(cnt, (assign[tr], y[tr]), 1)
            has_tr, y_tr = cnt.sum(1) > 0, cnt.argmax(1)
            base = dict(rate=rate, seed=seed, kept=k / n, purity=purity, coarse_homophily=homo,
                        labelled_supernodes_base=int(has_tr.sum()))

            v, acc, f1, prob_self = train_eval(A_c, X_c, y_tr, has_tr, A_full, X_full, y, val, te, seed)
            rows.append(dict(base, source="none (training labels only)", acc=acc, macro_f1=f1, val=v,
                             tau=float("nan"), n_pseudo=0, pseudo_acc=float("nan")))
            cnt_nt = np.zeros((k, K)); np.add.at(cnt_nt, (assign[nontest], y[nontest]), 1)
            v, acc, f1, _ = train_eval(A_c, X_c, cnt_nt.argmax(1), cnt_nt.sum(1) > 0,
                                       A_full, X_full, y, val, te, seed)
            rows.append(dict(base, source="oracle non-test labels (REFERENCE)", acc=acc, macro_f1=f1, val=v,
                             tau=float("nan"), n_pseudo=int((cnt_nt.sum(1) > 0).sum() - has_tr.sum()),
                             pseudo_acc=float("nan")))

            node_probs = {"self-training (GCN on X + graph)": prob_self}
            for name, Z in sources.items():
                clf = LogisticRegression(max_iter=3000).fit(Z[tr], y[tr])
                node_probs[name] = clf.predict_proba(Z)
            for name, Pn in node_probs.items():
                Ps = (P.T @ Pn) / size[:, None]
                conf, lab = Ps.max(1), Ps.argmax(1)
                best = None
                for tau in taus:
                    add = (~has_tr) & (conf >= tau)
                    yc = np.where(has_tr, y_tr, lab)
                    v, acc, f1, _ = train_eval(A_c, X_c, yc, has_tr | add, A_full, X_full, y, val, te, seed)
                    if best is None or v > best["val"]:
                        best = dict(val=v, acc=acc, macro_f1=f1, tau=tau, n_pseudo=int(add.sum()),
                                    pseudo_acc=float((lab[add] == sup_true[add]).mean()) if add.any() else float("nan"))
                rows.append(dict(base, source=name, **best))
            print(f"  exp4 rate={rate} seed={seed} done", flush=True)
    return pd.DataFrame(rows)


def holm(p):
    """Holm-Bonferroni; NaN p-values (e.g. a single seed) stay NaN."""
    p = np.asarray(p, float)
    adj = np.full_like(p, np.nan)
    ok = np.where(np.isfinite(p))[0]
    run = 0.0
    for r, i in enumerate(ok[np.argsort(p[ok])]):
        run = max(run, (len(ok) - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


def paired(df, a, b, metric="acc", col="mode"):
    out = []
    for rate, g in df.groupby("rate"):
        pa = g[g[col] == a].set_index("seed")[metric]
        pb = g[g[col] == b].set_index("seed")[metric]
        d = (pb - pa).dropna()
        p = stats.ttest_rel(pb.loc[d.index], pa.loc[d.index]).pvalue if len(d) > 1 else float("nan")
        out.append(dict(rate=rate, contrast=f"{b}  minus  {a}", mean_diff=d.mean(), ci95=ci95(d), p=p))
    return pd.DataFrame(out)


def summarise(df, by, metrics):
    g = df.groupby(by, sort=False)
    res = g[metrics].mean()
    for m in metrics[:2]:
        res[m + "_ci95"] = g[m].apply(ci95)
    return res


# ----------------------------------------------------------------- main ----
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=".")
    ap.add_argument("--pyg_root", default="./pyg_data")
    ap.add_argument("--out_dir", default="./validation_results")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--rates", default="0.005,0.01,0.02")
    ap.add_argument("--keep_ratio", type=float, default=0.3, help="fraction of nodes kept after coarsening")
    ap.add_argument("--svd_dim", type=int, default=64)
    ap.add_argument("--skip", default="", help="comma list of experiments to skip, e.g. 1")
    ap.add_argument("--demo", action="store_true", help="synthetic MeSH, all PubMed nodes")
    ap.add_argument("--exp4_keep_ratio", type=float, default=0.1, help="coarsening level for Exp 4")
    ap.add_argument("--exp4_taus", default="0,0.6,0.8", help="confidence thresholds tried (chosen on validation)")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    rates = [float(r) for r in args.rates.split(",")]
    seeds = list(range(args.seeds))
    skip = set(args.skip.split(",")) if args.skip else set()
    rng = np.random.default_rng(0)
    pd.set_option("display.width", 160); pd.set_option("display.max_columns", 20)

    X_all, y_all, ei = load_pubmed(args.pyg_root)
    if args.demo:
        idx = np.arange(len(y_all))
        M, vocab = make_demo(y_all, rng)
    else:
        idx = np.load(os.path.join(args.data_dir, "verified_idx.npy")).astype(np.int64)
        M = sp.load_npz(os.path.join(args.data_dir, "mesh.npz")).tocsr()
        vp = os.path.join(args.data_dir, "mesh_vocab.tsv")
        vocab = pd.read_csv(vp, sep="\t") if os.path.exists(vp) else None
        assert M.shape[0] == len(idx), "mesh.npz rows must match verified_idx length/order"
    X, y = X_all[idx], y_all[idx]
    edges = induced_edges(ei, idx, len(y_all))
    A = adjacency(edges, len(y))
    print(f"device={DEVICE}")
    print(f"nodes={len(y)} undirected_edges={len(edges)} classes={np.bincount(y).tolist()} "
          f"mesh_concepts={M.shape[1]} mean_concepts/node={M.getnnz(1).mean():.1f}")

    Mbin = M.copy(); Mbin.data[:] = 1.0
    M_idf = idf_rows(M)
    variants = {"MeSH": M_idf}
    if vocab is not None:
        sub, substr, prefixes = diabetes_columns(vocab)
        print(f"'Diabetes Mellitus' tree prefixes found: {prefixes or 'NONE (check mesh_vocab.tsv)'}; "
              f"subtree cols={len(sub)}, 'diabet*' cols={len(substr)}")
        if sub:
            variants["MeSH no-DM-subtree"] = idf_rows(drop_cols(M, sub))
        if substr:
            variants["MeSH no-diabet*"] = idf_rows(drop_cols(M, substr))
        tab = class_name_table(Mbin, y, vocab)
        if tab is not None and len(tab):
            print("\nShare of each class carrying each 'Diabetes Mellitus*' concept:")
            print(tab.to_string())
            tab.to_csv(os.path.join(args.out_dir, "diabetes_concepts_by_class.csv"))
    else:
        print("No mesh_vocab.tsv: diabetes-removal controls are skipped.")
    shuf = rng.permutation(len(y))

    t0 = time.time()
    # Exp 3 ------------------------------------------------------------------
    if "3" not in skip:
        print("\n=== Exp 3: can each block ALONE predict the class? (logistic regression) ===")
        sc = lambda Z: StandardScaler().fit_transform(Z).astype(np.float32)
        blocks = {"TF-IDF features (X)": sc(X)}
        for k, Mv in variants.items():
            blocks[f"{k} SVD-{args.svd_dim}"] = sc(svd_embed(Mv, args.svd_dim))
        blocks["MeSH rows shuffled"] = blocks[f"MeSH SVD-{args.svd_dim}"][shuf]
        blocks["Random block"] = rng.standard_normal((len(y), args.svd_dim)).astype(np.float32)
        r3 = exp3_probe(blocks, y, rates + [0.2], seeds)
        r3.to_csv(os.path.join(args.out_dir, "exp3_probe_raw.csv"), index=False)
        print(summarise(r3, ["rate", "block"], ["acc", "macro_f1"]).round(3).to_string())

    # Exp 2 ------------------------------------------------------------------
    if "2" not in skip:
        print("\n=== Exp 2: does similarity separate same-class from cross-class edges? ===")
        Xn = normalize(X)
        signals = {"TF-IDF cosine": row_cos(Xn, edges)}
        for k, Mv in variants.items():
            signals[f"{k} cosine"] = row_cos(Mv, edges)
        signals["MeSH shuffled cosine"] = row_cos(M_idf[shuf], edges)
        signals["graph-SVD cosine"] = row_cos(svd_embed(A.astype(np.float64), args.svd_dim), edges)
        signals["random"] = rng.random(len(edges))
        frac_same, single, r2 = exp2_edges(signals, edges, y)
        print(f"same-class edge fraction (homophily) = {frac_same:.3f}")
        print("Single-signal AUC:")
        for k, v in single.items():
            print(f"  {k:32s} {v:.3f}")
        print("Added value over TF-IDF (5-fold CV logistic regression on edge similarities):")
        print(r2.round(4).to_string(index=False))
        r2.to_csv(os.path.join(args.out_dir, "exp2_edges_cv.csv"), index=False)
        pd.Series(single).to_csv(os.path.join(args.out_dir, "exp2_edges_single_auc.csv"))

    # Exp 1 ------------------------------------------------------------------
    if "1" not in skip:
        print(f"\n=== Exp 1: headroom from class-pure merges (keep {args.keep_ratio:.0%} of nodes) ===")
        r1 = exp1_headroom(A, X, y, rates, seeds, args.keep_ratio)
        r1.to_csv(os.path.join(args.out_dir, "exp1_headroom_raw.csv"), index=False)
        print(summarise(r1, ["rate", "mode"], ["acc", "macro_f1", "kept", "purity", "coarse_homophily"]).round(3).to_string())
        pr = pd.concat([paired(r1, "A unconstrained", "B train-label preferred"),
                        paired(r1, "B train-label preferred", "C oracle-preferred merges"),
                        paired(r1, "C oracle-preferred merges", "D oracle + non-test labels"),
                        paired(r1, "B train-label preferred", "full graph")])
        print("\nPaired differences in test accuracy (uncorrected p-values):")
        print(pr.round(4).to_string(index=False))
        pr.to_csv(os.path.join(args.out_dir, "exp1_paired.csv"), index=False)

    # Exp 4 ------------------------------------------------------------------
    if "4" not in skip:
        print(f"\n=== Exp 4: ontology for SUPERVISION - pseudo-labelling unlabelled supernodes "
              f"(keep {args.exp4_keep_ratio:.0%} of nodes) ===")
        sc = lambda Z: StandardScaler().fit_transform(Z).astype(np.float32)
        ont_name = "MeSH no-DM-subtree" if "MeSH no-DM-subtree" in variants else "MeSH"
        if ont_name == "MeSH":
            print("WARNING: no mesh_vocab.tsv, so the ontology block still contains the label-naming terms")
        Xs = sc(X)
        O = sc(svd_embed(variants[ont_name], args.svd_dim))
        sources = {
            "TF-IDF (features only)": Xs,
            "MeSH no-DM (ontology only)": O,
            "TF-IDF + MeSH no-DM": np.hstack([Xs, O]),
            "TF-IDF + MeSH shuffled (control)": np.hstack([Xs, O[shuf]]),
            "TF-IDF + random block (control)": np.hstack([Xs, rng.standard_normal(O.shape).astype(np.float32)]),
            "MeSH full (LEAKY, reference only)": sc(svd_embed(M_idf, args.svd_dim)),
        }
        taus = [float(t) for t in args.exp4_taus.split(",")]
        r4 = exp4_supervision(A, X, y, rates, seeds, args.exp4_keep_ratio, sources, taus)
        r4.to_csv(os.path.join(args.out_dir, "exp4_supervision_raw.csv"), index=False)
        print(summarise(r4, ["rate", "source"],
                        ["acc", "macro_f1", "n_pseudo", "pseudo_acc", "tau"]).round(3).to_string())
        print(f"(coarse graph: kept={r4['kept'].mean():.3f}, supernode purity={r4['purity'].mean():.3f}, "
              f"coarse homophily={r4['coarse_homophily'].mean():.3f}, "
              f"supernodes with a training node={r4['labelled_supernodes_base'].mean():.0f})")
        none, st = "none (training labels only)", "self-training (GCN on X + graph)"
        x, xo = "TF-IDF (features only)", "TF-IDF + MeSH no-DM"
        contrasts = [(none, x), (none, st), (none, xo), (x, xo), (st, xo),
                     ("TF-IDF + MeSH shuffled (control)", xo), ("TF-IDF + random block (control)", xo),
                     (x, "MeSH no-DM (ontology only)")]
        p4 = pd.concat([paired(r4, a, b, col="source") for a, b in contrasts])
        p4["p_holm"] = p4.groupby("rate")["p"].transform(lambda s: holm(s.values))
        print("\nPaired differences in test accuracy (Holm-corrected within each label rate):")
        print(p4.round(4).to_string(index=False))
        p4.to_csv(os.path.join(args.out_dir, "exp4_paired.csv"), index=False)

    print(f"\nDone in {time.time() - t0:.0f}s. CSVs in {args.out_dir}")


if __name__ == "__main__":
    main()
