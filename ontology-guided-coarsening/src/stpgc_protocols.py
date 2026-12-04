"""
stpgc_protocols.py   (thesis: REPRODUCTION, BASELINE and ATTEMPT 1, Sections 5.1-5.4)
Run STPGC (Wu et al., ICML 2026; github.com/BITNEO/STPGC) under three label
protocols, on Cora (public split) or on the verified PubMed Diabetes subgraph.

Label protocols (which node labels STPGC may see):
  code    exactly the official code: supernode labels = majority over all
          NON-TEST members; dominator priority, edge collapse and coning use
          raw labels of all nodes (including test nodes).
  paper   the paper's text: labels of TRAINING + VALIDATION nodes only.
  strict  training labels only for coarsening and training supernode labels;
          validation labels only to label validation supernodes (model selection).
In 'paper' and 'strict', every label comparison in STPGC is restricted to
visible labels. Where a label is not visible, STPGC behaves as its paper
describes without label guidance: no dominator priority, and an edge is only
skipped in edge collapse if both endpoint labels are visible and equal
(--edge_rule skip_known_same, default), or, alternatively, only edges KNOWN to
be heterophilic are collapsed (--edge_rule only_known_diff).

The GNN and training loop replicate STPGC's train_gcn.py for Planetoid data
(2-layer GCNConv, hidden 256, lr 0.01, wd 5e-4, 200 epochs, model selection on
validation loss over coarse validation supernodes, test on the original graph).

Ontology guides (paper/strict protocols only, --guides): where STPGC would use a
label it may not see, a guide's node similarity is used instead: candidate
dominators and coning neighbours are ordered by similarity, edge collapse keeps
edges whose similarity is >= the edge_q quantile of all edge similarities (lower
ones may be collapsed), and DropEdge removes known cross-class edges first, then
the least similar supernode pairs below that threshold. Guides: mesh (MeSH, with
the Diabetes Mellitus subtree removed), mesh_shuffled, tfidf, random, mesh_full
(label-leaking reference). Every guide flags the same share of edges.

Usage (from the repository root, after `python src/stpgc_setup.py third_party/STPGC`):
  python src/stpgc_protocols.py --stpgc_dir third_party/STPGC/GNN --dataset cora --protocols code --ratios 0.5,0.3 --runs 10
  python src/stpgc_protocols.py --stpgc_dir third_party/STPGC/GNN --dataset pubmed --data_dir data/processed \
         --protocols strict --ratios 0.3,0.1 --rates 0.005,0.01,0.02 --theta1 10 --seeds 10
"""
import argparse, contextlib, copy, io, os, sys, time, types
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from argparse import Namespace

PROTOCOL_PATCHES = [
    # dominator priority in strong collapse: only visible labels count as "same label"
    ("if (not self.test_mask[node]) and (self.label[node] == self.label[v]):",
     "if self.vis[node] and self.vis[v] and (self.label[node] == self.label[v]):"),
    # ...remaining candidate dominators ordered by guide similarity (no-op without a guide)
    ("sorted_other_node = same_label_nodes + other_nodes",
     "sorted_other_node = same_label_nodes + self._order(v, other_nodes)"),
    # edge collapse: original skips every edge whose endpoint labels are equal (all labels)
    ("if self.label[e[0]] == self.label[e[1]]:",
     "if self._skip_edge(e[0], e[1]):"),
    # neighbourhood coning: candidate ordering
    ("mask = np.logical_not(self.test_mask[other_node])",
     "mask = self.vis[other_node] & bool(self.vis[k])"),
    ("other_node = np.concatenate([same_label_nodes, other_nodes])",
     "other_node = np.concatenate([same_label_nodes, self._order_arr(k, other_nodes)])"),
    # neighbourhood coning: which neighbour absorbs the removed node
    ("if self.label[k] == self.label[other_node[0] ]:",
     "if self._absorb_first(k, other_node[0], other_node[1] if len(other_node) > 1 else other_node[0]):"),
]
EDGE_RULES = ["skip_known_same", "only_known_diff"]


# ---- hooks attached to STPGC's CoreAlgorithm in paper/strict mode --------------
# self.vis: which node labels are visible; self.G: row-normalised guide vectors or None;
# self.tau_edge: similarity below which an edge with hidden labels counts as "probably
# cross-class"; self.unknown_skip: edge rule for hidden-label edges when there is no guide.
def _sim(self, a, b):
    return float(self.G[a] @ self.G[b])


def _order(self, v, others):
    return others if self.G is None else sorted(others, key=lambda z: -self._sim(v, z))


def _order_arr(self, k, others):
    if self.G is None or len(others) == 0:
        return others
    return others[np.argsort(-(self.G[others] @ self.G[k]))]


def _skip_edge(self, a, b):
    """True = edge collapse must NOT remove this edge."""
    if self.vis[a] and self.vis[b]:
        return self.label[a] == self.label[b]          # known same class: keep
    if self.G is None:
        return self.unknown_skip
    return self._sim(a, b) >= self.tau_edge            # similar: probably same class: keep


def _absorb_first(self, k, o0, o1):
    if self.vis[k] and self.vis[o0]:
        return self.label[k] == self.label[o0]
    if self.G is None:
        return True
    return self._sim(k, o0) >= self._sim(k, o1)


def _guided_delete(self, obj):
    """DropEdge: remove known cross-class edges first (visible labels), then edges
    whose supernodes are least similar under the guide (only those below tau_edge),
    up to the same quota as the original."""
    if self.G is None:
        return type(self)._orig_delete(self, obj)
    lab = {}
    for key, value in enumerate(self.label_list):
        if len(value) == 0:
            lab[key] = -1
        else:
            vals, cnts = np.unique(value, return_counts=True)
            lab[key] = int(vals[np.argmax(cnts)])
    n = len(self.deleted_node)
    rep = np.arange(n)
    for e_ in list(self.deleted_to_remain.keys()):
        rep[e_] = self.find_root(self.deleted_to_remain, e_)
    S = np.zeros_like(self.G); np.add.at(S, rep, self.G)
    S /= np.linalg.norm(S, axis=1, keepdims=True) + 1e-12
    known, guided = [], []
    for e in self.remain_edges:
        a_, b_ = e
        if lab[a_] != -1 and lab[b_] != -1:
            if lab[a_] != lab[b_]:
                known.append(e)
        else:
            s_ = float(S[a_] @ S[b_])
            if s_ < self.tau_edge:
                guided.append((s_, e))
    guided.sort(key=lambda t: t[0])
    victims = (known + [e for _, e in guided])[:obj]
    for e in victims:
        self.list_of_set[e[0]].discard(e[1]); self.list_of_set[e[1]].discard(e[0])
        self.remain_edges.discard(e)
        self.node_degree[e[0]] -= 1; self.node_degree[e[1]] -= 1
    self.n_dropped = len(victims)


def load_stpgc(stpgc_dir, protocol_mode):
    path = os.path.join(stpgc_dir, "graph_coarsening.py")
    src = open(path).read()
    anchor = "        # Save results"
    assert src.count(anchor) == 1, "unexpected graph_coarsening.py version"
    src = src.replace(anchor, "        self.result = (res, old_to_new)\n" + anchor)
    for old in ["np.save(filename, (res.cpu(), old_to_new))",
                "_obj = np.empty(2, dtype=object); _obj[0] = res.cpu(); _obj[1] = old_to_new; "
                "np.save(filename, _obj, allow_pickle=True)"]:
        src = src.replace(old, "pass")
    if protocol_mode:
        for old, new in PROTOCOL_PATCHES:
            assert src.count(old) == 1, f"patch target not found exactly once: {old}"
            src = src.replace(old, new)
    if stpgc_dir not in sys.path:
        sys.path.insert(0, stpgc_dir)
    mod = types.ModuleType("stpgc_protocol" if protocol_mode else "stpgc_code")
    mod.__file__ = path
    exec(compile(src, path, "exec"), mod.__dict__)
    if protocol_mode:
        C = mod.CoreAlgorithm
        for f in (_sim, _order, _order_arr, _skip_edge, _absorb_first):
            setattr(C, f.__name__, f)
        C._orig_delete = C.delete_heterophlic_edge
        C.delete_heterophlic_edge = _guided_delete
    return mod


# ---------------------------------------------------------------- guides ----
def build_guides(names, x, data_dir, svd_dim=64):
    """Row-normalised node vectors used as similarity guides."""
    from sklearn.preprocessing import normalize
    from sklearn.decomposition import TruncatedSVD
    out, n = {}, x.shape[0]
    rng = np.random.default_rng(0)
    perm = rng.permutation(n)

    def mesh_embed(drop_dm):
        M = sp.load_npz(os.path.join(data_dir, "mesh.npz")).tocsr().astype(np.float64)
        M.data[:] = 1.0
        if drop_dm:
            vocab = pd.read_csv(os.path.join(data_dir, "mesh_vocab.tsv"), sep="\t")
            names_ = vocab["name"].astype(str).str.strip().str.lower()
            roots = vocab.loc[names_ == "diabetes mellitus", "tree_numbers"]
            pref = [t.strip() for r in roots.dropna() for t in str(r).split(";") if t.strip()]
            assert pref, "Diabetes Mellitus not found in mesh_vocab.tsv"
            drop = [int(c) for c, tn in zip(vocab["col"], vocab["tree_numbers"].fillna(""))
                    if any(t.strip() == p or t.strip().startswith(p + ".") for t in str(tn).split(";") for p in pref)]
            keep = np.setdiff1d(np.arange(M.shape[1]), drop)
            M = M[:, keep]
            print(f"  MeSH guide: dropped {len(drop)} Diabetes Mellitus subtree columns")
        df = np.asarray(M.sum(0)).ravel()
        M = normalize(M @ sp.diags(np.log((1 + n) / (1 + df)) + 1.0))
        return normalize(TruncatedSVD(svd_dim, random_state=0).fit_transform(M))

    for g in names:
        if g == "none":
            out[g] = None
        elif g == "mesh":
            out[g] = mesh_embed(True)
        elif g == "mesh_shuffled":
            out[g] = (out["mesh"] if "mesh" in out else mesh_embed(True))[perm]
        elif g == "mesh_full":
            out[g] = mesh_embed(False)                      # LEAKY reference only
        elif g == "tfidf":
            out[g] = normalize(x.numpy().astype(np.float64))
        elif g == "random":
            out[g] = normalize(rng.standard_normal((n, svd_dim)))
        else:
            raise ValueError(g)
    return out


def edge_quantile(G, edge_index, q):
    ei = edge_index.numpy()
    m = ei[0] < ei[1]
    sims = (G[ei[0][m]] * G[ei[1][m]]).sum(1)
    return float(np.quantile(sims, q))


# ------------------------------------------------------------------ data ----
def load_dataset(name, pyg_root, data_dir):
    from torch_geometric.datasets import Planetoid
    if name == "cora":
        d = Planetoid(os.path.join(pyg_root, "Cora"), "Cora")[0]
        return d.x, d.y, d.edge_index, (d.train_mask.numpy(), d.val_mask.numpy(), d.test_mask.numpy())
    d = Planetoid(os.path.join(pyg_root, "PubMed"), "PubMed")[0]
    if data_dir:
        idx = np.load(os.path.join(data_dir, "verified_idx.npy")).astype(np.int64)
    else:
        print("WARNING: no --data_dir, using the full Planetoid PubMed graph")
        idx = np.arange(d.num_nodes)
    pos = -np.ones(d.num_nodes, dtype=np.int64); pos[idx] = np.arange(len(idx))
    ei = d.edge_index.numpy()
    u, v = pos[ei[0]], pos[ei[1]]
    keep = (u >= 0) & (v >= 0) & (u != v)
    e = np.unique(np.stack([u[keep], v[keep]], 1), axis=0)
    e = np.unique(np.vstack([e, e[:, ::-1]]), axis=0)               # both directions
    return d.x[idx], d.y[idx], torch.tensor(e.T, dtype=torch.long), None


def make_split(y, rate, seed, n_val=500, n_test=2000):
    """Same splits as validate_direction.py (fixed-size val/test, stratified train)."""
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
    masks = [np.zeros(n, bool) for _ in range(3)]
    masks[0][np.concatenate(train)] = True; masks[1][val] = True; masks[2][test] = True
    return tuple(masks)


# ------------------------------------------------------------ coarsening ----
def run_stpgc(mod, x, y, edge_index, masks, protocol, ratio, theta1, drop_edge, verbose=False,
              G=None, tau=0.0, unknown_skip=False):
    from torch_geometric.data import Data
    train, val, test = masks
    n = len(y)
    hidden = {"code": test, "paper": ~(train | val), "strict": ~train}[protocol]
    data = Data(x=x, y=y, edge_index=edge_index,
                train_mask=torch.tensor(train), val_mask=torch.tensor(val), test_mask=torch.tensor(hidden))
    ei = edge_index.numpy()
    A = sp.coo_matrix((np.ones(ei.shape[1]), (ei[0], ei[1])), shape=(n, n)).tocsr()
    adj = (A + sp.eye(n, format="csr")).tocsr()
    mod.node_degree = np.diff(adj.indptr)                           # global used by CoreAlgorithm
    mod.keep_mask = torch.tensor(train).int()                       # global used by find_component
    adj = adj.tolil().astype(bool)
    args = Namespace(del_edge=int(sp.triu(A, k=1).nnz * drop_edge), deg1=theta1, deg2=theta1,
                     dataname="run", compute_betti=False)
    out = io.StringIO()
    t0 = time.time()
    with contextlib.redirect_stdout(sys.stdout if verbose else out):
        keep_nodes = mod.find_component(data)
        algo = mod.CoreAlgorithm(adj, data, keep_nodes, ratio, y.clone(), args, save=True)
        if protocol != "code":
            algo.vis = ~hidden
            algo.G, algo.tau_edge, algo.unknown_skip = G, tau, unknown_skip
        algo.run_algorithm_relaxed_strong_collapse()
    res, old_to_new = algo.result
    return res, old_to_new, time.time() - t0


def supernode_labels(old_to_new, y, masks, protocol, k, K):
    train, val, test = masks
    nodes = np.fromiter(old_to_new.keys(), dtype=np.int64)
    sup = np.fromiter(old_to_new.values(), dtype=np.int64)
    yy = y.numpy()

    def majority(src):
        s = src[nodes]
        cnt = np.zeros((k, K)); np.add.at(cnt, (sup[s], yy[nodes[s]]), 1)
        return cnt.argmax(1)

    def contains(mask):
        out = np.zeros(k, bool); out[sup[mask[nodes]]] = True
        return out

    if protocol == "code":
        tl = vl = majority(~test)
    elif protocol == "paper":
        tl = vl = majority(train | val)
    else:
        tl, vl = majority(train), majority(val)
    allc = np.zeros((k, K)); np.add.at(allc, (sup, yy[nodes]), 1)    # diagnostics only
    return tl, contains(train), vl, contains(val), allc


# ---------------------------------------------------------------- training ----
class Net(torch.nn.Module):                                         # = STPGC network.Net
    def __init__(self, i, h, o):
        super().__init__()
        from torch_geometric.nn import GCNConv
        self.conv1, self.conv2 = GCNConv(i, h), GCNConv(h, o)

    def forward(self, x, ei):
        x = F.relu(self.conv1(x, ei))
        x = F.dropout(x, training=self.training)
        return F.log_softmax(self.conv2(x, ei), dim=1)


def train_eval(cx, cei, tl, tm, vl, vm, x, ei, y, val, test, seed, dev, epochs=200, patience=10):
    """Returns (test accuracy, validation accuracy on the ORIGINAL graph's validation nodes)."""
    torch.manual_seed(seed)
    model = Net(cx.shape[1], 256, int(y.max()) + 1).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    tl, tm, vl, vm = [torch.tensor(a, device=dev) for a in (tl, tm, vl, vm)]
    best, best_state, hist = float("inf"), None, []
    for epoch in range(epochs):
        model.train(); opt.zero_grad()
        F.nll_loss(model(cx, cei)[tm], tl[tm]).backward(); opt.step()
        model.eval()
        with torch.no_grad():
            vloss = F.nll_loss(model(cx, cei)[vm], vl[vm]).item()
        if vloss < best and epoch > epochs // 2:
            best, best_state = vloss, copy.deepcopy(model.state_dict())
        hist.append(vloss)
        if patience > 0 and epoch > epochs // 2 and vloss > np.mean(hist[-(patience + 1):-1]):
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred = model(x, ei).argmax(1).cpu().numpy()
    yy = y.numpy()
    return float((pred[test] == yy[test]).mean()), float((pred[val] == yy[val]).mean())


# -------------------------------------------------------------------- main ----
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


def parse_q(spec, guides):
    """'0.3' or '0.1,0.3' (grid for every guide) or 'mesh=0.3,tfidf=0.2' (one per guide)."""
    if "=" in spec:
        d = dict(item.split("=") for item in spec.split(","))
        return {g: [float(d[g])] for g in guides if g != "none"}
    vals = [float(v) for v in spec.split(",")]
    return {g: vals for g in guides if g != "none"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["cora", "pubmed"], default="cora")
    ap.add_argument("--data_dir", default="", help="folder with verified_idx.npy, mesh.npz, mesh_vocab.tsv")
    ap.add_argument("--stpgc_dir", default="/content/STPGC/GNN")
    ap.add_argument("--pyg_root", default="./pyg_data")
    ap.add_argument("--out_dir", default="./stpgc_results")
    ap.add_argument("--protocols", default="code,paper,strict")
    ap.add_argument("--guides", default="none",
                    help="similarity guides for paper/strict: none,mesh,mesh_shuffled,tfidf,random,mesh_full")
    ap.add_argument("--edge_q", default="0.3",
                    help="share of edges a guide flags as probably cross-class; grid '0.1,0.3' or per guide 'mesh=0.3,tfidf=0.2'")
    ap.add_argument("--full_graph", action="store_true", help="also train on the uncoarsened graph (same trainer)")
    ap.add_argument("--ratios", default="0.5,0.3", help="fraction of nodes kept")
    ap.add_argument("--theta1", default="15", help="degree threshold(s); several = grid")
    ap.add_argument("--drop_edge", type=float, default=0.1, help="heterophilic DropEdge ratio")
    ap.add_argument("--runs", type=int, default=10, help="Cora: model seeds per coarse graph")
    ap.add_argument("--rates", default="0.005,0.01,0.02", help="PubMed: training label rates")
    ap.add_argument("--seeds", type=int, default=5, help="PubMed: split seeds per rate")
    ap.add_argument("--seed_start", type=int, default=0, help="PubMed: first split seed")
    ap.add_argument("--edge_rule", choices=EDGE_RULES, default="skip_known_same",
                    help="no-guide runs: may edge collapse remove edges whose labels are hidden?")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    if not os.path.isdir(a.stpgc_dir):
        a.stpgc_dir = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(a.out_dir, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    protocols = a.protocols.split(",")
    guides = a.guides.split(",")
    ratios = [float(r) for r in a.ratios.split(",")]
    thetas = [int(t) for t in a.theta1.split(",")]
    qmap = parse_q(a.edge_q, guides)
    mods = {False: load_stpgc(a.stpgc_dir, False), True: load_stpgc(a.stpgc_dir, True)}

    x, y, ei, public = load_dataset(a.dataset, a.pyg_root, a.data_dir)
    n, K = len(y), int(y.max()) + 1
    print(f"device={dev} dataset={a.dataset} nodes={n} directed_edges={ei.shape[1]} "
          f"avg_degree={ei.shape[1] / n:.2f} | guides={guides} edge_q={a.edge_q}")
    if any(g.startswith("mesh") for g in guides) and not a.data_dir:
        sys.exit("MeSH guides need --data_dir with mesh.npz and mesh_vocab.tsv")
    G = build_guides(guides, x, a.data_dir)
    xd, eid = x.to(dev), ei.to(dev)
    if a.dataset == "cora":
        splits = [("public", 0, public)]
    else:
        splits = [(r, s, make_split(y.numpy(), r, s)) for r in [float(t) for t in a.rates.split(",")]
                  for s in range(a.seed_start, a.seed_start + a.seeds)]

    # one row per (configuration, model seed)
    configs = []
    for proto in protocols:
        if proto == "code":
            configs.append((proto, "none", float("nan")))
            continue
        for g in guides:
            for q in ([float("nan")] if g == "none" else qmap[g]):
                configs.append((proto, g, q))
    tau_cache = {}

    from torch_geometric.utils import add_self_loops
    rows = []
    t_start = time.time()
    for rate, split_seed, masks in splits:
        run_seeds = list(range(a.runs)) if a.dataset == "cora" else [split_seed]
        if a.full_graph:
            for ms in run_seeds:
                acc, vacc = train_eval(xd, eid, y.numpy(), masks[0], y.numpy(), masks[1], xd, eid, y,
                                       masks[1], masks[2], ms, dev)
                rows.append(dict(dataset=a.dataset, rate=rate, split_seed=split_seed, model_seed=ms, ratio=1.0,
                                 theta1=0, protocol="full_graph", guide="none", edge_q=float("nan"),
                                 acc=acc, val_acc=vacc, kept=1.0))
        for ratio in ratios:
            for theta in thetas:
                for proto, g, q in configs:
                    Gm = G.get(g)
                    if Gm is not None and (g, q) not in tau_cache:
                        tau_cache[(g, q)] = edge_quantile(Gm, ei, q)
                    tau = tau_cache.get((g, q), 0.0)
                    res, o2n, ctime = run_stpgc(mods[proto != "code"], x, y, ei, masks, proto, ratio, theta,
                                                a.drop_edge, a.verbose, G=Gm, tau=tau,
                                                unknown_skip=(a.edge_rule == "only_known_diff"))
                    k = res["new_x"].shape[0]
                    tl, tm, vl, vm, allc = supernode_labels(o2n, y, masks, proto, k, K)
                    cei = add_self_loops(res["new_edge_index"], num_nodes=k)[0].to(dev)
                    cx = res["new_x"].to(dev)
                    maj = allc.argmax(1)
                    ce = res["new_edge_index"].numpy()
                    homo = float((maj[ce[0]] == maj[ce[1]]).mean()) if ce.size else float("nan")
                    purity = float(allc.max(1).sum() / allc.sum())
                    accs = []
                    for ms in run_seeds:
                        acc, vacc = train_eval(cx, cei, tl, tm, vl, vm, xd, eid, y, masks[1], masks[2], ms, dev)
                        accs.append(acc)
                        rows.append(dict(dataset=a.dataset, rate=rate, split_seed=split_seed, model_seed=ms,
                                         ratio=ratio, theta1=theta, protocol=proto, guide=g, edge_q=q,
                                         acc=acc, val_acc=vacc, kept=k / n, train_supernodes=int(tm.sum()),
                                         supernode_purity=purity, coarse_homophily=homo, coarsen_s=ctime))
                    print(f"  rate={rate} seed={split_seed} ratio={ratio} theta1={theta} {proto:6s} "
                          f"guide={g:13s} q={q:<4} acc={np.mean(accs):.4f} homophily={homo:.3f} "
                          f"({ctime:.1f}s, total {time.time() - t_start:.0f}s)", flush=True)

    df = pd.DataFrame(rows)
    tag = f"{a.dataset}_{time.strftime('%Y%m%d_%H%M%S')}"
    path = os.path.join(a.out_dir, f"stpgc_{tag}.csv")
    df.to_csv(path, index=False)
    pd.set_option("display.width", 180); pd.set_option("display.max_columns", 20)
    df["edge_q"] = df["edge_q"].fillna(-1)
    gcols = ["rate", "ratio", "theta1", "protocol", "guide", "edge_q"]
    g = df.groupby(gcols, sort=False)
    cols = [c for c in ["acc", "val_acc", "kept", "train_supernodes", "supernode_purity", "coarse_homophily"] if c in df]
    summ = g[cols].mean()
    summ.insert(1, "acc_std", g["acc"].std())
    print("\n=== Summary (mean over runs/seeds; edge_q=-1 means not applicable) ===")
    print(summ.round(4).to_string())

    key = ["rate", "split_seed", "model_seed", "ratio", "theta1"]
    base = df[(df.protocol == "strict") & (df.guide == "none")]
    if len(base):
        base = base.set_index(key)["acc"]
        out = []
        for (proto, gname, q), sub in df[df.protocol != "full_graph"].groupby(["protocol", "guide", "edge_q"]):
            if proto == "strict" and gname == "none":
                continue
            d = (sub.set_index(key)["acc"] - base).dropna()
            for (rate, ratio, theta), dd in d.groupby(level=["rate", "ratio", "theta1"]):
                from scipy import stats
                p = stats.ttest_1samp(dd.values, 0).pvalue if len(dd) > 1 else float("nan")
                out.append(dict(rate=rate, ratio=ratio, theta1=theta, variant=f"{proto}/{gname}/q={q}",
                                diff_vs_strict=dd.mean(), std=dd.std(), n=len(dd), p=p))
        if out:
            od = pd.DataFrame(out)
            od["p_holm"] = od.groupby(["rate", "ratio", "theta1"])["p"].transform(lambda s_: holm(s_.values))
            print("\n=== Accuracy difference vs strict baseline (paired; Holm-corrected within rate/ratio) ===")
            print(od.round(4).to_string(index=False))
    if any(not np.isnan(q) for _, _, q in configs) and len(set(df["edge_q"])) > 2:
        sel = df[df.guide != "none"].groupby(["ratio", "guide", "edge_q"])["val_acc"].mean()
        print("\n=== edge_q chosen by VALIDATION accuracy (use these; never pick by test) ===")
        for (ratio, gname), s_ in sel.groupby(level=[0, 1]):
            print(f"  ratio={ratio} guide={gname}: edge_q={s_.idxmax()[2]}")
    if len(thetas) > 1:
        best = df[df.protocol != "full_graph"].groupby(["ratio", "protocol", "theta1"])["val_acc"].mean() \
            .groupby(level=[0, 1]).idxmax()
        print("\n=== theta1 chosen by VALIDATION accuracy (use these; never pick by test) ===")
        for (ratio, proto), (_, _, th) in best.items():
            print(f"  ratio={ratio} protocol={proto}: theta1={th}")
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
