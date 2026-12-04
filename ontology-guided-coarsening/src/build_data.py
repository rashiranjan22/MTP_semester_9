"""
build_data.py
Build the three input files used by every experiment script:

    verified_idx.npy   int64, length N: index (in PyTorch Geometric Planetoid PubMed order)
                       of every paper whose PubMed identifier was recovered and verified
    mesh.npz           scipy sparse (N, C) 0/1 matrix: row i = MeSH concepts of paper
                       verified_idx[i], assigned descriptors plus all their ancestors
    mesh_vocab.tsv     one row per column of mesh.npz: col, ui, name, tree_numbers

Steps (each one is checked; a failed check stops with a message):
  1. Load the Planetoid PubMed graph (19,717 papers) and the original LINQS table,
     which holds every paper's PubMed identifier (PMID), label and 500 word features.
  2. Match each Planetoid paper to the LINQS row with exactly the same 500 feature values.
     Keep a paper only if it matches exactly one row, that row is matched by no other
     paper, and the two sources give the same class.
  3. Read pmid_mesh.csv (from fetch_mesh.py) and the official MeSH descriptor file
     (desc2026.xml), add every ancestor of each assigned descriptor, and build the
     paper-by-concept matrix.

Expected on the real data: 17,754 verified papers, about 10,053 concepts, about 72.7
concepts per paper.

Usage:
    python src/build_data.py --raw_dir data/raw --download_only        # 1. LINQS archive + desc2026.xml
    python src/fetch_mesh.py ...                                        # 2. pmid_mesh.csv (see that file)
    python src/build_data.py --raw_dir data/raw --out_dir data/processed --pyg_root data/pyg   # 3.

  --raw_dir must contain (or, with --download, will receive):
      pubmed-diabetes/data/Pubmed-Diabetes.NODE.paper.tab   (LINQS archive)
      desc2026.xml                                          (MeSH 2026 descriptors, NLM)
      pmid_mesh.csv                                         (from fetch_mesh.py)
"""
import argparse, os, tarfile, urllib.request
import xml.etree.ElementTree as ET
from collections import defaultdict

import numpy as np
import pandas as pd
import scipy.sparse as sp

LINQS_URL = "https://linqs-data.soe.ucsc.edu/public/datasets/pubmed-diabetes/pubmed-diabetes.tar.gz"
MESH_URL = "https://nlmpubs.nlm.nih.gov/projects/mesh/MESH_FILES/xmlmesh/desc2026.xml"
NODE_TAB = os.path.join("pubmed-diabetes", "data", "Pubmed-Diabetes.NODE.paper.tab")
# LINQS label -> Planetoid label (1 = Experimental, 2 = Type 1, 3 = Type 2)
CLASS_MAP = {1: 0, 2: 2, 3: 1}


def download(raw_dir):
    os.makedirs(raw_dir, exist_ok=True)
    tab = os.path.join(raw_dir, NODE_TAB)
    if not os.path.exists(tab):
        tgz = os.path.join(raw_dir, "pubmed-diabetes.tar.gz")
        if not os.path.exists(tgz):
            print("downloading", LINQS_URL)
            urllib.request.urlretrieve(LINQS_URL, tgz)
        with tarfile.open(tgz, "r:gz") as t:
            t.extractall(raw_dir)
    xml = os.path.join(raw_dir, "desc2026.xml")
    if not os.path.exists(xml):
        print("downloading", MESH_URL)
        urllib.request.urlretrieve(MESH_URL, xml)


def read_linqs(tab):
    """PMIDs, LINQS labels and the 500 word features of the original table."""
    with open(tab, encoding="utf-8") as f:
        f.readline()
        header = f.readline().rstrip("\n").split("\t")
        names = [c.split(":")[1] for c in header if c.startswith("numeric:")]
        col = {n: j for j, n in enumerate(names)}
        pmids, labels, r, c, v = [], [], [], [], []
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                continue
            pmids.append(parts[0].strip())
            labels.append(int(parts[1].split("=", 1)[1]))
            i = len(pmids) - 1
            for item in parts[2:]:
                if "=" not in item or item.startswith("summary="):
                    continue
                k, val = item.split("=", 1)
                j = col.get(k)
                if j is not None and float(val) != 0:
                    r.append(i); c.append(j); v.append(float(val))
    X = sp.csr_matrix((v, (r, c)), shape=(len(pmids), len(names)), dtype=np.float32)
    return np.asarray(pmids, dtype=str), np.asarray(labels, dtype=np.int64), X


def read_mesh_xml(path):
    """{descriptor UI: (name, [tree numbers])} from the official MeSH descriptor XML."""
    info = {}
    for _, el in ET.iterparse(path, events=("end",)):
        if el.tag == "DescriptorRecord":
            info[el.findtext("DescriptorUI")] = (el.findtext("DescriptorName/String"),
                                                 [t.text for t in el.findall("TreeNumberList/TreeNumber") if t.text])
            el.clear()
    return info


def match_papers(X_pyg, y_pyg, X_raw, y_raw):
    """Exact feature matching Planetoid paper -> LINQS row, with uniqueness and label checks."""
    Xr = X_raw.toarray().astype(np.float32)
    by_vec = defaultdict(list)
    for i, row in enumerate(Xr):
        by_vec[row.tobytes()].append(i)
    p2r = np.full(len(X_pyg), -1, dtype=np.int64)
    counts = np.zeros(len(X_pyg), dtype=int)
    for n, row in enumerate(X_pyg.astype(np.float32)):
        hits = by_vec.get(row.tobytes(), [])
        counts[n] = len(hits)
        if len(hits) == 1:
            p2r[n] = hits[0]
    cand = np.where(p2r >= 0)[0]
    u, c = np.unique(p2r[cand], return_counts=True)
    dup = set(u[c > 1].tolist())
    not_dup = np.array([int(p2r[n]) not in dup for n in cand], dtype=bool)
    lab_ok = np.array([CLASS_MAP[int(y_raw[p2r[n]])] == int(y_pyg[n]) for n in cand], dtype=bool)
    keep = cand[not_dup & lab_ok]
    stats = dict(one_match=int((counts == 1).sum()), ambiguous=int((counts > 1).sum()),
                 no_match=int((counts == 0).sum()), dropped_duplicate=int((~not_dup).sum()),
                 dropped_label=int((~lab_ok).sum()), verified=len(keep),
                 label_agreement=float(lab_ok.mean()) if len(lab_ok) else float("nan"))
    return keep, p2r[keep], stats


def build_mesh_matrix(raw_pmids, mesh_csv, info):
    """0/1 matrix (LINQS row order) of assigned descriptors plus all ancestors."""
    df = pd.read_csv(mesh_csv, dtype=str).dropna()
    tree_to_ui = {t: ui for ui, (_, trees) in info.items() for t in trees}

    def ancestors(ui):
        out = set()
        for t in info.get(ui, ("", []))[1]:
            while "." in t:
                t = t.rsplit(".", 1)[0]
                if t in tree_to_ui:
                    out.add(tree_to_ui[t])
        return out

    concepts = {}
    for pmid, g in df.groupby("PMID"):
        direct = set(g["MeSH_ID"].astype(str))
        full = set(direct)
        for ui in direct:
            full |= ancestors(ui)
        concepts[str(pmid)] = full
    no_tree = sorted({u for u in df["MeSH_ID"].unique() if u not in info})
    uis = sorted({u for s in concepts.values() for u in s})
    col = {u: j for j, u in enumerate(uis)}
    row_of = {p: i for i, p in enumerate(raw_pmids)}
    r, c = [], []
    for p, s in concepts.items():
        i = row_of.get(p)
        if i is None:
            continue
        for u in s:
            r.append(i); c.append(col[u])
    O = sp.csr_matrix((np.ones(len(r), np.float32), (r, c)), shape=(len(raw_pmids), len(uis)), dtype=np.float32)
    O.data[:] = 1.0
    return O, uis, len(no_tree), df["PMID"].nunique()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_dir", default="data/raw")
    ap.add_argument("--out_dir", default="data/processed")
    ap.add_argument("--pyg_root", default="data/pyg")
    ap.add_argument("--mesh_xml", default="", help="default: RAW_DIR/desc2026.xml")
    ap.add_argument("--mesh_csv", default="", help="default: RAW_DIR/pmid_mesh.csv")
    ap.add_argument("--download", action="store_true", help="download the LINQS archive and desc2026.xml if missing")
    ap.add_argument("--download_only", action="store_true", help="only download the raw files, then stop")
    a = ap.parse_args()
    mesh_xml = a.mesh_xml or os.path.join(a.raw_dir, "desc2026.xml")
    mesh_csv = a.mesh_csv or os.path.join(a.raw_dir, "pmid_mesh.csv")
    if a.download or a.download_only:
        download(a.raw_dir)
        if a.download_only:
            print("raw files are in", a.raw_dir)
            return
    tab = os.path.join(a.raw_dir, NODE_TAB)
    for p in (tab, mesh_xml, mesh_csv):
        assert os.path.exists(p), f"missing {p} (see README, section 'Data')"

    from torch_geometric.datasets import Planetoid
    d = Planetoid(os.path.join(a.pyg_root, "PubMed"), "PubMed")[0]
    X_pyg, y_pyg = d.x.numpy(), d.y.numpy()
    print(f"[1] Planetoid PubMed: {X_pyg.shape[0]} papers, {X_pyg.shape[1]} features")

    raw_pmids, y_raw, X_raw = read_linqs(tab)
    print(f"[1] LINQS table: {len(raw_pmids)} rows, {X_raw.shape[1]} features")
    assert X_raw.shape[1] == X_pyg.shape[1], "feature counts differ between the two sources"

    keep, rows, st = match_papers(X_pyg, y_pyg, X_raw, y_raw)
    print(f"[2] exact matches: one {st['one_match']}, ambiguous {st['ambiguous']}, none {st['no_match']} | "
          f"dropped (raw row matched twice) {st['dropped_duplicate']}, dropped (label differs) {st['dropped_label']} | "
          f"label agreement {st['label_agreement']:.3%} | VERIFIED {st['verified']}")
    assert st["verified"] > 0, "no paper could be verified"

    info = read_mesh_xml(mesh_xml)
    O, uis, n_no_tree, n_annot = build_mesh_matrix(raw_pmids, mesh_csv, info)
    M = O[rows].tocsr()
    per_paper = np.asarray(M.sum(1)).ravel()
    print(f"[3] MeSH: {len(info)} descriptors in the XML, {n_annot} annotated PMIDs, "
          f"{n_no_tree} assigned descriptors without a tree number")
    print(f"[3] matrix {M.shape}, {per_paper.mean():.1f} concepts per verified paper, "
          f"{int((per_paper == 0).sum())} papers without concepts")

    vocab = pd.DataFrame({"col": range(len(uis)), "ui": uis,
                          "name": [info.get(u, ("", []))[0] for u in uis],
                          "tree_numbers": [";".join(info.get(u, ("", []))[1]) for u in uis]})
    dm = vocab["name"].astype(str).str.strip().str.lower() == "diabetes mellitus"
    assert dm.any(), "'Diabetes Mellitus' is not among the concepts: check pmid_mesh.csv and the MeSH file"

    os.makedirs(a.out_dir, exist_ok=True)
    np.save(os.path.join(a.out_dir, "verified_idx.npy"), keep.astype(np.int64))
    sp.save_npz(os.path.join(a.out_dir, "mesh.npz"), M.astype(np.float32))
    vocab.to_csv(os.path.join(a.out_dir, "mesh_vocab.tsv"), sep="\t", index=False)
    print("written:", ", ".join(os.path.join(a.out_dir, f) for f in ("verified_idx.npy", "mesh.npz", "mesh_vocab.tsv")))


if __name__ == "__main__":
    main()
