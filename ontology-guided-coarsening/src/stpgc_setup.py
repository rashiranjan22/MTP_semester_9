"""
stpgc_setup.py
Clone the official STPGC repository (Wu et al., ICML 2026) and apply three
compatibility patches. Safe to run every session; it skips work already done.

  1. NumPy 2.x: save the coarsened graph as an object array (original crashes).
  2. torch_sparse import made optional (only needed for ogbn-products).
  3. gcn_lib import made optional (only needed for ogbn-arxiv models).
None of the patches changes the algorithm.

Usage in a notebook:
    import sys; sys.path.insert(0, CODE_DIR)
    import stpgc_setup; stpgc_setup.setup()
"""
import os
import subprocess
import sys

REPO = "https://github.com/BITNEO/STPGC.git"

PATCHES = [
    ("graph_coarsening.py",
     "np.save(filename, (res.cpu(), old_to_new))",
     "_obj = np.empty(2, dtype=object); _obj[0] = res.cpu(); _obj[1] = old_to_new; "
     "np.save(filename, _obj, allow_pickle=True)",
     "numpy save fix"),
    ("train_gcn.py",
     "from torch_sparse import SparseTensor",
     "try:\n    from torch_sparse import SparseTensor   # only needed for ogbn-products\n"
     "except ImportError:\n    SparseTensor = None",
     "optional torch_sparse"),
    ("network.py",
     "from gcn_lib.sparse.torch_nn import norm_layer",
     "try:\n    from gcn_lib.sparse.torch_nn import norm_layer   # only needed for ogbn-arxiv\n"
     "except ImportError:\n    norm_layer = None",
     "optional gcn_lib"),
]


def _patch(path, old, new, label):
    s = open(path).read()
    if new in s:
        print(f"  {label}: already patched")
    elif old in s:
        open(path, "w").write(s.replace(old, new))
        print(f"  {label}: patched")
    else:
        raise RuntimeError(f"{label}: target line not found in {path} (repository changed?)")


def setup(root="/content/STPGC", install=True):
    """Clone (if needed), install pure-Python dependencies, patch. Returns the GNN folder."""
    if install:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ogb", "torch_geometric"], check=False)
    if not os.path.isdir(os.path.join(root, "GNN")):
        print(f"Cloning {REPO} ...")
        subprocess.run(["git", "clone", "-q", REPO, root], check=True)
    commit = subprocess.run(["git", "-C", root, "log", "-1", "--format=%h %ad"],
                            capture_output=True, text=True).stdout.strip()
    print(f"STPGC commit {commit}")
    gnn = os.path.join(root, "GNN")
    for fname, old, new, label in PATCHES:
        _patch(os.path.join(gnn, fname), old, new, label)
    print(f"STPGC ready at {gnn}")
    return gnn


if __name__ == "__main__":
    setup(sys.argv[1] if len(sys.argv) > 1 else "/content/STPGC")
