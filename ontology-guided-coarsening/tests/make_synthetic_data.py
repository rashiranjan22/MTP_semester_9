"""
make_synthetic_data.py
Create SYNTHETIC stand-ins for the three raw inputs, so that the whole pipeline can be
tested without internet access to LINQS, NCBI or the National Library of Medicine:

    RAW_DIR/pubmed-diabetes/data/Pubmed-Diabetes.NODE.paper.tab   (real Planetoid features, fake PMIDs)
    RAW_DIR/desc2026.xml                                          (small fake MeSH tree)
    RAW_DIR/pmid_mesh.csv                                         (fake, class-dependent annotations)

The word features and labels are the real Planetoid PubMed ones; everything about MeSH
is invented. Results obtained on these files say NOTHING about the thesis question;
they only show that the code runs end to end.

Usage: python tests/make_synthetic_data.py --pyg_root data/pyg --raw_dir tests/synthetic_raw
"""
import argparse, csv, os
import numpy as np

INV_CLASS = {0: 1, 2: 2, 1: 3}           # Planetoid label -> LINQS label


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pyg_root", default="data/pyg")
    ap.add_argument("--raw_dir", default="tests/synthetic_raw")
    ap.add_argument("--drop", type=int, default=1500, help="papers left out of the table (unmatched)")
    a = ap.parse_args()
    from torch_geometric.datasets import Planetoid
    d = Planetoid(os.path.join(a.pyg_root, "PubMed"), "PubMed")[0]
    X, y = d.x.numpy().astype(np.float32), d.y.numpy()
    n, f = X.shape
    rng = np.random.default_rng(0)

    # ---- LINQS-style table: shuffled order, fake PMIDs, some papers missing, 3 label errors
    order = rng.permutation(n)[: n - a.drop]
    pmids = {i: str(10_000_000 + i) for i in range(n)}
    wrong = set(order[:3].tolist())
    tab_dir = os.path.join(a.raw_dir, "pubmed-diabetes", "data")
    os.makedirs(tab_dir, exist_ok=True)
    with open(os.path.join(tab_dir, "Pubmed-Diabetes.NODE.paper.tab"), "w", encoding="utf-8") as fh:
        fh.write("NODE\tpaper\n")
        fh.write("cat=label=1,2,3\t" + "\t".join(f"numeric:w-{j}:0.0" for j in range(f)) + "\tstring:summary\n")
        for i in order:
            lab = INV_CLASS[int(y[i])]
            if i in wrong:
                lab = lab % 3 + 1
            nz = np.nonzero(X[i])[0]
            items = "\t".join(f"w-{j}={float(X[i, j])!r}" for j in nz)
            fh.write(f"{pmids[i]}\tlabel={lab}\t{items}\tsummary=w-0\n")

    # ---- small fake MeSH tree (real tree-number layout for the parts the code relies on)
    desc = [("D100001", "Nutritional and Metabolic Diseases", ["C18"]),
            ("D100002", "Metabolic Diseases", ["C18.452"]),
            ("D100003", "Glucose Metabolism Disorders", ["C18.452.394"]),
            ("D003920", "Diabetes Mellitus", ["C18.452.394.750", "C19.246"]),
            ("D003921", "Diabetes Mellitus, Experimental", ["C18.452.394.750.074", "C19.246.065"]),
            ("D003922", "Diabetes Mellitus, Type 1", ["C18.452.394.750.149", "C19.246.267"]),
            ("D003924", "Diabetes Mellitus, Type 2", ["C18.452.394.750.124", "C19.246.300"]),
            ("D100004", "Endocrine System Diseases", ["C19"]),
            ("D100005", "Obesity", ["C18.654.726.500"]),
            ("D100006", "Nutrition Disorders", ["C18.654"]),
            ("D100007", "Animals", ["B01.050"]), ("D100008", "Rats", ["B01.050.150.900.649.313.992.635"]),
            ("D100009", "Mice", ["B01.050.150.900.649.313.992.635.505"]), ("D006801", "Humans", ["B01.050.150.900.649.313.988.400.112.400.400"]),
            ("D100010", "Persons", ["M01"]), ("D100011", "Age Groups", ["M01.060"]),
            ("D100012", "Child", ["M01.060.406"]), ("D100013", "Adult", ["M01.060.116"]),
            ("D100014", "Middle Aged", ["M01.060.116.630"]),
            ("D008297", "Male", []), ("D005260", "Female", [])]
    generic = []
    for k in range(300):
        root = ["A01", "D02", "E01", "G03", "C10"][k % 5]
        generic.append((f"D2{k:05d}", f"Concept {k}", [f"{root}.{k // 5 + 100:03d}"]))
    roots = [("D300001", "Body Regions", ["A01"]), ("D300002", "Organic Chemicals", ["D02"]),
             ("D300003", "Diagnosis", ["E01"]), ("D300004", "Physiological Phenomena", ["G03"]),
             ("D300005", "Nervous System Diseases", ["C10"])]
    allrec = desc + generic + roots
    with open(os.path.join(a.raw_dir, "desc2026.xml"), "w", encoding="utf-8") as fh:
        fh.write('<?xml version="1.0"?>\n<DescriptorRecordSet>\n')
        for ui, name, trees in allrec:
            tn = "".join(f"<TreeNumber>{t}</TreeNumber>" for t in trees)
            fh.write(f"<DescriptorRecord><DescriptorUI>{ui}</DescriptorUI><DescriptorName><String>{name}</String>"
                     f"</DescriptorName><TreeNumberList>{tn}</TreeNumberList></DescriptorRecord>\n")
        fh.write("</DescriptorRecordSet>\n")

    # ---- class-dependent annotations (the class concept is always present, as in the real data)
    cls_ui = {0: "D003921", 2: "D003922", 1: "D003924"}
    prefer = {c: [g[0] for g in generic[c * 100:(c + 1) * 100]] for c in range(3)}
    all_generic = [g[0] for g in generic]
    with open(os.path.join(a.raw_dir, "pmid_mesh.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["PMID", "MeSH_ID"])
        for i in order:
            c = int(y[i])
            uis = {cls_ui[c], "D008297" if rng.random() < 0.5 else "D005260"}
            uis.add(rng.choice(["D100008", "D100009"]) if c == 0 and rng.random() < 0.8 else "D006801")
            if c == 2 and rng.random() < 0.4:
                uis.add("D100012")
            if c == 1 and rng.random() < 0.4:
                uis.add(rng.choice(["D100014", "D100005"]))
            for _ in range(8):
                uis.add(rng.choice(prefer[c]) if rng.random() < 0.45 else rng.choice(all_generic))
            for u in sorted(uis):
                w.writerow([pmids[i], u])
    print(f"synthetic raw files written to {a.raw_dir}: {len(order)} papers in the table, "
          f"{len(allrec)} MeSH descriptors")


if __name__ == "__main__":
    main()
