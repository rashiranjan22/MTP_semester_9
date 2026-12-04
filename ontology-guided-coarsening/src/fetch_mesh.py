"""
fetch_mesh.py
Download the Medical Subject Headings (MeSH) descriptors of every PubMed Diabetes paper
from the NCBI E-utilities service and write them to a CSV file with one row per
(paper, descriptor) pair:

    PMID,MeSH_ID
    10022324,D003920
    ...

Only the descriptor identifiers are stored (qualifiers are ignored). Ancestors are
added later by build_data.py from the official MeSH tree.

Usage:
    python src/fetch_mesh.py --node_tab data/raw/pubmed-diabetes/data/Pubmed-Diabetes.NODE.paper.tab \
                             --out data/raw/pmid_mesh.csv [--api_key YOUR_NCBI_KEY] [--email you@example.com]

Notes:
  * Needs internet access to eutils.ncbi.nlm.nih.gov. Without an API key NCBI allows
    3 requests per second; with one, 10. About 100 requests of 200 PMIDs are needed.
  * The script resumes: PMIDs already present in --out are skipped.
  * PubMed indexing can change over time. To reproduce the thesis numbers exactly,
    use the pmid_mesh.csv that was used for the thesis (see README) instead of a new download.
"""
import argparse, csv, os, sys, time, urllib.parse, urllib.request
import xml.etree.ElementTree as ET

EFETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"


def read_pmids(node_tab):
    pmids = []
    with open(node_tab, encoding="utf-8") as f:
        f.readline(); f.readline()          # comment line and header line
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2 and parts[0].strip():
                pmids.append(parts[0].strip())
    return pmids


def parse_efetch(xml_text):
    """Return {pmid: [descriptor UI, ...]} from a PubMed efetch XML response."""
    out = {}
    root = ET.fromstring(xml_text)
    for art in root.iter("PubmedArticle"):
        pmid = art.findtext("MedlineCitation/PMID")
        if not pmid:
            continue
        uis = [d.get("UI") for d in art.findall("MedlineCitation/MeshHeadingList/MeshHeading/DescriptorName")
               if d.get("UI")]
        out[pmid.strip()] = uis
    return out


def fetch_batch(pmids, api_key=None, email=None, retries=5):
    params = {"db": "pubmed", "id": ",".join(pmids), "retmode": "xml"}
    if api_key:
        params["api_key"] = api_key
    if email:
        params["email"] = email
    data = urllib.parse.urlencode(params).encode()
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(EFETCH, data=data), timeout=120) as r:
                return parse_efetch(r.read().decode("utf-8"))
        except Exception as e:                      # network hiccup or rate limit: wait and retry
            wait = 2 ** attempt
            print(f"  batch failed ({e}); retrying in {wait}s", file=sys.stderr)
            time.sleep(wait)
    raise RuntimeError("E-utilities request failed repeatedly")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--node_tab", required=True, help="Pubmed-Diabetes.NODE.paper.tab from the LINQS archive")
    ap.add_argument("--out", default="data/raw/pmid_mesh.csv")
    ap.add_argument("--batch", type=int, default=200)
    ap.add_argument("--api_key", default=os.environ.get("NCBI_API_KEY"))
    ap.add_argument("--email", default=None)
    a = ap.parse_args()

    pmids = read_pmids(a.node_tab)
    done = set()
    if os.path.exists(a.out):
        with open(a.out, newline="") as f:
            done = {row["PMID"] for row in csv.DictReader(f)}
    todo = [p for p in pmids if p not in done]
    print(f"{len(pmids)} PMIDs in the table, {len(done)} already fetched, {len(todo)} to fetch")
    new_file = not os.path.exists(a.out)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    pause = 0.11 if a.api_key else 0.35
    with open(a.out, "a", newline="") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["PMID", "MeSH_ID"])
        for i in range(0, len(todo), a.batch):
            chunk = todo[i:i + a.batch]
            res = fetch_batch(chunk, a.api_key, a.email)
            for p in chunk:
                for ui in res.get(p, []):
                    w.writerow([p, ui])
            f.flush()
            print(f"  {min(i + a.batch, len(todo))}/{len(todo)} fetched")
            time.sleep(pause)
    print("done ->", a.out)


if __name__ == "__main__":
    main()
