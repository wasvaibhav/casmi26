"""B4 data: a mass-sorted PubChem store for our own PubChem channel (public-domain PubChem FTP, internet on).

    KAGGLE_API_TOKEN="C:\\Users\\acer\\.kaggle_teammate\\access_token" kaggle kernels push -p kaggle_b4

Output /kaggle/working/store/part-*.parquet, sorted by monoisotopic mass, 150-1,200 Da, neutral organic formulas:
  cid, mass, formula, inchikey14, smiles, n_sid (substance records), n_pmid (PubMed links)
CID-Mass gives formula + monoisotopic mass (no RDKit pass over 120M molecules). Strings stay in Arrow large_string
buffers (v1 failed: plain `string` has 32-bit offsets and ~110M SMILES exceed 2 GB; Python str objects would not fit in RAM). Popularity = distinct (CID, SID) / (CID, PMID) pairs, the
same definition as B3's pubchem_pop.parquet (LB 0.348).
"""
import gzip
import time
import urllib.request
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pv
import pyarrow.parquet as pq

T0 = time.time()
FTP = "https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/"
OUT = Path("/kaggle/working/store")
OUT.mkdir(parents=True, exist_ok=True)


def log(msg):
    print(f"[{time.time() - T0:6.0f}s] {msg}", flush=True)


def batches(name, names, keep, types):
    """Stream a gzipped tab file from the FTP as Arrow record batches (no local copy)."""
    f = gzip.GzipFile(fileobj=urllib.request.urlopen(FTP + name, timeout=600))
    reader = pv.open_csv(f, read_options=pv.ReadOptions(column_names=names, block_size=1 << 26),
                         parse_options=pv.ParseOptions(delimiter="\t", quote_char=False, invalid_row_handler=lambda r: "skip"),
                         convert_options=pv.ConvertOptions(include_columns=keep, column_types=types))
    yield from reader


# 1. CIDs to keep: monoisotopic mass 150-1200, neutral organic formula containing carbon
cid_parts, form_parts, mass_parts, n = [], [], [], 0
for b in batches("CID-Mass.gz", ["cid", "formula", "mono", "exact"], ["cid", "formula", "mono"],
                 {"cid": pa.int64(), "formula": pa.large_string(), "mono": pa.float64()}):
    n += b.num_rows
    f, m = b.column("formula"), b.column("mono")
    ok = pc.and_(pc.and_(pc.greater_equal(m, 150.0), pc.less_equal(m, 1200.0)),
                 pc.and_(pc.match_substring_regex(f, r"^(?:(?:C|H|N|O|P|S|F|Cl|Br|I)[0-9]*)+$"),
                         pc.match_substring_regex(f, r"C([0-9A-Z]|$)")))
    t = b.filter(ok)
    cid_parts.append(t.column("cid").to_numpy()); form_parts.append(t.column("formula")); mass_parts.append(t.column("mono").to_numpy())
cid, mass = np.concatenate(cid_parts), np.concatenate(mass_parts)
formula = pa.chunked_array(form_parts).combine_chunks()
del cid_parts, form_parts, mass_parts
if not np.all(np.diff(cid) > 0):
    o = np.argsort(cid, kind="stable"); cid, mass, formula = cid[o], mass[o], formula.take(pa.array(o))
size = int(cid.max()) + 1
log(f"CID-Mass: {n:,} rows; kept {len(cid):,} CIDs (150-1200 Da, neutral organic)")


# 2. popularity arrays indexed by CID: distinct (CID, other id) pairs per batch
def counts(name):
    arr = np.zeros(size, np.int32)
    for b in batches(name, ["cid", "x", "t"], ["cid", "x"], {"cid": pa.int64(), "x": pa.int64()}):
        c, x = b.column("cid").to_numpy(), b.column("x").to_numpy()
        keep = c < size
        u = np.unique((c[keep] << 32) | x[keep])
        cc, k = np.unique(u >> 32, return_counts=True)
        arr[cc] += k.astype(np.int32)
    log(f"{name}: {int((arr > 0).sum()):,} CIDs with >= 1")
    return arr


n_sid = counts("CID-SID.gz")[cid]
n_pmid = counts("CID-PMID.gz")[cid]


# 3. SMILES and InChIKey14 aligned to `cid` (both files are streamed and filtered to the kept CIDs)
def aligned(name, names, col, first14=False):
    keep_mask = np.zeros(size, bool); keep_mask[cid] = True
    cs, vs = [], []
    for b in batches(name, names, ["cid", col], {"cid": pa.int64(), col: pa.large_string()}):
        c = b.column("cid").to_numpy()
        m = (c < size) & keep_mask[np.minimum(c, size - 1)]
        t = b.filter(pa.array(m))
        cs.append(t.column("cid").to_numpy())
        v = t.column(col)
        vs.append(pc.utf8_slice_codeunits(v, 0, 14) if first14 else v)
    c = np.concatenate(cs); v = pa.chunked_array(vs).combine_chunks()
    if not np.all(np.diff(c) >= 0):
        o = np.argsort(c, kind="stable"); c, v = c[o], v.take(pa.array(o))
    idx = np.minimum(np.searchsorted(c, cid), len(c) - 1)
    ok = c[idx] == cid
    log(f"{name}: matched {int(ok.sum()):,} of {len(cid):,}")
    return v.take(pa.array(idx)), ok


smiles, ok_s = aligned("CID-SMILES.gz", ["cid", "smiles"], "smiles")
ik14, ok_k = aligned("CID-InChI-Key.gz", ["cid", "inchi", "inchikey"], "inchikey", first14=True)
ok = ok_s & ok_k
table = pa.table({"cid": cid, "mass": mass, "formula": formula, "inchikey14": ik14, "smiles": smiles,
                  "n_sid": n_sid, "n_pmid": n_pmid})                 # no .filter(): that would copy every column
del smiles, ik14, formula
log(f"table built: {table.num_rows:,} rows, {table.nbytes / 1e9:.1f} GB")

# 4. mass-sorted shards of 10M valid rows, one take at a time (keeps peak memory low)
valid = np.flatnonzero(ok)
order = valid[np.argsort(mass[valid], kind="stable")]
for i, s in enumerate(range(0, len(order), 10_000_000)):
    pq.write_table(table.take(pa.array(order[s:s + 10_000_000])), OUT / f"part-{i:02d}.parquet", compression="zstd")
log(f"HEALTH | store rows {len(order):,} | with PubMed {int((n_pmid[valid] > 0).sum()):,}"
    f" | mass {mass[valid].min():.1f}-{mass[valid].max():.1f} | shards {len(list(OUT.glob('part-*.parquet')))}")
assert len(order) > 50_000_000, "store too small: check the FTP files"
