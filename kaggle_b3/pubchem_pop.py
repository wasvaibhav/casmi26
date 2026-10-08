"""B3 data: PubChem popularity per InChIKey14 of our candidate pool (public-domain PubChem FTP, internet on).

    KAGGLE_API_TOKEN="C:\\Users\\acer\\.kaggle_teammate\\access_token" kaggle kernels push -p kaggle_b3

Output /kaggle/working/pubchem_pop.parquet: inchikey14, n_cid, n_sid (substance records), n_pmid (PubMed links).
Other notebooks read it through `kernel_sources: busypersonn/casmi26-b3-pop`.
"""
import glob
import time

import pandas as pd

T0 = time.time()
FTP = "https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/"
CHUNK = 5_000_000


def log(msg):
    print(f"[{time.time() - T0:6.0f}s] {msg}", flush=True)


def chunks(name, cols, names):
    """Stream a gzipped tab file from the PubChem FTP (no local copy)."""
    return pd.read_csv(FTP + name, sep="\t", header=None, usecols=cols, names=names, compression="gzip",
                       chunksize=CHUNK, dtype=str, quoting=3, on_bad_lines="skip")


cands = pd.read_parquet(sorted(glob.glob("/kaggle/input/**/candidates.parquet", recursive=True))[0], columns=["inchikey14"])
keys = set(cands.inchikey14)
log(f"candidate pool: {len(keys):,} InChIKey14")

parts, n = [], 0
for c in chunks("CID-InChI-Key.gz", [0, 2], ["cid", "inchikey"]):
    n += len(c)
    c = c.assign(inchikey14=c.inchikey.str[:14])
    parts.append(c.loc[c.inchikey14.isin(keys), ["cid", "inchikey14"]])
    if len(parts) % 5 == 0:
        log(f"  CID-InChI-Key {n:,} rows, kept {sum(map(len, parts)):,}")
cid_map = pd.concat(parts, ignore_index=True)
log(f"CID-InChI-Key: {n:,} rows; {len(cid_map):,} CIDs for {cid_map.inchikey14.nunique():,} of our structures")
cids = set(cid_map.cid)


def count(name, label):
    total, counts = 0, []
    for c in chunks(name, [0, 1], ["cid", "x"]):
        total += len(c)
        counts.append(c.loc[c.cid.isin(cids)].drop_duplicates().cid.value_counts())
    s = pd.concat(counts).groupby(level=0).sum()
    log(f"{name}: {total:,} rows; {label} for {len(s):,} CIDs")
    return s.rename(label)


n_sid = count("CID-SID.gz", "n_sid")
n_pmid = count("CID-PMID.gz", "n_pmid")
pop = cid_map.join(n_sid, on="cid").join(n_pmid, on="cid").fillna({"n_sid": 0, "n_pmid": 0})
pop = pop.groupby("inchikey14").agg(n_cid=("cid", "size"), n_sid=("n_sid", "sum"), n_pmid=("n_pmid", "sum")).reset_index()
pop.to_parquet("/kaggle/working/pubchem_pop.parquet")
cover = len(pop) / len(keys)
log(f"HEALTH | structures with a PubChem CID: {len(pop):,} ({cover:.1%}) | with >=1 PubMed link: {(pop.n_pmid > 0).sum():,}")
log(pop.describe().to_string())
assert cover > 0.5, f"only {cover:.1%} of the pool matched PubChem; check the key format"
