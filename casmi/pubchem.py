"""B4: PubChem-only candidates for each query molecule, from the mass-sorted store (kaggle_b4/pubchem_store.py).

The pool (train + COCONUT + PubChemLite) misses answers that exist only in PubChem; until B4 our pipeline could never
rank them. Per molecule: every store row within +-ppm of the consensus neutral mass, minus structures already in the
pool, pre-filtered to the k_pop most documented + the k_fp best fingerprint fits. The rows are appended to the
candidate DB, so library / analog / fingerprint / ranker / popularity treat them like pool candidates (no fixed slots).

    extra = pubchem.extras(store_dir, consensus_mass(queries), fp_pred, exclude=set(cands.inchikey14))
    cands = pubchem.extend(cands, extra)
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

COLS = ["inchikey14", "smiles", "mass", "n_sid", "n_pmid"]


def _windows(store: Path, targets: pd.Series, ppm: float):
    """{shard path: (local row indices, molecule ids)} for every molecule's +-ppm window."""
    out = {}
    for shard in sorted(Path(store).glob("part-*.parquet")):
        m = pq.read_table(shard, columns=["mass"]).column("mass").to_numpy()
        idx, mids = [], []
        for mid, t in targets.items():
            lo, hi = np.searchsorted(m, [t * (1 - ppm * 1e-6), t * (1 + ppm * 1e-6)])
            if hi > lo:
                idx.append(np.arange(lo, hi)); mids.append(np.full(hi - lo, mid, dtype=object))
        if idx:
            out[shard] = (np.concatenate(idx), np.concatenate(mids))
    return out


def extras(store, targets: pd.Series, fp_pred: dict, exclude=frozenset(), ppm=10.0, k_pop=50, k_fp=50,
           max_window=20_000) -> pd.DataFrame:
    """Selected PubChem rows (one per structure) with candidate-DB columns, `in_pubchem` = True."""
    from casmi.fingerprint import tanimoto
    parts = []
    for shard, (idx, mids) in _windows(Path(store), targets, ppm).items():
        t = pq.read_table(shard, columns=COLS).take(pa.array(idx)).to_pandas()
        parts.append(t.assign(molecule_id=mids))
    if not parts:
        return pd.DataFrame(columns=COLS + ["molecule_id"])
    w = pd.concat(parts, ignore_index=True)
    w = w[~w.inchikey14.isin(exclude)].drop_duplicates(["molecule_id", "inchikey14"])
    w["pop"] = np.log1p(w.n_sid) + np.log1p(w.n_pmid)
    keep = []
    for mid, g in w.groupby("molecule_id", sort=False):
        if len(g) > max_window:                      # dense mass regions: fingerprint only the best documented
            g = g.nlargest(max_window, "pop")
        top_pop = g.nlargest(k_pop, "pop").index
        prob = fp_pred.get(mid)
        top_fp = g.index[np.argsort(-tanimoto(prob, g.smiles.tolist()))[:k_fp]] if prob is not None else []
        keep.append(g.loc[g.index.isin(top_pop) | g.index.isin(top_fp)])
    sel = pd.concat(keep).drop_duplicates("inchikey14")
    return pd.DataFrame({"inchikey14": sel.inchikey14.values, "smiles": sel.smiles.values, "mass": sel.mass.values,
                         "in_train": False, "in_coconut": False, "in_pcl": False, "in_pubchem": True,
                         "pubmed": sel.n_pmid.values.astype(np.int64), "patents": sel.n_sid.values.astype(np.int64),
                         "annotypes": 0})


def extend(cands: pd.DataFrame, extra: pd.DataFrame) -> pd.DataFrame:
    """Pool + PubChem rows, pool rows first on a key clash, sorted by mass (candidates.lookup needs that)."""
    out = pd.concat([cands.assign(in_pubchem=False), extra], ignore_index=True).drop_duplicates("inchikey14")
    return out.sort_values("mass", ignore_index=True)
