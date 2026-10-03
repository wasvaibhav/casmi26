"""Analog propagation (classes 2/3): a molecule without a reference spectrum still matches the spectra of its
structural relatives after a mass shift. Candidates inherit evidence from those relatives:

    score(c) = max_a sim(a)^p * Tanimoto(c, a)

sim = Flash-entropy hybrid (identity + neutral-loss, i.e. shift-tolerant) similarity to one representative
spectrum per (structure, ion mode), timsTOF preferred because the whole test set is timsTOF.
"""
from functools import lru_cache

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

from casmi import library

RDLogger.DisableLog("rdApp.*")
_morgan = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def pick_reps(path, exclude_libs=(), exclude_pairs=frozenset()) -> np.ndarray:
    """Global row numbers of one spectrum per (structure, ion mode): timsTOF first, then the richest.
    exclude_pairs: {"inchikey14|ingest_lib"} rows to skip (ranker simulations: the query's own source library)."""
    t = pq.read_table(path, columns=["inchikey14", "ionization_mode", "instrument_type", "num_peaks", "ingest_lib"]).to_pandas()
    t = t[~t.ingest_lib.isin(exclude_libs)]
    if exclude_pairs:
        t = t[~(t.inchikey14 + "|" + t.ingest_lib).isin(exclude_pairs)]
    t["tims"] = t.instrument_type.fillna("").str.lower().str.contains("timstof")
    t = t.sort_values(["tims", "num_peaks"], ascending=False)
    return np.sort(t.drop_duplicates(["inchikey14", "ionization_mode"]).index.to_numpy())


def read_rows(path, rows: np.ndarray, columns) -> pd.DataFrame:
    """Stream a parquet keeping only the given (sorted) global row numbers."""
    keep, start = [], 0
    for b in pq.ParquetFile(path).iter_batches(batch_size=200_000, columns=columns):
        lo, hi = np.searchsorted(rows, [start, start + len(b)])
        if hi > lo:
            keep.append(b.take(pa.array(rows[lo:hi] - start)))
        start += len(b)
    return pa.Table.from_batches(keep).to_pandas()


def search(index: dict, reps: pd.DataFrame, queries: pd.DataFrame, win=200.0, top=400) -> pd.DataFrame:
    """Per molecule: best hybrid similarity to each representative structure within +-win Da of precursor."""
    reps = reps.reset_index(drop=True)
    pmz = {mode: reps.precursor_mz.to_numpy()[pos] for mode, (_, pos) in index.items()}
    rows = []
    for q in queries.itertuples(index=False):
        if q.ionization_mode not in index:
            continue
        es, pos = index[q.ionization_mode]
        sim = es.search(precursor_mz=q.precursor_mz, peaks=library._peaks(q.ms2_mzs, q.ms2_normalized_intensities),
                        ms2_tolerance_in_da=0.02, method="hybrid")["hybrid_search"]
        ok = np.flatnonzero((sim > 0) & (np.abs(pmz[q.ionization_mode] - q.precursor_mz) <= win))
        for h in ok[np.argsort(-sim[ok])][:top]:
            r = pos[h]
            rows.append((q.molecule_id, reps.inchikey14.iat[r], reps.normalized_smiles.iat[r], sim[h]))
    hits = pd.DataFrame(rows, columns=["molecule_id", "inchikey14", "smiles", "sim"])
    return hits.sort_values("sim", ascending=False).drop_duplicates(["molecule_id", "inchikey14"])  # max over spectra


@lru_cache(maxsize=2**20)
def fp(smiles: str):
    m = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    return _morgan.GetFingerprint(m) if m is not None else None


def propagate(cand_smiles, analog_smiles, analog_sim, p=3.0, n=200) -> np.ndarray:
    """max_a sim(a)^p * Tanimoto(c, a) over the n best analogs, for each candidate."""
    order = np.argsort(-np.asarray(analog_sim))[:n]
    pairs = [(fp(analog_smiles[i]), analog_sim[i] ** p) for i in order]
    pairs = [(f, w) for f, w in pairs if f is not None]
    if not pairs:
        return np.zeros(len(cand_smiles))
    afps, w = [f for f, _ in pairs], np.array([w for _, w in pairs])
    out = np.zeros(len(cand_smiles))
    for j, s in enumerate(cand_smiles):
        f = fp(s)
        if f is not None:
            out[j] = (w * np.array(DataStructs.BulkTanimotoSimilarity(f, afps))).max()
    return out
