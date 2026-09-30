"""Class 1: Flash-entropy identity search of query spectra against labelled library spectra."""
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from ms_entropy import FlashEntropySearch


COLS = ["spectrum_id", "precursor_mz", "adduct", "ionization_mode", "ms2_mzs", "ms2_normalized_intensities",
        "inchikey14", "normalized_smiles", "ingest_lib"]  # train columns the library needs


def _peaks(mzs, ints) -> np.ndarray:
    return np.column_stack([mzs, ints]).astype(np.float32)


def read_near(path, queries: pd.DataFrame, ms1_tol=0.01, columns=None) -> pd.DataFrame:
    """Stream a spectra parquet, keeping rows within ms1_tol of some query precursor_mz.

    Identity search can't match anything else, so the 2.5M-spectrum train never has to sit in RAM.
    """
    qp = np.concatenate([[-np.inf], np.sort(queries.precursor_mz.to_numpy()), [np.inf]])
    keep = []
    for batch in pq.ParquetFile(path).iter_batches(batch_size=200_000, columns=columns):
        p = batch.column("precursor_mz").to_numpy(zero_copy_only=False)
        i = np.searchsorted(qp, p)
        near = np.minimum(p - qp[i - 1], qp[i] - p) <= ms1_tol
        keep.append(batch.filter(pa.array(near)))
    return pa.Table.from_batches(keep).to_pandas()


def build(lib: pd.DataFrame) -> dict:
    """One index per ionization_mode -> (FlashEntropySearch, library row positions in index order)."""
    lib = lib.reset_index(drop=True)
    out = {}
    for mode, g in lib.groupby("ionization_mode"):
        spectra = [{"precursor_mz": p, "peaks": _peaks(m, i), "row": r}
                   for p, m, i, r in zip(g.precursor_mz, g.ms2_mzs, g.ms2_normalized_intensities, g.index)]
        es = FlashEntropySearch()
        spectra = es.build_index(spectra)  # re-sorted by precursor_mz
        out[mode] = (es, np.array([s["row"] for s in spectra]))
    return out


def search(index: dict, lib: pd.DataFrame, queries: pd.DataFrame,
           ms1_tol=0.01, ms2_tol=0.02, top=100) -> pd.DataFrame:
    """Best identity similarity per (query spectrum, library structure).

    lib must be the same frame passed to build(). Returns molecule_id, spectrum_id, inchikey14, smiles, sim.
    """
    lib = lib.reset_index(drop=True)
    rows = []
    for q in queries.itertuples(index=False):
        if q.ionization_mode not in index:
            continue
        es, pos = index[q.ionization_mode]
        sim = es.search(precursor_mz=q.precursor_mz, peaks=_peaks(q.ms2_mzs, q.ms2_normalized_intensities),
                        ms1_tolerance_in_da=ms1_tol, ms2_tolerance_in_da=ms2_tol,
                        method="identity")["identity_search"]
        hits = np.flatnonzero(sim > 0)
        hits = hits[np.argsort(-sim[hits])][: top * 5]  # several spectra per structure
        for h in hits:
            r = pos[h]
            rows.append((q.molecule_id, q.spectrum_id, lib.inchikey14.iat[r], lib.normalized_smiles.iat[r], sim[h]))
    hits = pd.DataFrame(rows, columns=["molecule_id", "spectrum_id", "inchikey14", "smiles", "sim"])
    return hits.sort_values("sim", ascending=False).drop_duplicates(["spectrum_id", "inchikey14"])


def rank(hits: pd.DataFrame, queries: pd.DataFrame) -> pd.DataFrame:
    """Per molecule: mean over ALL its spectra of the best similarity (0 if unmatched), best first."""
    n_spec = queries.groupby("molecule_id").spectrum_id.nunique()
    agg = hits.groupby(["molecule_id", "inchikey14"]).agg(smiles=("smiles", "first"), score=("sim", "sum")).reset_index()
    agg["score"] /= agg.molecule_id.map(n_spec)
    return agg.sort_values(["molecule_id", "score"], ascending=[True, False])
