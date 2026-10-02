"""Per-molecule ranked SMILES: strong library hits, then mass-matched DB candidates by popularity, then weak hits."""
import numpy as np
import pandas as pd

from casmi import library
from casmi.candidates import lookup
from casmi.metric import ik14
from casmi.spectra import neutral_mass

FALLBACK = "C"  # every molecule needs >= 1 guess or Kaggle rejects the file


def consensus_mass(queries: pd.DataFrame) -> pd.Series:
    """Median neutral mass over a molecule's spectra (several adducts agree on one M)."""
    return neutral_mass(queries.precursor_mz, queries.adduct).groupby(queries.molecule_id).median()


def prior(c: pd.DataFrame) -> np.ndarray:
    # ponytail: hand-set popularity weights; replace with a learned ranker (Phase 3)
    return (np.log1p(c.pubmed) + np.log1p(c.patents) + c.annotypes + 2 * c.in_coconut).to_numpy()


def top_unique(smiles, k=25) -> list[str]:
    """First k SMILES with distinct metric keys; unparseable ones are skipped."""
    seen, out = set(), []
    for s in smiles:
        key = ik14(s)
        if key and key not in seen:
            seen.add(key)
            out.append(s)
            if len(out) == k:
                break
    return out


def predict(queries: pd.DataFrame, lib: pd.DataFrame, cands: pd.DataFrame,
            lib_min=0.5, ppm=10.0, k=25) -> pd.DataFrame:
    hits = library.rank(library.search(library.build(lib), lib, queries), queries) if len(lib) else None
    by_mol = dict(tuple(hits.groupby("molecule_id"))) if hits is not None else {}
    rows = []
    for mid, m in consensus_mass(queries).items():
        h = by_mol.get(mid, pd.DataFrame(columns=["smiles", "score"]))
        db = lookup(cands, m, ppm) if np.isfinite(m) else cands.iloc[:0]
        db = db.smiles.to_numpy()[np.argsort(-prior(db), kind="stable")]
        ranked = [*h[h.score >= lib_min].smiles, *db, *h[h.score < lib_min].smiles]
        rows.append((mid, ";".join(top_unique(ranked, k)) or FALLBACK))
    return pd.DataFrame(rows, columns=["molecule_id", "smiles"])


if __name__ == "__main__":
    # python -m casmi.predict [raw_dir] [candidates.parquet]  ->  submission.csv
    import sys

    from casmi.metric import validate

    raw = sys.argv[1] if len(sys.argv) > 1 else "data/raw"
    cands = sys.argv[2] if len(sys.argv) > 2 else "data/processed/candidates.parquet"
    test = pd.read_parquet(f"{raw}/test.parquet")
    sub = predict(test, library.read_near(f"{raw}/train.parquet", test, columns=library.COLS), pd.read_parquet(cands))
    validate(sub)
    assert set(sub.molecule_id) == set(test.molecule_id)
    sub.to_csv("submission.csv", index=False)
    print(f"wrote submission.csv: {len(sub)} molecules")
