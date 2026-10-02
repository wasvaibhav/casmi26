"""Local CV on enveda-np-examples: timsTOF natural products from the same pipeline as the hidden test.

Every val structure is scored in three views, one per test novelty class:
  proxy 1  other libraries keep their spectra of it                   (library match)
  proxy 2  removed from the library; in the DB only via COCONUT/PCL   (database retrieval)
  proxy 3  removed from the library and the DB                        (novel)
Run: python -m casmi.validate
"""
import time

import pandas as pd

from casmi import library
from casmi.metric import ik14, score
from casmi.predict import predict
from casmi.spectra import ADDUCT_SHIFT

TRAIN, CANDS, VAL_LIB = "data/raw/train.parquet", "data/processed/candidates.parquet", "enveda-np-examples"


def ranks(solution: pd.DataFrame, sub: pd.DataFrame) -> pd.Series:
    """1-based rank of the answer per molecule, 0 if absent."""
    answer = dict(zip(solution.molecule_id, solution.smiles.map(ik14)))
    return pd.Series({mid: next((r for r, g in enumerate(s.split(";"), 1) if ik14(g) == answer[mid]), 0)
                      for mid, s in zip(sub.molecule_id, sub.smiles)})


def main():
    q = pd.read_parquet(TRAIN, columns=library.COLS, filters=[("ingest_lib", "==", VAL_LIB)])
    q = q[q.adduct.isin(ADDUCT_SHIFT)].reset_index(drop=True)
    q = q.assign(molecule_id="v_" + q.inchikey14, spectrum_id="vs_" + q.index.astype(str))  # train has no spectrum_id
    solution = q.drop_duplicates("molecule_id")[["molecule_id", "normalized_smiles"]].rename(columns={"normalized_smiles": "smiles"})
    val = set(q.inchikey14)
    lib = library.read_near(TRAIN, q, columns=library.COLS)
    lib = lib[lib.ingest_lib != VAL_LIB]
    lib_wo = lib[~lib.inchikey14.isin(val)]
    cands = pd.read_parquet(CANDS)
    in_val = cands.inchikey14.isin(val)
    views = {1: (lib, cands),
             2: (lib_wo, cands[~in_val | cands.in_coconut | cands.in_pcl]),
             3: (lib_wo, cands[~in_val])}
    print(f"{len(solution)} molecules, {len(q)} spectra; library spectra near their precursors: {len(lib):,}")
    for proxy, (l, c) in views.items():
        t = time.time()
        sub = predict(q, l, c)
        r = ranks(solution, sub)
        mrr = score(solution, sub)
        assert abs(mrr - (1 / r[r > 0]).sum() / len(r)) < 1e-9  # our ranks agree with the official metric
        print(f"proxy {proxy}: MRR@25 {mrr:.4f} | top-1 {(r == 1).mean():.3f} | in top-25 {(r > 0).mean():.3f} | {time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
