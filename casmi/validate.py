"""Local CV on enveda-np-examples: timsTOF natural products from the same pipeline as the hidden test.

Every val structure is scored in three views, one per test novelty class:
  p1  other libraries keep their spectra of it                    (library match)
  p2  removed from library + analog reps; in DB via COCONUT/PCL    (database retrieval)
  p3  removed from library, reps and DB                            (novel)
Caveat (measured, see CLAUDE.md): these are common NPs, so p1/p2 and the popularity prior are flattering.

Channels are computed once and cached (data/processed/cv_*.parquet): a spectrum's similarity to one library
spectrum does not depend on the rest of the library, so the views are just filters on the cached hits.
Run: python -m casmi.validate [--fresh]
"""
import sys
import time
from pathlib import Path

import pandas as pd

from casmi import analog, library
from casmi.metric import ik14, score
from casmi.predict import candidate_table, channels, submission
from casmi.spectra import ADDUCT_SHIFT

TRAIN, CANDS, VAL_LIB = "data/raw/train.parquet", "data/processed/candidates.parquet", "enveda-np-examples"
CACHE = Path("data/processed")
CONFIGS = {
    "lib only": dict(w_lib=1, w_analog=0, mu=0),
    "pop only": dict(w_lib=0, w_analog=0, mu=1),
    "analog only": dict(w_lib=0, w_analog=1, mu=0),
    "frag only": dict(w_lib=0, w_analog=0, w_frag=1, mu=0),
    "lib + analog": dict(w_lib=1, w_analog=1, mu=0),
    "lib + analog + 0.02 pop": dict(w_lib=1, w_analog=1, mu=0.02),
    "lib + analog + 0.05 pop": dict(w_lib=1, w_analog=1, mu=0.05),
    "lib + analog + 0.15 pop": dict(w_lib=1, w_analog=1, mu=0.15),
    "lib + analog + 0.02 frag": dict(w_lib=1, w_analog=1, w_frag=0.02, mu=0),
    "lib + analog + 0.05 frag": dict(w_lib=1, w_analog=1, w_frag=0.05, mu=0),
    "lib + analog + 0.15 frag": dict(w_lib=1, w_analog=1, w_frag=0.15, mu=0),
    "lib + analog + .05 frag + .05 pop": dict(w_lib=1, w_analog=1, w_frag=0.05, mu=0.05),
}


def ranks(solution: pd.DataFrame, sub: pd.DataFrame) -> pd.Series:
    """1-based rank of the answer per molecule, 0 if absent."""
    answer = dict(zip(solution.molecule_id, solution.smiles.map(ik14)))
    return pd.Series({mid: next((r for r, g in enumerate(s.split(";"), 1) if ik14(g) == answer[mid]), 0)
                      for mid, s in zip(sub.molecule_id, sub.smiles)})


def main():
    t0 = time.time()
    q = pd.read_parquet(TRAIN, columns=library.COLS, filters=[("ingest_lib", "==", VAL_LIB)])
    q = q[q.adduct.isin(ADDUCT_SHIFT)].reset_index(drop=True)
    q = q.assign(molecule_id="v_" + q.inchikey14, spectrum_id="vs_" + q.index.astype(str))  # train has no spectrum_id
    solution = q.drop_duplicates("molecule_id")[["molecule_id", "normalized_smiles"]].rename(columns={"normalized_smiles": "smiles"})
    val = set(q.inchikey14)

    lh_path, an_path = CACHE / "cv_lib_hits.parquet", CACHE / "cv_analogs.parquet"
    if "--fresh" in sys.argv or not (lh_path.exists() and an_path.exists()):
        lib = library.read_near(TRAIN, q, columns=library.COLS)
        lib = lib[lib.ingest_lib != VAL_LIB]
        reps = analog.read_rows(TRAIN, analog.pick_reps(TRAIN, exclude_libs=[VAL_LIB]), library.COLS)
        print(f"library {len(lib):,} spectra, analog reps {len(reps):,} ({time.time() - t0:.0f}s)", flush=True)
        lib_hits, analogs = channels(q, lib, reps)
        lib_hits.to_parquet(lh_path)
        analogs.to_parquet(an_path)
        print(f"channels computed and cached ({time.time() - t0:.0f}s)", flush=True)
    lib_hits, analogs = pd.read_parquet(lh_path), pd.read_parquet(an_path)

    cands = pd.read_parquet(CANDS)
    in_val = cands.inchikey14.isin(val)
    pcl_only = cands.in_pcl & ~cands.in_coconut & ~cands.in_train
    lh2, an2 = lib_hits[~lib_hits.inchikey14.isin(val)], analogs[~analogs.inchikey14.isin(val)]
    views = {"p1": (lib_hits, analogs, cands),
             "p2": (lh2, an2, cands[~in_val | cands.in_coconut | cands.in_pcl]),
             "p3": (lh2, an2, cands[~in_val]),
             "p2 noPCL": (lh2, an2, cands[~pcl_only & (~in_val | cands.in_coconut)])}
    tables = {v: candidate_table(q, *args) for v, args in views.items()}
    print(f"feature tables built ({time.time() - t0:.0f}s)\n", flush=True)

    print(f"{'config':28s}" + "".join(f"{v:>10s}" for v in views) + "   (MRR@25)")
    for name, w in CONFIGS.items():
        row = []
        for v, t in tables.items():
            sub = submission(t, solution.molecule_id, **w)
            r = ranks(solution, sub)
            mrr = score(solution, sub)
            assert abs(mrr - (1 / r[r > 0]).sum() / len(r)) < 1e-9  # our ranks agree with the official metric
            row.append(mrr)
        print(f"{name:28s}" + "".join(f"{x:10.4f}" for x in row), flush=True)
    print(f"\ndone ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
