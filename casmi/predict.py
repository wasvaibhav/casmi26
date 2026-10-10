"""Per-molecule ranked SMILES from a candidate feature table.

Candidates = DB structures in a +-ppm neutral-mass window, plus direct library hits.
Evidence per candidate: lib (identity search), analog (analog propagation), frag (in-silico fragmentation),
pop (PubChem popularity).
score = W_LIB * lib + W_ANALOG * analog + W_FRAG * z(frag) + MU * z(pop), z taken within each molecule
"""
from functools import lru_cache

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from casmi import analog, frag, library
from casmi.candidates import lookup
from casmi.metric import ik14
from casmi.spectra import neutral_mass

FALLBACK = "C"  # every molecule needs >= 1 guess or Kaggle rejects the file
INFO = ["pubmed", "patents", "annotypes", "in_coconut", "in_pcl", "in_train"]
# v3 = learned ranker (no lib/pop features) + strong gated library term + analog + fingerprint, best CV row of
# grid 7 (CLAUDE.md). v2 was dict(w_lib=1, w_analog=1, w_frag=0.02, mu=0, lib_tau=0.75, w_fp=1) -> LB 0.250.
# Override with env CASMI_WEIGHTS='{"w_rk": 0}' etc.
WEIGHTS = dict(w_lib=10.0, lib_tau=0.75, w_analog=4.0, w_fp=4.0, w_rk=1.0, w_frag=0.0, mu=0.0)
import os as _os
# PubChemLite-only structures: never helped in CV without popularity; B3.x keeps them (env CASMI_KEEP_PCL=1)
DROP_PCL_ONLY = _os.environ.get("CASMI_KEEP_PCL") != "1"
FP_MODELS = ["fp_model.pt"]  # files next to candidates.parquet; several = averaged ensemble (e.g. + fp_model_merged.pt)
RANKER_MODELS = ["ranker.txt"]  # v3; several = seed-averaged (ranker v2: ranker_s0.txt ... ranker_s4.txt)


@lru_cache(maxsize=2**20)
def formula(smiles: str) -> str:
    m = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    return CalcMolFormula(m) if m is not None else ""


def consensus_mass(queries: pd.DataFrame) -> pd.Series:
    """Median neutral mass over a molecule's spectra (several adducts agree on one M)."""
    return neutral_mass(queries.precursor_mz, queries.adduct).groupby(queries.molecule_id).median()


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


def candidate_table(queries, lib_hits, analogs, cands, ppm=10.0, p=3.0, n_analog=200) -> pd.DataFrame:
    """One row per (molecule, candidate) with every channel's evidence."""
    lib_by = dict(tuple(lib_hits.groupby("molecule_id"))) if len(lib_hits) else {}
    an_by = dict(tuple(analogs.groupby("molecule_id"))) if len(analogs) else {}
    specs = {mid: list(zip(g.ms2_mzs, g.ms2_normalized_intensities, g.precursor_mz, g.ionization_mode == "positive"))
             for mid, g in queries.groupby("molecule_id")}
    parts = []
    for mid, m in consensus_mass(queries).items():
        db = lookup(cands, m, ppm) if np.isfinite(m) else cands.iloc[:0]
        t = db[["inchikey14", "smiles", "mass", *INFO]].assign(lib=0.0)
        if mid in lib_by:
            hits = lib_by[mid].rename(columns={"score": "lib"})[["inchikey14", "smiles", "lib"]]
            t = pd.concat([t, hits], ignore_index=True)
            t = t.groupby("inchikey14", sort=False).agg({"smiles": "first", "mass": "first", "lib": "max",
                                                         **{c: "max" for c in INFO}}).reset_index()
        t[INFO] = t[INFO].fillna(0)
        t[INFO[3:]] = t[INFO[3:]].astype(bool)  # flags; lib-only rows got 0
        t[INFO[:3]] = t[INFO[:3]].astype(np.int64)
        a = an_by.get(mid)
        t["analog"] = analog.propagate(t.smiles.tolist(), a.smiles.tolist(), a.sim.to_numpy(), p, n_analog) if a is not None else 0.0
        t["frag"] = [np.mean([frag.explained(s, *sp) for sp in specs[mid]]) for s in t.smiles]
        t["ppm"] = (t.mass - m) / m * 1e6  # lib-only rows have no DB mass -> NaN
        t["formula"] = [formula(s) for s in t.smiles]  # same-formula isomers are ~98% of the errors
        parts.append(t.assign(molecule_id=mid, n_spec=len(specs[mid])))
    cols = ["molecule_id", "inchikey14", "smiles", "lib", "analog", "frag", "ppm", "formula", "n_spec", *INFO]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=cols)


def add_fp(t: pd.DataFrame, fp_pred: dict) -> pd.DataFrame:
    """fpsim = continuous Tanimoto between the molecule's predicted fingerprint and each candidate's."""
    from casmi import fingerprint
    fpsim = np.zeros(len(t))
    for mid, idx in t.groupby("molecule_id").indices.items():
        if mid in fp_pred:
            fpsim[idx] = fingerprint.tanimoto(fp_pred[mid], t.smiles.to_numpy()[idx].tolist())
    return t.assign(fpsim=fpsim)


def _z(x: pd.Series, by: pd.Series) -> pd.Series:
    g = x.groupby(by)
    return ((x - g.transform("mean")) / (g.transform("std").fillna(0) + 1e-9)).fillna(0)


def score(t: pd.DataFrame, w_lib=1.0, w_analog=1.0, w_frag=0.0, mu=0.0, lib_tau=0.0, w_fp=0.0, w_rk=0.0) -> np.ndarray:
    pop = np.log1p(t.pubmed.astype(float)) + np.log1p(t.patents.astype(float))
    lib = t.lib.where(t.lib >= lib_tau, 0.0)  # weak identity hits are usually other structures' spectra
    s = w_lib * lib + w_analog * t.analog + w_frag * _z(t.frag.astype(float), t.molecule_id) + mu * _z(pop, t.molecule_id)
    if w_fp:
        s = s + w_fp * t.fpsim
    if w_rk:  # learned ranker score (casmi.ranker.add_rk)
        s = s + w_rk * t.rk
    return (s + 1e-6 * pop).to_numpy()  # pop breaks exact ties


def submission(t: pd.DataFrame, molecule_ids, k=25, **w) -> pd.DataFrame:
    t = t.assign(s=score(t, **w)).sort_values(["molecule_id", "s"], ascending=[True, False])
    by = {mid: g.smiles for mid, g in t.groupby("molecule_id", sort=False)}
    rows = [(mid, ";".join(top_unique(by.get(mid, []), k)) or FALLBACK) for mid in molecule_ids]
    return pd.DataFrame(rows, columns=["molecule_id", "smiles"])


def channels(queries, lib, reps):
    """Identity hits (full library near the precursors) and analog hits (one rep per structure)."""
    lib_hits = library.rank(library.search(library.build(lib), lib, queries), queries) if len(lib) else pd.DataFrame()
    analogs = analog.search(library.build(reps), reps, queries) if len(reps) else pd.DataFrame()
    return lib_hits, analogs


if __name__ == "__main__":
    # python -m casmi.predict [raw_dir] [candidates.parquet]  ->  submission.csv
    import json
    import os
    import sys
    import time

    from casmi.metric import validate

    t0 = time.time()
    weights = {**WEIGHTS, **json.loads(os.environ.get("CASMI_WEIGHTS", "{}"))}
    print("weights", weights, "| drop PCL-only", DROP_PCL_ONLY, flush=True)
    raw = sys.argv[1] if len(sys.argv) > 1 else "data/raw"
    cands = pd.read_parquet(sys.argv[2] if len(sys.argv) > 2 else "data/processed/candidates.parquet")
    if DROP_PCL_ONLY:
        cands = cands[~(cands.in_pcl & ~cands.in_coconut & ~cands.in_train)]
    if os.environ.get("CASMI_POP"):  # B3: PubChem popularity counts replace PubChemLite's
        from casmi.candidates import with_pop
        cands = with_pop(cands, os.environ["CASMI_POP"])
        print("popularity from", os.environ["CASMI_POP"], flush=True)
    test = pd.read_parquet(f"{raw}/test.parquet")
    assets = os.path.dirname(sys.argv[2] if len(sys.argv) > 2 else "data/processed/candidates.parquet")
    fp_paths, fp_pred = [os.path.join(assets, f) for f in FP_MODELS], None
    if os.environ.get("CASMI_PUBCHEM_STORE"):  # B4: PubChem-only candidates join the candidate DB
        from casmi import fingerprint, pubchem
        fp_pred = fingerprint.predict_all(fp_paths, test)
        extra = pubchem.extras(os.environ["CASMI_PUBCHEM_STORE"], consensus_mass(test), fp_pred,
                               exclude=set(cands.inchikey14), k_pop=int(os.environ.get("CASMI_PC_KPOP", "50")),
                               k_fp=int(os.environ.get("CASMI_PC_KFP", "50")))
        cands = pubchem.extend(cands, extra)
        print(f"PubChem extras {len(extra):,} for {test.molecule_id.nunique()} molecules ({time.time() - t0:.0f}s)", flush=True)
    lib = library.read_near(f"{raw}/train.parquet", test, columns=library.COLS)
    reps = analog.read_rows(f"{raw}/train.parquet", analog.pick_reps(f"{raw}/train.parquet"), library.COLS)
    print(f"library {len(lib):,} spectra, reps {len(reps):,} ({time.time() - t0:.0f}s)", flush=True)
    lib_hits, analogs = channels(test, lib, reps)
    print(f"channels done ({time.time() - t0:.0f}s)", flush=True)
    t = candidate_table(test, lib_hits, analogs, cands)
    if weights.get("w_fp"):
        assert all(map(os.path.exists, fp_paths)), f"w_fp set but missing one of {fp_paths}"
        from casmi import fingerprint
        t = add_fp(t, fp_pred if fp_pred is not None else fingerprint.predict_all(fp_paths, test))
        print(f"fingerprint channel added from {FP_MODELS} ({time.time() - t0:.0f}s)", flush=True)
    if weights.get("w_rk"):
        rankers = os.environ.get("CASMI_RANKERS", ",".join(RANKER_MODELS)).split(",")  # e.g. ranker_s0.txt,...,ranker_s4.txt
        rk_paths = [os.path.join(assets, f) for f in rankers]
        assert all(map(os.path.exists, rk_paths)) and "fpsim" in t, f"w_rk needs {rk_paths} and the fingerprint channel"
        from casmi import ranker
        t = ranker.add_rk(t, ranker.load(rk_paths))
        print(f"ranker added from {rankers} ({time.time() - t0:.0f}s)", flush=True)
    sub = submission(t, test.molecule_id.unique(), **weights)
    validate(sub)
    assert set(sub.molecule_id) == set(test.molecule_id)
    if fp_pred is not None and os.environ.get("CASMI_PUBCHEM_STORE"):  # B4 health: did PubChem rows reach the lists?
        ex, lists = set(extra.smiles), sub.smiles.str.split(";")
        print(f"B4 HEALTH | PubChem extras at rank 1: {int(lists.str[0].isin(ex).sum())} of {len(sub)} molecules | "
              f"in the lists: {int(lists.map(lambda l: sum(s in ex for s in l)).sum())} entries", flush=True)
    sub.to_csv("submission.csv", index=False)
    print(f"wrote submission.csv: {len(sub)} molecules ({time.time() - t0:.0f}s)")
