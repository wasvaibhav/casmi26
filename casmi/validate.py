"""Local CV on enveda-np-examples: timsTOF natural products from the same pipeline as the hidden test.

Every val structure is scored in three views, one per test novelty class:
  p1  other libraries keep their spectra of it                    (library match)
  p2  removed from library + analog reps; in DB via COCONUT/PCL    (database retrieval)
  p3  removed from library, reps and DB                            (novel)
Caveat (measured, IMPLEMENTATION.md): these are common NPs, so the popularity prior looks far better than on the LB.

Channels are computed once and cached (data/processed/cv_*.parquet): a spectrum's similarity to one library
spectrum does not depend on the rest of the library, so the views are just filters on the cached hits.

  python -m casmi.validate --grid=v3 [--model=fp_a.pt,fp_b.pt] [--ranker=r1.txt,r2.txt] [--fresh | --rebuild]
--fresh recomputes the channels, --rebuild only the cached feature tables (after changing channel code/candidates).
The fingerprint model / ranker are loaded only when the chosen grid uses them; both must be trained without the CV
structures (fp_model_rk*.pt, ranker trained on simulations) or every view is leaked.
"""
import os
import sys
import time
from itertools import product
from pathlib import Path

import pandas as pd

from casmi import analog, library
from casmi.candidates import with_pop
from casmi.metric import ik14, score
from casmi.predict import add_fp, candidate_table, channels, submission
from casmi.spectra import ADDUCT_SHIFT

TRAIN, CANDS, VAL_LIB = "data/raw/train.parquet", "data/processed/candidates.parquet", "enveda-np-examples"
CACHE = Path("data/processed")

B = dict(w_analog=1, lib_tau=0.75)  # v1B (LB 0.225)
R = dict(w_lib=10, lib_tau=0.75, w_analog=0, w_rk=1)  # ranker + strong gated library term
GRIDS = {  # results of every grid run so far: IMPLEMENTATION.md
    "linear": {"analog only": dict(w_lib=0, w_analog=1), "B (gate.75 + analog)": B,
               "B + .05 frag": {**B, "w_frag": 0.05}, "B + .05 frag + .05 pop": {**B, "w_frag": 0.05, "mu": 0.05}},
    "fp": {"B": B, "fp only": dict(w_lib=0, w_analog=0, w_fp=1), "B + 1 fp": {**B, "w_fp": 1},
           "B + 2 fp": {**B, "w_fp": 2}, "v2 (B + 1 fp + .02 frag)": {**B, "w_fp": 1, "w_frag": 0.02}},
    "v3": {"v2": {**B, "w_fp": 1, "w_frag": 0.02}, "rk only": dict(w_lib=0, w_analog=0, w_rk=1), "R": R,
           "R + 2 analog + 2 fp": {**R, "w_analog": 2, "w_fp": 2}, "v3 (R + 4 analog + 4 fp)": {**R, "w_analog": 4, "w_fp": 4}},
    "v2rk": {"v3 weights": {**R, "w_analog": 4, "w_fp": 4}, "rk only": dict(w_lib=0, w_analog=0, w_rk=1),
             "rk + 1 fp": dict(w_lib=0, w_analog=0, w_fp=1, w_rk=1),
             "rk + gate.9 lib x10": dict(w_lib=10, lib_tau=0.9, w_analog=0, w_rk=1),
             "rk + 2 analog + 2 fp": {**R, "w_analog": 2, "w_fp": 2}},
    # B2-a: ranker v2's raw score may swamp the library term (p1 fell 0.87 -> 0.78), so scale it down / lift the library
    "b2a": {f"rk{r} lib{l} tau{t} anfp{a}": dict(w_rk=r, w_lib=l, lib_tau=t, w_analog=a, w_fp=a)
            for r, l, t, a in product((0.25, 0.5, 1), (10, 20, 40), (0.6, 0.75, 0.9), (0, 2, 4))},
    # B2-b: ranker v2 refit without library features (v3's recipe), library left to the gated linear term
    "b2b": {f"rk{r} lib{l} tau{t} anfp{a}": dict(w_rk=r, w_lib=l, lib_tau=t, w_analog=a, w_fp=a)
            for r, l, t, a in product((0.5, 1), (10, 20), (0.6, 0.75, 0.9), (0, 2, 4))},
    # B3: v3 (LB 0.323; B2's ranker v2 scored lower, 0.305) + PubChem popularity mu * z(log1p(n_pmid) + log1p(n_sid))
    "b3": {f"v3 + pop mu {m}": {**R, "w_analog": 4, "w_fp": 4, "mu": m} for m in (0, 0.1, 0.25, 0.5, 1.0, 2.0)},
    # B4: best B3 (mu 0.25, LB 0.348) scored on the PubChem views (env CASMI_PUBCHEM_STORE adds p1+pc, p2+pc, p2 pc)
    "b4": {f"B3 mu {m}": {**R, "w_analog": 4, "w_fp": 4, "mu": m} for m in (0, 0.25, 0.5)},
}


def arg(name, default=None):
    return next((a.split("=", 1)[1] for a in sys.argv if a.startswith(f"--{name}=")), default)


def ranks(solution: pd.DataFrame, sub: pd.DataFrame) -> pd.Series:
    """1-based rank of the answer per molecule, 0 if absent."""
    answer = dict(zip(solution.molecule_id, solution.smiles.map(ik14)))
    return pd.Series({mid: next((r for r, g in enumerate(s.split(";"), 1) if ik14(g) == answer[mid]), 0)
                      for mid, s in zip(sub.molecule_id, sub.smiles)})


def main():
    t0 = time.time()
    configs = GRIDS[arg("grid", "linear")]
    q = pd.read_parquet(TRAIN, columns=library.COLS + ["collision_energy_ev"], filters=[("ingest_lib", "==", VAL_LIB)])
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
    if os.environ.get("CASMI_POP"):  # B3: PubChem popularity counts
        cands = with_pop(cands, os.environ["CASMI_POP"])
        print("popularity from", os.environ["CASMI_POP"], "| with PubMed links:", int((cands.pubmed > 0).sum()), flush=True)
    in_val = cands.inchikey14.isin(val)
    pcl_only = cands.in_pcl & ~cands.in_coconut & ~cands.in_train
    lh2, an2 = lib_hits[~lib_hits.inchikey14.isin(val)], analogs[~analogs.inchikey14.isin(val)]
    views = {"p1": (lib_hits, analogs, cands),
             "p2": (lh2, an2, cands[~in_val | cands.in_coconut | cands.in_pcl]),
             "p3": (lh2, an2, cands[~in_val]),
             "p2 noPCL": (lh2, an2, cands[~pcl_only & (~in_val | cands.in_coconut)])}
    if os.environ.get("CASMI_PUBCHEM_STORE"):  # B4: PubChem extras (truths allowed in them) for three more views
        from casmi import fingerprint, pubchem
        from casmi.predict import consensus_mass
        fp_cv = fingerprint.predict_all(arg("model", "data/processed/fp_model_rk.pt").split(","), q)
        extra = pubchem.extras(os.environ["CASMI_PUBCHEM_STORE"], consensus_mass(q), fp_cv,
                               exclude=set(cands.inchikey14[~in_val]), k_pop=int(os.environ.get("CASMI_PC_KPOP", "50")),
                               k_fp=int(os.environ.get("CASMI_PC_KFP", "50")))
        found = extra.inchikey14.isin(val)
        print(f"PubChem extras {len(extra):,}; val truths among them: {int(found.sum())} of {len(val)}", flush=True)
        views["p1+pc"] = (lib_hits, analogs, pubchem.extend(cands, extra))           # do extras hurt class 1?
        views["p2+pc"] = (lh2, an2, pubchem.extend(views["p2"][2], extra))           # ... or class 2?
        views["p2 pc"] = (lh2, an2, pubchem.extend(cands[~in_val], extra))           # truth only reachable via PubChem
    tables = {}
    for v, a in views.items():
        path = CACHE / f"cv_table_{v.replace(' ', '_')}.parquet"
        if "--rebuild" in sys.argv or "--fresh" in sys.argv or not path.exists():
            candidate_table(q, *a).to_parquet(path)
        tables[v] = pd.read_parquet(path)
    uses = lambda key: any(w.get(key) for w in configs.values())
    if uses("w_fp") or uses("w_rk"):  # the ranker's features include fpsim
        from casmi import fingerprint
        model = arg("model", "data/processed/fp_model_rk.pt")
        print("fingerprint model:", model, flush=True)
        fp_pred = fingerprint.predict_all(model.split(","), q)  # comma-separated paths -> averaged ensemble
        tables = {v: add_fp(t, fp_pred) for v, t in tables.items()}
    if uses("w_rk"):
        from casmi import ranker
        rk_paths = arg("ranker", ",".join(ranker.MODELS)).split(",")
        print("ranker:", rk_paths, flush=True)
        boosters = ranker.load(rk_paths)
        tables = {v: ranker.add_rk(t, boosters) for v, t in tables.items()}
    print(f"feature tables ready ({time.time() - t0:.0f}s)\n", flush=True)

    print(f"{'config':28s}" + "".join(f"{v:>10s}" for v in views) + "   (MRR@25)")
    results = {}
    for name, w in configs.items():
        row = []
        for v, t in tables.items():
            sub = submission(t, solution.molecule_id, **w)
            r = ranks(solution, sub)
            mrr = score(solution, sub)
            assert abs(mrr - (1 / r[r > 0]).sum() / len(r)) < 1e-9  # our ranks agree with the official metric
            row.append(mrr)
        results[name] = row
        print(f"{name:28s}" + "".join(f"{x:10.4f}" for x in row), flush=True)
    keep = {n: r for n, r in results.items() if r[0] >= 0.85}  # class 1 must stay near v3 (0.87)
    print(f"\nbest p2 with p1 >= 0.85 ({len(keep)} of {len(results)} configs):")
    for n, r in sorted(keep.items(), key=lambda x: -x[1][1])[:5]:
        print(f"  {n:28s}" + "".join(f"{x:10.4f}" for x in r))
    print(f"\ndone ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
