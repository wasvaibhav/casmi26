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
from casmi.predict import add_fp, candidate_table, channels, submission
from casmi.spectra import ADDUCT_SHIFT

TRAIN, CANDS, VAL_LIB = "data/raw/train.parquet", "data/processed/candidates.parquet", "enveda-np-examples"
CACHE = Path("data/processed")
# Grid 1 (2026-10-03, results in CLAUDE.md): lib only / pop only / analog only / frag only, lib+analog +- pop/frag.
# Grid 2: gate the identity channel (ungated lib hits of other structures sank p2 from 0.53 to 0.31).
CONFIGS = {
    "analog only": dict(w_lib=0, w_analog=1),
    "gate.6 lib + analog": dict(w_analog=1, lib_tau=0.6),
    "gate.75 lib + analog": dict(w_analog=1, lib_tau=0.75),
    "gate.9 lib + analog": dict(w_analog=1, lib_tau=0.9),
    "gate.75 + .05 frag": dict(w_analog=1, lib_tau=0.75, w_frag=0.05),
    "gate.75 + .1 frag": dict(w_analog=1, lib_tau=0.75, w_frag=0.1),
    "gate.75 + .05 frag + .05 pop": dict(w_analog=1, lib_tau=0.75, w_frag=0.05, mu=0.05),
    "gate.75 + .1 frag + .1 pop": dict(w_analog=1, lib_tau=0.75, w_frag=0.1, mu=0.1),
    "gate.75 + .05 pop": dict(w_analog=1, lib_tau=0.75, mu=0.05),
    "gate.75 + .02 frag + .05 pop": dict(w_analog=1, lib_tau=0.75, w_frag=0.02, mu=0.05),
    "gate.6 + .05 frag + .05 pop": dict(w_analog=1, lib_tau=0.6, w_frag=0.05, mu=0.05),
}
B = dict(w_analog=1, lib_tau=0.75)  # best LB so far (0.225)
CONFIGS_FP = {  # grid 3: spectrum -> fingerprint model channel (needs data/processed/fp_model.pt)
    "B (gate.75 + analog)": B,
    "fp only": dict(w_lib=0, w_analog=0, w_fp=1),
    "B + 0.5 fp": {**B, "w_fp": 0.5},
    "B + 1 fp": {**B, "w_fp": 1},
    "B + 2 fp": {**B, "w_fp": 2},
    "B + 1 fp + .02 frag": {**B, "w_fp": 1, "w_frag": 0.02},
}
CONFIGS_RK = {  # grid 4: learned ranker (needs --fp with the ranker's fp model, and data/processed/ranker.txt)
    "B + 1 fp + .02 frag (linear)": {**B, "w_fp": 1, "w_frag": 0.02},
    "B + 2 fp (linear)": {**B, "w_fp": 2},
    "rk only": dict(w_lib=0, w_analog=0, w_rk=1),
    "rk + gate.75 lib x10": dict(w_lib=10, lib_tau=0.75, w_analog=0, w_rk=1),
    "rk + gate.9 lib x10": dict(w_lib=10, lib_tau=0.9, w_analog=0, w_rk=1),
    "rk + gate.75 lib x1": dict(w_lib=1, lib_tau=0.75, w_analog=0, w_rk=1),
}
LIN = {**B, "w_fp": 1, "w_frag": 0.02}  # v2 linear score
CONFIGS_ROUTE = {  # grid 5: route per molecule -- library match >= tau -> linear, else ranker
    "linear (v2)": LIN,
    "rk only": dict(w_lib=0, w_analog=0, w_rk=1),
    "route .6": {**LIN, "w_rk": 1, "route_tau": 0.6},
    "route .75": {**LIN, "w_rk": 1, "route_tau": 0.75},
    "route .85": {**LIN, "w_rk": 1, "route_tau": 0.85},
    "route .9": {**LIN, "w_rk": 1, "route_tau": 0.9},
}
R = dict(w_lib=10, lib_tau=0.75, w_analog=0, w_rk=1)  # ranker + strong gated library term
CONFIGS_BLEND = {  # grid 6: ranker blended with the linear evidence
    "R (rk + gate.75 lib x10)": R,
    "R gate .7": {**R, "lib_tau": 0.7},
    "R gate .8": {**R, "lib_tau": 0.8},
    "R + 1 analog": {**R, "w_analog": 1},
    "R + 2 analog": {**R, "w_analog": 2},
    "R + 1 fp": {**R, "w_fp": 1},
    "R + 1 analog + 1 fp": {**R, "w_analog": 1, "w_fp": 1},
    "R + 2 analog + 2 fp": {**R, "w_analog": 2, "w_fp": 2},
}
if "--blend2" in sys.argv:  # grid 7: push the blend weights further
    CONFIGS_BLEND = {
        "R + 2 analog + 2 fp": {**R, "w_analog": 2, "w_fp": 2},
        "R + 3 analog + 3 fp": {**R, "w_analog": 3, "w_fp": 3},
        "R + 4 analog + 4 fp": {**R, "w_analog": 4, "w_fp": 4},
        "R + 2 analog + 4 fp": {**R, "w_analog": 2, "w_fp": 4},
        "R gate.8 + 3 analog + 3 fp": {**R, "lib_tau": 0.8, "w_analog": 3, "w_fp": 3},
        "R + 3 an + 3 fp + .05 frag": {**R, "w_analog": 3, "w_fp": 3, "w_frag": 0.05},
    }
V3 = {**R, "w_analog": 4, "w_fp": 4}  # v3 submission weights (LB 0.323)
CONFIGS_V2 = {  # grid 8: ranker v2 (class-1 + class-2 views, formula features, 5 seeds)
    "v3 weights": V3,
    "rk only": dict(w_lib=0, w_analog=0, w_rk=1),
    "rk + 1 fp": dict(w_lib=0, w_analog=0, w_fp=1, w_rk=1),
    "rk + gate.9 lib x10": dict(w_lib=10, lib_tau=0.9, w_analog=0, w_rk=1),
    "rk + 2 analog + 2 fp": {**R, "w_analog": 2, "w_fp": 2},
}
if "--v2" in sys.argv:
    CONFIGS_BLEND = CONFIGS_V2
if "--blend" in sys.argv or "--v2" in sys.argv:
    CONFIGS = CONFIGS_BLEND
elif "--route" in sys.argv:
    CONFIGS = CONFIGS_ROUTE
elif "--rk" in sys.argv:
    CONFIGS = CONFIGS_RK
elif "--fp" in sys.argv:
    CONFIGS = CONFIGS_FP
elif "--only-new" in sys.argv:  # re-run just the rows added last
    CONFIGS = dict(list(CONFIGS.items())[-3:])


def ranks(solution: pd.DataFrame, sub: pd.DataFrame) -> pd.Series:
    """1-based rank of the answer per molecule, 0 if absent."""
    answer = dict(zip(solution.molecule_id, solution.smiles.map(ik14)))
    return pd.Series({mid: next((r for r, g in enumerate(s.split(";"), 1) if ik14(g) == answer[mid]), 0)
                      for mid, s in zip(sub.molecule_id, sub.smiles)})


def main():
    t0 = time.time()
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
    in_val = cands.inchikey14.isin(val)
    pcl_only = cands.in_pcl & ~cands.in_coconut & ~cands.in_train
    lh2, an2 = lib_hits[~lib_hits.inchikey14.isin(val)], analogs[~analogs.inchikey14.isin(val)]
    views = {"p1": (lib_hits, analogs, cands),
             "p2": (lh2, an2, cands[~in_val | cands.in_coconut | cands.in_pcl]),
             "p3": (lh2, an2, cands[~in_val]),
             "p2 noPCL": (lh2, an2, cands[~pcl_only & (~in_val | cands.in_coconut)])}
    tables = {}
    for v, args in views.items():  # cached; pass --rebuild after changing channel code or candidates
        path = CACHE / f"cv_table_{v.replace(' ', '_')}.parquet"
        if "--rebuild" in sys.argv or "--fresh" in sys.argv or not path.exists():
            candidate_table(q, *args).to_parquet(path)
        tables[v] = pd.read_parquet(path)
    if "--fp" in sys.argv:  # model was trained without the val structures, so every view stays honest
        from casmi import fingerprint
        model = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--model=")), fingerprint.MODEL)
        print("fingerprint model:", model, flush=True)
        fp_pred = fingerprint.predict_all(model.split(","), q)  # comma-separated paths -> averaged ensemble
        tables = {v: add_fp(t, fp_pred) for v, t in tables.items()}
    if any(f in sys.argv for f in ("--rk", "--route", "--blend", "--v2")):
        from casmi import ranker
        rk_paths = next((a.split("=", 1)[1].split(",") for a in sys.argv if a.startswith("--ranker=")), ranker.MODELS)
        print("ranker:", rk_paths, flush=True)
        booster = ranker.load(rk_paths)
        tables = {v: ranker.add_rk(t, booster) for v, t in tables.items()}
    print(f"feature tables ready ({time.time() - t0:.0f}s)\n", flush=True)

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
