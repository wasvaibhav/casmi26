"""Learned ranker (LightGBM lambdarank) over the candidate feature table.

Training queries simulate class 2 (no reference spectrum, structure in the DB): ~1,000 COCONUT structures from
train. Their own spectra are filtered out of the identity and analog hits, and they are left out of the
fingerprint model used for the features (fp_model_rk.pt), so every feature looks like it would for an unseen
test molecule. `in_train` is NOT a feature: every training truth is in train, no class-2 test answer is.

  python -m casmi.ranker queries   -> rk_queries.parquet, rk_structs.npy
  python -m casmi.fingerprint train --epochs=16 --exclude=data/processed/rk_structs.npy --out=data/processed/fp_model_rk.pt
  python -m casmi.ranker table     -> rk_table.parquet (channels + feature table)
  python -m casmi.ranker fit       -> ranker.txt (+ held-out MRR on 20% of the training molecules)
"""
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from casmi import analog, library
from casmi.spectra import ADDUCT_SHIFT

TRAIN, CANDS, P = "data/raw/train.parquet", "data/processed/candidates.parquet", "data/processed/"
MODEL = P + "ranker.txt"
FEATURES = ["lib", "analog", "fpsim", "frag", "pop", "in_coconut",
            "r_analog", "r_fpsim", "r_frag", "r_pop", "max_lib", "max_analog", "max_fpsim", "log_n"]
# Popularity is biased in the simulation (training truths have public spectra, so they are better studied than
# real class-2 answers; same bias that made pop look great in CV and do nothing on the LB). --no-pop drops it.
POP = ["pop", "r_pop"]


def features(t: pd.DataFrame) -> pd.DataFrame:
    """Raw evidence plus within-molecule context (percentile ranks, molecule maxima, list size)."""
    f = t[["lib", "analog", "fpsim", "frag", "in_coconut"]].astype(float)
    f["pop"] = np.log1p(t.pubmed.astype(float)) + np.log1p(t.patents.astype(float))
    g = f.groupby(t.molecule_id.to_numpy())
    for c in ["analog", "fpsim", "frag", "pop"]:
        f[f"r_{c}"] = g[c].rank(pct=True)
    for c in ["lib", "analog", "fpsim"]:
        f[f"max_{c}"] = g[c].transform("max")
    f["log_n"] = np.log(g["lib"].transform("size"))
    return f[FEATURES]


def make_queries(n=1000, per=5, seed=0):
    t = pq.read_table(TRAIN, columns=["inchikey14", "ingest_lib", "adduct", "instrument_type", "num_peaks"]).to_pandas()
    np_ik = set(t.inchikey14[t.ingest_lib == "enveda-np-examples"])
    c = pd.read_parquet(CANDS, columns=["inchikey14", "in_coconut"])
    coconut = set(c.inchikey14[c.in_coconut])
    t = t[t.adduct.isin(ADDUCT_SHIFT) & (t.ingest_lib != "enveda-np-examples")
          & t.inchikey14.isin(coconut) & ~t.inchikey14.isin(np_ik)]
    structs = pd.Series(t.inchikey14.unique()).sample(n, random_state=seed).to_numpy()
    t = t[t.inchikey14.isin(set(structs))].assign(tims=lambda d: d.instrument_type.fillna("").str.lower().str.contains("timstof"))
    t = t.sort_values(["tims", "num_peaks"], ascending=False).groupby("inchikey14").head(per)
    q = analog.read_rows(TRAIN, np.sort(t.index.to_numpy()), library.COLS + ["collision_energy_ev"]).reset_index(drop=True)
    q = q.assign(molecule_id="r_" + q.inchikey14, spectrum_id="rs_" + q.index.astype(str))
    q.to_parquet(P + "rk_queries.parquet")
    np.save(P + "rk_structs.npy", structs.astype(object), allow_pickle=True)
    print(f"{q.molecule_id.nunique()} molecules, {len(q)} spectra")


def build_table():
    from casmi import fingerprint
    from casmi.predict import add_fp, candidate_table
    from pathlib import Path
    t0 = time.time()
    q = pd.read_parquet(P + "rk_queries.parquet")
    base = Path(P + "rk_table_base.parquet")  # each stage cached: a late failure costs nothing
    if not base.exists():
        # ponytail: one analog index + identity library per chunk of molecules keeps peak RAM at CV-run level
        # (all 3,820 spectra at once needed 11 GB and thrashed a 16 GB laptop). Each chunk is saved as it
        # finishes and skipped on re-run, so a killed run (30-min background limit) loses at most one chunk.
        chunks = np.array_split(q.molecule_id.unique(), 8)
        todo = [k for k in range(8) if not Path(P + f"rk_chunk{k}_an.parquet").exists()]
        if todo:
            reps = analog.read_rows(TRAIN, analog.pick_reps(TRAIN, exclude_libs=["enveda-np-examples"]), library.COLS)
            rep_index = library.build(reps)
            reps = reps.drop(columns=["ms2_mzs", "ms2_normalized_intensities"])  # the index keeps its own copy
            for k in todo:
                qc = q[q.molecule_id.isin(set(chunks[k]))]
                lib = library.read_near(TRAIN, qc, columns=library.COLS)
                lib = lib[lib.ingest_lib != "enveda-np-examples"]
                library.rank(library.search(library.build(lib), lib, qc), qc).to_parquet(P + f"rk_chunk{k}_lib.parquet")
                analog.search(rep_index, reps, qc).to_parquet(P + f"rk_chunk{k}_an.parquet")  # written last = done
                print(f"chunk {k + 1}/8: library {len(lib):,} ({time.time() - t0:.0f}s)", flush=True)
                del lib
            del rep_index, reps
        lib_hits = pd.concat([pd.read_parquet(P + f"rk_chunk{k}_lib.parquet") for k in range(8)], ignore_index=True)
        analogs = pd.concat([pd.read_parquet(P + f"rk_chunk{k}_an.parquet") for k in range(8)], ignore_index=True)
        own = lambda d: d.molecule_id.str[2:] == d.inchikey14  # the query's own structure: class-2 simulation
        lib_hits, analogs = lib_hits[~own(lib_hits)], analogs[~own(analogs)]
        print(f"channels ({time.time() - t0:.0f}s)", flush=True)
        candidate_table(q, lib_hits, analogs, pd.read_parquet(CANDS)).to_parquet(base)
        print(f"base table ({time.time() - t0:.0f}s)", flush=True)
    fp_paths = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--fp=")), P + "fp_model_rk.pt").split(",")
    print("fingerprint models:", fp_paths, flush=True)
    t = add_fp(pd.read_parquet(base), fingerprint.predict_all(fp_paths, q))
    t.to_parquet(P + "rk_table.parquet")
    print(f"table {len(t):,} rows, {t.molecule_id.nunique()} molecules ({time.time() - t0:.0f}s)")


def mrr(t: pd.DataFrame, s: np.ndarray, truth) -> float:
    """MRR@25 by standard InChIKey14 (good enough for model selection; final scoring uses the metric)."""
    d = t.assign(s=s, hit=truth).sort_values(["molecule_id", "s"], ascending=[True, False])
    d["r"] = d.groupby("molecule_id").cumcount() + 1
    first = d[d.hit].groupby("molecule_id").r.min()
    return float((1 / first[first <= 25]).sum() / d.molecule_id.nunique())


def fit(rounds=400, seed=0):
    import lightgbm as lgb
    # --drop=a,b: leave features out. In the class-2 simulation the truth's own spectra are removed, so every
    # candidate with lib > 0 is a decoy -> lib/max_lib teach "library match = wrong", backwards for class 1.
    drop = next((a.split("=", 1)[1].split(",") for a in sys.argv if a.startswith("--drop=")), [])
    drop += POP if "--no-pop" in sys.argv else []
    cols = [c for c in FEATURES if c not in drop]
    out = MODEL.replace(".txt", "_drop-" + "-".join(sorted(drop)) + ".txt") if drop else MODEL
    t = pd.read_parquet(P + "rk_table.parquet")
    t["y"] = (t.inchikey14 == t.molecule_id.str[2:]).astype(int)
    t = t[t.groupby("molecule_id").y.transform("max") == 1].sort_values("molecule_id").reset_index(drop=True)
    mols = t.molecule_id.unique()
    val = set(np.random.default_rng(seed).choice(mols, len(mols) // 5, replace=False))
    tr, va = t[~t.molecule_id.isin(val)], t[t.molecule_id.isin(val)]
    params = dict(objective="lambdarank", learning_rate=0.03, num_leaves=15, min_data_in_leaf=30, bagging_fraction=0.8,
                  bagging_freq=1, feature_fraction=0.8, seed=seed, verbose=-1)  # native API: no scikit-learn needed
    data = lambda d: lgb.Dataset(features(d)[cols], d.y, group=d.groupby("molecule_id", sort=False).size().to_numpy())
    b = lgb.train(params, data(tr), num_boost_round=rounds)
    lin = va.analog + va.lib.where(va.lib >= 0.75, 0) + va.fpsim + 0.02 * va.frag  # roughly the v2 linear score
    print(f"{len(mols)} molecules with the truth in the pool; held-out {len(val)}; features {cols}")
    print(f"  linear v2-like MRR {mrr(va, lin.to_numpy(), va.y == 1):.4f} | ranker MRR {mrr(va, b.predict(features(va)[cols]), va.y == 1):.4f}")
    print("  importance:", {k: int(v) for k, v in sorted(zip(cols, b.feature_importance("gain")), key=lambda x: -x[1])})
    lgb.train(params, data(t), num_boost_round=rounds).save_model(out)
    print(f"saved {out} (trained on all {len(mols)} molecules)")


def load(path=MODEL):
    import lightgbm as lgb
    return lgb.Booster(model_file=path)


def add_rk(t: pd.DataFrame, booster) -> pd.DataFrame:
    """Ranker score per candidate row (needs the fpsim column from predict.add_fp)."""
    return t.assign(rk=booster.predict(features(t)[booster.feature_name()]))  # the model knows its own columns


if __name__ == "__main__":
    {"queries": make_queries, "table": build_table, "fit": fit}[sys.argv[1]]()
