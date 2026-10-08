"""Learned ranker (LightGBM lambdarank, seed-averaged) over the candidate feature table.

Training molecules are train structures (3,000 in COCONUT + 1,000 not), each queried with up to 5 of its spectra.
Spectra of the structure from the query's own source library are removed from the library and the analog reps
(a test spectrum is a new timsTOF acquisition matched against other labs' spectra). One search then gives two views:
  c1_<ik>  class 1: the structure's spectra from other libraries stay -> lib/analog can find it
  c2_<ik>  class 2: the structure's own hits are dropped too (COCONUT structures only: reachable via the DB)
The fingerprint features come from fp_model_rk2.pt, trained without these structures. `in_train` and popularity
are not features (every training truth is in train; popularity is inflated for structures with public spectra).

  python -m casmi.ranker queries        -> rk2_queries.parquet, rk2_structs.npy
  python -m casmi.fingerprint train --epochs=12 --hidden=4096 --exclude=data/processed/rk2_structs.npy --out=data/processed/fp_model_rk2.pt
  python -m casmi.ranker table          -> rk2_c<k>.parquet per chunk (resumable, re-run until done), then rk2_table.parquet
  python -m casmi.ranker fit            -> ranker_s<seed>.txt (5 seeds) + held-out MRR per view
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from casmi import analog, library
from casmi.spectra import ADDUCT_SHIFT

TRAIN, CANDS, P = "data/raw/train.parquet", "data/processed/candidates.parquet", "data/processed/"
V = P + "rk2_"
NCHUNK, SEEDS = 32, range(5)
# fit variants: CASMI_RK_DROP=lib,max_lib leaves features out, CASMI_RK_TAG=_nolib names the models ranker_nolib_s<k>.txt
DROP = set(filter(None, os.environ.get("CASMI_RK_DROP", "").split(",")))
MODELS = [P + f"ranker{os.environ.get('CASMI_RK_TAG', '')}_s{s}.txt" for s in SEEDS]
NP = "enveda-np-examples"
FEATURES = [f for f in ["lib", "analog", "fpsim", "frag", "in_coconut", "abs_ppm", "n_spec", "n_formula",
                        "r_analog", "r_fpsim", "r_frag", "rf_analog", "rf_fpsim", "rf_frag", "max_lib", "max_analog",
                        "max_fpsim", "log_n"] if f not in DROP]


def features(t: pd.DataFrame) -> pd.DataFrame:
    """Raw evidence + within-molecule and within-formula-group context (isomers are the main error)."""
    f = t[["lib", "analog", "fpsim", "frag", "in_coconut"]].astype(float)
    f["abs_ppm"] = t["ppm"].abs() if "ppm" in t else np.nan
    f["n_spec"] = t["n_spec"] if "n_spec" in t else np.nan
    mol = t.molecule_id.to_numpy()
    g = f.groupby(mol)
    for c in ["analog", "fpsim", "frag"]:
        f[f"r_{c}"] = g[c].rank(pct=True)
    for c in ["lib", "analog", "fpsim"]:
        f[f"max_{c}"] = g[c].transform("max")
    f["log_n"] = np.log(g["lib"].transform("size"))
    form = t["formula"].to_numpy() if "formula" in t else np.full(len(t), "")
    gf = f.groupby([mol, form])
    f["n_formula"] = gf["lib"].transform("size")
    for c in ["analog", "fpsim", "frag"]:
        f[f"rf_{c}"] = gf[c].rank(pct=True)
    return f[FEATURES]


def make_queries(n_coconut=3000, n_other=1000, per=5, seed=0):
    t = pq.read_table(TRAIN, columns=["inchikey14", "ingest_lib", "adduct", "instrument_type", "num_peaks"]).to_pandas()
    np_ik = set(t.inchikey14[t.ingest_lib == NP])
    c = pd.read_parquet(CANDS, columns=["inchikey14", "in_coconut"])
    coconut = set(c.inchikey14[c.in_coconut])
    t = t[t.adduct.isin(ADDUCT_SHIFT) & (t.ingest_lib != NP) & ~t.inchikey14.isin(np_ik)]
    u = pd.Series(t.inchikey14.unique())
    in_c = u.isin(coconut)
    structs = np.concatenate([u[in_c].sample(n_coconut, random_state=seed), u[~in_c].sample(n_other, random_state=seed)])
    t = t[t.inchikey14.isin(set(structs))].assign(tims=lambda d: d.instrument_type.fillna("").str.lower().str.contains("timstof"))
    t = t.sort_values(["tims", "num_peaks"], ascending=False).groupby("inchikey14").head(per)
    q = analog.read_rows(TRAIN, np.sort(t.index.to_numpy()), library.COLS + ["collision_energy_ev"]).reset_index(drop=True)
    q = q.assign(spectrum_id="rs_" + q.index.astype(str), coconut=q.inchikey14.isin(coconut))
    q.to_parquet(V + "queries.parquet")
    np.save(V + "structs.npy", structs.astype(object), allow_pickle=True)
    print(f"{q.inchikey14.nunique()} structures ({q.coconut.groupby(q.inchikey14).first().sum()} in COCONUT), {len(q)} spectra")


def build_table():
    """Per chunk: one identity + analog search, two views, two candidate tables. Resumable: re-run until done."""
    from casmi import fingerprint
    from casmi.predict import add_fp, candidate_table
    t0 = time.time()
    q = pd.read_parquet(V + "queries.parquet")
    pairs = set(q.inchikey14 + "|" + q.ingest_lib)  # the query's own source library is removed for its structure
    chunks = np.array_split(np.sort(q.inchikey14.unique()), NCHUNK)
    todo = [k for k in range(NCHUNK) if not Path(V + f"c{k}.parquet").exists()]
    part = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--part=")), None)
    if part:  # --part=i/n: parallel worker i of n builds only its own chunks, then exits (run once more to finish)
        i, n = map(int, part.split("/"))
        todo = [k for k in todo if k % n == i]
    if todo:
        cands = pd.read_parquet(CANDS)
        cands = cands[~(cands.in_pcl & ~cands.in_coconut & ~cands.in_train)]  # same pool as the submission
        reps = analog.read_rows(TRAIN, analog.pick_reps(TRAIN, exclude_libs=[NP], exclude_pairs=pairs), library.COLS)
        rep_index = library.build(reps)
        reps = reps.drop(columns=["ms2_mzs", "ms2_normalized_intensities"])  # the index keeps its own copy
        print(f"reps {len(reps):,} ({time.time() - t0:.0f}s)", flush=True)
        for k in todo:
            qc = q[q.inchikey14.isin(set(chunks[k]))]
            lib = library.read_near(TRAIN, qc, columns=library.COLS)
            lib = lib[(lib.ingest_lib != NP) & ~(lib.inchikey14 + "|" + lib.ingest_lib).isin(pairs)]
            q1 = qc.assign(molecule_id="c1_" + qc.inchikey14)
            lh = library.rank(library.search(library.build(lib), lib, q1), q1)
            an = analog.search(rep_index, reps, q1)
            t1 = candidate_table(q1, lh, an, cands)
            q2 = qc[qc.coconut].assign(molecule_id="c2_" + qc.inchikey14)
            to2 = lambda d: d[(d.molecule_id.str[3:] != d.inchikey14) & d.molecule_id.str[3:].isin(set(q2.inchikey14))] \
                .assign(molecule_id=lambda x: "c2_" + x.molecule_id.str[3:])
            t2 = candidate_table(q2, to2(lh), to2(an), cands)
            pd.concat([t1, t2], ignore_index=True).to_parquet(V + f"c{k}.parquet")
            print(f"chunk {k + 1}/{NCHUNK}: library {len(lib):,} ({time.time() - t0:.0f}s)", flush=True)
            del lib
        del rep_index, reps, cands
    if part:
        return
    t = pd.concat([pd.read_parquet(V + f"c{k}.parquet") for k in range(NCHUNK)], ignore_index=True)
    qa = pd.concat([q.assign(molecule_id=pre + q.inchikey14) for pre in ("c1_", "c2_")], ignore_index=True)
    t = add_fp(t, fingerprint.predict_all([P + "fp_model_rk2.pt"], qa))
    t.to_parquet(V + "table.parquet")
    print(f"table {len(t):,} rows, {t.molecule_id.nunique()} molecules ({time.time() - t0:.0f}s)")


def mrr(t: pd.DataFrame, s: np.ndarray, truth) -> float:
    """MRR@25 by standard InChIKey14 (good enough for model selection; final scoring uses the metric)."""
    d = t.assign(s=s, hit=truth).sort_values(["molecule_id", "s"], ascending=[True, False])
    d["r"] = d.groupby("molecule_id").cumcount() + 1
    first = d[d.hit].groupby("molecule_id").r.min()
    return float((1 / first[first <= 25]).sum() / d.molecule_id.nunique())


def fit(rounds=300, leaves=7):
    import lightgbm as lgb
    t = pd.read_parquet(V + "table.parquet")
    t["y"] = (t.inchikey14 == t.molecule_id.str[3:]).astype(int)
    t = t[t.groupby("molecule_id").y.transform("max") == 1].sort_values("molecule_id").reset_index(drop=True)
    params = lambda s: dict(objective="lambdarank", learning_rate=0.03, num_leaves=leaves, min_data_in_leaf=30,
                            bagging_fraction=0.8, bagging_freq=1, feature_fraction=0.8, seed=s, verbose=-1)
    data = lambda d: lgb.Dataset(features(d), d.y, group=d.groupby("molecule_id", sort=False).size().to_numpy())
    structs = t.molecule_id.str[3:].unique()  # split by structure: both views of a structure on the same side
    val = set(np.random.default_rng(0).choice(structs, len(structs) // 5, replace=False))
    is_va = t.molecule_id.str[3:].isin(val)
    tr, va = t[~is_va], t[is_va]
    pred = np.mean([lgb.train(params(s), data(tr), rounds).predict(features(va)) for s in SEEDS], 0)
    lin = 10 * va.lib.where(va.lib >= 0.75, 0) + 4 * va.analog + 4 * va.fpsim  # v3's linear part, for reference
    for view in ("c1_", "c2_"):
        m = va.molecule_id.str.startswith(view).to_numpy()
        print(f"{view} held-out ({va[m].molecule_id.nunique()} mols): linear {mrr(va[m], lin.to_numpy()[m], va[m].y == 1):.4f}"
              f" | ranker {mrr(va[m], pred[m], va[m].y == 1):.4f}", flush=True)
    b = lgb.train(params(0), data(tr), rounds)
    print("importance:", {k: int(v) for k, v in sorted(zip(FEATURES, b.feature_importance("gain")), key=lambda x: -x[1])})
    for s, path in zip(SEEDS, MODELS):
        lgb.train(params(s), data(t), rounds).save_model(path)
    print(f"saved {len(MODELS)} seed models (all {t.molecule_id.nunique()} molecules)")


def load(paths=None):
    import lightgbm as lgb
    paths = paths or MODELS
    return [lgb.Booster(model_file=p) for p in ([paths] if isinstance(paths, str) else paths)]


def add_rk(t: pd.DataFrame, boosters) -> pd.DataFrame:
    """Seed-averaged ranker score per candidate row (needs fpsim from predict.add_fp)."""
    boosters = boosters if isinstance(boosters, list) else [boosters]
    f = features(t)
    return t.assign(rk=np.mean([b.predict(f[b.feature_name()]) for b in boosters], 0))  # each model knows its columns


if __name__ == "__main__":
    {"queries": make_queries, "table": build_table, "fit": fit}[sys.argv[1]]()
