"""Candidate structures (train + COCONUT + PubChemLite), one row per InChIKey14, looked up by neutral mass.

Build: python -m casmi.candidates   ->  data/processed/candidates.parquet
"""
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Descriptors import ExactMolWt

RDLogger.DisableLog("rdApp.*")
COUNTS = ["pubmed", "patents", "annotypes"]


def from_train(train: pd.DataFrame) -> pd.DataFrame:
    u = train.drop_duplicates("inchikey14")[["inchikey14", "normalized_smiles"]]
    mols = [Chem.MolFromSmiles(s) for s in u.normalized_smiles]
    return pd.DataFrame({"inchikey14": u.inchikey14.values, "smiles": u.normalized_smiles.values,
                         "mass": [ExactMolWt(m) if m else np.nan for m in mols], "in_train": True})


def from_coconut(path) -> pd.DataFrame:
    df = pd.read_csv(path, usecols=["canonical_smiles", "standard_inchi_key", "exact_molecular_weight"])
    return pd.DataFrame({"inchikey14": df.standard_inchi_key.str[:14], "smiles": df.canonical_smiles,
                         "mass": df.exact_molecular_weight, "in_coconut": True})


def from_pubchemlite(path) -> pd.DataFrame:
    df = pd.read_csv(path, usecols=["FirstBlock", "SMILES", "MonoisotopicMass", "PubMed_Count", "Patent_Count", "AnnoTypeCount"])
    return pd.DataFrame({"inchikey14": df.FirstBlock, "smiles": df.SMILES, "mass": df.MonoisotopicMass,
                         "in_pcl": True, "pubmed": df.PubMed_Count, "patents": df.Patent_Count, "annotypes": df.AnnoTypeCount})


def build(*sources: pd.DataFrame) -> pd.DataFrame:
    """Merge sources, first source wins for smiles/mass (pass train first). Sorted by mass for lookup()."""
    df = pd.concat(sources, ignore_index=True).dropna(subset=["inchikey14", "smiles", "mass"])
    flags = [c for c in df.columns if c.startswith("in_")]
    df[flags] = df[flags].astype("boolean").fillna(False).astype(bool)
    agg = {"smiles": "first", "mass": "first", **{f: "any" for f in flags}, **{c: "max" for c in COUNTS if c in df}}
    out = df.groupby("inchikey14", sort=False).agg(agg).reset_index()
    out[[c for c in COUNTS if c in out]] = out[[c for c in COUNTS if c in out]].fillna(0).astype(np.int64)
    return out.sort_values("mass", ignore_index=True)


def with_pop(cands: pd.DataFrame, path) -> pd.DataFrame:
    """B3: PubChem counts (kaggle_b3/pubchem_pop.py) replace PubChemLite's: pubmed <- n_pmid, patents <- n_sid.
    predict.score's popularity is log1p(pubmed) + log1p(patents), so no scoring code changes."""
    pop = pd.read_parquet(path, columns=["inchikey14", "n_sid", "n_pmid"]).set_index("inchikey14")
    m = cands.inchikey14.map
    return cands.assign(pubmed=m(pop.n_pmid).fillna(0).astype(np.int64), patents=m(pop.n_sid).fillna(0).astype(np.int64))


def lookup(cands: pd.DataFrame, mass: float, ppm: float = 10.0) -> pd.DataFrame:
    """Candidates whose monoisotopic mass is within ppm of the query neutral mass."""
    lo, hi = np.searchsorted(cands.mass.values, [mass * (1 - ppm * 1e-6), mass * (1 + ppm * 1e-6)])
    return cands.iloc[lo:hi]


if __name__ == "__main__":
    raw, ext = Path("data/raw"), Path("data/external")
    sources = []
    if (raw / "train.parquet").exists():
        sources.append(from_train(pd.read_parquet(raw / "train.parquet", columns=["inchikey14", "normalized_smiles"])))
    sources.append(from_coconut(next(ext.glob("coconut_csv_lite-*.zip"))))
    sources.append(from_pubchemlite(next(ext.glob("PubChemLite_exposomics_*.csv"))))
    cands = build(*sources)
    cands = cands[(cands.mass > 100) & (cands.mass < 1300)]  # test range is 157-1,159 Da
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    cands.to_parquet("data/processed/candidates.parquet", index=False)
    flags = [c for c in cands.columns if c.startswith("in_")]
    print(f"{len(cands):,} candidates;", {f: int(cands[f].sum()) for f in flags})
