"""Run: python -m tests.test_pubchem"""
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from casmi import pubchem
from casmi.fingerprint import NBITS, cached_bits


def _store(d: Path):
    rows = pd.DataFrame({
        "inchikey14": ["AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB", "CCCCCCCCCCCCCC", "DDDDDDDDDDDDDD", "EEEEEEEEEEEEEE"],
        "smiles": ["CCO", "CCCO", "c1ccccc1O", "CC(=O)O", "CCCCCCCCO"],
        "mass": [100.0, 100.0005, 100.0008, 200.0, 300.0],   # 3 inside +-10 ppm of 100, two far away
        "n_sid": [1, 50, 0, 5, 5], "n_pmid": [0, 9, 0, 0, 0]})
    rows.iloc[:3].to_parquet(d / "part-00.parquet")
    rows.iloc[3:].to_parquet(d / "part-01.parquet")


def test_extras_window_exclude_and_pick():
    with tempfile.TemporaryDirectory() as d:
        _store(Path(d))
        prob = cached_bits("c1ccccc1O").astype(np.float64)          # fingerprint "predicts" the phenol exactly
        targets = pd.Series({"m1": 100.0004})
        e = pubchem.extras(d, targets, {"m1": prob}, exclude={"AAAAAAAAAAAAAA"}, ppm=10, k_pop=1, k_fp=1)
        assert set(e.inchikey14) == {"BBBBBBBBBBBBBB", "CCCCCCCCCCCCCC"}, e   # most documented + best fp fit; A excluded
        assert e.in_pubchem.all() and not e.in_coconut.any() and len(prob) == NBITS
        b = e.set_index("inchikey14").loc["BBBBBBBBBBBBBB"]
        assert b.pubmed == 9 and b.patents == 50
        pool = pd.DataFrame({"inchikey14": ["CCCCCCCCCCCCCC", "ZZZZZZZZZZZZZZ"], "smiles": ["Oc1ccccc1", "C"],
                             "mass": [100.0008, 16.0], "in_train": True, "in_coconut": True, "in_pcl": False,
                             "pubmed": 0, "patents": 0, "annotypes": 0})
        c = pubchem.extend(pool, e)
        assert c.mass.is_monotonic_increasing and len(c) == 3
        assert c.set_index("inchikey14").loc["CCCCCCCCCCCCCC", "in_coconut"]   # pool row wins a key clash
        assert pubchem.extras(d, pd.Series({"m2": 500.0}), {}).empty         # no store row near 500 Da


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
