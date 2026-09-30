"""Run: python -m tests.test_predict"""
import pandas as pd

from casmi.candidates import build
from casmi.metric import validate
from casmi.predict import predict, top_unique
from casmi.spectra import ADDUCT_SHIFT

ETHANOL, PROPANOL = 46.041865, 60.057515


def q(mid, sid, mass, adduct="[M+H]+"):
    return dict(molecule_id=mid, spectrum_id=sid, precursor_mz=mass + ADDUCT_SHIFT[adduct], adduct=adduct,
                ionization_mode="positive" if adduct.endswith("+") else "negative",
                ms2_mzs=[29.0, 31.0], ms2_normalized_intensities=[1.0, 0.5])


def test_top_unique_dedupes_by_metric_key():
    assert top_unique(["C[C@H](N)C(=O)O", "CC(N)C(=O)O", "junk(", "CCO"]) == ["C[C@H](N)C(=O)O", "CCO"]
    assert len(top_unique(["C" * n for n in range(1, 40)], k=25)) == 25


def test_db_ranked_by_prior_and_fallback():
    cands = build(pd.DataFrame({"inchikey14": ["A" * 14, "B" * 14, "C" * 14], "smiles": ["CCO", "COC", "CCCO"],
                                "mass": [ETHANOL, ETHANOL, PROPANOL], "in_pcl": True, "in_coconut": False,
                                "pubmed": [5, 900, 1], "patents": 0, "annotypes": 0}))
    queries = pd.DataFrame([q("m1", "s1", ETHANOL), q("m1", "s2", ETHANOL, "[M-H]-"), q("m2", "s3", 999.0)])
    sub = predict(queries, pd.DataFrame(), cands).set_index("molecule_id").smiles
    assert sub["m1"] == "COC;CCO", sub["m1"]  # dimethyl ether has more PubMed hits; propanol excluded by mass
    assert sub["m2"] == "C"  # nothing in the mass window -> fallback keeps the file valid
    validate(sub.reset_index())


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
