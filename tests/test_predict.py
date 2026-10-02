"""Run: python -m tests.test_predict"""
import pandas as pd

from casmi.analog import propagate
from casmi.candidates import build
from casmi.metric import validate
from casmi.predict import candidate_table, submission, top_unique
from casmi.spectra import ADDUCT_SHIFT

ETHANOL, PROPANOL = 46.041865, 60.057515
EMPTY = pd.DataFrame()


def q(mid, sid, mass, adduct="[M+H]+"):
    return dict(molecule_id=mid, spectrum_id=sid, precursor_mz=mass + ADDUCT_SHIFT[adduct], adduct=adduct,
                ionization_mode="positive" if adduct.endswith("+") else "negative",
                ms2_mzs=[29.0, 31.0], ms2_normalized_intensities=[1.0, 0.5])


CANDS = build(pd.DataFrame({"inchikey14": ["A" * 14, "B" * 14, "C" * 14], "smiles": ["CCO", "COC", "CCCO"],
                            "mass": [ETHANOL, ETHANOL, PROPANOL], "in_pcl": True, "in_coconut": False, "in_train": False,
                            "pubmed": [5, 900, 1], "patents": 0, "annotypes": 0}))
QUERIES = pd.DataFrame([q("m1", "s1", ETHANOL), q("m1", "s2", ETHANOL, "[M-H]-"), q("m2", "s3", 999.0)])


def test_top_unique_dedupes_by_metric_key():
    assert top_unique(["C[C@H](N)C(=O)O", "CC(N)C(=O)O", "junk(", "CCO"]) == ["C[C@H](N)C(=O)O", "CCO"]
    assert len(top_unique(["C" * n for n in range(1, 40)], k=25)) == 25


def test_popularity_ranking_and_fallback():
    t = candidate_table(QUERIES, EMPTY, EMPTY, CANDS)
    sub = submission(t, ["m1", "m2"], w_lib=0, w_analog=0, mu=1).set_index("molecule_id").smiles
    assert sub["m1"] == "COC;CCO", sub["m1"]  # dimethyl ether has more PubMed hits; propanol excluded by mass
    assert sub["m2"] == "C"  # nothing in the mass window -> fallback keeps the file valid
    validate(sub.reset_index())


def test_analog_evidence_beats_popularity():
    # an analog spectrum match to ethanol's relative (propanol) should lift ethanol over the more popular ether
    analogs = pd.DataFrame({"molecule_id": ["m1"], "inchikey14": ["C" * 14], "smiles": ["CCCO"], "sim": [0.9]})
    t = candidate_table(QUERIES, EMPTY, analogs, CANDS)
    assert t.set_index("smiles").analog["CCO"] > t.set_index("smiles").analog["COC"]
    sub = submission(t, ["m1", "m2"], w_lib=1, w_analog=1, mu=0).set_index("molecule_id").smiles
    assert sub["m1"].startswith("CCO;"), sub["m1"]


def test_propagate_formula():
    s = propagate(["CCO", "CCO"], ["CCO", "c1ccccc1"], [0.5, 1.0], p=2)
    assert abs(s[0] - 0.25) < 1e-9  # identical analog: 0.5^2 * 1.0 beats benzene's 1.0 * tanimoto 0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
