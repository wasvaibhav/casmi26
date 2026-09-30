"""Run: python -m tests.test_candidates"""
import pandas as pd

from casmi.candidates import build, from_train, lookup


def test_merge_and_lookup():
    train = from_train(pd.DataFrame({"inchikey14": ["LFQSCWFLJHTTHZ"], "normalized_smiles": ["CCO"]}))
    coconut = pd.DataFrame({"inchikey14": ["LFQSCWFLJHTTHZ", "XXXXXXXXXXXXXX"], "smiles": ["OCC", "CCCCO"],
                            "mass": [46.0419, 74.0732], "in_coconut": True})
    pcl = pd.DataFrame({"inchikey14": ["LFQSCWFLJHTTHZ"], "smiles": ["C(C)O"], "mass": [46.0419], "in_pcl": True,
                        "pubmed": [500], "patents": [9], "annotypes": [7]})
    c = build(train, coconut, pcl)
    assert len(c) == 2 and c.mass.is_monotonic_increasing
    eth = c[c.inchikey14 == "LFQSCWFLJHTTHZ"].iloc[0]
    assert eth.smiles == "CCO" and eth.in_train and eth.in_coconut and eth.in_pcl and eth.pubmed == 500
    other = c[c.inchikey14 == "XXXXXXXXXXXXXX"].iloc[0]
    assert not other.in_train and not other.in_pcl and other.pubmed == 0
    assert list(lookup(c, 46.04186).inchikey14) == ["LFQSCWFLJHTTHZ"]  # ~1 ppm away
    assert lookup(c, 46.0419 * 1.00002).empty  # 20 ppm away


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
