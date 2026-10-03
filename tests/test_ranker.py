"""Run: python -m tests.test_ranker"""
import numpy as np
import pandas as pd

from casmi.ranker import FEATURES, features


def test_features_are_within_molecule():
    t = pd.DataFrame({"molecule_id": ["a", "a", "b"], "lib": [0.0, 0.9, 0.0], "analog": [0.1, 0.5, 0.3],
                      "fpsim": [0.2, 0.4, 0.1], "frag": [0.3, 0.1, 0.0], "in_coconut": [True, False, True],
                      "pubmed": [0, 10, 3], "patents": [0, 0, 1]})
    f = features(t)
    assert list(f.columns) == FEATURES
    assert f.r_analog.tolist() == [0.5, 1.0, 1.0]  # percentile rank inside each molecule
    assert f.max_lib.tolist() == [0.9, 0.9, 0.0] and np.allclose(f.log_n, np.log([2, 2, 1]))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
