"""Behaviour checks from the official metric's examples. Run: python -m tests.test_metric"""
import pandas as pd

from casmi.metric import ik14, score


def df(ids, smiles):
    return pd.DataFrame({"molecule_id": ids, "smiles": smiles})


SOL = df(["m_1", "m_2"], ["CCO", "c1ccccc1"])


def raises(fn, msg):
    try:
        fn()
    except ValueError as e:
        assert msg in str(e), e
        return
    raise AssertionError(f"expected ValueError containing {msg!r}")


def test_ranks():
    assert score(SOL, df(["m_1", "m_2"], ["CCO;CC(=O)O", "CC(=O)O;c1ccccc1"])) == 0.75
    # Only the first correct guess counts; a missing molecule scores 0.
    assert score(SOL, df(["m_1", "m_2"], ["CC(=O)O", "c1ccccc1;c1ccccc1;c1ccccc1"])) == 0.5
    assert score(SOL, df(["m_2"], ["c1ccccc1"])) == 0.5


def test_stereo_and_tautomers_ignored():
    assert ik14("OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O") == ik14("OCC1OC(O)C(O)C(O)C1O") == "WQZGKKKJIJFFOK"
    assert score(df(["m_1"], ["C[C@H](N)C(=O)O"]), df(["m_1"], ["CC(N)C(=O)O"])) == 1.0
    assert ik14("Oc1ccccn1") == ik14("O=c1cccc[nH]1")  # 2-hydroxypyridine vs 2-pyridone


def test_rejections():
    raises(lambda: score(SOL, df(["m_1", "m_1"], ["CCO", "CCO"])), "exactly once")
    raises(lambda: score(SOL, df(["m_1"], [";".join(["CCO"] * 3)]), max_rank=2), "At most 2")
    raises(lambda: score(SOL, pd.DataFrame({"molecule_id": ["m_1"]})), "Missing columns")
    raises(lambda: score(SOL, df([], [])), "empty")
    raises(lambda: score(SOL, df(["m_1"], [None])), "NaN")
    raises(lambda: score(SOL, df(["m_1"], [" ; "])), "No guesses")
    raises(lambda: score(df(["m_1"], ["not a molecule"]), df(["m_1"], ["CCO"])), "could not be parsed")


def test_bad_guess_is_just_wrong():
    assert score(df(["m_1"], ["CCO"]), df(["m_1"], ["not_smiles;CCO"])) == 0.5


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
