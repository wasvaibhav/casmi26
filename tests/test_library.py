"""Run: python -m tests.test_library"""
import pandas as pd

from casmi import library


def spec(mid, sid, pmz, mzs, ints, ik="", smi="", mode="positive"):
    return dict(molecule_id=mid, spectrum_id=sid, precursor_mz=pmz, ms2_mzs=mzs, ms2_normalized_intensities=ints,
                ionization_mode=mode, inchikey14=ik, normalized_smiles=smi)


LIB = pd.DataFrame([
    spec("a", "s1", 300.10, [100.0, 150.0, 200.0], [1.0, 0.5, 0.2], "AAAAAAAAAAAAAA", "CCO"),
    spec("a", "s2", 300.10, [100.0, 150.0, 210.0], [1.0, 0.4, 0.3], "AAAAAAAAAAAAAA", "CCO"),
    spec("b", "s3", 300.10, [90.0, 120.0, 250.0], [1.0, 0.8, 0.1], "BBBBBBBBBBBBBB", "CCN"),
    spec("c", "s4", 300.10, [100.0, 150.0, 200.0], [1.0, 0.5, 0.2], "CCCCCCCCCCCCCC", "CCC", mode="negative"),
])


def test_identity_search_ranks_true_structure_first():
    idx = library.build(LIB)
    q = pd.DataFrame([spec("m1", "q1", 300.101, [100.0, 150.0, 200.0], [1.0, 0.5, 0.2]),
                      spec("m1", "q2", 300.101, [90.0, 120.0], [1.0, 0.1]),  # weakly matches b only
                      spec("m2", "q3", 500.0, [100.0], [1.0])])  # no precursor match
    hits = library.search(idx, LIB, q)
    assert hits.duplicated(["spectrum_id", "inchikey14"]).sum() == 0
    assert not (hits.inchikey14 == "CCCCCCCCCCCCCC").any()  # other ion mode never matches
    r = library.rank(hits, q)
    top = r[r.molecule_id == "m1"].iloc[0]
    assert top.inchikey14 == "AAAAAAAAAAAAAA" and abs(top.score - 0.5) < 1e-3, top  # (1.0 + 0) / 2 spectra
    assert "m2" not in set(r.molecule_id)


def test_read_near_streams_only_matching_precursors():
    import tempfile, pathlib
    path = pathlib.Path(tempfile.mkdtemp()) / "lib.parquet"
    lib = LIB.assign(precursor_mz=[300.10, 300.115, 450.0, 299.0])
    lib.to_parquet(path)
    got = library.read_near(path, pd.DataFrame({"precursor_mz": [300.105]}))
    assert list(got.spectrum_id) == ["s1", "s2"], got.spectrum_id.tolist()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
