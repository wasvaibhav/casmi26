"""Run: python -m tests.test_spectra"""
import pandas as pd

from casmi.spectra import ADDUCT_SHIFT, neutral_mass

CAFFEINE = 194.08037556  # RDKit ExactMolWt


def test_shifts_match_reference_values():
    # Standard adduct shifts (Fiehn lab table), 6 decimals.
    ref = {"[M+H]+": 1.007276, "[M+NH4]+": 18.033823, "[M+Na]+": 22.989218, "[M+K]+": 38.963158,
           "[M-H]-": -1.007276, "[M+Cl]-": 34.969402, "[M+CH2O2-H]-": 44.998201}
    for adduct, shift in ref.items():
        assert abs(ADDUCT_SHIFT[adduct] - shift) < 1e-5, (adduct, ADDUCT_SHIFT[adduct])
    assert len(ADDUCT_SHIFT) == 10


def test_neutral_mass():
    assert abs(neutral_mass(195.087652, "[M+H]+") - CAFFEINE) < 1e-5
    ions = pd.Series({a: CAFFEINE + s for a, s in ADDUCT_SHIFT.items()})
    back = neutral_mass(ions.values, pd.Series(ions.index))
    assert (abs(back - CAFFEINE) < 1e-9).all()
    assert neutral_mass(pd.Series([400.0]), pd.Series(["[2M+H]+"])).isna().all()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
