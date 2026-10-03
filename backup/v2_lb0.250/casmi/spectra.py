"""Spectrum helpers: adduct math (precursor m/z <-> neutral monoisotopic mass)."""
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Descriptors import ExactMolWt


_keep_h = Chem.SmilesParserParams()
_keep_h.removeHs = False  # a lone [H+] would otherwise trigger an RDKit warning


def _w(smiles: str) -> float:
    return ExactMolWt(Chem.MolFromSmiles(smiles, _keep_h))  # charged ions include electron mass


_H, _W = _w("[H+]"), _w("O")

# ion m/z = M + shift, for the 10 test adducts (all singly charged).
# Train has more adducts; they map to NaN and are dropped or handled later.
ADDUCT_SHIFT = {
    "[M+H]+": _H,
    "[M+NH4]+": _w("[NH4+]"),
    "[M-H2O+H]+": _H - _W,
    "[M-2H2O+H]+": _H - 2 * _W,
    "[M+Na]+": _w("[Na+]"),
    "[M+K]+": _w("[K+]"),
    "[M-H]-": -_H,
    "[M-H2O-H]-": -_H - _W,
    "[M+CH2O2-H]-": _w("[O-]C=O"),  # formate
    "[M+Cl]-": _w("[Cl-]"),
}


def neutral_mass(precursor_mz, adduct):
    """Neutral monoisotopic mass M. Scalars or pandas Series; unknown adducts give NaN (Series) / KeyError."""
    if isinstance(adduct, pd.Series):
        return precursor_mz - adduct.map(ADDUCT_SHIFT)
    return precursor_mz - ADDUCT_SHIFT[adduct]
