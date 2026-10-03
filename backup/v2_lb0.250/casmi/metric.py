"""Local mirror of the competition metric: MRR@25 on tautomer-canonical InChIKey14.

Same rules as https://www.kaggle.com/code/metric/casmi-mean-reciprocal-rank. The RDKit version is
part of the metric (tautomer output changes between releases), so keep rdkit==2026.3.3.
"""
from functools import lru_cache

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")
_tautomers = rdMolStandardize.TautomerEnumerator()


@lru_cache(maxsize=2**20)
def ik14(smiles: str) -> str | None:
    """Tautomer-canonical InChIKey first block, the key the metric compares. None if unparseable."""
    if not isinstance(smiles, str):
        return None
    try:
        mol = Chem.MolFromSmiles(smiles)
        return None if mol is None else Chem.MolToInchiKey(_tautomers.Canonicalize(mol))[:14]
    except (ValueError, RuntimeError, TypeError):
        return None


def validate(submission: pd.DataFrame, max_rank: int = 25) -> dict[str, list[str]]:
    """Apply Kaggle's rejection rules; return {molecule_id: [guesses, best first]}."""
    cols = ["molecule_id", "smiles"]
    if not all(c in submission.columns for c in cols):
        raise ValueError(f"Missing columns: {cols}")
    if submission.empty:
        raise ValueError("Submission is empty")
    if submission[cols].isna().any().any():
        raise ValueError("NaN in required columns")
    if submission["molecule_id"].duplicated().any():
        raise ValueError("Each molecule_id must appear exactly once")
    guesses = {}
    for mid, raw in zip(submission["molecule_id"], submission["smiles"]):
        g = [s.strip() for s in str(raw).split(";") if s.strip()]
        if not g:
            raise ValueError(f"No guesses for molecule_id {mid}")
        if len(g) > max_rank:
            raise ValueError(f"At most {max_rank} guesses per molecule_id, got {len(g)} for {mid}")
        guesses[mid] = g
    return guesses


def score(solution: pd.DataFrame, submission: pd.DataFrame, max_rank: int = 25) -> float:
    """solution: molecule_id, smiles (comma-separated if several answers are accepted)."""
    guesses = validate(submission, max_rank)
    rr = []
    for mid, answer in zip(solution["molecule_id"], solution["smiles"]):
        accept = {ik14(s) for s in str(answer).split(",") if s} - {None}
        if not accept:
            raise ValueError(f"Solution SMILES for {mid} could not be parsed: {answer!r}")
        # Missing molecule_id scores 0, same as the official metric.
        rr.append(next((1 / r for r, g in enumerate(guesses.get(mid, []), 1) if ik14(g) in accept), 0.0))
    return sum(rr) / len(rr)
