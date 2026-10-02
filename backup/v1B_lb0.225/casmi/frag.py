"""In-silico fragmentation (MetFrag-lite): share of spectrum intensity explained by fragments obtained by breaking
1 or 2 bonds of the candidate. Unlike spectrum-similarity channels it depends on atom connectivity, so it can
separate same-formula isomers (the dominant error). Settings from a public ablation (discussion 743254):
2-bond cleavages x0.6, linear intensity, 0.005 Da, H shifts -2..+3.
"""
from functools import lru_cache

import numpy as np
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
PROTON, H = 1.007276467, 1.00782503207
SHIFTS = np.arange(-2, 4) * H
_PT = Chem.GetPeriodicTable()
MAX_BONDS = 90  # ponytail: 2-bond enumeration is O(bonds^2); bigger molecules use 1-bond cleavages only


@lru_cache(maxsize=300_000)
def fragments(smiles: str) -> tuple[np.ndarray, np.ndarray]:
    """Unique neutral fragment masses (atoms + their implicit H) and weight: 1.0 if reachable by one cleavage, else w2."""
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        return np.empty(0), np.empty(0)
    n = mol.GetNumAtoms()
    mass = [_PT.GetMostCommonIsotopeMass(a.GetSymbol()) + a.GetTotalNumHs() * H for a in mol.GetAtoms()]
    adj = [[] for _ in range(n)]
    for b in mol.GetBonds():
        i, j, k = b.GetBeginAtomIdx(), b.GetEndAtomIdx(), b.GetIdx()
        adj[i].append((j, k))
        adj[j].append((i, k))

    def parts(cut):
        seen, out = [False] * n, []
        for s in range(n):
            if seen[s]:
                continue
            seen[s], stack, m = True, [s], 0.0
            while stack:
                a = stack.pop()
                m += mass[a]
                for nb, k in adj[a]:
                    if not seen[nb] and k not in cut:
                        seen[nb] = True
                        stack.append(nb)
            out.append(m)
        return out if len(out) > 1 else []

    nb = mol.GetNumBonds()
    one = {round(m, 4) for k in range(nb) for m in parts((k,))}
    two = set()
    if nb <= MAX_BONDS:
        two = {round(m, 4) for i in range(nb) for j in range(i + 1, nb) for m in parts((i, j))} - one
    m = np.array([*one, *two])
    w = np.array([1.0] * len(one) + [0.6] * len(two))
    return m, w


def explained(smiles: str, mzs, ints, precursor_mz: float, positive: bool, tol=0.005, floor=0.01) -> float:
    """Intensity-weighted share of fragment peaks (below the precursor) matched by a candidate fragment ion."""
    mzs, ints = np.asarray(mzs, float), np.asarray(ints, float)
    keep = (ints >= floor * ints.max()) & (mzs < precursor_mz - 1.5) if len(ints) else np.zeros(0, bool)
    mzs, ints = mzs[keep], ints[keep]
    fm, fw = fragments(smiles)
    if not len(mzs) or not len(fm):
        return 0.0
    ion = (fm[:, None] + SHIFTS[None, :] + (PROTON if positive else -PROTON)).ravel()
    w = np.repeat(fw, len(SHIFTS))
    o = np.argsort(ion)
    ion, w = ion[o], w[o]
    i = np.clip(np.searchsorted(ion, mzs), 1, len(ion) - 1)
    left, right = np.abs(mzs - ion[i - 1]), np.abs(ion[i] - mzs)
    best = np.where(left <= right, w[i - 1], w[i]) * (np.minimum(left, right) <= tol)
    return float((ints * best).sum() / ints.sum())
