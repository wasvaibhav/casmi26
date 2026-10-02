"""Spectrum -> molecular fingerprint model (class-2 evidence that reasons from the spectrum itself).

Prep (no torch): python -m casmi.fingerprint prep  ->  data/processed/fp_train.npz
  peaks   (N, 64, 2) float32  top-64 peaks (m/z, intensity) per spectrum
  meta    (N, 13)    float32  precursor m/z/1000, collision energy/100, positive flag, adduct one-hot (10)
  struct  (N,)       int32    row into fps
  fps     (S, 256)   uint8    packed 2048-bit Morgan r2 per structure
  heldout (N,)       bool     spectrum belongs to an enveda-np-examples structure (excluded from CV training)
"""
import sys

import numpy as np
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator

from casmi.spectra import ADDUCT_SHIFT

RDLogger.DisableLog("rdApp.*")
TRAIN, OUT = "data/raw/train.parquet", "data/processed/fp_train.npz"
ADDUCTS = list(ADDUCT_SHIFT)
NPEAKS, NBITS = 64, 2048
_morgan = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=NBITS)


def top_peaks(mzs, ints, precursor_mz, n=NPEAKS) -> np.ndarray:
    """(n, 2) array of the n most intense peaks at or below precursor + 1 Da, zero-padded."""
    mzs, ints = np.asarray(mzs, np.float32), np.asarray(ints, np.float32)
    keep = mzs <= precursor_mz + 1.0
    mzs, ints = mzs[keep], ints[keep]
    o = np.argsort(-ints)[:n]
    out = np.zeros((n, 2), np.float32)
    out[: len(o), 0], out[: len(o), 1] = mzs[o], ints[o] / (ints[o].max() if len(o) else 1.0)
    return out


def meta_row(precursor_mz, ce, positive, adduct) -> np.ndarray:
    ce = np.asarray(ce, np.float32) if ce is not None else np.zeros(0, np.float32)
    m = np.zeros(3 + len(ADDUCTS), np.float32)
    m[0], m[1], m[2] = precursor_mz / 1000, (ce.mean() / 100 if len(ce) else 0.0), positive
    m[3 + ADDUCTS.index(adduct)] = 1
    return m


def fingerprint_bits(smiles: str) -> np.ndarray:
    mol = Chem.MolFromSmiles(smiles)
    bits = np.zeros(NBITS, np.uint8)
    if mol is not None:
        bits[list(_morgan.GetFingerprint(mol).GetOnBits())] = 1
    return bits


def prep():
    cols = ["inchikey14", "normalized_smiles", "ingest_lib", "adduct", "ionization_mode", "precursor_mz",
            "collision_energy_ev", "ms2_mzs", "ms2_normalized_intensities"]
    heldout_ik = set(pq.read_table(TRAIN, columns=["inchikey14", "ingest_lib"],
                                   filters=[("ingest_lib", "==", "enveda-np-examples")]).column("inchikey14").to_pylist())
    struct_of, smiles = {}, []
    peaks, meta, struct, held = [], [], [], []
    for i, b in enumerate(pq.ParquetFile(TRAIN).iter_batches(batch_size=100_000, columns=cols)):
        d = b.to_pandas()
        d = d[d.adduct.isin(ADDUCT_SHIFT) & (d.ingest_lib != "enveda-np-examples")]
        for r in d.itertuples(index=False):
            ik = r.inchikey14
            if ik not in struct_of:
                struct_of[ik] = len(smiles)
                smiles.append(r.normalized_smiles)
            peaks.append(top_peaks(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz))
            meta.append(meta_row(r.precursor_mz, r.collision_energy_ev, r.ionization_mode == "positive", r.adduct))
            struct.append(struct_of[ik])
            held.append(ik in heldout_ik)
        print(f"batch {i}: {len(peaks):,} spectra, {len(smiles):,} structures", flush=True)
    fps = np.packbits(np.stack([fingerprint_bits(s) for s in smiles]), axis=1)
    np.savez(OUT, peaks=np.stack(peaks), meta=np.stack(meta), struct=np.array(struct, np.int32), fps=fps,
             heldout=np.array(held), ik14=np.array(list(struct_of)))
    print(f"wrote {OUT}: {len(peaks):,} spectra, {len(smiles):,} structures, held-out spectra {sum(held):,}")


if __name__ == "__main__" and sys.argv[1:] == ["prep"]:
    prep()
