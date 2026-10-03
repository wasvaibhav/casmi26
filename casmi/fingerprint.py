"""Spectrum -> molecular fingerprint model (class-2 evidence that reasons from the spectrum itself).

Prep (no torch): python -m casmi.fingerprint prep  ->  data/processed/fp_train.npz
  peaks   (N, 64, 2) float32  top-64 peaks (m/z, intensity) per spectrum
  meta    (N, 13)    float32  precursor m/z/1000, collision energy/100, positive flag, adduct one-hot (10)
  struct  (N,)       int32    row into fps
  fps     (S, 256)   uint8    packed 2048-bit Morgan r2 per structure
  heldout (N,)       bool     spectrum belongs to an enveda-np-examples structure (excluded from CV training)
"""
import sys
from pathlib import Path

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


MODEL = "data/processed/fp_model.pt"
BIG = {"peaks": "data/processed/fp_peaks.npy", "meta": "data/processed/fp_meta.npy"}  # streamed out of OUT once


def split_big(rows=200_000):
    """One-time: stream the two big arrays out of the .npz into plain .npy files, a slice at a time, so training
    can memory-map them (the laptop has ~1 GB free RAM; loading the npz member needs 1.1 GB at once)."""
    import zipfile
    with zipfile.ZipFile(OUT) as zf:
        for name, path in BIG.items():
            with zf.open(name + ".npy") as f:
                version = np.lib.format.read_magic(f)
                shape, fortran, dtype = np.lib.format._read_array_header(f, version)
                out = np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape)
                per = int(np.prod(shape[1:]))
                for i in range(0, shape[0], rows):
                    n = min(rows, shape[0] - i)
                    out[i:i + n] = np.frombuffer(f.read(n * per * dtype.itemsize), dtype).reshape((n, *shape[1:]))
                out.flush()
                del out
            print(f"wrote {path} {shape}", flush=True)


def gpu_array(path, dev, rows=200_000):
    """Memory-mapped .npy -> one tensor on the GPU, copied a slice at a time (host RAM stays small)."""
    import torch
    a = np.load(path, mmap_mode="r")
    t = torch.empty(a.shape, dtype=torch.float32, device=dev)
    for i in range(0, len(a), rows):
        t[i:i + rows] = torch.from_numpy(np.ascontiguousarray(a[i:i + rows]))
    return t
NFRAG, NLOSS = 1000, 500  # 1-Da bins: fragment m/z < 1000, neutral loss < 500


def featurize(peaks, meta):
    """Torch: (B,64,2) peaks + (B,13) meta -> (B, NFRAG + NLOSS + 13) binned sqrt intensities."""
    import torch
    mz, it = peaks[..., 0], peaks[..., 1].clamp(min=0).sqrt()
    B = mz.shape[0]
    frag = torch.zeros(B, NFRAG, device=mz.device)
    frag.scatter_add_(1, mz.long().clamp(0, NFRAG - 1), it * (mz > 0) * (mz < NFRAG))
    loss = meta[:, :1] * 1000 - mz  # precursor - fragment
    lossv = it * (mz > 0) * (loss >= 1) * (loss < NLOSS)
    nl = torch.zeros(B, NLOSS, device=mz.device)
    nl.scatter_add_(1, loss.long().clamp(0, NLOSS - 1), lossv)
    return torch.cat([frag, nl, meta], 1)


def net(hidden=2048):
    import torch.nn as nn
    d = NFRAG + NLOSS + 3 + len(ADDUCTS)
    return nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(0.2), nn.Linear(hidden, hidden), nn.ReLU(),
                         nn.Dropout(0.2), nn.Linear(hidden, NBITS))


def merge(feats, mask):
    """(B,K,F) per-spectrum features + (B,K) mask -> (B,F): peak blocks summed and re-normalised, meta averaged.
    Used identically in merged training and at test time (a molecule's spectra -> one input)."""
    import torch
    m = mask.unsqueeze(-1).float()
    F = NFRAG + NLOSS
    pk = (feats[..., :F] * m).sum(1)
    pk = pk / pk.amax(1, keepdim=True).clamp(min=1e-9)
    return torch.cat([pk, (feats[..., F:] * m).sum(1) / m.sum(1).clamp(min=1)], 1)


def train(include_heldout=False, epochs=8, bs=2048, lr=1e-3, out=MODEL, hidden=2048, exclude=None, merged=False):
    """Spectrum -> fingerprint MLP. Held-out (np-examples) structures are excluded unless include_heldout;
    `exclude` = .npy of extra InChIKey14s to leave out (e.g. the ranker's training structures).
    merged=True: each sample is 1-4 random spectra of one structure merged (see merge); an epoch = one pass
    over the structures."""
    import time
    import torch
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    z = np.load(OUT)  # only the small arrays are read from here; peaks/meta live on the GPU (see BIG)
    struct_all = z["struct"]
    keep = np.ones(len(struct_all), bool) if include_heldout else ~z["heldout"]
    if exclude:
        keep &= ~np.isin(z["ik14"][struct_all], np.load(exclude, allow_pickle=True))
    sel = np.flatnonzero(keep)
    sel = sel[np.argsort(struct_all[sel], kind="stable")]  # spectra grouped by structure (needed for merged)
    if not all(Path(p).exists() for p in BIG.values()):
        split_big()
    gpu_peaks, gpu_meta = gpu_array(BIG["peaks"], dev), gpu_array(BIG["meta"], dev)
    sel_gpu = torch.from_numpy(sel).to(dev)
    peaks = lambda idx: gpu_peaks[sel_gpu[idx.to(dev)]]  # idx = positions in sel
    meta = lambda idx: gpu_meta[sel_gpu[idx.to(dev)]]
    s_np = struct_all[sel]
    struct = torch.from_numpy(s_np).long()
    uniq, starts, counts = (torch.from_numpy(a).long() for a in np.unique(s_np, return_index=True, return_counts=True))
    fps = torch.from_numpy(z["fps"]).to(dev)
    shifts = torch.arange(7, -1, -1, device=dev, dtype=torch.uint8)
    model = net(hidden).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    n = len(uniq) if merged else len(struct)
    steps = epochs * (n // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    lossf = torch.nn.BCEWithLogitsLoss()
    print(f"training on {len(struct):,} spectra / {len(uniq):,} structures, merged={merged}, {dev}, {steps} steps", flush=True)
    K = 4
    for ep in range(epochs):
        model.train()
        perm, tot = torch.randperm(n), 0.0
        for k in range(n // bs):
            i = perm[k * bs:(k + 1) * bs]
            if merged:
                rows = starts[i, None] + (torch.rand(len(i), K) * counts[i, None]).long()  # with replacement
                mask = torch.arange(K)[None] < torch.randint(1, K + 1, (len(i), 1))
                f = featurize(peaks(rows.flatten()), meta(rows.flatten())).view(len(i), K, -1)
                x, s = merge(f, mask.to(dev)), uniq[i]
            else:
                x, s = featurize(peaks(i), meta(i)), struct[i]
            y = ((fps[s.to(dev)][:, :, None] >> shifts) & 1).reshape(len(i), -1).float()
            loss = lossf(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        print(f"epoch {ep + 1}/{epochs}: loss {tot / (n // bs):.4f} ({time.time() - t0:.0f}s)", flush=True)
    sd = {k: v.half() for k, v in model.state_dict().items()}
    sd["merged"] = torch.tensor(int(merged))  # predict_all picks the right input format
    torch.save(sd, out)
    print(f"saved {out}")


def load(path=MODEL):
    import torch
    sd = torch.load(path, map_location="cpu")
    merged = bool(sd.pop("merged", torch.tensor(0)).item())
    model = net(hidden=sd["0.weight"].shape[0])
    model.load_state_dict({k: v.float() for k, v in sd.items()})
    model.merged = merged
    return model.eval()


def predict(model, queries) -> dict:
    """Predicted bit probabilities per molecule_id: per-spectrum model -> mean over spectra;
    merged model -> one prediction from all of the molecule's spectra merged."""
    import torch
    with torch.no_grad():
        peaks = torch.from_numpy(np.stack([top_peaks(m, i, p) for m, i, p in
                                           zip(queries.ms2_mzs, queries.ms2_normalized_intensities, queries.precursor_mz)]))
        meta = torch.from_numpy(np.stack([meta_row(p, ce, mode == "positive", a) if a in ADDUCT_SHIFT else
                                          meta_row(p, ce, mode == "positive", "[M+H]+" if mode == "positive" else "[M-H]-")
                                          for p, ce, mode, a in zip(queries.precursor_mz, queries.collision_energy_ev,
                                                                     queries.ionization_mode, queries.adduct)]))
        feats = featurize(peaks, meta)
        mids = queries.molecule_id.to_numpy()
        rows = {mid: np.flatnonzero(mids == mid) for mid in queries.molecule_id.unique()}
        if getattr(model, "merged", False):
            return {mid: torch.sigmoid(model(merge(feats[r][None], torch.ones(1, len(r), dtype=torch.bool))))[0].numpy()
                    for mid, r in rows.items()}
        prob = torch.sigmoid(model(feats)).numpy()
    return {mid: prob[r].mean(0) for mid, r in rows.items()}


def predict_all(paths, queries) -> dict:
    """Average of several models' per-molecule predictions (e.g. per-spectrum + merged)."""
    preds = [predict(load(p), queries) for p in paths]
    return {mid: np.mean([p[mid] for p in preds], 0) for mid in preds[0]}


def tanimoto(prob: np.ndarray, smiles_list) -> np.ndarray:
    """Continuous Tanimoto between predicted bit probabilities and each candidate's fingerprint."""
    bits = np.stack([cached_bits(s) for s in smiles_list]).astype(np.float32) if len(smiles_list) else np.zeros((0, NBITS))
    inter = bits @ prob
    return inter / (prob.sum() + bits.sum(1) - inter + 1e-9)


_bits_cache = {}


def cached_bits(smiles: str) -> np.ndarray:
    if smiles not in _bits_cache:
        _bits_cache[smiles] = fingerprint_bits(smiles) if isinstance(smiles, str) else np.zeros(NBITS, np.uint8)
    return _bits_cache[smiles]


if __name__ == "__main__":
    if sys.argv[1:] == ["prep"]:
        prep()
    elif sys.argv[1:2] == ["train"]:  # --all: final model incl. CV structures, saved separately so CV stays honest
        full = "--all" in sys.argv
        arg = lambda name, default: next((a.split("=")[1] for a in sys.argv if a.startswith(f"--{name}=")), default)
        out = arg("out", MODEL.replace(".pt", "_all.pt") if full else MODEL)
        train(include_heldout=full, epochs=int(arg("epochs", 8)), hidden=int(arg("hidden", 2048)), out=out,
              exclude=arg("exclude", None), merged="--merged" in sys.argv, bs=int(arg("bs", 2048)))
