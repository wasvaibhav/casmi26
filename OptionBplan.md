# Option B plan: rebuild the v29 architecture from clean parts (prize-eligible)

**Owner:** Vipin (see `vipinB.md`). **Compute:** 2 GPUs (Kaggle "GPU T4 x2" on Vipin's account).
**Goal:** win. Same architecture as v29 (two engines + spectrum simulators + PubChem channel + fusion), but every
input must allow commercial use and redistribution, as the host requires for winners (welcome post 741359).

## License rule (check at every step)
| Allowed | Not allowed |
|---|---|
| train.parquet and models we train on it (host 742265) | anything trained on NIST (banned, 744470) |
| CC0, CC-BY, MIT, Apache-2.0, public-domain data (PubChem) | "other (non-commercial)", CC-BY-NC, CC-BY-NC-SA |
| MassSpecGym data, GLACIER (host 744338); ms-pred MassSpecGym-trained ICEBERG weights (MIT) | ms-pred NIST-trained ICEBERG weights, the ICEBERG PubChem atlas |
Keep a `LICENSES.md` row for every external file used.

## What replaces each non-commercial part of v29
| v29 part (not allowed) | Clean replacement |
|---|---|
| Ahmed's engine: pool, FPNet, LightGBM ranker (`ahmedberatozer/*`) | our engine: analog propagation + fingerprint MLP + ranker v2 (`casmi/`) |
| ICEBERG/GLACIER packaging (`ahmedberatozer/casmi26-iceberg/-glacier`) | official ms-pred MassSpecGym checkpoints (MIT), packaged by us |
| PubChem tier + popularity arrays (`ahmedberatozer/casmi26-pubchem-tier`, `dmitriigluzdov/...`) | our own mass-filtered PubChem subset + counts from PubChem FTP (public domain) |
| ChEBI / LIPID MAPS mirror (CC-BY-NC-SA) | dropped (COCONUT CC0 covers most) |
| engine 2 models (`prvsiyan/casmi26-fp-models-v2`, `megayak/casmi26-simulated-ranker-rows`) | already CC0, keep |

## Steps

| Step | Change | Expected | Cost |
|---|---|---|---|
| B0 | Baseline = v3 (our pipeline): LB 0.323 | done | - |
| B1 | Ranker v2 (4,000 simulated structures, class-1 + class-2 views, formula-group features, 5 seeds); notebook `kaggle_train/` | +0.02 to +0.04 | ~3-4 GPU h |
| B2 | Clean engine 2 (prvsiyan analog-propagation engine with CC0 models, COCONUT only) + reciprocal-rank fusion with our engine | +0.01 to +0.02 | 1-2 days + run |
| B3 | Isomer re-rank with ms-pred MassSpecGym GLACIER (+ ICEBERG) inside same-formula groups | +0.01 to +0.03 | 2-4 days + GPU |
| B4 | Clean PubChem channel: subset by mass/elements, fingerprint-scored, gated merge (slots 2/4/6/8/10 or 4/8/12/16/20) | +0.01 to +0.03 | 2 days + data prep |
| B5 | Final fusion tuning + seed averaging; license audit; reproducibility check (fresh run gives the same file) | stability | 1 day |

**Realistic target:** ~0.38-0.42, fully prize-eligible. If the host enforces the license rule, this can rank high
among eligible teams (the host has not yet said whether prizes then pass to the next eligible team; thread 745615).

## Rules for every step
1. One change at a time; one submission per step (team limit is 5/day for both accounts together).
2. Measure on CV first (`python -m casmi.validate --grid=...`), then submit; differences below ~0.02 are LB noise.
3. Record each step in `IMPLEMENTATION.md` (entry `B<n>`), back up every scored version in `backup/`.
4. Nothing runs without the owner's explicit yes.
