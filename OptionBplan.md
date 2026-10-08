# Option B plan: our own pipeline, no other team's notebook (prize-eligible)

**Owner:** Vipin (see `vipinB.md`), runs on Vipin's Kaggle GPU (`busypersonn`). **Goal:** win, which needs a
pipeline where every input allows commercial use (host, welcome post 741359). Updated 2026-10-07 after B1 and the
public-notebook study (`reference/PUBLIC_NOTEBOOKS.md`).

## Where we stand
| | Public LB | Prize-eligible |
|---|---|---|
| Best public notebook (V18) | 0.425 | no |
| Our v29 copy | 0.411 | no |
| **Our own pipeline v3** | **0.323** | **yes** |
| Leaderboard 1st / 3rd / 10th (2026-10-07) | 0.481 / 0.452 / 0.441 | unknown |

Gap from v3 to the public stack: about 0.10. The public stack's own history says where that comes from:
| Public component | Measured gain | Do we have it? |
|---|---|---|
| Large candidate pool (train + COCONUT, 711k) + FPNet fingerprints + LightGBM ranker | base 0.366 | partly (our pool, our fp MLP, our ranker) |
| PubChem-only channel (105M structures) | +0.004 to +0.011 | **no**: we drop PubChem-only structures |
| PubChem answers allowed at rank 1 (promotion / join) | +0.011 to +0.024 | **no** |
| Popularity prior (PubChem substances + PubMed counts) | +0.005 to +0.010 | tried once in a different form, no gain |
| Spectrum simulators for isomers (ICEBERG/GLACIER) | +0.006 to +0.013 (noisy) | **no** |
| Second engine + reciprocal-rank fusion | +0.023 | **no** (fusing our weak v3 into v29 hurt: A2 -0.008) |

## License rule (check at every step)
| Allowed | Not allowed |
|---|---|
| train.parquet and models we train on it (host 742265) | anything trained on NIST (744470) |
| PubChem (public domain), COCONUT (CC0), PubChemLite (CC-BY), MIT/Apache/CC0/CC-BY code and data | "other (non-commercial)", CC-BY-NC, CC-BY-NC-SA (Ahmed's datasets, ChEBI/LIPID MAPS mirror) |
| MassSpecGym data and MassSpecGym-trained ms-pred ICEBERG/GLACIER weights (host 744338, MIT) | ms-pred NIST-trained weights, the ICEBERG PubChem atlas |
Keep a `LICENSES.md` row for every external file we use.

## Steps (each: CV first, then 1 submission; record in IMPLEMENTATION.md as B<n>)

### B2. Ranker v2 with a re-tuned library gate (1 day, ~1 GPU h) -> expected 0.34-0.36
B1 showed ranker v2 lifts class 2 (CV p2 0.660 -> 0.712) but breaks class 1 (p1 0.87 -> 0.54-0.78).
- Grid on Kaggle CV with ranker v2: `w_lib` {5, 10, 20} x `lib_tau` {0.6, 0.75, 0.9} x `w_fp` {0, 1, 2} x
  `w_analog` {0, 1, 2}. Pick the best p2 with p1 >= 0.85.
- Final models: retrain the fp model on all data (as v3) + the 5 ranker seeds; new assets version; submit "v4".

### B3. Popularity prior done the public way (1-2 days) -> expected +0.005 to +0.010
- Data (public domain, PubChem FTP): `CID-SID` (substance records per compound), `CID-PMID` (PubMed papers),
  `CID-InChI-Key` (to join on InChIKey14). Built in a Kaggle notebook with internet on, saved as our private dataset.
- Score = z(ranker score within the molecule) + mu x (log1p(substances) + log1p(papers)), pool candidates only.
  Try mu {0.10, 0.15, 0.25}. CV over-rates popularity (CV molecules are famous), so pick a small mu and let the LB
  decide.

### B4. Our own PubChem channel + promotion (3-5 days, ~5 GPU h) -> expected +0.02 to +0.04
The biggest public gain of the last week (V18's promotion) comes from letting PubChem-only answers reach rank 1.
- **Store:** PubChem `CID-SMILES` (~120M) -> keep C, H, N, O, P, S, F, Cl, Br, I; mass 150-1,200 Da; RDKit
  monoisotopic mass; sort by mass; keep SMILES + mass + substance/paper counts. Kaggle notebook with internet,
  output as a private dataset (~5-8 GB).
- **Inference per molecule:** +-10 ppm window -> always keep the 200 most-documented structures + top N by a fast
  fingerprint pre-score -> full features for the top ~50 (fp similarity from our fp model, MetFrag-lite fragments,
  analog Tanimoto, popularity) -> they join our candidate table and **our ranker orders them with the pool** (no
  fixed slots).
- **Promotion rule** on top: a PubChem candidate may take rank 1 only when its fit beats the best pool candidate by a
  margin and it is well documented; thresholds tuned on CV (V18 uses S > 6, popularity >= 5, or margin > 250).
- Keep `lib_max >= 0.7` molecules untouched (library hits are almost always right).

### B5. Isomer re-ranking (1-2 weeks, ~10-15 GPU h) -> expected +0.01 to +0.03
Most wrong answers have the right formula; this is where top teams most likely beat the public stack.
- (a) ms-pred **MassSpecGym-trained** GLACIER (and ICEBERG) weights, MIT, allowed: package code + weights + cp312
  wheels in our dataset; re-score same-formula groups: z(score) + lambda x z(simulated cosine). Only [M+H]+ at first
  (public finding).
- (b) **Our own isomer model**, trained on train.parquet (allowed): for each training spectrum, hard negatives = all
  same-formula candidates in our pool. Features per (spectrum, candidate): explained intensity of 1-2 bond
  cleavages, per-peak subformula match, neutral-loss patterns, fp similarity. Pairwise LightGBM first (cheap), then
  a contrastive spectrum-structure network if it pays off. Hold out structures (not spectra) for CV.

### B6. A second strong engine of our own + fusion (2-3 days) -> expected +0.005 to +0.015
Fuse only lists of similar strength (A2 lesson). Second fp model (count fingerprint or different bits), second
ranker (XGBoost pairwise), reciprocal-rank fusion 1/(3 + r1) + alpha/(3 + r2), alpha tuned on CV.

### B7. Novel structures (class 3), small (2 days) -> expected +0.000 to +0.005
Generate formula-consistent edits of the top analogs (+-CH2, +-O, methylation, glycoside on/off). Keep it narrow:
public "much wider generator" cost -0.024.

## Implementation (files, notebooks, inputs) - all on Vipin's account `busypersonn`, submit only on the user's word
| Step | Code change | Kaggle notebook | Inputs | GPU |
|---|---|---|---|---|
| B2 | `validate.py`: grid `b2` (w_lib {5,10,20} x lib_tau {0.6,0.75,0.9} x w_fp {0,1,2} x w_analog {0,1,2}); best row -> `predict.WEIGHTS`, `RANKER_MODELS = ranker_s0..s4` | CV notebook (variant of `kaggle_train/`), then the submit notebook (`kaggle/`) re-pointed to `busypersonn` | competition data, `busypersonn/casmi26-assets` (new version: code + 5 ranker seeds), output of kernel `busypersonn/casmi26-train` (fp_model_rk2.pt, ranker_s*.txt) via `kernel_sources` | none for CV (CPU) |
| B3 | `candidates.py`: join popularity by InChIKey14; `predict.score`: + mu x z(log1p(substances) + log1p(papers)) | data notebook with internet on: PubChem FTP `CID-SID`, `CID-PMID`, `CID-InChI-Key` -> counts per InChIKey14 -> dataset `busypersonn/casmi26-pubchem-pop` | PubChem FTP (public domain) | none |
| B4 | new `casmi/pubchem.py`: +-10 ppm window -> top 200 by popularity + top N by a fast fingerprint pre-score -> top 50 join the candidate table (`in_pubchem_only`) -> ranker; promotion rule after ranking; `DROP_PCL_ONLY` off for this channel | data notebook: `CID-SMILES` -> element/mass filter -> RDKit mass -> mass-sorted shards -> dataset `busypersonn/casmi26-pubchem-store` (~5-8 GB) | PubChem FTP | none for the store; GPU for fp scoring at inference |
| B5 | new `casmi/isomer.py`: LightGBM lambdarank per spectrum over same-formula pool candidates; features from `frag.py` (explained intensity, per-peak subformula match, neutral losses) + fp similarity; structure-held-out CV; output joins the ranker as a feature | training notebook (variant of `kaggle_train/`) | train.parquet, our pool | ~10-15 h |
Every step: CV first, record B<n> in IMPLEMENTATION.md, follow `codeimple.md` (health lines, log check before submit).

## Projection (honest)
0.323 -> B2 ~0.35 -> B3 ~0.36 -> B4 ~0.39 -> B5 ~0.41 -> B6/B7 ~0.42. All-in 0.40-0.43 in about 3-4 weeks; top 3
(0.45-0.48) needs B5 to work clearly better than the public simulators. If the host enforces the license rule, many
teams above us use non-commercial datasets, so our **prize** ranking can be better than our leaderboard rank (host
has not said whether prizes pass down; thread 745615).

Compute: Vipin 25.3 h + Vaibhav 4.8 h GPU left this week; both reset to 30 h on 2026-10-10. Submission scoring
reruns do not use quota (checked 2026-10-07). Deadlines: team merge 2026-12-07, final 2026-12-14.

## Rules for every step
1. One change at a time; one submission per step (team limit 5/day for both accounts together).
2. CV first (`python -m casmi.validate --grid=...`), then submit; differences below ~0.02 are LB noise.
3. Record each step in `IMPLEMENTATION.md` (entry `B<n>`), back up every scored version in `backup/`.
4. Nothing runs without the owner's explicit yes.
