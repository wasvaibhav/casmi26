# CASMI 2026 (Kaggle: enveda-CASMI26-molecule-id-mass-spectra)

## USER RULES (current, 2026-10-03) -- follow exactly
- Do nothing without the user's explicit yes: training runs, uploads, Kaggle notebooks/submissions, installs, closing
  their apps. Read-only checks (RAM, status, logs) are fine. Propose the next step and wait.
- One Kaggle submission is allowed after each roadmap step (GOAL_450_PROMPT.md), to measure it.
- GitHub push only after a version scores 0.450+ on the public LB. Local commits are fine.
- Update the docs (this file + backup/backup.md) after every step; backup + zip every scored version.
- Everything runs on the user's laptop; using Kaggle for training needs their yes first.

## RESUME HERE (paused 2026-10-03 for a laptop restart)
Best: v3 = LB 0.323 (backup/v3_lb0.323 + v3_lb0.323_full.zip). Goal 0.450 (GOAL_450_PROMPT.md). Roadmap step 1 = ranker v2.
Last state (2026-10-03, stopped by the user): after the restart only ~1.8 GB RAM free (vmmem 4.1 GB back). Recommended
running step 1 on Kaggle (kaggle_train/, ~3-4 GPU hours); waiting for the user's yes -- nothing uploaded or started.
Paused in the middle of ranker v2 (code done, tests pass, nothing running):
- Done: rk2_queries.parquet / rk2_structs.npy (4,000 structures, 15,701 spectra) in data/processed.
- Blocked locally by RAM (~0.3-1 GB available: Docker vmmem 4.1 GB + Codex sandbox VM 4.1 GB, the latter needs
  admin to stop). After the restart check `(Get-Counter '\Memory\Available MBytes')`; need >= ~4 GB.
- Next, locally if RAM allows (one job at a time, each < 30 min):
  1. `python -m casmi.fingerprint train --epochs=12 --hidden=4096 --exclude=data/processed/rk2_structs.npy --out=data/processed/fp_model_rk2.pt`
     (first run streams fp_train.npz into fp_peaks.npy/fp_meta.npy and keeps the data on the GPU -> little host RAM)
  2. `python -m casmi.ranker table` repeatedly until all 32 chunks exist (resumable), then once more for the final table
  3. `python -m casmi.ranker fit`, then `python -m casmi.validate --rebuild --fp --v2 --model=data/processed/fp_model_rk2.pt`
- Or on Kaggle (no RAM/30-min limits): kaggle_train/ notebook does all of the above + CV in one run. Before pushing it,
  upload the current code: copy casmi\*.py to data\kaggle\assets, `kaggle datasets version -p data\kaggle\assets -m "ranker v2 code"`,
  then `kaggle kernels push -p kaggle_train`. Outputs land in its out/ folder (fp_model_rk2.pt, ranker_s*.txt, rk2_table, logs).

Predict 2D structures (SMILES) of natural-product-like molecules from LC-MS/MS spectra.
Deadlines: team merge / entry Dec 7 2026, final submission Dec 14 2026 (23:59 UTC).

## Metric (casmi/metric.py mirrors the official notebook)
- MRR@25 per molecule_id. Up to 25 SMILES, `;`-separated, best first.
- Match = same tautomer-canonical InChIKey14 (RDKit 2026.03.3). Stereo/tautomers ignored.
- Always dedupe candidates and key labels with `casmi.metric.ik14`, not raw InChIKeys.
- Rejected if: missing columns, empty, nulls, duplicate molecule_id, >25 guesses.

## Data (data/raw/, gitignored; CC BY-NC, never commit or share)
- train.parquet: ~2.5M spectra / ~275k structures, 11 source libraries (`ingest_lib`).
  Label = `normalized_smiles`. Also inchikey14, molecular_formula, precursor_error_ppm, ...
- test.parquet: visible copy is train examples; hidden test (~400 molecules, ~1,500 spectra,
  timsTOF only, 157-1,159 Da) replaces it at re-run. Never depend on its ids.
- Predict per molecule_id: aggregate all its spectra (1-16, different adducts / energies).
- Closest domain: ingest_lib == "enveda-np-examples" (timsTOF, natural products).
  "enveda-180" is timsTOF but drug-like chemistry.
- Use `collision_energy_ev` (aligned with test), not the raw energy columns.
- Test novelty classes (hidden mix): 1 in spectral libraries, 2 in PubChem/COCONUT only, 3 novel.

## Kaggle submission constraints
- Notebook only, internet OFF, <= 9 h, writes submission.csv.
- External data/models allowed if free & public; upload as Kaggle datasets.
- RDKit is NOT in the Kaggle image: attach the rdkit 2026.3.3 wheel dataset and
  `pip install --no-deps --no-index --find-links=<dir> rdkit==2026.3.3`.

## Kaggle workflow (user: vaibhavsinghkaira, CLI auth via OAuth in ~/.kaggle/credentials.json)
- Private dataset `vaibhavsinghkaira/casmi26-assets` = data/kaggle/assets/: casmi/*.py (flat),
  candidates.parquet, ms_entropy linux wheels cp310-313. RDKit wheel comes from `metric/rdkit-2026-3-3-wheel`.
- Update after code/DB changes: copy casmi\*.py + candidates.parquet into data\kaggle\assets, then
  `kaggle datasets version -p data\kaggle\assets -m "msg"`.
- Notebook kaggle/casmi26-submit.ipynb (offline, locates inputs by glob): `kaggle kernels push -p kaggle`,
  poll `kaggle kernels status vaibhavsinghkaira/casmi26-submit`, then
  `kaggle competitions submit -c enveda-CASMI26-molecule-id-mass-spectra -k vaibhavsinghkaira/casmi26-submit -f submission.csv -v <version> -m "msg"`.

## Commands (Windows, from repo root)
```
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m tests.test_metric
kaggle competitions download -c enveda-CASMI26-molecule-id-mass-spectra -p data/raw
```

## Rules for working here
- CV splits by ik14 (never by spectrum). Report MRR@25 overall + per class proxy
  + on enveda-np-examples (with their structures removed from train/index).
- Trust CV over public LB (~400 test molecules = noisy).
- Every non-trivial function gets one runnable check. Never report an uncomputed score.
- Ask before adding a dependency; pin it in requirements.txt.

## Status
Pipeline: `python -m casmi.candidates` (3 min) -> `python -m casmi.validate` -> `python -m casmi.predict` (10 min
local, 12-14 min on Kaggle CPU). validate: `--fresh` recomputes channels (5.5 min), `--rebuild` recomputes the
cached feature tables (3.5 min; needed after changing channel code or candidates), plain run only re-ranks.
Weights live in `casmi/predict.py:WEIGHTS`; a variant notebook just sets env `CASMI_WEIGHTS='{"mu": 0}'`
before calling `python -m casmi.predict` (variant B = kernel `casmi26-submit-b`).

CV = `python -m casmi.validate` (250 enveda-np-examples molecules, 1,184 spectra):
| Version | proxy 1 (library) | proxy 2 (DB) | proxy 3 (novel) |
|---|---|---|---|
| v0 baseline: entropy identity search + DB by popularity prior | 0.919 | 0.635 | 0.036 |

Public LB: v0 = 0.163 (2026-09-30, rank 1341/1918; top 0.464, median 0.314, p90 0.377).
=> CV is far too optimistic; it does not track LB. Fix CV before tuning against it.
Public notebooks worth reading: analog propagation / analog ranker (0.336), "v4n + Engine Fusion + Union"
(0.399), "CASMI denovo tutorial" (inversion). Analog generation around library hits seems to be the main lever.

Caveats: np-examples are deliberately *common* natural products, so the PubMed/patent prior flatters
proxy 2 (real class-2 molecules have no public spectra, likely less studied). Proxy 3 hits are
tautomers/forms of the answer still in the DB under a different standard InChIKey.

Data facts learned: train has NO spectrum_id column (docs say it does). Candidate DB = 1.08M
structures 100-1,300 Da (275k train, 470k COCONUT, 446k PubChemLite). Adduct math checked on
20k train spectra: median error 0-2 ppm per adduct; shipped precursor_error_ppm uses the opposite sign.

## Competition intelligence (2026-10-02)
- LB: 2,174 teams; top 0.471, top-10 cut 0.423, top-50 0.411, top-100 0.405, median 0.323.
  Public LB ~130 molecules -> noise about +-0.02; 1 molecule = 0.0025. Rules: 5 subs/day, 2 final picks,
  team <= 5, external data must be free/public (host: NIST and anything trained on it is banned).
- Public SOTA (~0.409-0.415, notebooks by wangpenghua / huseyinemreaksoy / seyitkaangunes) = shared stack:
  FPNet spectrum->fingerprint nets + 711k pool (train + COCONUT) + LightGBM ranker + 105M PubChem tier (gated
  merge) + ICEBERG/GLACIER forward simulators re-ranking same-formula isomers (T4, 4-5 h) + popularity prior
  mu*(log1p substances + log1p PubMed) on z(ranker) + reciprocal-rank fusion with an analog-propagation engine.
  Several of those datasets are "Other (non-commercial)" licensed -> prize eligibility unclear.
- Library-only engines score ~0.15 on LB (= our v0): class 1 is only ~16% of the hidden test.
- Analog propagation (prvsiyan): score(c) = max_a sim(a)^3 * Tanimoto(c, a), shifted similarity to one
  representative spectrum per structure (exact instrument timsTOF preferred), +-200 Da, 200 analogs,
  pool = train + COCONUT, +-10 ppm. Class-2 sim MRR 0.52 vs 0.16 for mass-error order; adding PubChem
  isomers to the pool is catastrophic (0.52 -> 0.35) because they are near-duplicate decoys.
- Discussion 743254: ~98% of DB-route errors are same-formula isomers -> connectivity-aware evidence
  (fragmentation, forward simulation) is the lever. MetFrag-lite best settings: 1-2 bond cleavages,
  2-bond x0.6, linear intensity, 0.005 Da, H shifts -2..+3. Curated-DB membership flags hurt LB.
- np-examples CV disagrees with LB for everyone (molecules too common). Use it only as "does no harm".

## Experiment log
| # | Change | p1 | p2 | p3 | LB | Notes |
|---|---|---|---|---|---|---|
| v0 | identity search, then DB by popularity | 0.919 | 0.635 | 0.036 | 0.163 | effectively library-only |
| v1A | analog + gated lib 0.75 + 0.05 frag + 0.05 pop | 0.928 | 0.795 | 0.036 | 0.221 | Kaggle 14 min |
| v1B | analog + gated lib 0.75 (no frag, no pop) | 0.853 | 0.524 | 0.045 | 0.225 | rank 1412/2185 (2026-10-03) |
| v2 | v1B + fingerprint MLP (8 ep, all data) + 0.02 frag | 0.857 | 0.565 | 0.048 | 0.250 | Kaggle 13 min; fp channel transfers to LB |
| v3 | LightGBM ranker (no lib/pop) + 10x gated lib + 4 analog + 4 fp (4096-wide fp) | 0.872 | 0.657 | 0.028 | **0.323** | Kaggle 15 min; projection 0.30-0.31 was conservative |

Fingerprint model variants (trained without CV structures; `validate --fp --model=...`), fp-only p2 / best combo p2:
8 ep 2048 hidden: 0.412 / 0.565 | 16 ep (E1, fp_model_e16.pt): 0.477 / 0.571 | E2 (4096 hidden, 12 ep, train loss
0.0476, fp_model_h4096.pt): 0.515 / 0.589 (B + 2 fp) and 0.581 / p2-noPCL 0.600 (B + 1 fp + .02 frag) -> bigger is
better; next submission should use the 4096-wide model trained on all data.
RAM: this laptop has ~4 GB free with the user's apps open. Never run two big jobs at once (ranker table + GPU
training thrashed at 0.2 GB free); the ranker table is built in 8 chunks with one shared analog index.
Backups of every scored version: backup/ (+ backup/backup.md). User rule (2026-10-03, after v3 = 0.323): Kaggle submit AND GitHub push only at 0.450+ (projected for submit,
scored for push); ask before any measurement submission below that. Next-phase prompt: GOAL_450_PROMPT.md.
A vs B: CV said popularity+frag = +0.27 on p2; LB says -0.004 (noise). np-examples CV is useless for
popularity-type features. Analog propagation alone moved LB +0.06 (public notebook saw +0.08 at this stage).
Next levers (in order): spectrum->fingerprint model channel, learned ranker on the feature table with an honest
(obscure-molecule) CV panel, forward-simulation isomer re-rank, reciprocal-rank fusion with a second engine.

Grid 3 (spectrum->fingerprint MLP, `python -m casmi.fingerprint prep|train`, 2.12M spectra, 8 epochs, 4 min on
RTX 4050; trained WITHOUT the 250 CV structures, so all views are honest; `python -m casmi.validate --fp`):
| config | p1 | p2 | p3 | p2 noPCL |
|---|---|---|---|---|
| B (gate 0.75 + analog) | 0.853 | 0.524 | 0.045 | 0.538 |
| fp only | 0.410 | 0.412 | 0.022 | 0.431 |
| B + 0.5 fp | 0.853 | 0.550 | 0.045 | 0.560 |
| B + 1 fp | 0.849 | 0.550 | 0.044 | 0.564 |
| B + 2 fp | 0.839 | 0.560 | 0.045 | 0.571 |
| B + 1 fp + 0.02 frag (= v2) | 0.857 | 0.565 | 0.048 | 0.582 |
Submission model = same recipe incl. CV structures (`train --all` -> fp_model_all.pt, uploaded as fp_model.pt).

Learned ranker (casmi/ranker.py; LightGBM lambdarank, native API). Training = 1,000 simulated class-2 molecules
(COCONUT structures from train, own spectra filtered out of lib/analog hits, excluded from fp_model_rk.pt which is
4096-wide/12 ep), 147k candidate rows, 924 molecules with the truth in the pool. Held-out (184) sim MRR:
linear v2-like 0.480 | ranker all features 0.717 | no pop 0.639 | no pop, no lib/max_lib 0.594.
Pitfalls found: pop is biased in the sim (truths have public spectra); lib/max_lib teach "library match = decoy"
(truth's own spectra are removed in the sim) -> ranker with lib scored p1 0.20. Fixed by dropping them and adding
a strong gated library term outside the ranker. A per-molecule router on max lib did NOT work (p1 0.75 at best;
the lib score is averaged over all spectra so class-1 and class-2 overlap).
CV with fp_model_rk + ranker_drop-lib-max_lib-pop-r_pop (`validate --fp --blend [--blend2]`):
| config | p1 | p2 | p3 | p2 noPCL |
|---|---|---|---|---|
| linear v2 weights (4096 fp model) | 0.851 | 0.595 | 0.048 | 0.606 |
| rk only | 0.767 | 0.662 | 0.022 | 0.655 |
| R = rk + 10 * lib gated at 0.75 | 0.856 | 0.641 | 0.026 | 0.633 |
| R + 2 analog + 2 fp | 0.867 | 0.649 | 0.028 | 0.654 |
| R + 4 analog + 4 fp (= v3) | 0.872 | 0.657 | 0.028 | 0.659 |
Projected LB for v3 ~ 0.30-0.31 (v2 0.250 + ~0.6 x CV p2 gain). Actual v3 LB: 0.323.

Toward 0.450 (GOAL_450_PROMPT.md):
- FAILED: merged-spectrum fp model (1-4 spectra of a structure summed per sample, 30 passes, fp_model_rk_merged.pt):
  fp-only p2 0.352 vs per-spectrum 0.496; averaging both 0.482. Fewer distinct samples (268k structures vs 2.1M
  spectra), higher loss. The public +0.019 did not reproduce. Not used.
- Ranker v1 tuning on its table (3 splits): 0.606-0.627 for any rounds/leaves; 5-seed average +0.01; smaller trees
  slightly better -> data-limited. => Ranker v2: 4,000 structures (3,000 COCONUT + 1,000 other), two views per
  structure (c1 class-1: only the query's own source library removed; c2 class-2: structure removed), formula-group
  features (n_formula, rank within formula), abs ppm, n_spec, 5 seeds, pool without PCL-only (= submission pool).

Grid 1 (feature-table ranker, channels cached: 327 s; tables 191 s; grid ~5 min). Columns p1/p2/p3/p2-noPCL
(noPCL = pool without PubChemLite-only structures):
| config | p1 | p2 | p3 | p2 noPCL |
|---|---|---|---|---|
| lib only | 0.932 | 0.122 | 0.052 | 0.123 |
| pop only | 0.742 | 0.742 | 0.013 | 0.755 |
| analog only (sim^3 * Tanimoto, 200 analogs) | 0.789 | 0.532 | 0.045 | 0.547 |
| frag only (MetFrag-lite) | 0.300 | 0.301 | 0.019 | 0.346 |
| lib + analog | 0.925 | 0.309 | 0.054 | 0.312 |
| lib + analog + 0.05 pop | 0.944 | 0.570 | 0.049 | 0.566 |
| lib + analog + 0.15 pop | 0.926 | 0.669 | 0.034 | 0.670 |
| lib + analog + 0.05 frag | 0.922 | 0.354 | 0.057 | 0.365 |
| lib + analog + 0.05 frag + 0.05 pop | 0.946 | 0.597 | 0.052 | 0.598 |
Reading: analog reproduces the public class-2 number (0.52). Ungated lib hurts p2 badly (other structures'
spectra win). Frag adds +0.03-0.05 everywhere. "pop only" = 0.74 proves the np-examples bias.

Grid 2 (identity channel gated: lib counts only if >= lib_tau; tables cached, grid ~4 min):
| config | p1 | p2 | p3 | p2 noPCL |
|---|---|---|---|---|
| analog only | 0.789 | 0.532 | 0.045 | 0.547 |
| gate 0.6 + analog | 0.882 | 0.504 | 0.050 | 0.516 |
| gate 0.75 + analog (= submission B) | 0.853 | 0.524 | 0.045 | 0.538 |
| gate 0.9 + analog | 0.807 | 0.530 | 0.045 | 0.545 |
| gate 0.75 + 0.05 frag | 0.845 | 0.515 | 0.047 | 0.535 |
| gate 0.75 + 0.1 frag (FAILED) | 0.810 | 0.475 | 0.038 | 0.501 |
| gate 0.75 + 0.05 pop | 0.924 | 0.778 | 0.032 | 0.785 |
| gate 0.75 + 0.02 frag + 0.05 pop | 0.926 | 0.792 | 0.033 | 0.793 |
| gate 0.75 + 0.05 frag + 0.05 pop (= submission A) | 0.928 | 0.795 | 0.036 | 0.794 |
| gate 0.6 + 0.05 frag + 0.05 pop | 0.939 | 0.754 | 0.041 | 0.754 |
| gate 0.75 + 0.1 frag + 0.1 pop | 0.914 | 0.792 | 0.031 | 0.789 |
Frag alone on top of analog is neutral/negative (z(frag) swamps the small analog spread); with pop it adds
~+0.017. Pop numbers here are inflated by the np-examples bias -> A vs B on the LB measures its real value.
End-to-end `python -m casmi.predict` locally: 598 s (channels 334 s).

## External data (candidate DB, planned)
- COCONUT CSV lite 09-2026 (CC0): https://coconut.s3.uni-jena.de/prod/downloads/2026-09/coconut_csv_lite-09-2026.zip
- PubChemLite exposomics 2026-09-25 (CC-BY-4.0): https://zenodo.org/records/22953038
