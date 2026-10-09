# CASMI 2026 (Kaggle: enveda-CASMI26-molecule-id-mass-spectra)

Predict 2D structures (SMILES) of natural-product-like molecules from LC-MS/MS spectra.
Deadlines: team merge / entry Dec 7 2026, final submission Dec 14 2026 (23:59 UTC).
**Full history of every step, grid and result: IMPLEMENTATION.md. Scored backups: backup/backup.md.**
**Code rules learned from mistakes (read before writing a notebook cell): codeimple.md.**
**Account rule (user, 2026-10-09):** prize-eligible models (our own code + commercially usable data: v3, B-line) run
AND are submitted on Vipin's account `busypersonn`; ranking-only models (V18, E1, E1.x, anything with
non-commercial data) run AND are submitted on Vaibhav's account `vaibhavsinghkaira`.

## USER RULES (current) -- follow exactly
- Do nothing without the user's explicit yes: training runs, uploads, Kaggle notebooks/submissions, installs, closing
  their apps. Read-only checks (RAM, status, logs) are fine. Propose the next step and wait.
- One Kaggle submission is allowed after each roadmap step (GOAL_450_PROMPT.md), to measure it.
- GitHub: commit and push after every step (user, 2026-10-09; replaces the old 'push only at 0.450+' rule).
- After every step: append an entry to IMPLEMENTATION.md, update backup/backup.md; backup + zip every scored version.
- Everything runs on the user's laptop; using Kaggle for training needs their yes first.
- Never permanently delete files; give the user the command instead.

## RESUME HERE
Best LB: E1 = 0.439 (V18 + looser promotion, not prize-eligible). Best own/prize-eligible: v3 = 0.323. Goal 0.450+.
Open decision for the user: base = our prize-safe pipeline vs the public 0.415 stack (reference/v29_lb0.415, not
prize-eligible). Step S7 ranker v2 is coded but not run (laptop RAM ~1.8 GB free; Kaggle notebook kaggle_train/ ready):
1. `python -m casmi.fingerprint train --epochs=12 --hidden=4096 --exclude=data/processed/rk2_structs.npy --out=data/processed/fp_model_rk2.pt`
2. `python -m casmi.ranker table` (re-run until all 32 chunks exist; `--part=i/n` for parallel workers), once more for the table
3. `python -m casmi.ranker fit`, then `python -m casmi.validate --rebuild --grid=v2rk --model=data/processed/fp_model_rk2.pt`
Kaggle variant: copy casmi\*.py to data\kaggle\assets, `kaggle datasets version -p data\kaggle\assets -m "msg"`,
`kaggle kernels push -p kaggle_train`; results in its out/ folder.

## Metric (casmi/metric.py mirrors the official notebook)
- MRR@25 per molecule_id; up to 25 SMILES, `;`-separated, best first.
- Match = tautomer-canonical InChIKey14 (RDKit 2026.03.3); dedupe candidates with `casmi.metric.ik14`.
- Rejected if: missing columns, empty, nulls, duplicate molecule_id, >25 guesses.

## Data (data/raw/, gitignored; CC BY-NC, never commit or share)
- train.parquet: ~2.5M spectra / ~275k structures, 11 libraries (`ingest_lib`); label `normalized_smiles`.
  It has **no spectrum_id** column.
- test.parquet: the visible file is train examples; the hidden test (~400 molecules, timsTOF, 157-1,159 Da) replaces it.
- Predict per molecule_id (1-16 spectra). Closest domain: `enveda-np-examples`. Use `collision_energy_ev`.
- Hidden classes: 1 in libraries (~16%), 2 in PubChem/COCONUT, 3 novel.

## Kaggle (user vaibhavsinghkaira, CLI auth: ~/.kaggle/credentials.json)
- Code competition: notebook only, internet off, <= 9 h, T4 (P100 retired), submission.csv. 5 subs/day, 2 finals.
- Allowed external data: free + public. NIST (and anything trained on it) banned. Non-commercial inputs make a
  solution prize-ineligible. MassSpecGym / GLACIER / open models trained on train.parquet allowed.
- Private dataset `casmi26-assets` = data/kaggle/assets (casmi/*.py flat, candidates.parquet, fp_model.pt,
  ranker.txt, ms_entropy wheels); RDKit wheel from `metric/rdkit-2026-3-3-wheel`.
- Submission notebook `kaggle/` (casmi26-submit): `kaggle kernels push -p kaggle`, poll
  `kaggle kernels status vaibhavsinghkaira/casmi26-submit`, then `kaggle competitions submit -c
  enveda-CASMI26-molecule-id-mass-spectra -k vaibhavsinghkaira/casmi26-submit -f submission.csv -v <n> -m "msg"`.
- Training notebook `kaggle_train/` (casmi26-train, GPU): ranker v2 end to end + CV.

## Repo map
| Path | What |
|---|---|
| casmi/metric.py | official metric mirror, `ik14` |
| casmi/spectra.py | adduct shifts, neutral mass |
| casmi/candidates.py | candidate DB (train + COCONUT + PubChemLite), mass lookup |
| casmi/library.py | Flash-entropy identity search, streaming reader |
| casmi/analog.py | analog propagation (shift-tolerant reps, sim^3 x Tanimoto) |
| casmi/frag.py | MetFrag-lite fragmentation score |
| casmi/fingerprint.py | spectrum -> fingerprint MLP (prep, GPU-resident training, predict) |
| casmi/ranker.py | LightGBM ranker v2 (simulation queries, resumable table, 5 seeds) |
| casmi/predict.py | feature table, weighted score, submission (`WEIGHTS`, `FP_MODELS`, `RANKER_MODELS`) |
| casmi/validate.py | CV harness, `--grid=linear|fp|v3|v2rk` |
| kaggle/, kaggle_train/ | submission and training notebooks |
| reference/v29_lb0.415/ | public 0.415 notebook, for study (licenses in its README) |
| backup/ | every scored version (+ backup.md) |

## Commands (Windows, from the repo root)
```
py -3.11 -m venv .venv && .venv\Scripts\python -m pip install -r requirements.txt
for %t in (metric spectra library candidates predict frag fingerprint ranker) do .venv\Scripts\python -m tests.test_%t
.venv\Scripts\python -m casmi.candidates                     # candidate DB (3 min)
.venv\Scripts\python -m casmi.validate --grid=v3 --model=data/processed/fp_model_rk.pt --ranker=data/processed/ranker_drop-lib-max_lib-pop-r_pop.txt
.venv\Scripts\python -m casmi.predict                        # local submission.csv (~10 min)
```
Weights: `casmi/predict.py:WEIGHTS`; override with env `CASMI_WEIGHTS='{"mu": 0}'`.

## Working rules
- CV splits by structure; models used for CV features must be trained without the CV structures.
- One big job at a time on the laptop (~4 GB free at best); background jobs die at ~30 min, keep long jobs resumable.
- Every non-trivial function gets one runnable check. Never report an uncomputed score.
