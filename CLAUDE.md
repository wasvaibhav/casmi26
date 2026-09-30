# CASMI 2026 (Kaggle: enveda-CASMI26-molecule-id-mass-spectra)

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
| Phase | State | CV MRR@25 |
|---|---|---|
| 0 setup + metric | done | - |
| 1 validation split | todo (needs data) | - |
| 2 baseline submission | adduct math, library search, candidate DB done; fusion + submission todo | - |

Candidate DB (`python -m casmi.candidates`, 20 s): 842k structures 100-1,300 Da without train
(470k COCONUT, 446k PubChemLite). Quercetin mass -> 78 candidates in 10 ppm; PubMed count alone ranks it 1st.
Rebuild after train.parquet arrives so train structures are included.

## External data (candidate DB, planned)
- COCONUT CSV lite 09-2026 (CC0): https://coconut.s3.uni-jena.de/prod/downloads/2026-09/coconut_csv_lite-09-2026.zip
- PubChemLite exposomics 2026-09-25 (CC-BY-4.0): https://zenodo.org/records/22953038
