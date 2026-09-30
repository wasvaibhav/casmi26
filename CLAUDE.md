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
Pipeline: `python -m casmi.candidates` (3 min) -> `python -m casmi.validate` (~17 min) -> `python -m casmi.predict`.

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

## External data (candidate DB, planned)
- COCONUT CSV lite 09-2026 (CC0): https://coconut.s3.uni-jena.de/prod/downloads/2026-09/coconut_csv_lite-09-2026.zip
- PubChemLite exposomics 2026-09-25 (CC-BY-4.0): https://zenodo.org/records/22953038
