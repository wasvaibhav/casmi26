# Reference: public notebook "casmi26 v29 fusion pop glmh" (public LB 0.415)

Pulled 2026-10-04 with `kaggle kernels pull wangpenghua/casmi26-v29-fusion-pop-glmh -m`, for study only.
Author: wang penghua (Kaggle), building on Ahmed Berat Özer (engine 1), Seyit Kaan Gunes (fusion recipe),
prvsiyan (engine 2 models), megayak (ranker rows), Dmitrii Gluzdov (popularity arrays), Coley lab ms-pred
(ICEBERG/GLACIER). Public Kaggle notebooks are Apache-2.0; credit the authors if anything is reused.

## Files
- `casmi26-v29-fusion-pop-glmh.ipynb`, `kernel-metadata.json`: as pulled.
- `cell_01.py` ... `cell_10.py`: the notebook's code cells, unchanged. `original_notes.md`: its markdown.

| Cell | What it does |
|---|---|
| 01 | setup: datasets, RDKit wheel, popularity-prior parameters, manifest checks |
| 02 | smoke switch: commit run = 12 molecules, scoring rerun = everything |
| 03 | engine 2 (two rankers + BIO + AFIX, prvsiyan/seyitkaangunes) in a subprocess |
| 04 | PubChem-only channel (105M structures) + popularity prior |
| 05-06 | engine 1 (Ahmed's v4n): imports the engine **code shipped inside his datasets** (not in this notebook) |
| 07 | base candidate lists + pool popularity re-rank |
| 08 | ICEBERG + GLACIER re-scoring of same-formula isomers |
| 09 | gated PubChem merge (slots 2/4/6/8/10 or 4/8/12/16/20) |
| 10 | weighted reciprocal-rank fusion of both engines (1/(3+r1) + 0.6/(3+r2)) + final simulator re-rank |

Runtime: ~4-5 h on a T4 for the scoring rerun (GPU required). P100 is retired on Kaggle.

## Datasets and licenses (checked 2026-10-04 with `kaggle datasets metadata`)
| Dataset | License | Prize-eligible? |
|---|---|---|
| ahmedberatozer/casmi26-{v2-pool, v3-models, v4b-models, fpnet-full1, pubchem-tier, iceberg, glacier} | other (non-commercial) | no |
| dmitriigluzdov/casmi26-pubchem-popularity-prior | other | no / unclear |
| prvsiyan/chebi-lipidmaps-casmi26 | CC-BY-NC-SA-4.0 | no |
| prvsiyan/casmi26-fp-models-v2, prvsiyan/casmi26-ranker-features, megayak/casmi26-simulated-ranker-rows | CC0-1.0 | yes |
| prvsiyan/coconut-casmi26-candidates | CC-BY-4.0 | yes |

Host (welcome post 741359): solutions built on data/tools that cannot be commercially licensed are **not eligible to
win** and may be disqualified. Host (744338): MassSpecGym and GLACIER are allowed. Host (742265): open models
trained on train.parquet are fine. NIST and anything trained on it is banned (744470); ms-pred's NIST-trained
ICEBERG weights are therefore banned, its MassSpecGym-trained ICEBERG/GLACIER weights are allowed.

=> This stack is a **leaderboard / medal** route, not a prize route, unless the non-commercial parts are replaced.
