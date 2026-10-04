# CASMI26 | v29 — Two-Engine Fusion + Popularity Priors + GLACIER on [M+H]+ · public LB 0.415

This notebook identifies natural products from their LC-MS/MS spectra for the [Enveda CASMI 2026](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra) competition. For each test molecule it returns 25 ranked structures. The score is MRR@25 on the tautomer-canonical InChIKey-14.

It combines two independent candidate engines with physics-based spectrum simulators, and adds three small changes on top of the public fusion recipe. Each step below was measured on the public leaderboard.

## How it works

```
test spectra ─┬─► Engine 1: Ahmed Berat Özer's v4n (FPNet fingerprints, 711k pool, class-3 generation, LightGBM ranker)
              │        └─► + pool popularity re-rank (log PubChem substances + papers)
              ├─► PubChem-only channel (105M structures) + popularity prior ─► gated merge into Engine 1's list
              ├─► Engine 2: two-ranker engine (prvsiyan fingerprint models, COCONUT + ChEBI/LIPID MAPS, MetFrag-lite)
              │
              ├─► ICEBERG + GLACIER spectrum simulators re-rank same-formula candidates (GLACIER on [M+H]+ only)
              └─► weighted reciprocal-rank fusion of both engines ─► simulator re-rank of the fused list ─► top 25
```

## Leaderboard history

| Step | Public LB |
|---|---|
| Ahmed's public v4g pipeline | 0.366 |
| + PubChem popularity prior in the PubChem-only list | 0.370 |
| + popularity re-rank of the main candidate list | 0.380 |
| newer v4i base + GLACIER + deeper PubChem search | 0.384 |
| GLACIER restricted to [M+H]+ spectra | 0.390 |
| v4n base + second engine + reciprocal-rank fusion (Seyit Kaan Gunes's public recipe, 0.399 on its own) | 0.413 |
| **v29: everything above** | **0.415** |

## What did not help (measured on the public LB)

| Change | Effect |
|---|---|
| Switching ICEBERG off for the main list | −0.013 |
| Doubling the ICEBERG weight | −0.002 |
| Adding the `fpnet_full1` model as in v4m | −0.002 |
| A much wider class-3 structure generator | −0.024 |
| A learned router that puts PubChem candidates first | −0.069 |

Local validation on the 250 `enveda-np-examples` repeatedly disagreed with the leaderboard. Those molecules are well known and have many public spectra, so they are much easier than the hidden test.

## Credits

This notebook stands on other people's public work. Please upvote them.

| Part | Author |
|---|---|
| Main engine, candidate pool, models, PubChem tier, ICEBERG/GLACIER packaging | [Ahmed Berat Özer](https://www.kaggle.com/ahmedberatozer) |
| Second engine and the fusion recipe | [Seyit Kaan Gunes](https://www.kaggle.com/seyitkaangunes) |
| Fingerprint models, ranker features, COCONUT and ChEBI/LIPID MAPS candidates | [prvsiyan](https://www.kaggle.com/prvsiyan) |
| Simulated ranker training rows | [megayak](https://www.kaggle.com/megayak) |
| Public PubChem popularity arrays used by this version | [Dmitrii Gluzdov](https://www.kaggle.com/dmitriigluzdov) |
| ICEBERG and GLACIER models | [ms-pred](https://github.com/coleygroup/ms-pred), Coley lab, MIT licence |

## How to run

1. Copy the notebook. Keep the attached datasets, a **T4 GPU** and **Internet off**.
2. **Save Version** runs a 12-molecule smoke test on the placeholder test file, which takes about 20 minutes.
3. **Submit** reruns everything on the hidden test, which takes about 4–5 hours on Kaggle.

The scored version used private popularity arrays built from PubChem. This copy points to Dmitrii Gluzdov's public dataset instead. It has the same file names and gave equivalent rankings in our local check, so everyone can run it.


## 1. Setup

Locates every dataset, installs the competition's RDKit wheel, sets the popularity-prior parameters for the PubChem channel (`POP_LAM = 0.25`, `POP_UNION = 200`) and checks the v4b model files against their manifest.


## 2. Commit switch

When the visible placeholder test is detected, the notebook runs only 12 molecules with a short ICEBERG budget, so saving a version is quick. The scoring rerun on the hidden test runs everything. Nothing else depends on this switch.


## 3. Engine 2: two-ranker engine (BIO + AFIX)

This engine runs first in its own process, while GPU memory is still empty. It writes a top-40 list per molecule with tautomer-canonical InChIKey-14 keys.

- **Candidates** come from COCONUT, ChEBI/LIPID MAPS (BIO) and the training structures.
- **Evidence** comes from library matching (including adduct-shifted matches), analog propagation, prvsiyan's fingerprint models and MetFrag-lite fragment matching.
- **Ranking** blends two gradient-boosted rankers.


## 4. PubChem-only channel with a popularity prior

This channel searches about 105 million PubChem structures that are not in the main candidate pool. Its score combines the spectrum fit with how well documented a structure is.

$$\text{score} = z(f\cdot z) + 0.25\,\big(\log(1+\#\text{PubChem substances}) + \log(1+\#\text{PubMed papers})\big)$$

The 200 most documented structures in the mass window are always added to the shortlist. A gate later decides how many PubChem candidates enter the final list. This prior added +0.004 on the leaderboard.


## 5. Engine 1: Ahmed Berat Özer's v4n

This step builds the spectral library from `train.parquet` and links the precomputed candidate pool: training structures plus COCONUT, about 711k in total. The pool comes with FPNet fingerprints and fragment tables.


## 6. Main candidate lists + pool popularity re-rank

For each molecule, v4n scores candidates with FPNet fingerprints, its feature families and a 4-booster LightGBM ranker, and keeps the top 60. The list is then re-ranked by

$$z(\text{ranker score}) + 0.15\,\big(\log(1+\#\text{substances}) + \log(1+\#\text{papers})\big)$$

Only pool structures are re-ranked. Generated (novel) candidates keep their positions and form their own simulator groups. This step added +0.010 on the leaderboard.


## 7. ICEBERG + GLACIER spectrum simulators

Both models predict each candidate's spectrum and compare it with the measured one. Candidates with the same molecular formula are then re-ranked by

$$z(\text{score}) + 1.0\,z(\text{ICEBERG}) + 1.0\,z(\text{GLACIER})$$

Most wrong answers share the right answer's formula, so this is where isomers get separated.

- Second-engine candidates join the simulator input, so they are scored too.
- **GLACIER uses [M+H]+ spectra only.** Restricting it this way added +0.006 on the leaderboard.


## 8. Gated PubChem merge

PubChem-only candidates enter the main list only when there is no strong library match (`lib_max < 0.9`). When the PubChem fingerprint fit beats the best pool candidate by a wide margin, they take slots 2, 4, 6, 8 and 10. Otherwise they take slots 4, 8, 12, 16 and 20.


## 9. Two-engine fusion + final simulator re-rank

The two lists are combined by weighted reciprocal-rank fusion. A candidate's score is $\frac{1}{3 + r_{\text{main}}} + \frac{0.6}{3 + r_{\text{engine 2}}}$, and the top 40 are kept. ICEBERG and GLACIER then re-rank same-formula groups of the fused list one last time, and the top 25 become the submission.


## Notes

- **Licences.** Ahmed Berat Özer's datasets are published under "Other (non-commercial)". If you aim for a prize, check the host's eligibility answer first. ICEBERG, GLACIER (ms-pred) and RDKit are MIT or BSD licensed.
- **Runtime.** The full hidden-test run stays well inside Kaggle's 9-hour limit on a T4.
- **Output.** `submission.csv` with up to 25 SMILES per molecule, separated by `;`.

Good luck, and please credit the authors above if you build on this.
