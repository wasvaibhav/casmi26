# Licensing notice

**MIT (see `LICENSE`)** covers our own work: `casmi/`, `tests/`, `kaggle/`, `kaggle_train/`, `kaggle_v18/variants.py`,
the code copies in `backup/`, and the docs. MIT is the competition's winner license (Rules 2.5).

**Not ours, keep their license and credit:**
| Path | Source | License |
|---|---|---|
| `reference/v29_lb0.415/`, `reference/pub_*/` | public Kaggle notebooks (wangpenghua, bobthebot369 and others named in each notebook) | Apache-2.0 (public Kaggle code) |
| `kaggle_v29/` | wangpenghua's v29 notebook with our A2 changes | Apache-2.0 for the original parts |

These notebooks depend on Kaggle datasets with their own licenses, several "other (non-commercial)"
(see `reference/PUBLIC_NOTEBOOKS.md`); nothing built on them is prize-eligible.

**Not in this repository:** the competition data (Enveda, CC BY-NC 4.0, competition use only, never shared),
external data (COCONUT CC0, PubChemLite CC-BY) and trained model files. They live in `data/` (git-ignored).

**Dependencies** (all OSI-approved, commercial use allowed): RDKit BSD-3, pandas BSD-3, numpy BSD, pyarrow Apache-2.0,
ms_entropy Apache-2.0, LightGBM MIT, PyTorch BSD-3.
