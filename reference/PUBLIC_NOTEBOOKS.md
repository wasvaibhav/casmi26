# Best public notebook (0.425) vs v29 (0.415), 2026-10-07

Pulled with `kaggle kernels pull <ref> -m` into `reference/pub_*/` (public Kaggle code = Apache-2.0). Public scores
read from the competition's Code tab, sorted by public score.

| Public score | Notebook |
|---|---|
| **0.425** (best public) | `bobthebot369/enveda-casmi-2026-v18-sovereign-zenith` (89 votes); `goodjane/chem-v3-1` and `nursrijan/...-w-sovereign-zenith` are byte-identical copies |
| 0.415 | `wangpenghua/casmi26-v29-fusion-pop-glmh` = our `kaggle_v29/` (we got 0.411) |

Private leaderboard top on the same day: 0.481, 0.466, 0.452; 10th 0.441. No public notebook is above 0.425, so
nothing public explains those teams.

## V18 (0.425) vs v29 (0.415): the exact code difference
V18 is v29 cell for cell (it builds on Sutee's `lszlst/casmi26-b4xx` "CLAW" experiments). Cells 1-3 and 5-7 are
identical. Changed:

1. **PubChem promotion (cell 9), the real gain.** In v29 a PubChem-only proposal can only be *interleaved* into
   slots 2/4/6/8/10 (or 4/8/12/16/20), so it can never be rank 1. V18 puts the best PubChem proposal at **rank 1**
   when it is a confident outlier: `S > 6.0 and popularity >= 5.0` (S = z-scored fingerprint fit + 0.25 x popularity)
   **or** `rel > 250` (fit margin over the best pool candidate); otherwise the v29 merge is unchanged. Author's
   evidence: worth >= +0.024 (b416 0.417 with promotion vs 0.393 without, both runs with ICEBERG broken).
2. **ICEBERG off, GLACIER only (cells 8 and 10).** `BASE_ICE = False` (base list) and `CELL19_ICE = False` (final
   fused list). Author: ICEBERG + GLACIER 0.402 vs GLACIER only 0.417. v29's own notes measured the opposite
   (ICEBERG off = -0.013). Both are single submissions on ~130 molecules, so this knob is inside the noise.
3. **cp313 wheel fix (cell 8).** On the current Kaggle image (Python 3.13) the ICEBERG package's bundled
   rdkit-2025.3.6 wheel (cp312) is rejected, and v29 then *silently* skips ICEBERG and GLACIER ("ICE FAILED ->
   ranker order kept"). V18 installs a cp313 build of the same rdkit (`eveliaveldrine/rdkit-wheels`) and logs stage
   health. Our `kaggle_v29/` pins v29's Docker image (Python 3.12), so ICEBERG ran fine for us (A2 log: "ICE
   reordered 11").
4. **DreaMS tail fill (cell 10).** Molecules with fewer than 25 candidates get extra structures from hengck23's
   DreaMS natural-product list (same mass +-10 ppm). Ranks above 10 are worth < 0.1 each: tiny effect.
5. **Cell 4:** 4 lines so the PubChem worker also returns `S` and `top_pop` for rule 1.

New inputs: `hengck23/hengck23-dreams-enveda-casmi26` (MIT), `eveliaveldrine/rdkit-wheels`. Still uses Ahmed's
non-commercial datasets, so **not prize-eligible**, like v29. Code checked: reads only competition files and attached
datasets, internet off, no fixed predictions.

## The lesson
The +0.010 comes almost entirely from one fact: **answers that exist only in PubChem were never allowed to be
rank 1**, and promotion fixes that. The simulator (ICEBERG/GLACIER) changes are noise-level.

Our own pipeline (v3, 0.323) **drops PubChem-only structures completely** (`DROP_PCL_ONLY=True`), so it cannot get
any of these answers. That is the first thing to fix in our own work (OptionBplan.md, B3-B4).
