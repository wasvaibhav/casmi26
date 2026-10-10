# Backups

One folder per scored version: the exact `casmi/` code, Kaggle notebook, `requirements.txt` and the
`submission.csv` that notebook produced on Kaggle. Restore a version by copying its `casmi/` over the repo's.

Score = Kaggle **public leaderboard** MRR@25 (higher is better; one molecule ~ 0.0025, noise ~ +-0.02).
CV = local `python -m casmi.validate` on 250 enveda-np-examples molecules (p1 library / p2 database / p3 novel);
CV is optimistic and does not track the LB well, the LB score is the one that counts.

Rules from the user (current, 2026-10-03):
- Nothing runs without the user's explicit yes (training, uploads, Kaggle runs/submissions, installs, closing apps).
- One Kaggle submission is allowed after each roadmap step (GOAL_450_PROMPT.md) to measure it.
- GitHub: commit and push after every step (user, 2026-10-09; replaces the old 'push only at 0.450+' rule).
- Docs (this file, CLAUDE.md) are updated after every step.
History: push after 0.300+ was met by v3 (0.323) and pushed. CV -> LB calibration (no-popularity configs):
v1B p2 0.524 -> 0.225, v2 p2 0.565 -> 0.250, v3 p2 0.657 -> 0.323 (slope ~0.75 LB per CV p2).

| # | Backup folder | Date (UTC) | What it is | CV p1 / p2 / p3 | LB score | Kaggle notebook |
|---|---|---|---|---|---|---|
| 1 | `v0_lb0.163` | 2026-09-30 | identity library search, then DB candidates by popularity | 0.919 / 0.635 / 0.036 | **0.163** | casmi26-submit v1 |
| 2 | `v1A_lb0.221` | 2026-10-02 | analog propagation + gated library (0.75) + 0.05 frag + 0.05 popularity | 0.928 / 0.795 / 0.036 | **0.221** | casmi26-submit v2 |
| 3 | `v1B_lb0.225` | 2026-10-02 | analog propagation + gated library (0.75), no frag, no popularity (env `CASMI_WEIGHTS='{"w_frag": 0, "mu": 0}'`) | 0.853 / 0.524 / 0.045 | **0.225** | casmi26-submit-b v1 |
| 4 | `v2_lb0.250` | 2026-10-02 | v1B + spectrum->fingerprint MLP (8 epochs, all data; `fp_model.pt` included) + 0.02 frag | 0.857 / 0.565 / 0.048 | **0.250** | casmi26-submit v3 |
| 5 | `v3_lb0.323` | 2026-10-03 | LightGBM ranker (no lib/pop features) + 10x library gated at 0.75 + 4 analog + 4 fingerprint (4096-wide fp model, all data); `fp_model.pt` + `ranker.txt` included | 0.872 / 0.657 / 0.028 | **0.323** | casmi26-submit v4 |
| 6 | `kaggle_v29/` (repo folder) | 2026-10-04 | unchanged public v29 fusion notebook (wangpenghua), our private copy; non-commercial datasets -> **not prize-eligible** | not CV-able | 0.411 | casmi26-v29-public v1 |
| 7 | git commit `A2: v3 as third engine` (kaggle_v29/) | 2026-10-07 | v29 + our v3 as a third fusion engine (W3 0.3); worse, do not pick | not CV-able | 0.403 | busypersonn/casmi26-v29-a2 v1 |
| 8 | `reference/pub_enveda-casmi-2026-v18-sovereign-zenith/` | 2026-10-07 | public V18 Sovereign Zenith, unchanged; not prize-eligible | not CV-able | 0.425 | casmi26-v18 v1 |
| 9 | `kaggle_v18/variants.py e1` | 2026-10-08 | V18 + looser promotion (S > 5.5, pop >= 4, margin > 150); not prize-eligible | not CV-able | **0.439** (best LB) | casmi26-v18-e1 v1 |
| 10 | `kaggle_v18/variants.py e2` | 2026-10-08 | V18 + tighter promotion (S > 6.5, pop >= 6, margin > 400); not prize-eligible | not CV-able | 0.430 | casmi26-v18-e2 v1 |
| 11 | `kaggle_v18/variants.py e3` | 2026-10-08 | V18 + non-promoted PubChem always in slots 2/4/6/8/10; not prize-eligible | not CV-able | 0.426 | casmi26-v18-e3 v1 |
| 12 | `kaggle_v18/variants.py e1-1` | 2026-10-08 | E1.1: V18 + promotion looser than E1 (S > 5.0, pop >= 3, margin > 100); not prize-eligible | not CV-able | 0.433 | casmi26-v18-e1-1 v1 |
| 13 | git `B2: submission package` (kaggle_b2/make.py submit) | 2026-10-08 | own pipeline: ranker v2 (5 seeds) + lib10 gate 0.9 + 4 analog + 4 fp; prize-eligible; worse than v3 | 0.690 / 0.694 / - | 0.305 | busypersonn/casmi26-b2-submit v1 |
| 14 | `kaggle_v18/variants.py e1-2` | 2026-10-09 | E1 + pool popularity mu 0.15 -> 0.25; not prize-eligible | not CV-able | 0.425 | casmi26-v18-e1-2 v1 |
| 15 | `kaggle_v18/variants.py e1-3` | 2026-10-09 | E1 + engine-2 fusion weight 0.6 -> 0.8; not prize-eligible | not CV-able | 0.431 | casmi26-v18-e1-3 v1 |
| 16 | `kaggle_v18/variants.py e1-4` | 2026-10-09 | E1 + PubChem shortlist POP_UNION 200 -> 500 (ran on busypersonn); not prize-eligible | not CV-able | 0.439 | busypersonn/casmi26-v18-e1-4 v1 |
| 17 | `kaggle_b2/make.py b3-mu025` | 2026-10-10 | v3 + own PubChem popularity mu 0.25 (prize-eligible) | 0.903 / 0.729 (inflated) | **0.348** (best prize-safe) | busypersonn/casmi26-b3-mu025 v1 |
| 18 | `kaggle_b2/make.py b3-mu10` | 2026-10-10 | v3 + own PubChem popularity mu 1.0 (prize-eligible) | 0.942 / 0.852 (inflated) | 0.314 | busypersonn/casmi26-b3-mu10 v1 |
| 19 | `kaggle_b2/make.py b3-1` | 2026-10-10 | B3.1: mu 1.0 + keep PubChemLite-only (prize-eligible) | - | 0.316 | busypersonn/casmi26-b3-1 v1 |
| 20 | `kaggle_v18/variants.py e1-5` / `e1-6` | 2026-10-10 | E1 + ALPHA 0.45 / E1 + POOLPOP_MU 0.08; not prize-eligible | not CV-able | 0.428 / 0.434 | busypersonn/casmi26-v18-e1-5, -e1-6 v1 |
