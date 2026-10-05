# Option A plan: climb the leaderboard on the public v29 stack

**Owner:** Vaibhav (see `vaibhavA.md`). **Compute:** 1 GPU (Kaggle T4, account `vaibhavsinghkaira`).
**Goal:** best possible public/private LB rank and medals. **Not prize-eligible**: v29 depends on non-commercial
datasets (see `reference/v29_lb0.415/README.md`). Never make an Option A version the team's prize-relevant final pick
without the team agreeing on it.

## Starting point
- `kaggle_v29/` = private copy of wangpenghua's v29 fusion notebook. **Scored 0.411** on 2026-10-04 (S10 in
  IMPLEMENTATION.md). The public original claims 0.415 (it used private popularity arrays; ours uses the public ones).
- Runtime: ~20 min commit run (12-molecule smoke mode), ~4-5 h scoring rerun on a T4 (~5 GPU hours per test).
- Budget: 30 GPU h/week -> about 5 scored experiments per week.

## Rules for every step
1. One change at a time; one submission per step (team limit is 5/day for both accounts together).
2. Differences below ~0.02 are noise on the public LB (~130 molecules). Do not chase thousandths.
3. Record each step in `IMPLEMENTATION.md` (entry `A<n>`), back up the notebook in `backup/` with its score.
4. Nothing runs without Vaibhav's explicit yes.

## Steps

| Step | Change | Why | Expected | Cost |
|---|---|---|---|---|
| A1 | Reproduce v29 (done) | baseline on our account | 0.411 (done) | 5 GPU h |
| A2 | Add our v3 engine (0.323, different method) as a **third engine** in v29's reciprocal-rank fusion: score = 1/(3+r1) + 0.6/(3+r2) + w3/(3+r3), w3 in {0.3, 0.5} | independent errors fuse well; public fusion of two engines gave +0.014 | +0.00 to +0.01 | 1 day + 5 GPU h |
| A3 | GLACIER/ICEBERG budget: more time and more adducts covered (currently [M+H]+/[M+Na]+ only) | isomer separation is the main loss (~98% of DB errors) | +0.00 to +0.01 | 5 GPU h |
| A4 | Replace engine 2's ranker with our ranker v2 (from Option B step B1) once it exists | better class-2 ordering | +0.00 to +0.02 | 1 day + 5 GPU h |
| A5 | Seed-average the LightGBM rankers inside both engines | public evidence: a single seed draw moves ~0.017 | stability, +0.00 to +0.01 | 5 GPU h |

**Realistic ceiling:** ~0.42-0.45 (top-10 cut is ~0.423, rank 1 is 0.471). Chance of rank 1: ~5-10%.

## How to run a step (Vaibhav's laptop, Kaggle CLI allowed by `.claude/settings.local.json`)
```
kaggle kernels push -p kaggle_v29
kaggle kernels status vaibhavsinghkaira/casmi26-v29-public
kaggle competitions submit -c enveda-CASMI26-molecule-id-mass-spectra -k vaibhavsinghkaira/casmi26-v29-public -f submission.csv -v <version> -m "A<n>: <change>"
kaggle competitions submissions -c enveda-CASMI26-molecule-id-mass-spectra
```
