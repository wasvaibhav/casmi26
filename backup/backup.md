# Backups

One folder per scored version: the exact `casmi/` code, Kaggle notebook, `requirements.txt` and the
`submission.csv` that notebook produced on Kaggle. Restore a version by copying its `casmi/` over the repo's.

Score = Kaggle **public leaderboard** MRR@25 (higher is better; one molecule ~ 0.0025, noise ~ +-0.02).
CV = local `python -m casmi.validate` on 250 enveda-np-examples molecules (p1 library / p2 database / p3 novel);
CV is optimistic and does not track the LB well, the LB score is the one that counts.

Rules from the user. NOW (2026-10-03, after v3 = 0.323): submit to Kaggle AND push to GitHub only when a version
scores / is projected to score **0.450+**. Earlier rule (done with v3): push after 0.300+ on the LB, and
submit to Kaggle only when a version is expected to score **above 0.300**. Expected LB is estimated from CV
(no-popularity configs only): v1B p2 0.524 -> 0.225, v2 p2 0.565 -> 0.250, so submit at CV p2 >= ~0.65 with p1 >= ~0.85.

| # | Backup folder | Date (UTC) | What it is | CV p1 / p2 / p3 | LB score | Kaggle notebook |
|---|---|---|---|---|---|---|
| 1 | `v0_lb0.163` | 2026-09-30 | identity library search, then DB candidates by popularity | 0.919 / 0.635 / 0.036 | **0.163** | casmi26-submit v1 |
| 2 | `v1A_lb0.221` | 2026-10-02 | analog propagation + gated library (0.75) + 0.05 frag + 0.05 popularity | 0.928 / 0.795 / 0.036 | **0.221** | casmi26-submit v2 |
| 3 | `v1B_lb0.225` | 2026-10-02 | analog propagation + gated library (0.75), no frag, no popularity (env `CASMI_WEIGHTS='{"w_frag": 0, "mu": 0}'`) | 0.853 / 0.524 / 0.045 | **0.225** | casmi26-submit-b v1 |
| 4 | `v2_lb0.250` | 2026-10-02 | v1B + spectrum->fingerprint MLP (8 epochs, all data; `fp_model.pt` included) + 0.02 frag | 0.857 / 0.565 / 0.048 | **0.250** | casmi26-submit v3 |
| 5 | `v3_lb0.323` | 2026-10-03 | LightGBM ranker (no lib/pop features) + 10x library gated at 0.75 + 4 analog + 4 fingerprint (4096-wide fp model, all data); `fp_model.pt` + `ranker.txt` included | 0.872 / 0.657 / 0.028 | **0.323** (best) | casmi26-submit v4 |
