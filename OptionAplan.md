# Option A plan: climb the leaderboard on the best public notebook

**Base:** V18 Sovereign Zenith, public LB **0.425** (`reference/pub_enveda-casmi-2026-v18-sovereign-zenith/`; diff
against v29 in `reference/PUBLIC_NOTEBOOKS.md`). **Not prize-eligible** (non-commercial datasets): this line is for
leaderboard rank and medals. Rules for every change: `codeimple.md`.

History: v29 copy 0.411 (S10), v29 + our v3 as third engine 0.403 (A2, dropped). Leaderboard 2026-10-07: 1st 0.481,
3rd 0.452, 10th 0.441.

## Experiment queue (one change per submission, keep the best)
Evidence column: **measured** = someone scored it on the LB; **hypothesis** = reasoned, not yet measured.

| Step | Change on top of V18 | Evidence | Expected | Cost |
|---|---|---|---|---|
| A0 | Run V18 unchanged on our account | measured 0.425 | ~0.42-0.425 | 30 min GPU + 1 submission |
| A1 | Own popularity arrays from PubChem (public domain: substances per compound, PubMed papers), same file format as `dmitriigluzdov/casmi26-pubchem-popularity-prior` | v29 with its author's own arrays 0.415, with the public ones 0.411 (inside noise) | +0.000 to +0.005 | 1-2 days data prep; also used by Option B |
| A2 | Promotion thresholds: looser (S > 5.5 or margin > 200) and tighter (S > 6.5 or margin > 300) | promotion itself measured >= +0.024; its thresholds never tuned | +0.000 to +0.008 | 2 submissions |
| A3 | PubChem proposals that are not promoted: place them by their score against the base list instead of fixed slots 2/4/6... | same principle as the promotion (codeimple rule 16); not measured in V18 | +0.000 to +0.010 | 1 day + 1 submission |
| A4 | Our own isomer model (trained on train.parquet only) next to GLACIER in the final same-formula re-rank | hypothesis: most errors are isomers; ICEBERG gave +0.013 in v29's history | +0.01 to +0.03 if it works | 1-2 weeks + ~10 GPU h |

**Honest ceiling:** A0-A3 bring ~0.43. Top 10 (~0.44) and above need A4 to work clearly; top 1 (0.481 today, higher
later) needs +0.06 over V18, which no public experiment has shown. A4 is shared with Option B (B5).

## How a step runs
1. Edit a copy of the V18 notebook (one change), keep `codeimple.md` section 1 (health lines, counts).
2. Push, wait for the commit run (~30 min), download only the log, check section 2 of `codeimple.md`.
3. Submit with the expected score in the message; record A<n> in `IMPLEMENTATION.md`, backup row in `backup.md`.
4. Nothing runs without the owner's yes. Pushing V18-based code from this laptop was blocked by the permission
   check on 2026-10-07: either the user runs Copy & Edit on Kaggle and pastes the changed cell, or adds a permission
   rule that allows the push.
