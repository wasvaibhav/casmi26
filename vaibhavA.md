# vaibhavA: Vaibhav's account runs Option A

| | |
|---|---|
| Person | Vaibhav (team leader) |
| Kaggle account | `vaibhavsinghkaira` |
| Compute | 1 GPU: Kaggle T4 (30 GPU h/week); laptop RTX 4050 for light local work |
| Runs | **Option A**: leaderboard climb on the public v29 stack -> `OptionAplan.md` |
| Prize-eligible? | **No** (v29 uses non-commercial datasets); for rank and medals |
| Notebook | `kaggle_v29/` -> v1 on `vaibhavsinghkaira/casmi26-v29-public` (0.411); from A2 on `busypersonn/casmi26-v29-a2` (Vipin's GPU, user's call 2026-10-07: Vaibhav had 4.8 h left) |
| Best so far | v29 reproduction **0.411** (2026-10-04); our own v3 **0.323** |

## Setup (already done on this laptop)
- Kaggle CLI logged in (`~/.kaggle/credentials.json`); competition rules accepted.
- `.claude/settings.local.json` allows only: `kaggle kernels push/status/output`, `kaggle competitions submit/submissions`.
- Repo: `C:\Users\acer\Desktop\casmi26` (private GitHub `wasvaibhav/casmi26`; push after every step).

## Workflow per step
1. Propose the change (OptionAplan.md step) -> Vaibhav says yes.
2. Edit the notebook in `kaggle_v29/`, `kaggle kernels push -p kaggle_v29`, wait for COMPLETE (~20 min).
3. Submit (uses 1 of the **team's** 5 daily submissions), wait ~4-5 h for the score.
4. Record: `IMPLEMENTATION.md` entry `A<n>`, `backup/` folder + `backup.md` row.

## Coordination with Vipin (vipinB.md)
- Submissions are shared: **5 per day for the whole team**. Default split: Option A max 2/day, Option B max 3/day.
- Final picks (2 per team): agree together. Keep at least one **prize-eligible** (Option B) final pick.
- Share code only inside the team (Kaggle forbids private sharing outside it).

**Account rule (user, 2026-10-09):** prize-eligible models (our own code + commercially usable data: v3, B-line) run
AND are submitted on Vipin's account `busypersonn`; ranking-only models (V18, E1, E1.x, anything with
non-commercial data) run AND are submitted on Vaibhav's account `vaibhavsinghkaira`.
