# vipinB: Vipin's account runs Option B (V29 architecture, clean parts)

| | |
|---|---|
| Person | Vipin (teammate) |
| Kaggle account | `busypersonn` |
| Compute | 2 GPUs: Kaggle "GPU T4 x2" accelerator (Vipin's own 30 GPU h/week) |
| Runs | **Option B**: rebuild the v29 architecture with prize-eligible parts -> `OptionBplan.md` |
| Prize-eligible? | **Yes**, if every step passes the license check in OptionBplan.md |
| Notebooks | `kaggle_train/` -> `busypersonn/casmi26-train` (B1: ranker v2 training + CV; current code embedded by `kaggle_train/embed_code.py`), `kaggle/` (submission) |

## Before Vipin's account is used (checklist)
1. **Team merge done** (confirmed 2026-10-05): Vipin and Vaibhav are on the same Kaggle team for this competition.
   Without it, sharing our private code/datasets with Vipin would break the rules.
2. Vipin has accepted the competition rules on Kaggle.
3. Vipin's API token (done, verified 2026-10-05): file `C:\Users\acer\.kaggle_teammate\access_token`. **Never pasted
   in chat, never printed.** Commands for Vipin's account run with the env var pointing at the file path:
   `KAGGLE_API_TOKEN="C:\Users\acer\.kaggle_teammate\access_token" kaggle ...`. (`KAGGLE_CONFIG_DIR` does NOT work:
   Kaggle CLI 2.2.4 reads `access_token` only from `~/.kaggle/`, and silently falls back to Vaibhav's login.)
   Check: `kaggle kernels list --mine` must show `busypersonn/...` kernels.
4. Assets: sharing `vaibhavsinghkaira/casmi26-assets` still gave 403 on 2026-10-07, so a private copy
   `busypersonn/casmi26-assets` was uploaded (candidates.parquet, v3 ranker.txt, ms_entropy wheels; staged in
   `data/kaggle/assets_b/`). Code is not in it: the notebook embeds the current `casmi/*.py`.
5. In each notebook's `kernel-metadata.json`: `id` = `busypersonn/<notebook>`, GPU on, accelerator T4 x2.
6. Vipin's Kaggle account is phone-verified (Kaggle requires it for GPU).

## Workflow per step
1. Propose the OptionBplan.md step -> owner says yes.
2. Measure on CV first, then run/submit on Vipin's account (uses 1 of the **team's** 5 daily submissions).
3. Record: `IMPLEMENTATION.md` entry `B<n>`, `backup/` folder + `backup.md` row, license row in `LICENSES.md`.

## Coordination with Vaibhav (vaibhavA.md)
- Default submission split: Option B max 3/day, Option A max 2/day.
- At least one of the team's 2 final picks must be an Option B (prize-eligible) version.

**Account rule (user, 2026-10-09):** prize-eligible models (our own code + commercially usable data: v3, B-line) run
AND are submitted on Vipin's account `busypersonn`; ranking-only models (V18, E1, E1.x, anything with
non-commercial data) run AND are submitted on Vaibhav's account `vaibhavsinghkaira`.
