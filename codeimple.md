# Code rules (codeimple.md)

Rules for every notebook and every change in this repo. Each one comes from a real mistake, either in the best
public notebook (V18, 0.425; see `reference/PUBLIC_NOTEBOOKS.md`) or in our own runs (see `IMPLEMENTATION.md`).
Read this before writing a notebook cell; check the list before every push and submission.

## 1. Nothing may fail silently
1. **A stage that changes the ranking must never swallow its error quietly.** v29 on the new Kaggle image skipped
   ICEBERG and GLACIER with one easy-to-miss line ("ICE FAILED -> ranker order kept") and people submitted it for
   days. Keep a `try/except` only around optional stages, and then record the failure in a health variable.
2. **Print a health summary at the end of the run**: for every stage, `ran / failed: <error>` and how many molecules
   it scored (`n_scored`). Set the health value on success too: V18 only sets it on failure, so its log says
   "ICE NOT RUN | GL NOT RUN" right next to "ice=11 gl=11" (both ran).
3. **Catch specific exceptions** (`FileNotFoundError`, `subprocess.TimeoutExpired`, ...), never a bare
   `except Exception` around new code. V18's DreaMS block hit a `NameError` (`Path` was never imported), the bare
   `except` hid it, and the feature never ran in any scored version.
4. **Never put the success message inside an `except`.** V18 moved "fused submission written" into the DreaMS
   `except`, so the log said the opposite of what happened.
5. **Each new block prints one line with a count** ("v3 engine lists 12", "promoted 37"), so the commit-run log proves
   it ran.

## 2. Check the commit run before every submission
6. The commit run scores only 12 visible molecules; its score means nothing. Use it to check the log.
7. Download only the log: `kaggle kernels output <owner>/<kernel> -p <dir> --file-pattern "(\.log$|^submission\.csv$)"`
   (the full output is 70+ MB of installed libraries).
8. Before submitting, the log must show: every stage health "ran", the new block's count line, `submission.csv`
   written with all molecules, and no `Traceback`. If any is missing, do not submit.

9a. **Account rule (user, 2026-10-09):** prize-eligible models (our own code + commercially usable data: v3, B-line) run
    AND are submitted on Vipin's account `busypersonn`; ranking-only models (V18, E1, E1.x, anything with
    non-commercial data) run AND are submitted on Vaibhav's account `vaibhavsinghkaira`.
    
9b. **Submit from the account that can read every input.** The scoring rerun runs as the submitter. B3 used
    Vipin's private dataset + private notebook output and was submitted from Vaibhav's ID -> both submissions
    failed ("Notebook Threw Exception"; commit runs had passed). Private `busypersonn/*` inputs -> submit from
    `busypersonn`; public-only notebooks (V18/E1.x) work from either team account.

## 3. Environment
9. **Pin the Docker image** (`docker_image` in kernel-metadata.json). A new Kaggle image (Python 3.12 -> 3.13)
   broke the ICEBERG wheels. If the image changes, re-check every wheel install in the log.
10. **Wheels must match the Python tag** (`cp312` vs `cp313`); pick them by `f"cp{sys.version_info.major}{sys.version_info.minor}"`.
11. **Always `glob(..., recursive=True)`** under `/kaggle/input`: datasets mount at `/kaggle/input/<slug>/` or
    `/kaggle/input/datasets/<owner>/<slug>/` depending on the layout.
11b. **Find an input by a file only that input has.** B3 v1 failed because B1's output was located by
    `ranker_s0.txt`, which a later dataset version also contained; `find()` took the wrong folder.
12. **Two packages with the same name** (our `casmi` and Ahmed's `casmi`) must run in separate processes (A2 cell).
13. Internet off, everything offline; total runtime under 9 h (aim under 6 h); give slow optional stages a timeout
    and a fallback so the submission is never lost.

## 4. Experiments and decisions
14. **One change per submission.** The public LB has ~130 molecules: +-0.02 is noise. The same knob (ICEBERG on/off)
    was measured as -0.013 by one author and +0.009 by another.
15. **Read the code, not the title.** V18's headline lists "class-1 lock" and "RRF 0.6/3.0" (already in v29) and a
    DreaMS channel (never ran). Diff against the parent notebook before believing a claim.
16. **No candidate source may be capped below rank 1.** v29 allowed PubChem answers only at slots 2/4/6/...; letting
    a confident one take rank 1 is where V18's gain came from. Gate by evidence (fit margin, popularity), not by
    position.
17. **Protect library hits** (`lib_max >= 0.9`): simulators, popularity and promotions must not reorder them.
18. **Only fuse lists of similar strength.** Our v3 (0.323) as a third engine in v29 (0.411) scored 0.403.
19. **Local CV is for "does no harm" checks.** It over-rates popularity (the CV molecules are famous) and disagreed
    with the LB repeatedly; the LB decides.
20. Write the expected score before submitting and the real score after (IMPLEMENTATION.md), so we learn how far off
    our guesses are.

## 5. Rules of the competition and the team
Official Rules tab (read 2026-10-08): prizes $16k / $12k / $9k / $7k / $6k for private-LB places 1-5; winner
license **MIT** (OSI, commercial use allowed); competition data CC BY-NC 4.0 (never share it outside the
competition, never commit it); max team size 5; 5 submissions/day, 2 final picks; tie -> the earlier submission wins.
- **Code:** only OSI-licensed code that does not limit commercial use (Foundational 6.c). Code shipped inside a
  "non-commercial" dataset (Ahmed's engine) breaks this.
- **Data / pretrained models with an incompatible license:** the winner need not open-source them (2.5.a.3), but
  the host said on the forum (741359) that non-commercial inputs make a solution ineligible, and host decisions are
  final. Treat them as not prize-eligible.
- **External data/tools:** public, equally accessible to all, free or minimal cost (2.6). No hand-labelling of
  test data (Foundational 4.b).
- **Disqualified winner -> the next-ranked submission becomes the potential winner** (Foundational 7.b). If the
  host enforces licenses, eligible teams move up.
- **Sponsor may ask a potential winner to fix license conflicts within one week** (Foundational 9.b).
- **Winner must deliver:** training + inference code, environment description, a reproducible method write-up and
  a code repository link (2.5.b, 2.8); sign prize documents (W-8BEN outside the US) within two weeks; prize is split
  evenly among team members unless all agree otherwise.
- One Kaggle account per person; no private code/data sharing outside the team (public sharing on Kaggle is
  allowed and counts as an OSI license).
21. Prize-eligible work uses only commercially usable inputs (no Ahmed datasets, no CC-BY-NC, nothing trained on
    NIST). Mark every version eligible / not eligible in backup.md.
22. Team: 5 submissions per day for both accounts together; keep one prize-eligible final pick. At most 2 GPU
    commit runs at once per account ("Maximum batch GPU session count of 2 reached").
23. Scoring reruns after a submission do not use GPU quota; only the commit run does.
24. Vipin's account: `KAGGLE_API_TOKEN="C:\Users\acer\.kaggle_teammate\access_token" kaggle ...`
    (`KAGGLE_CONFIG_DIR` silently falls back to Vaibhav's login). Never print the token.
