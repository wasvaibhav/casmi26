# Implementation log

Step-by-step record of everything built, measured and decided in this project, so any step can be reproduced,
compared or undone later. **Append a new entry (template at the bottom) after every step**, and update the index.

- Score = Kaggle **public LB** MRR@25 (~130 public molecules: noise about +-0.02, one molecule = 0.0025;
  a seed change alone moved a public engine by 0.017).
- CV = `python -m casmi.validate --grid=...` on 250 `enveda-np-examples` molecules, three views:
  p1 library (class 1), p2 database (class 2), p3 novel (class 3), p2-noPCL = pool without PubChemLite-only structures.
  CV over-rates popularity-type signals; calibration on the LB (no-popularity configs): p2 0.524 -> 0.225,
  0.565 -> 0.250, 0.657 -> 0.323 (about 0.75 LB per unit of CV p2).
- Scored versions are backed up in `backup/` (see `backup/backup.md`).

## Index

| Step | Date | What | CV p1 / p2 / p3 | Public LB | Verdict |
|---|---|---|---|---|---|
| S0 | 09-30 | Setup: repo, metric mirror, adduct math | - | - | done |
| S1 | 09-30 | v0: identity library search + DB by popularity | 0.919 / 0.635 / 0.036 | 0.163 | library-only, weak |
| S2 | 10-02 | Research: public notebooks, discussions, rules | - | - | led to S3 |
| S3 | 10-02 | Analog propagation + MetFrag-lite + gated library (v1A, v1B) | 0.853 / 0.524 / 0.045 | 0.225 (v1B) | worked (+0.062) |
| S4 | 10-02 | Spectrum->fingerprint MLP channel (v2) | 0.857 / 0.565 / 0.048 | 0.250 | worked (+0.025) |
| S5 | 10-03 | Wider fp model (4096) + LightGBM ranker v1 (v3) | 0.872 / 0.657 / 0.028 | **0.323** | worked (+0.073), best |
| S6 | 10-03 | Merged-spectrum fp model | fp-only p2 0.352 vs 0.496 | not submitted | failed |
| S7 | 10-03 | Ranker v2 pipeline (4k structures, 2 views) | pending | - | code done, not run (RAM) |
| S8 | 10-04 | Public-notebook research + licensing rules | - | - | see findings |
| S9 | 10-04 | Repo optimisation, reference/ pull, this log | v3 re-scored identically | - | done |
| S10 | 10-04 | Reproduce public v29 stack (0.415) on our account | not CV-able (public datasets) | 0.411 | worked, not prize-eligible |
| S11 | 10-05 | Team split: Option A (Vaibhav) / Option B (Vipin) plans | - | - | docs done |
| B1 | 10-07 | Ranker v2 training + CV on Kaggle (busypersonn, T4 x2) | rk+1fp: 0.541 / 0.712 / 0.028 | not submitted | p2 +0.05, p1 broken; fix config |
| A2 | 10-07 | v29 + our v3 as a third fusion engine (W3 0.3), on busypersonn | not CV-able | 0.403 | failed (-0.008), dropped |
| A0 | 10-07 | Public V18 Sovereign Zenith (0.425) unchanged, on vaibhavsinghkaira | not CV-able | **0.425** | reproduced; new Option A base |
| B2 | 10-08 | Ranker v2 + library balance: b2a (weight grid, 81) and b2b (refit without lib features, 36), GPU T4 on busypersonn | best b2a: p1 0.690 / p2 0.694 (mix 0.693 vs v3 0.682) | **0.305** | failed on LB (< v3 0.323) |
| B3 | 10-08 | PubChem popularity per InChIKey14 of our pool (public-domain FTP), GPU T4 + internet on busypersonn | mu 0.25: 0.903 / 0.729; mu 1: 0.942 / 0.852 (CV inflated) | pending | 2 submit notebooks running |
| A2b | 10-08 | V18 promotion variants e1 looser / e2 tighter / e3 slots 2-4-6-8-10 | not CV-able | **e1 0.439**, e2 0.430, e3 0.426, E1.1 0.433 | E1 is the sweet spot; keep E1 |

---

## S0 Setup (2026-09-30)
- **Goal:** project skeleton and an exact local copy of the metric.
- **Changes:** `casmi/metric.py` (MRR@25 on tautomer-canonical InChIKey14, RDKit 2026.03.3), `casmi/spectra.py`
  (shifts for the 10 test adducts derived from RDKit exact masses), `tests/`, `requirements.txt`, private GitHub repo.
- **Checks:** metric reproduces the official examples (glucose stereo, tautomers, rejection rules); adduct error on
  20k train spectra median 0-2 ppm (shipped `precursor_error_ppm` has the opposite sign).
- **Lessons:** train.parquet has **no spectrum_id** column (docs say it does).

## S1 v0 baseline (2026-09-30) -> LB 0.163
- **Changes:** `library.py` (Flash-entropy identity search, one index per ion mode, `read_near` streams only spectra
  within 0.01 Da of a query precursor), `candidates.py` (train + COCONUT + PubChemLite = 1.08M structures,
  100-1,300 Da, mass lookup), `predict.py` (strong library hits, then DB candidates by popularity).
- **Kaggle:** private dataset `casmi26-assets`, notebook `kaggle/casmi26-submit` (offline, finds inputs by glob,
  RDKit wheel from `metric/rdkit-2026-3-3-wheel`). Runtime 4 min.
- **Result:** CV 0.919 / 0.635 / 0.036, **LB 0.163** (rank 1341/1918). **Backup:** `backup/v0_lb0.163`.
- **Lesson:** library-only engines score ~0.15 on the LB -> class 1 is only ~16% of the hidden test; the CV (common
  natural products) flatters popularity.

## S2 Research (2026-10-02)
- Public SOTA ~0.41 = shared stack (FPNet + 711k pool + LightGBM ranker + PubChem tier + ICEBERG/GLACIER + popularity
  + two-engine reciprocal-rank fusion). Analog propagation (prvsiyan): class-2 sim MRR 0.52 vs 0.16 by mass error.
- Discussion 743254: ~98% of database-route errors are same-formula isomers; tuned MetFrag-lite settings
  (1-2 bond cleavages, 2-bond x0.6, linear intensity, 0.005 Da, H shifts -2..+3).

## S3 Analog propagation + gated library (2026-10-02) -> LB 0.225
- **Changes:** `analog.py` (score(c) = max_a sim(a)^3 * Tanimoto(c, a); hybrid shift-tolerant entropy similarity to
  one rep spectrum per (structure, ion mode), timsTOF preferred, +-200 Da, 200 analogs), `frag.py` (MetFrag-lite),
  `predict.py` rebuilt as a feature table + weighted ranker, cached CV harness.
- **Grid 1** (p1 / p2 / p3 / p2-noPCL):

| config | p1 | p2 | p3 | p2 noPCL |
|---|---|---|---|---|
| lib only | 0.932 | 0.122 | 0.052 | 0.123 |
| pop only | 0.742 | 0.742 | 0.013 | 0.755 |
| analog only | 0.789 | 0.532 | 0.045 | 0.547 |
| frag only | 0.300 | 0.301 | 0.019 | 0.346 |
| lib + analog (ungated) | 0.925 | 0.309 | 0.054 | 0.312 |
| lib + analog + 0.05 frag + 0.05 pop | 0.946 | 0.597 | 0.052 | 0.598 |

- **Grid 2** (identity channel gated at lib_tau):

| config | p1 | p2 | p3 | p2 noPCL |
|---|---|---|---|---|
| gate 0.6 + analog | 0.882 | 0.504 | 0.050 | 0.516 |
| **gate 0.75 + analog (v1B)** | 0.853 | 0.524 | 0.045 | 0.538 |
| gate 0.9 + analog | 0.807 | 0.530 | 0.045 | 0.545 |
| gate 0.75 + 0.1 frag (failed) | 0.810 | 0.475 | 0.038 | 0.501 |
| gate 0.75 + 0.05 frag + 0.05 pop (v1A) | 0.928 | 0.795 | 0.036 | 0.794 |

- **Submissions:** v1A (with frag + pop) **0.221**, v1B (without) **0.225** -> popularity's +0.27 CV gain was worth
  nothing on the LB. **Backups:** `backup/v1A_lb0.221`, `backup/v1B_lb0.225`. Runtime 12-14 min on Kaggle CPU.
- **Lessons:** ungated library hits of *other* structures destroy class 2; never tune popularity on this CV;
  PubChemLite-only structures never helped (dropped from the pool, `DROP_PCL_ONLY`).

## S4 Spectrum -> fingerprint MLP (2026-10-02) -> LB 0.250
- **Changes:** `fingerprint.py` (top-64 peaks -> 1 Da fragment bins <1000 + neutral-loss bins <500 + adduct/CE/
  precursor -> 3-layer MLP -> 2048-bit Morgan r2; candidates scored by continuous Tanimoto), `add_fp` in predict.
- **Commands:** `python -m casmi.fingerprint prep` (2,175,693 spectra / 269,846 structures, 1.26 GB npz),
  `python -m casmi.fingerprint train [--all]` (8 epochs, 4 min on RTX 4050).
- **Grid 3:** fp only p2 0.412; B + 1 fp + 0.02 frag = **v2**: 0.857 / 0.565 / 0.048 / 0.582.
- **Model variants:** 16 epochs fp-only p2 0.477; **4096 wide, 12 epochs** 0.515 (best).
- **Result:** **LB 0.250**, Kaggle 13 min. **Backup:** `backup/v2_lb0.250` (with `fp_model.pt`).

## S5 Learned ranker v1 + 4096-wide fp model (2026-10-03) -> LB 0.323 (best)
- **Changes:** `ranker.py` v1 (LightGBM lambdarank on 1,000 simulated class-2 molecules; their own spectra removed
  from library/analog hits; fp model `fp_model_rk.pt` trained without them).
- **Pitfalls found:** popularity is inflated in the simulation; `lib`/`max_lib` teach "library match = decoy"
  (truth spectra removed) -> ranker with lib scored p1 0.20. Fix: drop them, add a strong gated library term outside
  the ranker. A per-molecule router on max lib failed (p1 0.75 at best).
- **Held-out sim MRR:** linear 0.480 | all features 0.717 | no pop 0.639 | no pop, no lib 0.594.
- **CV (grid `v3`):**

| config | p1 | p2 | p3 | p2 noPCL |
|---|---|---|---|---|
| v2 linear (4096 fp) | 0.851 | 0.595 | 0.048 | 0.606 |
| rk only | 0.767 | 0.662 | 0.022 | 0.655 |
| R = rk + 10 x lib gated 0.75 | 0.856 | 0.641 | 0.026 | 0.633 |
| **v3 = R + 4 analog + 4 fp** | **0.872** | **0.657** | 0.028 | 0.659 |

- **Weights:** `w_lib=10, lib_tau=0.75, w_analog=4, w_fp=4, w_rk=1, w_frag=0, mu=0`, `DROP_PCL_ONLY=True`.
- **Result:** projected 0.30-0.31, **actual LB 0.323**, rank 1137/2228 (median 0.327). Kaggle 15 min.
  Pushed to GitHub (0.300 rule). **Backup:** `backup/v3_lb0.323` + `backup/v3_lb0.323_full.zip`.

## S6 Merged-spectrum fingerprint model (2026-10-03) -> failed
- **Idea:** public notebook's largest gain (+0.019): one prediction from all of a molecule's spectra merged.
- **Result:** fp-only p2 **0.352** vs per-spectrum 0.496; averaging both 0.482 (worse). Fewer distinct samples
  (268k structures vs 2.1M spectra). Not used; code removed in S9 (git history, commit 8dbb505).

## S7 Ranker v2 (2026-10-03) -> code done, not yet run
- **Why:** ranker v1 tuning gave 0.606-0.627 for any setting (data-limited); 5-seed average +0.01.
- **Design:** 4,000 structures (3,000 COCONUT + 1,000 other), up to 5 spectra each (15,701). The query's own source
  library is removed for its structure; one search gives two views: `c1_` class 1 (other libraries' spectra stay),
  `c2_` class 2 (structure removed). New features: |ppm|, n_spec, formula-group size and ranks within the formula
  group. 5 seeds. Pool = submission pool. Resumable chunks (`--part=i/n` for parallel workers).
- **Status:** `rk2_queries.parquet` built. Blocked locally by RAM (Docker + Codex VMs ~8 GB); the
  `kaggle_train/` notebook runs the whole step on Kaggle (needs the user's yes).
- **Next commands:** see CLAUDE.md "RESUME HERE".

## S8 Public-notebook research and licensing (2026-10-04)
- Best public notebooks: v29 fusion (wangpenghua) **0.415**, gengsr 0.413, "V44 Top1" (base 0.411; its 0.420-0.425
  is only "expected"). Pulled to `reference/v29_lb0.415/` (see its README).
- **Host rulings:** non-commercial inputs make a solution **ineligible to win** (welcome post 741359); NIST and
  anything trained on it banned (744470); MassSpecGym and GLACIER allowed (744338); open models trained on
  train.parquet allowed (742265); P100 retired, T4 only.
- **Licenses:** Ahmed's engine datasets "other (non-commercial)"; prvsiyan fp models/ranker features and megayak
  ranker rows CC0; COCONUT candidates CC-BY; ChEBI/LIPID MAPS mirror CC-BY-NC-SA; DreaMS MIT.
- **Assessment:** v29 stack = leaderboard/medal route (~0.42-0.45 ceiling), not prize-eligible; our own pipeline +
  CC0/MIT public parts = prize route (~0.38-0.42). 0.66 is not reachable (class 3 caps everyone; top is 0.471).

## S9 Repo optimisation (2026-10-04)
- **Removed:** failed router (`route_tau`), merged fp model code, 8 CV grids and 11 overlapping flags.
- **Now:** `validate.py` has one `GRIDS` table and `--grid=linear|fp|v3|v2rk`; the fp model / ranker load only
  when the grid needs them (`--model=`, `--ranker=`). Fingerprint training indexes GPU-resident arrays directly;
  bit cache bounded (`lru_cache`). `lightgbm==4.7.0` added to requirements. CLAUDE.md slimmed; logs moved here.
- **Check:** all 8 test files pass; v3 re-scored after the cleanup: 0.8724 / 0.6568 / 0.0283 / 0.6593 (identical).

## S10 Reproduce the public v29 stack (2026-10-04) -> LB 0.411
- **Goal:** the user asked to submit the public 0.415 notebook, as the leaderboard/medal route.
- **Changes:** `kaggle_v29/` = unchanged copy of `wangpenghua/casmi26-v29-fusion-pop-glmh` + our private
  kernel-metadata (`vaibhavsinghkaira/casmi26-v29-public`, T4, internet off, same 14 datasets and Docker image).
- **Commands:** `kaggle kernels push -p kaggle_v29` (laptop; allowed by `.claude/settings.local.json`), commit run
  ~20 min (12-molecule smoke mode), then `kaggle competitions submit -c enveda-CASMI26-molecule-id-mass-spectra
  -k vaibhavsinghkaira/casmi26-v29-public -f submission.csv -v 1 -m "..."`; scoring rerun ~4-5 h on a T4.
- **Licence note:** uses non-commercial datasets -> **not prize-eligible**; fine for LB rank / medals.
- **Result:** submitted 2026-10-04 (kernel version 1) -> **public LB 0.411**. The 0.004 gap to 0.415: the public copy
  uses public popularity arrays (the author used private ones), GLACIER/ICEBERG run under time budgets, plus LB noise.
- **Verdict:** worked as the leaderboard route; not our code and not prize-eligible. Best prize-safe score stays 0.323.
- **Backup:** notebook is in `kaggle_v29/` (kernel output download failed; not needed). backup.md row 6.

## S11 Team split into Option A / Option B (2026-10-05) -> docs
- **Goal:** run two tracks in parallel on two Kaggle accounts in one team.
- **Docs:** `OptionAplan.md` + `vaibhavA.md` (Vaibhav, 1 GPU: improve v29 for rank/medals, not prize-eligible);
  `OptionBplan.md` + `vipinB.md` (Vipin, T4 x2: rebuild the v29 architecture from clean parts, prize-eligible).
- **Rules:** team shares 5 submissions/day (default A 2, B 3); at least one final pick from Option B; team merge
  done (2026-10-05, both accounts see the same team submissions); Vipin's account `busypersonn` is used via
  `KAGGLE_API_TOKEN="C:\Users\acer\.kaggle_teammate\access_token"` (`KAGGLE_CONFIG_DIR` silently falls back to
  Vaibhav's login with Kaggle CLI 2.2.4).
- **Next:** A2 (v3 as a third engine in v29) and B1 (ranker v2 on Kaggle), each on the owner's yes.

## B1 Ranker v2 on Kaggle (2026-10-07) -> running
- **Goal:** run S7 (ranker v2: 4,000 simulated structures, class-1 + class-2 views, 5 seeds) where RAM is not a limit.
- **Changes:** `kaggle_train/` -> `busypersonn/casmi26-train` (private, T4 x2, internet off). First cell embeds the
  current `casmi/*.py` (`python kaggle_train/embed_code.py`; the assets dataset has v3-era code). The 3 CPU table
  workers now run while the fp model trains on the GPU. Inputs: competition data, `busypersonn/casmi26-assets`
  (private copy, sharing the original gave 403), `metric/rdkit-2026-3-3-wheel`.
- **Commands:** `KAGGLE_API_TOKEN="C:\Users\acer\.kaggle_teammate\access_token" kaggle kernels push -p kaggle_train`
  (laptop), version 1 pushed 2026-10-07. Outputs in `/kaggle/working/out`: `fp_model_rk2.pt`, `rk2_table.parquet`,
  `ranker_s0-4.txt`, `table_part*.log`; CV lines for ranker v2 vs the v3 ranker are in the log.
- **Quota at push:** Vipin 27.3 h GPU left, Vaibhav 4.8 h (refresh 2026-10-10).
- **Runtime:** 5,348 s total (prep 200 s, fp training 12 epochs ~2,750 s in parallel with the table workers, table
  concat 215 s, fit 5 seeds ~300 s, CV 813 s + 241 s). Outputs saved on Kaggle (kernel output).
- **CV (fp_model_rk2 in both, MRR@25 p1 / p2 / p3 / p2-noPCL):**

  | config | ranker v2 (5 seeds) | v3 ranker |
  |---|---|---|
  | v3 weights | 0.778 / 0.665 / 0.034 / 0.676 | 0.867 / 0.647 / 0.029 / 0.646 |
  | rk only | 0.532 / 0.707 / 0.028 / 0.716 | 0.766 / 0.655 / 0.022 / 0.651 |
  | rk + 1 fp | 0.541 / **0.712** / 0.028 / 0.722 | 0.771 / 0.660 / 0.023 / 0.655 |
  | rk + gate.9 lib x10 | 0.610 / 0.703 / 0.028 / 0.712 | 0.799 / 0.653 / 0.022 / 0.647 |
  | rk + 2 analog + 2 fp | 0.764 / 0.664 / 0.031 / 0.680 | 0.858 / 0.639 / 0.029 / 0.640 |
- **Verdict:** ranker v2 is clearly better on class 2 (p2 +0.05) but loses class 1 (p1 0.87 -> 0.54-0.78): the
  library gate/weight must be re-tuned for it before a submission. Not submitted yet.

## A2 v3 as a third engine in the v29 fusion (2026-10-07) -> pending
- **Goal:** v3 (0.323) makes different mistakes from v29's two engines; add it to the reciprocal-rank fusion.
- **Changes:** `kaggle_v29/` notebook: new cell after the smoke switch runs v3 (`casmi.predict` from
  `busypersonn/casmi26-assets`: v3-era code, `fp_model.pt`, `ranker.txt`, `candidates.parquet`) in its own process
  (both packages are named `casmi`), timeout 90 min; any failure leaves the list empty and v29 runs unchanged.
  Fusion: score = 1/(3+r_v29) + 0.6/(3+r_engine2) + **0.3/(3+r_v3)**, then the same ICEBERG/GLACIER re-rank.
- **Account:** Vipin's GPU on the user's request (Vaibhav had 4.8 h left): kernel `busypersonn/casmi26-v29-a2`
  (T4, internet off, v29's pinned Docker image). The assets dataset got version 2 (+ v3 code + `fp_model.pt`).
- **Not prize-eligible** (v29 datasets).
- **Commit run (12 molecules):** COMPLETE; log: v3 `library 22,575 spectra, reps 371,921 (79s)`, `v3 engine lists 12 255s`,
  fused submission written at 1646 s. Full rerun estimate for v3: ~1 h (channels ~8 s/molecule), under the 90-min
  timeout. Get only the log: `kaggle kernels output <kernel> --file-pattern '(\.log$|^submission\.csv$)'`
  (the full output is 70+ MB of library files).
- **Submitted:** 2026-10-07 10:05 IST (ref 56900231, kernel v1, from busypersonn). Expected ~0.413 (range 0.40-0.425).
- **Result:** public LB **0.403** (v29 alone 0.411): -0.008, inside noise but negative. **Verdict:** failed; a weak
  third engine (0.323) adds wrong candidates. Do not pick it as a final. Leaderboard at that time: 1st 0.481,
  2nd 0.466, 3rd 0.452, 10th 0.441; public notebooks now claim 0.417-0.425.

## A0 Best public notebook V18 on our account (2026-10-07) -> pending
- **Goal:** new Option A base = best public notebook (`bobthebot369/enveda-casmi-2026-v18-sovereign-zenith`, 0.425).
  Diff vs v29 in `reference/PUBLIC_NOTEBOOKS.md`; rules learned in `codeimple.md`.
- **How:** the user edited `reference/pub_enveda-casmi-2026-v18-sovereign-zenith/kernel-metadata.json` (id
  `vaibhavsinghkaira/casmi26-v18`, private) and pushed it from the laptop (Claude's own push of third-party code was
  blocked by the permission check). Code unchanged; 16 datasets; V18's newer Docker image (Python 3.13).
- **Commit-run log:** ICEBERG 11/12 molecules scored, GLACIER 11/11, final re-rank reordered 11, promotion 0 (all 12
  smoke molecules are library hits, so the PubChem merge left them untouched), DreaMS bypassed (`Path` not defined,
  as found in the diff), 400 molecules written, 1,059 s. "CLAW STAGE HEALTH | ICE NOT RUN" is printed although both
  ran: the health variable is only set on failure (codeimple rule 2).
- **Submitted:** 2026-10-07 20:18 IST (ref 56913958, kernel v1). Expected ~0.42-0.425. **Not prize-eligible.**
- **Result:** public LB **0.425** (same as the public notebook). Our best LB; leaderboard 2026-10-08: 1st 0.481,
  2nd 0.466, 3rd 0.452.

## A2b Promotion variants on V18 (2026-10-08) -> pending
- **Why:** V18's gain comes from promoting confident PubChem-only proposals to rank 1 (`reference/PUBLIC_NOTEBOOKS.md`);
  its thresholds (S > 6.0 and popularity >= 5, or margin > 250) were never tuned. No offline check is possible: the
  smoke molecules are all library hits (promotion never fires) and V18's models saw all of train, so the LB decides.
- **Variants** (`python kaggle_v18/variants.py e1 e2 e3` -> `data/kaggle/v18_<name>/`, one change each):
  e1 looser (S > 5.5, pop >= 4, margin > 150); e2 tighter (S > 6.5, pop >= 6, margin > 400); e3 non-promoted
  proposals always in slots 2/4/6/8/10 (instead of 4/8/12/16/20 unless margin > 600).
- **Runs:** kernels `vaibhavsinghkaira/casmi26-v18-e1`, `-e2` pushed 2026-10-08 08:35 IST; `-e3` refused ("Maximum
  batch GPU session count of 2 reached"), push after e1/e2 finish. ~18 min GPU each.
- **Commit runs:** e1, e2 COMPLETE (logs: ice=11 gl=11, promoted 0 on the 12 library-hit smoke molecules, 400 rows,
  no errors). Submitted 2026-10-08 09:20 IST: e1 ref 56932811, e2 ref 56932816. e3 pushed 09:17 IST.
- **Result:** **e1 (looser) 0.439**, e2 (tighter) 0.430, V18 0.425. Both moves beat V18 and looser beat tighter by
  0.009: more PubChem proposals at rank 1 helps. e1 is our best LB (+0.014). e3 submitted 2026-10-08 13:37 IST
  (ref 56943667), pending.
- **E1.1** (the user's name for E1 loosened further; kernel `casmi26-v18-e1-1`, variant `e1-1`): S > 5.0, pop >= 3,
  margin > 100. Submitted 14:50 IST (ref 56946626): **0.433** (< E1 0.439). e3 (slots 2/4/6/8/10): **0.426** (= V18).
  Verdict: E1's thresholds (S > 5.5, pop >= 4, margin > 150) are near the best; looser or tighter both lose.
- **Naming rule (user):** a follow-up of a variant is named after it (E1.1, E1.2, ...), not a new number.
- **E1.x round 2 (2026-10-08 22:00 IST)**, each = E1 + one untuned V18 knob (`kaggle_v18/variants.py`):
  E1.2 pool popularity `POOLPOP_MU` 0.15 -> 0.25 (same raise gave +0.005 in the other public line);
  E1.3 engine-2 fusion weight `ALPHA` 0.6 -> 0.8 (inherited, never tuned);
  E1.4 PubChem shortlist `POP_UNION` 200 -> 500 (feeds the promotion). E1.2, E1.3 pushed (queued);
  E1.4 waits for a GPU slot. E1.2 and E1.3 submitted 2026-10-09 08:07 IST from vaibhavsinghkaira (refs 56986451,
  56986456). E1.4 ran on Vipin's account (`busypersonn/casmi26-v18-e1-4`, user's call; `CASMI_KAGGLE_OWNER`); log OK
  (POP_UNION 500); submitted 2026-10-09 08:45 IST **from vaibhavsinghkaira** (a teammate's kernel can be submitted).
  **Scores: E1.2 0.425, E1.3 0.431, E1.4 0.439** (none beats E1 0.439).
- **E1.5 / E1.6 (2026-10-09 21:50 IST, Vipin's GPU):** the opposite directions of the two losers: E1.5 fusion
  `ALPHA` 0.6 -> 0.45, E1.6 `POOLPOP_MU` 0.15 -> 0.08. Submit 2026-10-10 (0 submissions left on 10-09).
- **Next big V18 step: PubChem join** (idea from the 0.421 public line, +0.011 measured there: 0.409 -> 0.420).
  Its `pc_join.py` (17.5 KB, `reference/pub_casmi26-v4n-fusion-pubchem-on-public-0-421`) wraps the same v1 engine
  (`install(E, V)`, `build_records`, `set_injection` before `V.run`, `injected_mask`); V18 already computes the
  PubChem lists (cell 4) before the base lists (cell 7), so the port is: embed the module, install after cell 6,
  inject the top 50 PubChem proposals per molecule when lib_max < 0.7, fall back to no injection on any error.
- **B3 submit runs COMPLETE** (logs show "popularity from ...pubchem_pop.parquet", mu 0.25 / 1.0, 400 molecules).
  Submitted 2026-10-09 21:38 IST from vaibhavsinghkaira: mu 0.25 ref 57014435, mu 1.0 ref 57014437 -> **both
  "Notebook Threw Exception"**: the scoring rerun runs as the submitter, and Vaibhav's account cannot read Vipin's
  private inputs (casmi26-assets, casmi26-b3-pop). B2 (same inputs, submitted by Vipin) scored; E1.4 (public inputs,
  submitted by Vaibhav) scored. Fix: resubmit both from busypersonn on 2026-10-10 (codeimple rule 9b).

## B2 Ranker v2 with the library balanced (2026-10-08) -> running (CV only)
- **Problem (B1):** ranker v2 lifts class 2 (CV p2 0.660 -> 0.712) but class 1 falls (p1 0.87 -> 0.54-0.78).
  Likely cause: `predict.score` adds the raw lambdarank score (`w_rk * rk`, not z-scored); ranker v2's scale can swamp
  the gated library term (`w_lib * lib`, at most 10).
- **Two plans in parallel** (user asked for both of Vipin's GPU slots):
  - **b2a** `busypersonn/casmi26-b2a`: B1's ranker v2 as is, grid `b2a` = w_rk {0.25, 0.5, 1} x w_lib {10, 20, 40}
    x lib_tau {0.6, 0.75, 0.9} x w_analog = w_fp {0, 2, 4} (81 configs).
  - **b2b** `busypersonn/casmi26-b2b`: refit ranker v2 on B1's `rk2_table.parquet` without `lib`/`max_lib` (v3's
    recipe; `CASMI_RK_DROP=lib,max_lib CASMI_RK_TAG=_nolib python -m casmi.ranker fit`), grid `b2b` (36 configs).
- **Code:** `ranker.py` (env `CASMI_RK_DROP`, `CASMI_RK_TAG`), `validate.py` (grids b2a/b2b + "best p2 with p1 >= 0.85"
  summary), `kaggle_b2/make.py` (builds both notebooks, embeds current code; inputs: competition data,
  `busypersonn/casmi26-assets`, rdkit wheel, kernel output `busypersonn/casmi26-train`). Tests pass.
- **Result (CV, fp_model_rk2):** a clear p1/p2 trade-off: a low library gate saves class 1 and hurts class 2.
  Mixed 16:84 (hidden test ~16% library hits): v3 ranker + v3 weights 0.867 / 0.647 -> 0.682; **b2a best
  `rk1 lib10 tau0.9 anfp4` 0.690 / 0.694 -> 0.693** (+0.011, ~+0.008 LB, inside noise); b2b (no lib features)
  best 0.836 / 0.638 -> 0.670, worse than v3. Ranker v2 is not the big jump hoped for (~0.35 was based on p2 only).
- **Submission package (2026-10-08 21:25 IST):** `busypersonn/casmi26-assets` new version = current code +
  `ranker_s0-4.txt` (B1) + v3's all-data `fp_model.pt`; notebook `busypersonn/casmi26-b2-submit` (GPU T4) built by
  `python kaggle_b2/make.py submit` from `kaggle/casmi26-submit.ipynb` with env `CASMI_WEIGHTS` (rk1 lib10 tau0.9
  anfp4) and `CASMI_RANKERS` (new in `predict.py`). Commit run COMPLETE (log: library 442,695 spectra, 5 ranker seeds, 400 molecules, 710 s). Submitted
  2026-10-08 21:52 IST (ref 56962301, from busypersonn). Expected ~0.33. **Result: LB 0.305 (< v3 0.323).**
  Verdict: failed. Trading class 1 for class 2 (gate 0.9) lost on the LB: the 16:84 CV mix over-rated p2, or the
  hidden test has more library hits than assumed. Keep v3's library protection (gate 0.75) in every next step.
- **Pushed:** first on CPU (~15:05 IST); the user wanted GPU, and both CPU kernels were gone from Kaggle by 15:16,
  so both were pushed again on **GPU T4** (`machine_shape NvidiaTeslaT4`) at ~15:20 IST (b2a queued, b2b running).
  User rule: when the user names the hardware (GPU/CPU), use exactly that; ask before changing it. **Result:** pending. Next: best row -> new assets version + submit notebook on
  Vipin's account; submit only on the user's word.

## B3 Our own PubChem popularity (2026-10-08) -> data run queued
- **Why:** popularity priors gave the public stack +0.005 to +0.010; ours used only PubChemLite counts (most pool
  structures had none). PubChem FTP is public domain, so this stays prize-eligible.
- **Data run:** `kaggle_b3/pubchem_pop.py` (Kaggle script `busypersonn/casmi26-b3-pop`, GPU T4 per the user's
  "Plan B on Vipin's GPUs", internet on). Streams `CID-InChI-Key.gz` (keep CIDs whose InChIKey14 is in our 1,081,036
  candidates), then counts `CID-SID.gz` (substance records) and `CID-PMID.gz` (PubMed links) for those CIDs; output
  `pubchem_pop.parquet` (inchikey14, n_cid, n_sid, n_pmid) with a HEALTH line (coverage must be > 50%).
- **Data result:** 124.7M CID-InChIKey rows -> 2.60M CIDs for 1,043,215 of 1,081,036 pool structures (96.5%);
  389M CID-SID rows, 51.9M CID-PMID rows; 193,070 structures with >= 1 PubMed link (PubChemLite gave 91,777), all
  1,043,215 with substance counts (was 249,894). 1,191 s.
- **CV run (2026-10-09 08:15 IST):** `busypersonn/casmi26-b3` (GPU T4), grid `b3` = v3 (ranker.txt, gate 0.75,
  4 analog + 4 fp) + mu {0, 0.1, 0.25, 0.5, 1, 2} on z(log1p(n_pmid) + log1p(n_sid)); code: `candidates.with_pop`,
  env `CASMI_POP` in validate/predict, `python kaggle_b2/make.py 3`. CV over-rates popularity: pick a small mu.
- **v1 ERROR:** `data/processed/fp_model_rk2.pt` missing: the setup found B1's output via `ranker_s0.txt`, which since
  B2 also sits in `casmi26-assets` (sorted first). Fixed: locate B1's output by `fp_model_rk2.pt`. v2 pushed 08:40 IST.
- **CV (v2, p1 / p2 / p3 / p2-noPCL):** mu 0: 0.867 / 0.647 / 0.029 / 0.646 (= v3); mu 0.1: 0.887 / 0.681;
  mu 0.25: 0.903 / 0.729; mu 0.5: 0.922 / 0.795; mu 1: 0.942 / 0.852; mu 2: 0.942 / 0.867 / 0.025. **Not trusted:**
  the CV molecules are famous natural products (v1A: popularity +0.27 CV p2, LB -0.004). The LB decides.
- **Submit notebooks** (`python kaggle_b2/make.py b3-mu025 b3-mu10`): `busypersonn/casmi26-b3-mu025` and `-mu10`
  (GPU T4) = v3 + env `CASMI_WEIGHTS {"mu": m}` + `CASMI_POP` from kernel `casmi26-b3-pop`. The assets dataset
  got the current code first (its `predict.py` predated `CASMI_POP` and would have ignored it silently).
  Log must show "popularity from ..." before submitting.
- **Next:** score += mu x z(log1p(n_sid) + log1p(n_pmid)) for pool candidates; CV mu {0.1, 0.15, 0.25} on top of B2;
  submit the best on the user's word.

## Queue for 2026-10-10 (built and run 2026-10-09 night; submit only if the log is right)
Logs are saved with `python logs/fetch.py <owner/kernel> ...` into `logs/<slug>.log` (health lines printed).
| Name | Account (run + submit) | Change | Log |
|---|---|---|---|
| B3 mu 0.25 / mu 1.0 | busypersonn | v3 + own popularity (failed only because submitted from Vaibhav's ID) | OK, saved |
| E1.5 | run on busypersonn (public inputs) -> submit vaibhavsinghkaira | E1 + fusion ALPHA 0.45 | OK, saved |
| E1.6 | run on busypersonn (public inputs) -> submit vaibhavsinghkaira | E1 + POOLPOP_MU 0.08 | OK, saved |
| **B3.1** | busypersonn | v3 + popularity mu 1.0 + keep PubChemLite-only structures (env `CASMI_KEEP_PCL=1`; CV: with PCL p2 0.852 vs noPCL 0.841) | running |
| **B3.2** | busypersonn | same with mu 0.25 | running |
| **E1.7** | vaibhavsinghkaira | E1 + fusion KRR 3 -> 5 | running |
| **E1.8** | vaibhavsinghkaira | E1 + base list TOPN 60 -> 100 | running |
| E1.9 | vaibhavsinghkaira | E1 + LIB_TAU 0.9 -> 0.95 (PubChem merge also for lib_max 0.90-0.95) | built, push after E1.7/E1.8 (2-GPU limit) |
Submissions: 5 per day for the team; 2026-10-10 starts with the 4 already-checked ones (B3 x2, E1.5, E1.6).
**2026-10-10 08:55 IST:** logs of B3.1, B3.2 (`drop PCL-only False`, popularity attached), E1.7, E1.8 OK and saved.
Submitted (5/5): B3 mu 0.25 (57029556), B3 mu 1.0 (57029562), B3.1 (57029564) from **busypersonn**; E1.5 (57029566),
E1.6 (57029568) from **vaibhavsinghkaira** (public inputs). E1.9 pushed on vaibhavsinghkaira. Left for 2026-10-11:
B3.2, E1.7, E1.8, E1.9.
**E1.10 = E1 + PubChem join** (pushed 2026-10-10 ~09:40 IST on vaibhavsinghkaira): `pc_join.py` (extracted from the
public 0.420 notebook, Apache-2.0, saved in reference/) wraps engine 1 (`install(E, V, 'first')`); per molecule the
top 25 of V18's PubChem list are injected as ordinary candidates (`build_records` with Ahmed's `chem`/`frag`,
+-30 ppm) and the public ranker places them; gate lib_max < 0.7 on the rerun only (commit run injects on every smoke
molecule so bugs show); any failure -> that molecule without injection; injected rows keep PubChem's SMILES so the
promotion's dedupe works; per-SMILES caches cleared every 50 molecules. V18's promotion/merge unchanged. Log line
`PC JOIN {rows, mols, fail}` must show injections before submitting.
**Results 2026-10-10 15:35 IST:** B3 mu 0.25 **0.348** (new best prize-eligible, v3 0.323), B3 mu 1.0 0.314, B3.1
(mu 1.0 + keep PCL) 0.316, E1.5 0.428, E1.6 0.434 (E1 0.439 stays best). E1.9 and E1.10 logs OK; E1.10
`PC JOIN {'rows': 300, 'mols': 12, 'fail': 0}`. Leaderboard: our rank **34 / 2,956** (1st 0.484, 50th 0.438).
Next (2026-10-11, 5 slots, by value): E1.10 (join) + E1.9 from vaibhavsinghkaira; B3.2 (mu 0.25 + keep PCL), B3.3
(mu 0.1), B3.4 (mu 0.5) from busypersonn. E1.7/E1.8 (knobs) after that.
**B4 step 1 (2026-10-10 evening):** `kaggle_b4/pubchem_store.py` (Kaggle script `busypersonn/casmi26-b4-store`, GPU T4,
internet on): CID-Mass (formula + monoisotopic mass, no RDKit) -> 150-1200 Da neutral organic formulas with carbon;
popularity = distinct (CID, SID) / (CID, PMID) pairs (B3's definition); SMILES + InChIKey14 aligned by CID; Arrow
buffers (Python strings for ~110M rows would not fit); mass-sorted zstd shards of 10M rows. Tested locally end to
end on 3,000-line samples of the real FTP files. B3.3 (mu 0.1) pushed; B3.4 (mu 0.5) built, waits for a slot.
- **Store v1 ERROR** (after 115 s): CID-Mass kept 113,659,719 CIDs; SID counts 124.7M CIDs, PMID 2.59M CIDs; then
  `ArrowInvalid: offset overflow` concatenating SMILES (plain `string` = 32-bit offsets, > 2 GB). **v2:** `large_string`
  everywhere, and the table is no longer `.filter()`ed (shards take only valid row indices, no full copy). Re-tested
  locally; pushed 18:10 IST. B3.3 log OK (mu 0.1); B3.4 (mu 0.5) pushed.
- **Store v2 COMPLETE (516 s):** 113,659,718 PubChem structures (150-1200 Da, neutral organic), 2,472,125 with
  PubMed links, table 14.4 GB in memory, 12 mass-sorted zstd shards (`busypersonn/casmi26-b4-store` output `store/`).
  B3.4 log OK (mu 0.5). Next: B4 step 2 = the PubChem channel in `casmi/` (window, pre-filter, fp score, join).
**Pre-run backlog (2026-10-10 20:30 IST, all 4 GPU slots):** E1.10.1 (join gate 0.9) and E1.10.2 (join N 10) on
vaibhavsinghkaira; B3.5 (mu 0.25 + lib_tau 0.6) and B3.6 (mu 0.25 + w_lib 20) on busypersonn. Submission order
after 2026-10-11's five: E1.10.x by E1.10's score, then B3.5/B3.6, then E1.7/E1.8.

## B4 step 2: our PubChem channel (2026-10-10 night) -> built, waiting for Vipin's GPU slots
- **Design (minimal code):** `casmi/pubchem.py` -> per molecule every store row within +-10 ppm of the consensus mass,
  minus pool structures, pre-filtered to the 50 most documented (log1p SID + log1p PMID) + 50 best fingerprint fits
  (Tanimoto to the predicted fingerprint; windows > 20,000 rows are cut to the 20,000 most documented first). The
  rows are **appended to the candidate DB** (`pubchem.extend`, pool row wins a key clash, mass-sorted), so library,
  analog, MetFrag-lite, fingerprint, ranker and popularity score them like pool candidates: PubChem-only answers can now
  reach rank 1 (the lesson of V18). Known bias: ranker v3 has `in_coconut` as a feature, extras are 0.
- **predict.py:** env `CASMI_PUBCHEM_STORE` (+ `CASMI_PC_KPOP`, `CASMI_PC_KFP`); fingerprint predicted once and reused;
  log line `B4 HEALTH | PubChem extras at rank 1: x of 400 | in the lists: y`.
- **validate.py:** with `CASMI_PUBCHEM_STORE`, three more views: p1+pc, p2+pc (do extras hurt?) and **p2 pc** (truth
  removed from the pool, only reachable via PubChem); grid `b4` = B3 mu {0, 0.25, 0.5}. Prints how many CV truths the
  pre-filter kept.
- **Tests:** `tests/test_pubchem.py` (window, pool exclusion, popularity + fingerprint pick, extend order); all pass.
- **Kaggle:** `busypersonn/casmi26-b4` (CV) and `busypersonn/casmi26-b4-1` (submit: B3 mu 0.25 + extras), built by
  `python kaggle_b2/make.py 4 b4-1`; assets dataset updated with pubchem.py first. Both wait for B3.5/B3.6 to free
  Vipin's two GPU slots.
- **2026-10-11 09:10 IST:** backlog logs OK (B3.5, B3.6; E1.10.1 join rows 300, E1.10.2 rows 120, 0 fail). B4 CV
  (`casmi26-b4`) and B4.1 pushed on Vipin's GPU. Submitted 4: B3.3 (mu 0.1), B3.4 (mu 0.5), B3.5 (mu 0.25 + gate
  0.6) from busypersonn; **E1.10 (join)** from vaibhavsinghkaira. Last slot kept for B4.1 after its log check.
  Waiting: E1.9, E1.10.1, E1.10.2, B3.2, B3.6, E1.7, E1.8.

---

## Template for the next entry
```
## S<n> <title> (<date>) -> <LB score or status>
- **Goal:**
- **Changes:** files and what changed
- **Commands:** exact commands, where they ran (laptop / Kaggle) and runtime
- **Settings:** weights / hyperparameters / model files
- **CV:** p1 / p2 / p3 / p2-noPCL (grid name)
- **Result:** public LB, rank, Kaggle runtime; projected vs actual
- **Verdict:** worked / failed / neutral, and why
- **Backup:** backup/<folder> (+ zip), backup.md row
- **Lessons / next:**
```
