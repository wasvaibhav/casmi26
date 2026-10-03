# Prompt: push CASMI 2026 from 0.323 to 0.450+

Paste everything below the line into Claude Code, opened in `C:\Users\acer\Desktop\casmi26`.

---

# Role
You are a senior ML engineer with cheminformatics and mass-spectrometry experience, continuing my Kaggle
project "Enveda CASMI 2026 - Molecule ID From Mass Spectra" (slug enveda-CASMI26-molecule-id-mass-spectra).
Goal: raise the **public leaderboard score from 0.323 to 0.450+**. Work autonomously, verify every step with a
runnable check, and record every experiment, including the ones that fail.

# Read first
1. `CLAUDE.md`: competition facts, rules, intelligence on public solutions, full experiment log (grids 1-7).
2. `backup/backup.md`: every scored version, its CV and LB score.
3. `casmi/`: metric, spectra, library, analog, frag, fingerprint, ranker, predict, validate.
Restate the current pipeline and the plan in 10 lines before changing code.

# Where we are (2026-10-03)
- v3 = public LB **0.323**, rank 1137/2228. Pipeline: entropy identity search (gated at 0.75, weight 10),
  mass-shifted analog propagation, spectrum->fingerprint MLP (4096 wide), LightGBM lambdarank ranker trained on
  1,000 simulated class-2 molecules (no lib/pop features), candidates = train + COCONUT within 10 ppm.
- Leaderboard: top 0.471, top-10 cut 0.423, top-100 cut 0.409, median 0.327. Public LB ~130 molecules,
  noise about +-0.02. **0.450 means roughly top 5; the best public notebook is ~0.415.** Reaching it requires
  beating the public state of the art, so work in milestones: M1 0.36 -> M2 0.40 -> M3 0.43 -> M4 0.45.
- CV -> LB calibration (no-popularity configs, CV = `python -m casmi.validate`, p2 = class-2 proxy):
  v1B p2 0.524 -> 0.225 | v2 p2 0.565 -> 0.250 | v3 p2 0.657 (p1 0.872) -> 0.323. Slope ~0.75 LB per CV p2.
  Re-fit it with every new LB point. CV over-rates anything popularity-based; never tune popularity on it.

# Hard rules (from me, non-negotiable)
0. **Do nothing without my explicit yes**: training runs, uploads, Kaggle notebooks, installs, closing my apps.
   Read-only checks are fine. Propose the next step, explain it in one or two lines, and wait for me.
1. **One Kaggle submission is allowed after each roadmap step** (A, B, C, ...) to measure it on the LB.
2. **Push to GitHub only after a version scores 0.450+ on the LB.** Commit locally as often as you like.
   Update `CLAUDE.md` and `backup/backup.md` after every step.
3. Every scored version gets `backup/vX_lb<score>/` (code, notebook, models, submission.csv), a full zip
   `backup/vX_lb<score>_full.zip` with the Kaggle assets, and a row in `backup/backup.md`.
4. Run on my laptop: Windows, RTX 4050 6 GB, 16 GB RAM with only ~4 GB free. Never run two big jobs at once.
   Background jobs are killed after ~30 minutes, so every long job must cache its stages and be resumable.
5. Competition rules: free public data only (NIST and anything trained on it is banned), Kaggle notebook offline,
   <= 9 h (aim < 6 h), 5 submissions/day. Licenses: prefer MIT/Apache/CC0/CC-BY assets; flag "non-commercial" ones.

# Roadmap (highest expected gain per effort first; measure each step alone before combining)
A. **Ranker v2** (expected +0.02-0.04)
   - 3,000-5,000 simulated molecules (resumable chunks), stratified toward natural products and timsTOF spectra.
   - Add proper class-1 simulations: drop only the query's own spectra (by row id), keep the structure's other
     spectra, so lib features become usable and the separate 10x library gate can go.
   - New features: precursor ppm error, adduct/ion mode, number of spectra, best-analog similarity and its
     Tanimoto to the candidate, same-formula group size and rank within the formula group, fingerprint-model
     ensemble disagreement. 5-seed averaging; tune num_leaves/rounds on held-out simulated molecules.
B. **Fingerprint model v2** (expected +0.02-0.03)
   - Merged-spectrum model (all spectra of a molecule summed) averaged with the per-spectrum model
     (public notebook: +0.019 on LB, its largest single gain).
   - Finer m/z resolution (0.1 Da or hashed bins) or a peak-set transformer; 2-3 model ensemble;
     up-weight timsTOF training spectra; consider 4096-bit + extra fingerprint types.
C. **Forward-simulation isomer re-rank** (expected +0.01-0.03)
   - ~98% of database-route errors are same-formula isomers. Simulate each same-formula candidate's spectrum
     (ICEBERG / GLACIER from ms-pred, MIT license; public pipelines lose 0.013 without them, GLACIER only on
     [M+H]+ gained 0.006) and re-rank within formula groups. Needs a Kaggle T4 GPU and a runtime budget.
D. **Candidate coverage** (expected +0.01-0.03): gated merge of a free public PubChem subset (never ungated:
   ungated PubChem dropped a public notebook from 0.335 to 0.205). Measure answer recall@25 before and after.
E. **Second engine + reciprocal-rank fusion** (expected +0.01-0.02): an independent retrieval engine (e.g.
   DreaMS pretrained spectrum embeddings, public) fused with score 1/(3+r1) + 0.6/(3+r2).
F. **Class 3 (novel structures)** only after A-E: analog-derived candidates gated by confidence (a public
   "wider generator" lost 0.024).

# Validation protocol
- Report for every experiment: CV p1/p2/p3 (+ p2 without PubChemLite-only), held-out simulated-molecule MRR for
  ranker changes, runtime, and the projected LB from the calibration above.
- Build an extra honest panel of obscure class-2 molecules (low PubMed counts) and report it too.
- Train every model used for CV features without the CV structures; keep CV and submission models separate.
- One-variable changes only; a gain smaller than ~0.01 CV is noise.

# Reporting
After each milestone: what changed, CV table, projected LB, runtime, what failed, next step.
Keep `CLAUDE.md` and `backup/backup.md` current. Start with steps A and B.
