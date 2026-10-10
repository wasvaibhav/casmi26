"""Build one-change variants of the public V18 notebook (0.425) as separate private kernels.

    python kaggle_v18/variants.py e1 e2 e3      -> data/kaggle/v18_<name>/ (notebook + kernel-metadata.json)
    kaggle kernels push -p data/kaggle/v18_<name>

Base: reference/pub_enveda-casmi-2026-v18-sovereign-zenith/ (pulled 2026-10-07, unchanged code).
Each variant is a list of exact text replacements in the notebook's code; each must match exactly once.
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "reference" / "pub_enveda-casmi-2026-v18-sovereign-zenith"

PROMO = "if (S is not None and float(S) > S_TAU and pop_top >= POP_TAU) or (rel > 250.0):"
VARIANTS = {
    # A2 looser promotion: more confident PubChem proposals take rank 1
    "e1": [("S_TAU, POP_TAU = 6.0, 5.0", "S_TAU, POP_TAU = 5.5, 4.0"), (PROMO, PROMO.replace("250.0", "150.0"))],
    # A2 tighter promotion: fewer PubChem proposals take rank 1
    "e2": [("S_TAU, POP_TAU = 6.0, 5.0", "S_TAU, POP_TAU = 6.5, 6.0"), (PROMO, PROMO.replace("250.0", "400.0"))],
    # A3-lite: proposals that are not promoted always get slots 2/4/6/8/10 instead of 4/8/12/16/20
    "e3": [("slots = SLOTS_AGG if rel > REL_TH else SLOTS_GENTLE", "slots = SLOTS_AGG")],
    # E1.1 = E1 (0.439) loosened further; Kaggle slugs allow no dots, so the kernel is casmi26-v18-e1-1
    "e1-1": [("S_TAU, POP_TAU = 6.0, 5.0", "S_TAU, POP_TAU = 5.0, 3.0"), (PROMO, PROMO.replace("250.0", "100.0"))],
}
E1 = VARIANTS["e1"]  # best so far (0.439); E1.x = E1 + one more change
VARIANTS.update({
    # E1.2: pool popularity re-rank 0.15 -> 0.25 (the same raise gave +0.005 in the other public line, 0.404 -> 0.409)
    "e1-2": E1 + [("POOLPOP_MU = 0.15", "POOLPOP_MU = 0.25")],
    # E1.3: more weight on engine 2 in the final fusion (0.6 was inherited, never tuned)
    "e1-3": E1 + [("ALPHA, KRR = 0.6, 3.0", "ALPHA, KRR = 0.8, 3.0")],
    # E1.4: more well-documented PubChem structures always in the PubChem shortlist (feeds the promotion)
    "e1-4": E1 + [("POP_LAM, POP_UNION = 0.25, 200", "POP_LAM, POP_UNION = 0.25, 500")],
    # E1.5 / E1.6: the opposite directions of E1.3 (ALPHA 0.8 -> 0.431) and E1.2 (POOLPOP_MU 0.25 -> 0.425)
    "e1-5": E1 + [("ALPHA, KRR = 0.6, 3.0", "ALPHA, KRR = 0.45, 3.0")],
    "e1-6": E1 + [("POOLPOP_MU = 0.15", "POOLPOP_MU = 0.08")],
    # E1.7: softer reciprocal-rank fusion (KRR 3 -> 5: lower ranks of both engines count more)
    "e1-7": E1 + [("ALPHA, KRR = 0.6, 3.0", "ALPHA, KRR = 0.6, 5.0")],
    # E1.8: longer base list from engine 1 (TOPN 60 -> 100) before popularity, simulators and fusion
    "e1-8": E1 + [("TOPN, ICE_LAM, ICE_BUDGET, ICE_PC = 60, 1.0, 5400, True", "TOPN, ICE_LAM, ICE_BUDGET, ICE_PC = 100, 1.0, 5400, True")],
    # E1.9: PubChem merge/promotion also for molecules with library similarity 0.90-0.95 (LIB_TAU 0.9 -> 0.95)
    "e1-9": E1 + [("LIB_TAU, REL_TH = 0.9, 600.0", "LIB_TAU, REL_TH = 0.95, 600.0")],
})

# E1.10 = E1 + PubChem join: the top PubChem proposals enter engine 1 as ordinary candidates and the ranker places them
# (idea + pc_join.py from huseyinemreaksoy's public 0.420 notebook, Apache-2.0; +0.011 there). V18's promotion/merge
# stay. Gate lib_max < 0.7 on the scoring rerun only, so the commit run exercises the join on every smoke molecule.
PC_JOIN = (ROOT / "reference" / "pub_casmi26-v4n-fusion-pubchem-on-public-0-421" / "pc_join.py").read_text(encoding="utf-8")
ENGINE_READY = "print('engine ready; ranker features', len(RK_FEATS), 'boosters', len(RK_B), f'{time.time()-T0:.0f}s')"
JOIN_SETUP = f"""
# E1.10: PubChem join setup
open('/kaggle/working/pc_join.py', 'w').write({PC_JOIN!r})
sys.path.insert(0, '/kaggle/working')
import pc_join
from casmi import frag as fragmod
pc_join.install(E, V, 'first')
JOIN_N, JOIN_MAX_LIB = 25, 0.7
JOIN_STATS = dict(rows=0, mols=0, fail=0)
print('PC JOIN installed: N', JOIN_N, 'max lib', JOIN_MAX_LIB, '| gate on rerun only:', IS_RERUN)
"""
RUN = "            C, X, F, names, info = V.run(spectra, target)\n"
JOIN_RUN = """            _recs, _out = [], {}
            try:
                _p = PC.get(mid) or PC.get(str(mid))
                if _p and _p.get('pc') and (not IS_RERUN or pc_join.library_max(E, spectra, target) < JOIN_MAX_LIB):
                    _n = min(JOIN_N, len(_p['pc']))
                    _recs = pc_join.build_records(_p['pc'][:_n], _p['pc_keys'][:_n], chem, fragmod, P.bits)
                    _recs = [r for r in _recs if abs(r['mass'] - target) <= target * 30e-6]
            except Exception as _e:
                if not IS_RERUN:
                    raise
                print('PC JOIN FAILED -> no injection', mid, repr(_e)); _recs = []; JOIN_STATS['fail'] += 1
            pc_join.set_injection(E, _recs)
            try:
                C, X, F, names, info = V.run(spectra, target)
            except Exception as _e:
                if not _recs or not IS_RERUN:
                    raise
                print('JOINED RUN FAILED -> run without injection', mid, repr(_e)); JOIN_STATS['fail'] += 1
                pc_join.set_injection(E, []); C, X, F, names, info = V.run(spectra, target)
            _inj = pc_join.injected_info(E)
            _out = {len(C.pid) - len(_inj) + t: d['pc_smiles'] for t, d in enumerate(_inj)}   # keep PubChem's SMILES
            JOIN_STATS['rows'] += len(_inj); JOIN_STATS['mols'] += int(len(_inj) > 0)
            pc_join.set_injection(E, [])
            if (gi + 1) % 50 == 0:                                # per-SMILES caches of injected rows grow per molecule
                for _fm, _c in (('fragnet', '_GEN'), ('frag2', '_GF'), ('frag2', '_GC')):
                    if _fm in V.mods and hasattr(V.mods[_fm], _c):
                        getattr(V.mods[_fm], _c).clear()
"""
APPEND = "seen.add(k); smis.append(C.smiles[i]);"
DONE = "print('errors', n_err, '| popularity re-ranked lists', n_pp)"
VARIANTS["e1-10"] = E1 + [
    (ENGINE_READY, ENGINE_READY + "\n" + JOIN_SETUP),
    (RUN, JOIN_RUN),
    (APPEND, "seen.add(k); smis.append(_out.get(int(i), C.smiles[i]));"),
    (DONE, DONE + "\nprint('PC JOIN', JOIN_STATS, '(rows = injected candidates, mols = molecules with >= 1)')"),
]

# E1.10.x = follow-ups of E1.10 (named after it): join for more molecules / fewer injected candidates
VARIANTS["e1-10-1"] = VARIANTS["e1-10"] + [("JOIN_N, JOIN_MAX_LIB = 25, 0.7", "JOIN_N, JOIN_MAX_LIB = 25, 0.9")]
VARIANTS["e1-10-2"] = VARIANTS["e1-10"] + [("JOIN_N, JOIN_MAX_LIB = 25, 0.7", "JOIN_N, JOIN_MAX_LIB = 10, 0.7")]


def build(name):
    nb = json.loads(next(BASE.glob("*.ipynb")).read_text(encoding="utf-8"))
    for old, new in VARIANTS[name]:
        hits = [c for c in nb["cells"] if c["cell_type"] == "code" and old in "".join(c["source"])]
        assert len(hits) == 1 and "".join(hits[0]["source"]).count(old) == 1, f"{name}: not exactly one match: {old}"
        src = "".join(hits[0]["source"]).replace(old, new)
        hits[0]["source"] = src.splitlines(keepends=True)
    meta = json.loads((BASE / "kernel-metadata.json").read_text(encoding="utf-8"))
    meta.pop("id_no", None)
    owner = os.environ.get("CASMI_KAGGLE_OWNER", "vaibhavsinghkaira")  # busypersonn = Vipin's account
    meta.update(id=f"{owner}/casmi26-v18-{name}", title=f"casmi26-v18-{name}",
                code_file=f"casmi26-v18-{name}.ipynb", is_private=True)
    out = ROOT / "data" / "kaggle" / f"v18_{name}"
    out.mkdir(parents=True, exist_ok=True)
    (out / meta["code_file"]).write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(name, "->", out, VARIANTS[name])


if __name__ == "__main__":
    for n in sys.argv[1:]:
        build(n)
