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
