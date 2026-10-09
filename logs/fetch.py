"""Save a Kaggle run's log into logs/<slug>.log and print its health lines (codeimple.md section 2).

    python logs/fetch.py vaibhavsinghkaira/casmi26-v18-e1-7 busypersonn/casmi26-b3-1 ...

busypersonn kernels are read with Vipin's token file; nothing else is downloaded (outputs are 70+ MB of libraries).
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEAMMATE = r"C:\Users\acer\.kaggle_teammate\access_token"
HEALTH = ("weights", "popularity from", "drop PCL-only", "ranker added", "wrote submission", "merge stats",
          "CLAW STAGE SCORED", "fused submission", "pool popularity re-rank", "popularity prior", "Traceback", "Error")

for ref in sys.argv[1:]:
    env = {**os.environ, **({"KAGGLE_API_TOKEN": TEAMMATE} if ref.startswith("busypersonn/") else {})}
    status = subprocess.run(["kaggle", "kernels", "status", ref], capture_output=True, text=True, env=env).stdout.strip()
    print(f"== {ref}: {status.rsplit('.', 1)[-1]}")
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["kaggle", "kernels", "output", ref, "-p", tmp, "-q", "--file-pattern", r"\.log$"],
                       capture_output=True, text=True, env=env, timeout=300)
        logs = list(Path(tmp).glob("*.log"))
        if not logs:
            print("   no log yet")
            continue
        raw = logs[0].read_text(encoding="utf-8", errors="replace")
    (HERE / f"{ref.split('/')[1]}.log").write_text(raw, encoding="utf-8")
    try:
        text = "".join(e.get("data", "") for e in json.loads(raw))
    except ValueError:
        text = raw
    for line in dict.fromkeys(text.splitlines()):
        if any(h in line for h in HEALTH) and "Warning" not in line:
            print("  ", line[:180])
