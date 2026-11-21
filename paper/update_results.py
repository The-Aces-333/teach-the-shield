"""Copy the figures (PDF) and tables (.tex) of an experiment to paper/figures and paper/tables.

    python paper/update_results.py            # from runs/exp/quick/paper
    python paper/update_results.py full       # from runs/exp/full/paper

Run this first: python paper_analysis.py runs/exp/<experimento>
"""
import shutil
import sys
from pathlib import Path

repo = Path(__file__).resolve().parents[1]
exp = sys.argv[1] if len(sys.argv) > 1 else "quick"
src = repo / "runs" / "exp" / exp / "paper"
if not src.exists():
    raise SystemExit(f"{src} does not exist. Run first: python paper_analysis.py runs/exp/{exp}")

dst_fig = repo / "paper" / "figures"
dst_tab = repo / "paper" / "tables"
dst_fig.mkdir(exist_ok=True)
dst_tab.mkdir(exist_ok=True)
n = 0
for f in src.glob("*.pdf"):
    shutil.copy2(f, dst_fig / f.name)
    n += 1
for f in src.glob("*.tex"):
    shutil.copy2(f, dst_tab / f.name)
    n += 1
print(f"Copied {n} files from {src} to paper/figures and paper/tables")
