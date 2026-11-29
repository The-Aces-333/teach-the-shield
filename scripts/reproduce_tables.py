"""Regenerate every table and figure of the paper from the archived logs, without training,
and check that they match the versions in paper/.

Needs only the logs (runs/exp/<experiment>/..., the runs_logs.zip archive unpacked at the
repository root) and a CPU; takes a few minutes.

    python scripts/reproduce_tables.py            # regenerate and compare
    python scripts/reproduce_tables.py --keep     # leave the regenerated files in paper/

Without --keep, paper/tables and paper/figures are restored afterwards, so the check never
changes the paper. Exit status 1 if any table differs.
"""
from __future__ import annotations

import argparse
import filecmp
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PY = sys.executable

STEPS = [  # (command, files to copy from runs/exp/... into paper/)
    (["obstacle_analysis.py", "runs/exp/obstacle"],
     ["runs/exp/obstacle/paper/obstacle_c3_violations.tex", "runs/exp/obstacle/paper/obstacle_c1_learning.pdf",
      "runs/exp/obstacle/paper/obstacle_c3_curves.pdf", "runs/exp/obstacle/paper/obstacle_final.pdf"]),
    (["obstacle_analysis.py", "runs/exp/refuel"], ["runs/exp/refuel/paper/refuel_c3_violations.tex"]),
    (["scripts/c1_survival.py"], []),
    (["scripts/c3_exposure.py"], []),
    (["scripts/c3_exposure.py", "refuel"], []),
    (["scripts/snake_final_tables.py"], []),
    (["scripts/robustness_table.py"], []),
    (["scripts/duel_table.py"], []),
    (["scripts/ppo_diagnosis_table.py"], []),
    (["scripts/verdicts.py"], []),
]
# tables of the preliminary experiment (appendix of the TMLR version), whose runs are not archived
NOT_REGENERATED = {"results_table.tex", "shield_eval_summary.tex"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--keep", action="store_true", help="keep the regenerated files in paper/")
    a = ap.parse_args()
    tables, figures = REPO / "paper" / "tables", REPO / "paper" / "figures"
    with tempfile.TemporaryDirectory() as tmp:
        ref = Path(tmp)
        shutil.copytree(tables, ref / "tables")
        shutil.copytree(figures, ref / "figures")
        try:
            for cmd, outs in STEPS:
                print(f"$ python {' '.join(cmd)}", flush=True)
                subprocess.run([PY, *cmd], cwd=REPO, check=True, stdout=subprocess.DEVNULL)
                for o in outs:
                    src = REPO / o
                    shutil.copy2(src, (tables if src.suffix == ".tex" else figures) / src.name)
            same, diff = [], []
            for f in sorted((ref / "tables").glob("*.tex")):
                if f.name in NOT_REGENERATED:
                    continue
                (same if filecmp.cmp(f, tables / f.name, shallow=False) else diff).append(f.name)
            print(f"\n{len(same)} tables identical to the paper: {', '.join(same)}")
            if diff:
                print(f"{len(diff)} tables DIFFER: {', '.join(diff)}")
            print(f"not regenerated (preliminary experiment, runs not archived): {', '.join(sorted(NOT_REGENERATED))}")
            print("figures regenerated: obstacle_c1_learning.pdf, obstacle_c3_curves.pdf, obstacle_final.pdf "
                  "(compare by eye: PDF bytes include a timestamp)")
        finally:
            if not a.keep:
                shutil.rmtree(tables); shutil.copytree(ref / "tables", tables)
                shutil.rmtree(figures); shutil.copytree(ref / "figures", figures)
    sys.exit(1 if diff else 0)


if __name__ == "__main__":
    main()
