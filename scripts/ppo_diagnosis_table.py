"""Table of the error diagnosis in critical states (paper/tables/ppo_diagnosis.tex), from
runs/exp/repro/paper/ppo_diagnosis.csv (scripts/ppo_diagnosis.py). No shield, all segments.

    python scripts/ppo_diagnosis_table.py
"""
import csv
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
rows = list(csv.DictReader(open(REPO / "runs/exp/repro/paper/ppo_diagnosis.csv", encoding="utf-8")))
CFGS = [("DQN", "Informed shield", "repro_informed"), ("DQN", "Shield always", "repro_shield"),
        ("PPO", "Informed shield", "repro_informed_ppo"), ("PPO", "Shield always", "repro_shield_ppo"),
        ("PPO", "Smooth switch-off", "repro_smooth_ppo"), ("PPO", "No shield", "repro_none_ppo")]
lines = ["% scripts/ppo_diagnosis_table.py, from runs/exp/repro/paper/ppo_diagnosis.csv (scripts/ppo_diagnosis.py)",
         r"\begin{tabular}{llrrrrr}", r"\toprule",
         r" & & Critical & \multicolumn{2}{c}{Error per critical state (\%)} & Errors & Fill \\",
         r"Algo. & Regime & states (\%) & immediate & trap & per game & (\%) \\", r"\midrule"]
prev = None
for algo, label, cfg in CFGS:
    sel = [r for r in rows if r["cfg"] == cfg and r["shield"] == "0" and r["bin"] == "0.00-1.00"]
    f = lambda k: np.nanmean([float(r[k]) for r in sel])  # noqa: E731
    errs = np.mean([float(r["steps"]) * float(r["crit"]) * (float(r["err_imm"]) + float(r["err_trap"])) / 64
                    for r in sel])
    if prev and algo != prev:
        lines.append(r"\midrule")
    lines.append(f"{algo if algo != prev else ''} & {label} & {100 * f('crit'):.0f} & {100 * f('err_imm'):.2f} & "
                 f"{100 * f('err_trap'):.2f} & {errs:.1f} & {100 * f('fill_end'):.0f} \\\\")
    prev = algo
lines += [r"\bottomrule", r"\end{tabular}", ""]
(REPO / "paper" / "tables" / "ppo_diagnosis.tex").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
