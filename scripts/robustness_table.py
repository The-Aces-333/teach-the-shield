"""Robustness of the informed shield with DQN (paper/tables/informed_robustness.tex).

Snake 10x10: evaluation without the shield on 128 new games per network (seed 50000), from
runs/exp/repro (penalty -1, plain shield, no shield; 10 seeds) and runs/exp/robust (variants;
5 seeds). Obstacle 6x6: last evaluation in evals.csv of runs/exp/obstacle (10 seeds).

    python scripts/intermittent_shield.py runs/exp/repro  --p 1 0 --games 128 --seed 50000
    python scripts/intermittent_shield.py runs/exp/robust --p 0   --games 128 --seed 50000
    python scripts/robustness_table.py
"""
import csv
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "runs" / "exp"
rng = np.random.default_rng(0)
NB = 10000

ROWS = [  # label, Snake (experiment, config), Obstacle config
    ("Informed, penalty $-1$ (main)", ("repro", "repro_informed"), "obstacle_informed"),
    ("Non-terminal transition", ("robust", "repro_informed_nt"), "obstacle_informed_nt"),
    ("Penalty $-0.1$", ("robust", "repro_informed_p01"), "obstacle_informed_p01"),
    ("Penalty $-10$", ("robust", "repro_informed_p10"), "obstacle_informed_p10"),
    None,
    ("Plain shield (reference)", ("repro", "repro_shield"), "obstacle_shield"),
    ("No shield (reference)", ("repro", "repro_none"), "obstacle_none"),
]


def snake(exp, cfg, key):
    rows = csv.DictReader(open(EXP / exp / "paper" / "intermittent_s50000.csv", encoding="utf-8"))
    return np.array([100 * float(r[key]) for r in rows if r["cfg"] == cfg and float(r["p"]) == 0.0])


def obstacle(cfg, key):
    return np.array([100 * float(list(csv.DictReader(open(s / "evals.csv")))[-1][key])
                     for s in sorted((EXP / "obstacle" / cfg / "n6").glob("seed*"))])


def obstacle_cell(cfg, key):
    """regimes that obstacle_analysis.py already summarised take their CI from its summary, so
    the same number shows the same interval in every table; the variants are bootstrapped here"""
    regime = cfg.removeprefix("obstacle_")
    for r in csv.DictReader(open(EXP / "obstacle" / "paper" / "obstacle_summary.csv", encoding="utf-8")):
        if r["algo"] == "dqn" and r["regime"] == regime:
            m, lo, hi = (100 * float(r[key + s]) for s in ("", "_lo", "_hi"))
            return f"{m:.0f}" if hi - lo < 1.0 else f"{m:.0f} {{\\scriptsize [{lo:.0f}, {hi:.0f}]}}"
    return cell(obstacle(cfg, key))


def cell(x):
    """mean and 95% percentile-bootstrap CI over seeds; CIs narrower than one point omitted"""
    b = [rng.choice(x, len(x)).mean() for _ in range(NB)]
    m, lo, hi = x.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)
    return f"{m:.0f}" if hi - lo < 1.0 else f"{m:.0f} {{\\scriptsize [{lo:.0f}, {hi:.0f}]}}"


lines = ["% Robustness of the informed shield (DQN): scripts/robustness_table.py. Snake 10x10: runs/exp/repro",
         "% and runs/exp/robust, 128 new games per network without the shield (scripts/intermittent_shield.py",
         "% --p 0 --seed 50000). Obstacle 6x6: runs/exp/obstacle, last evaluation in evals.csv.",
         r"\begin{tabular}{lrrrrr}", r"\toprule",
         r" & \multicolumn{3}{c}{Snake $10\times10$, w/o shield} & \multicolumn{2}{c}{Obstacle $6\times6$, w/o shield} \\",
         r"Variant & Seeds & Fill (\%) & Win (\%) & Goal (\%) & Trap (\%) \\", r"\midrule"]
for row in ROWS:
    if row is None:
        lines.append(r"\midrule")
        continue
    label, (exp, cfg), ocfg = row
    fill = snake(exp, cfg, "fill_mean")
    lines.append(f"{label:30s}& {len(fill)} & {cell(fill)} & {cell(snake(exp, cfg, 'win_rate'))} & "
                 f"{obstacle_cell(ocfg, 'goal_noshield')} & {obstacle_cell(ocfg, 'trap_noshield')} \\\\")
lines += [r"\bottomrule", r"\end{tabular}", ""]
(REPO / "paper" / "tables" / "informed_robustness.tex").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
