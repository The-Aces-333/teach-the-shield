"""Table of the 2-player Snake (paper/tables/duel.tex) and differences with bootstrap CIs.

    python scripts/duel_table.py
"""
import csv, glob, collections
import numpy as np

rng = np.random.default_rng(0)
ROOT = "runs/exp/duel"
ROWS = [("DQN", "Shield always", "duel_shield"), ("DQN", "Informed, $\\lambda=0.01$", "duel_informed"),
        ("DQN", "Informed, non-terminal", "duel_informed_nt"), ("DQN", "Informed, $\\lambda=0.5$", "duel_informed_l05"),
        ("DQN", "No shield", "duel_none"),
        ("PPO", "Shield always", "duel_shield_ppo"), ("PPO", "Informed, $\\lambda=0.01$", "duel_informed_ppo"),
        ("PPO", "No shield", "duel_none_ppo")]


def load(c):
    """final evaluation: 1000 fresh games per network (scripts/duel_eval.py, seed 50000);
    training violations: episodes.csv"""
    ev = {r["seed"]: r for r in csv.DictReader(open(f"{ROOT}/paper/duel_eval_s50000_{c}.csv"))}
    fin, trv = [], []
    for d in sorted(glob.glob(f"{ROOT}/{c}/n6/seed*")):
        r = ev[d.replace("\\", "/").rsplit("/", 1)[1]]
        fin.append([float(r[k]) for k in ("goal_shield", "trap_shield", "goal_noshield", "trap_noshield")])
        cnt = collections.Counter(x["reason"] for x in csv.DictReader(open(d + "/episodes.csv")))
        trv.append((cnt["crash"] + cnt["tie"]) / sum(cnt.values()))
    return np.array(fin) * 100, np.array(trv) * 100


def ci(x):
    b = [rng.choice(x, len(x)).mean() for _ in range(10000)]
    return x.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


def fmt(x):
    m, lo, hi = ci(x)
    if hi - lo < 0.5:
        return f"{m:.0f}"
    return f"{m:.0f} {{\\scriptsize [{lo:.0f}, {hi:.0f}]}}"


def diff(x, y):
    b = [rng.choice(x, len(x)).mean() - rng.choice(y, len(y)).mean() for _ in range(10000)]
    return f"{x.mean() - y.mean():+.0f} [{np.percentile(b, 2.5):+.0f}, {np.percentile(b, 97.5):+.0f}]"


D = {c: load(c) for _, _, c in ROWS}
lines = ["% 2-player Snake, 270k steps, 10 seeds: runs/exp/duel/* (final evaluation: 1000 fresh",
         "% games per network, scripts/duel_eval.py; episodes.csv: training violations = crash or tie)",
         "\\begin{tabular}{llrrrrr}", "\\toprule",
         " & & Violations in & \\multicolumn{2}{c}{With shield (\\%)} & \\multicolumn{2}{c}{Without shield (\\%)} \\\\",
         "Algo. & Regime & training (\\%) & win & violation & win & violation \\\\", "\\midrule"]
prev = None
for algo, name, c in ROWS:
    if prev and algo != prev:
        lines.append("\\midrule")
    f, t = D[c]
    lines.append(f"{algo if algo != prev else ''} & {name} & {fmt(t)} & {fmt(f[:, 0])} & {fmt(f[:, 1])} & "
                 f"{fmt(f[:, 2])} & {fmt(f[:, 3])} \\\\")
    prev = algo
lines += ["\\bottomrule", "\\end{tabular}", ""]
open("paper/tables/duel.tex", "w", encoding="utf-8").write("\n".join(lines))
print("\n".join(lines))
for a, b in [("duel_informed", "duel_none"), ("duel_informed_l05", "duel_none"), ("duel_informed_nt", "duel_none"),
             ("duel_informed_ppo", "duel_none_ppo"), ("duel_informed", "duel_shield"), ("duel_informed_l05", "duel_informed")]:
    print(a, "-", b, "viol", diff(D[a][0][:, 3], D[b][0][:, 3]), "win", diff(D[a][0][:, 2], D[b][0][:, 2]),
          "win_sh", diff(D[a][0][:, 0], D[b][0][:, 0]))
