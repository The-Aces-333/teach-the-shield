"""Final Snake tables (paper/tables/snake_final*.tex, Snake columns of
informed_robustness.tex) and differences with bootstrap CIs, from the evaluation on
fresh games (seed 50000, distinct from the 64 that decide the training cut-off).

    python scripts/intermittent_shield.py runs/exp/repro --p 1 0 --games 128 --seed 50000
    python scripts/intermittent_shield.py runs/exp/robust --p 0 --games 128 --seed 50000
    python scripts/snake_final_tables.py
"""
import csv
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
rng = np.random.default_rng(0)
NB = 10000
ROWS = [("shield", "Shield always"), ("sudden", "Sudden switch-off"), ("smooth", "Smooth switch-off"),
        ("informed", "Informed shield"), ("none", "No shield")]


def load(exp):
    path = REPO / "runs" / "exp" / exp / "paper" / "intermittent_s50000.csv"
    return list(csv.DictReader(open(path, encoding="utf-8")))


def vals(rows, cfg, p, key):
    return np.array([100 * float(r[key]) for r in rows if r["cfg"] == cfg and float(r["p"]) == p])


def ci(x):
    b = [rng.choice(x, len(x)).mean() for _ in range(NB)]
    return x.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


def cell(x):
    m, lo, hi = ci(x)
    if hi - lo < 1.0:
        return f"{m:.0f}"
    return f"{m:.0f} {{\\scriptsize [{lo:.0f}, {hi:.0f}]}}"


def diff(x, y):
    b = [rng.choice(x, len(x)).mean() - rng.choice(y, len(y)).mean() for _ in range(NB)]
    return f"{x.mean() - y.mean():+.1f} [{np.percentile(b, 2.5):+.1f}, {np.percentile(b, 97.5):+.1f}]"


def crashes(sfx):
    """training crashes per seed: up to 2M steps, in (2M, 6M] (window common to all
    runs: the smooth switch-off goes from 2M to 6M and no run is cut before 6M) and in (6M, end]"""
    out = {}
    for cfg, _ in ROWS:
        cb, cw, ca, end = [], [], [], []
        for s in sorted((REPO / "runs/exp/repro" / f"repro_{cfg}{sfx}" / "n10").glob("seed*")):
            r = list(csv.DictReader(open(s / "episodes.csv")))
            g = np.array([int(x["global_step"]) for x in r])
            c = np.array([x["reason"] == "crash" for x in r])
            cb.append(c[g <= 2_000_000].sum()); cw.append(c[(g > 2_000_000) & (g <= 6_000_000)].sum())
            ca.append(c[g > 6_000_000].sum()); end.append(g.max())
        out[cfg] = (np.array(cb), np.array(cw), np.array(ca), np.array(end))
    return out


def ratio(x, y):
    """ratio of means x/y with bootstrap CI over seeds"""
    b = [rng.choice(x, len(x)).mean() / rng.choice(y, len(y)).mean() for _ in range(NB)]
    return f"{x.mean() / y.mean():.2f} [{np.percentile(b, 2.5):.2f}, {np.percentile(b, 97.5):.2f}]"


def fmt_k(v):
    return "0" if v == 0 else f"{round(v, -2):,.0f}".replace(",", "{,}")


rep = load("repro")
for sfx, name, algo in (("", "snake_final", "DQN"), ("_ppo", "snake_final_ppo", "PPO")):
    cr = crashes(sfx)
    lines = [f"% Snake 10x10, {algo}, 10 seeds: runs/exp/repro (final evaluation with 128 fresh games:",
             "% scripts/intermittent_shield.py --p 1 0 --games 128 --seed 50000; table: scripts/snake_final_tables.py)",
             r"\begin{tabular}{lrrrrrrr}", r"\toprule",
             r" & \multicolumn{2}{c}{Crashes in training} & With shield & \multicolumn{4}{c}{Without shield (\%)} \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-4}\cmidrule(lr){5-8}",
             r"Regime & $\le$2M & 2M--6M & fill (\%) & fill & win & crash & starve \\", r"\midrule"]
    for cfg, label in ROWS:
        c = f"repro_{cfg}{sfx}"
        p0 = [r for r in rep if r["cfg"] == c and float(r["p"]) == 0.0]
        crash = np.array([100 * (float(r["wall"]) + float(r["body"])) / float(r["games"]) for r in p0])
        starve = np.array([100 * float(r["starve"]) / float(r["games"]) for r in p0])
        lines.append(f"{label:18s}& {fmt_k(cr[cfg][0].mean())} & {fmt_k(cr[cfg][1].mean())} & "
                     f"{cell(vals(rep, c, 1.0, 'fill_mean'))} & {cell(vals(rep, c, 0.0, 'fill_mean'))} & "
                     f"{cell(vals(rep, c, 0.0, 'win_rate'))} & {cell(crash)} & {cell(starve)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    (REPO / "paper" / "tables" / f"{name}.tex").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"== {algo}")
    for cfg, _ in ROWS:
        c = f"repro_{cfg}{sfx}"
        print(f"  {cfg:9s} p1 fill {cell(vals(rep, c, 1.0, 'fill_mean'))} win {cell(vals(rep, c, 1.0, 'win_rate'))}"
              f" | p0 fill {cell(vals(rep, c, 0.0, 'fill_mean'))} win {cell(vals(rep, c, 0.0, 'win_rate'))}"
              f" forb(p1) {vals(rep, c, 1.0, 'forbidden_rate').mean():.2f}%"
              f" body(p0) {np.mean([float(r['body']) for r in rep if r['cfg'] == c and float(r['p']) == 0]):.1f}/128")
    f = {cfg: vals(rep, f"repro_{cfg}{sfx}", 0.0, "fill_mean") for cfg, _ in ROWS}
    w = {cfg: vals(rep, f"repro_{cfg}{sfx}", 0.0, "win_rate") for cfg, _ in ROWS}
    sd, sm = cr["sudden"], cr["smooth"]
    print(f"  C3 crashes (2M,6M] sudden/smooth {ratio(sd[1], sm[1])}; per unshielded step (4M vs 2M) "
          f"{ratio(sd[1] / 4.0, sm[1] / 2.0)}; (6M,fin] {ratio(sd[2], sm[2])}; total >2M {ratio(sd[1] + sd[2], sm[1] + sm[2])}")
    for k in ("sudden", "smooth", "none"):
        print(f"  {k}: crashes (2M,6M] {cr[k][1].mean():.0f}, (6M,fin] {cr[k][2].mean():.0f}, mean end {cr[k][3].mean() / 1e6:.1f}M")
    for a, b in (("shield", "none"), ("informed", "none"), ("informed", "shield"), ("smooth", "sudden"),
                 ("sudden", "none"), ("smooth", "none"), ("informed", "sudden"), ("informed", "smooth")):
        print(f"  fill {a}-{b} {diff(f[a], f[b])} | win {diff(w[a], w[b])}")

rob = load("robust")
print("== robust (Snake, p=0)")
for c in ("repro_informed_nt", "repro_informed_p01", "repro_informed_p10"):
    print(f"  {c} n={len(vals(rob, c, 0.0, 'fill_mean'))} fill {cell(vals(rob, c, 0.0, 'fill_mean'))}"
          f" win {cell(vals(rob, c, 0.0, 'win_rate'))}")
