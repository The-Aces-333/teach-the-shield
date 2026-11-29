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


def cell2(x):
    """value with two significant decimals and CI (crashes per 1000 steps)"""
    m, lo, hi = ci(x)
    d = 2 if m < 10 else 1
    return f"{m:.{d}f} {{\\scriptsize [{lo:.{d}f}, {hi:.{d}f}]}}"


def diff(x, y):
    b = [rng.choice(x, len(x)).mean() - rng.choice(y, len(y)).mean() for _ in range(NB)]
    return f"{x.mean() - y.mean():+.1f} [{np.percentile(b, 2.5):+.1f}, {np.percentile(b, 97.5):+.1f}]"


def crashes(sfx):
    """training crashes per seed: up to 2M steps, in (2M, 6M] (the smooth switch-off goes from 2M
    to 6M) and in (6M, end], plus the steps each run played in (2M, 6M]. Some runs reach the
    stopping criterion before 6M (three PPO runs with the sudden switch-off, two unshielded PPO
    runs and most informed DQN runs), so the window is compared as a rate per million steps
    played in it, not as a count."""
    out = {}
    for cfg, _ in ROWS:
        cb, cw, ca, end = [], [], [], []
        for s in sorted((REPO / "runs/exp/repro" / f"repro_{cfg}{sfx}" / "n10").glob("seed*")):
            r = list(csv.DictReader(open(s / "episodes.csv")))
            g = np.array([int(x["global_step"]) for x in r])
            c = np.array([x["reason"] == "crash" for x in r])
            cb.append(c[g <= 2_000_000].sum()); cw.append(c[(g > 2_000_000) & (g <= 6_000_000)].sum())
            ca.append(c[g > 6_000_000].sum()); end.append(g.max())
        end = np.array(end, float)
        w = (np.minimum(end, 6_000_000) - 2_000_000) / 1e6  # millions of steps played in (2M, 6M]
        out[cfg] = (np.array(cb), np.array(cw), np.array(ca), end, w)
    return out


def unshielded(cfg, w):
    """millions of steps played without the shield in (2M, 6M], given w millions played there:
    sudden, all of them; smooth, the shield is applied with probability 1 - (t - 2M) / 4M, so the
    expected unshielded steps are w^2 / 8 (2M for a full window)"""
    return w if cfg == "sudden" else w ** 2 / 8.0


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
             r" & \multicolumn{2}{c}{Training crashes} & With shield & \multicolumn{4}{c}{Without shield} \\",
             r" & \multicolumn{2}{c}{per $10^6$ steps} & & & & & \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-4}\cmidrule(lr){5-8}",
             r" & & & board & board & games & crashes per & games \\",
             r"Regime & $\le$2M & 2M--6M & filled (\%) & filled (\%) & won (\%) & 1000 steps & starved (\%) \\",
             r"\midrule"]
    for cfg, label in ROWS:
        c = f"repro_{cfg}{sfx}"
        p0 = [r for r in rep if r["cfg"] == c and float(r["p"]) == 0.0]
        per1k = np.array([1000 * (float(r["wall"]) + float(r["body"])) / (float(r["steps_mean"]) * float(r["games"]))
                          for r in p0])
        starve = np.array([100 * float(r["starve"]) / float(r["games"]) for r in p0])
        lines.append(f"{label:18s}& {fmt_k(cr[cfg][0].mean() / 2)} & {fmt_k((cr[cfg][1] / cr[cfg][4]).mean())} & "
                     f"{cell(vals(rep, c, 1.0, 'fill_mean'))} & {cell(vals(rep, c, 0.0, 'fill_mean'))} & "
                     f"{cell(vals(rep, c, 0.0, 'win_rate'))} & {cell2(per1k)} & {cell(starve)} \\\\")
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
    print(f"  C3 crashes per 1M steps played in (2M,6M], sudden/smooth {ratio(sd[1] / sd[4], sm[1] / sm[4])}; "
          f"per unshielded step {ratio(sd[1] / unshielded('sudden', sd[4]), sm[1] / unshielded('smooth', sm[4]))}; "
          f"(6M,fin] {ratio(sd[2], sm[2])}")
    for k in ("sudden", "smooth", "none", "informed"):
        print(f"  {k}: crashes (2M,6M] {cr[k][1].mean():.0f} ({(cr[k][1] / cr[k][4]).mean():.0f} per 1M played), "
              f"(6M,fin] {cr[k][2].mean():.0f}, runs ending before 6M {int((cr[k][3] < 6e6).sum())}, "
              f"mean end {cr[k][3].mean() / 1e6:.1f}M")
    for a, b in (("shield", "none"), ("informed", "none"), ("informed", "shield"), ("smooth", "sudden"),
                 ("sudden", "none"), ("smooth", "none"), ("informed", "sudden"), ("informed", "smooth")):
        print(f"  fill {a}-{b} {diff(f[a], f[b])} | win {diff(w[a], w[b])}")

rob = load("robust")
print("== robust (Snake, p=0)")
for c in ("repro_informed_nt", "repro_informed_p01", "repro_informed_p10"):
    print(f"  {c} n={len(vals(rob, c, 0.0, 'fill_mean'))} fill {cell(vals(rob, c, 0.0, 'fill_mean'))}"
          f" win {cell(vals(rob, c, 0.0, 'win_rate'))}")
