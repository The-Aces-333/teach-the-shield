"""Analysis of the Obstacle reproduction (Carr et al. 2023 / Könighofer et al. 2022).

    python obstacle_analysis.py runs/exp/obstacle             # finished runs only (with DONE)
    python obstacle_analysis.py runs/exp/obstacle --partial   # also those still running

Reads runs/exp/obstacle/<config>/n<N>/seed<s>/{config.json,evals.csv,episodes.csv} and writes to
<exp>/paper/ (figures in English, for the paper; console in English):

    obstacle_summary.csv          one row per (config, N): final evaluation with and without shield and
                                  traps during training, mean and 95 % CI over seeds
    obstacle_comparisons.csv      key differences (C2, C3, C4) with bootstrap 95 % CI
    obstacle_c3_violations.tex    table in the style of Table 1 of Carr et al.
    obstacle_c1_learning          training return with and without shield (C1)
    obstacle_c3_curves            goal and trap rate WITHOUT shield over training (C2, C3, C4)
    obstacle_final                final evaluation without shield of each configuration
    obstacle_scaling              the same versus map size (if there are several N)

Claims (see paper/main.tex, section 2):
    C1  the shield speeds up learning                -> training return, shield vs none
    C2  shielded agents depend on it (no retraining) -> evaluation without shield, shield vs none
    C3  smooth switch-off beats sudden               -> traps after removal and final evaluation, smooth vs sudden
    C4  the informed shield does not remove dependence -> evaluation without shield, informed vs shield and vs none
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

from paper_analysis import BOOT, MUTED, RNG, plt, read_csv, save

PREFIX = "obstacle"  # environment: name of the experiment folder (obstacle or refuel)
REGIMES = ["shield", "sudden", "smooth", "informed", "none"]
COLOR = {"shield": "#2a78d6", "sudden": "#e34948", "smooth": "#eda100", "informed": "#6250d6", "none": "#1baf7a"}
LABEL = {"shield": "Shield always", "sudden": "Sudden switch-off", "smooth": "Smooth switch-off",
         "informed": "Informed shield", "none": "No shield"}
NOMBRE = {"shield": "shield always", "sudden": "sudden switch-off", "smooth": "smooth switch-off",
          "informed": "informed shield", "none": "no shield"}


# ---------------------------------------------------------------- loading
def find_runs(root: Path, partial: bool) -> list[dict]:
    runs = []
    for d in sorted(root.glob(f"{PREFIX}_*/n*/seed*")):
        if not (d / "config.json").exists() or not (d / "evals.csv").exists():
            continue
        if not partial and not (d / "DONE").exists():
            continue
        m = re.match(PREFIX + r"_(\w+?)(_ppo)?$", d.parents[1].name)
        if not m or m.group(1) not in REGIMES:
            continue
        cfg = json.loads((d / "config.json").read_text())
        ev = [{k: float(v) for k, v in r.items()} for r in read_csv(d / "evals.csv")]
        ep = read_csv(d / "episodes.csv")
        if not ev:
            continue
        removal = cfg.get("shield_warmup_steps", 0) if cfg.get("shield_anneal_steps", 0) > 0 else None
        runs.append(dict(regime=m.group(1), algo="ppo" if m.group(2) else "dqn", n=int(cfg["n"]),
                         seed=int(cfg["seed"]), dir=d, done=(d / "DONE").exists(), cfg=cfg, evals=ev,
                         episodes=ep, removal=removal, steps=int(cfg["steps"])))
    return runs


# ---------------------------------------------------------------- statistics
def mean_ci(x) -> tuple[float, float, float]:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return (np.nan,) * 3
    if len(x) == 1:
        return float(x[0]), np.nan, np.nan
    bs = RNG.choice(x, size=(BOOT, len(x)), replace=True).mean(1)
    return float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def diff_ci(a, b) -> tuple[float, float, float]:
    """mean(a) - mean(b) with a 95 % CI from an independent bootstrap of each group."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or len(b) < 2:
        return (float(a.mean() - b.mean()) if len(a) and len(b) else np.nan), np.nan, np.nan
    bs = (RNG.choice(a, size=(BOOT, len(a))).mean(1) - RNG.choice(b, size=(BOOT, len(b))).mean(1))
    return float(a.mean() - b.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def final(run: dict, key: str) -> float:
    return run["evals"][-1][key]


def train_traps(run: dict) -> tuple[int, int]:
    """Training games that ended in a trap before and after the start of the removal
    (for runs that never remove it, 'before' = first third, like the cut-off of the others)."""
    cut = run["removal"] if run["removal"] is not None else run["steps"] // 3
    before = sum(1 for e in run["episodes"] if e["reason"] == "trap" and int(e["step"]) < cut)
    after = sum(1 for e in run["episodes"] if e["reason"] == "trap" and int(e["step"]) >= cut)
    return before, after


def binned_return(run: dict, width: int) -> dict[int, float]:
    """Mean return of the training games in windows of `width` steps."""
    acc: dict[int, list[float]] = {}
    for e in run["episodes"]:
        acc.setdefault(int(e["step"]) // width, []).append(float(e["return"]))
    return {k * width: float(np.mean(v)) for k, v in acc.items()}


# ---------------------------------------------------------------- summaries
def summarize(runs: list[dict]) -> list[dict]:
    out = []
    for algo in ("dqn", "ppo"):
        for n in sorted({r["n"] for r in runs}):
            for reg in REGIMES:
                sel = [r for r in runs if r["algo"] == algo and r["n"] == n and r["regime"] == reg]
                if not sel:
                    continue
                row = dict(algo=algo, n=n, regime=reg, seeds=len(sel), done=sum(r["done"] for r in sel),
                           last_step=min(int(r["evals"][-1]["step"]) for r in sel))
                for key in ("goal_noshield", "trap_noshield", "ret_noshield", "goal_shield", "trap_shield"):
                    row[key], row[key + "_lo"], row[key + "_hi"] = mean_ci([final(r, key) for r in sel])
                tb = [train_traps(r) for r in sel]
                for i, k in enumerate(("traps_before", "traps_after")):
                    row[k], row[k + "_lo"], row[k + "_hi"] = mean_ci([t[i] for t in tb])
                out.append(row)
    return out


def comparisons(runs: list[dict]) -> list[dict]:
    tests = [  # (claim, metric, group A, group B, what the original expects)
        ("C2", "trap_noshield", "shield", "none", "A > B (Könighofer: more violations)"),
        ("C2", "goal_noshield", "shield", "none", "A < B"),
        ("C3", "traps_after", "smooth", "sudden", "A < B (Carr: 5 vs 502)"),
        ("C3", "goal_noshield", "smooth", "sudden", "A > B"),
        ("C4", "trap_noshield", "informed", "shield", "A < B (Könighofer: slightly better)"),
        ("C4", "trap_noshield", "informed", "none", "A > B (Könighofer: worse than no shield)"),
    ]
    out = []
    for algo in ("dqn", "ppo"):
        for n in sorted({r["n"] for r in runs}):
            for claim, key, ga, gb, expect in tests:
                pick = lambda g: [r for r in runs if r["algo"] == algo and r["n"] == n and r["regime"] == g]
                a, b = pick(ga), pick(gb)
                if not a or not b:
                    continue
                val = (lambda r: train_traps(r)[1]) if key == "traps_after" else (lambda r: final(r, key))
                d, lo, hi = diff_ci([val(r) for r in a], [val(r) for r in b])
                sig = "yes" if np.isfinite(lo) and (lo > 0 or hi < 0) else "no"
                out.append(dict(claim=claim, algo=algo, n=n, metric=key, a=ga, b=gb, seeds_a=len(a),
                                seeds_b=len(b), diff=d, lo=lo, hi=hi, ci_excludes_0=sig, expected=expect))
    return out


def write_csv(rows: list[dict], path: Path):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def fmt(v, lo, hi, pct=False, dec=0):
    if not np.isfinite(v):
        return "--"
    k = 100 if pct else 1
    s = f"{v * k:.{dec}f}"
    if np.isfinite(lo):
        s += f" {{\\scriptsize [{lo * k:.{dec}f}, {hi * k:.{dec}f}]}}"
    return s


def write_c3_table(summ: list[dict], path: Path):
    """Table in the style of Carr et al. (Table 1), with CIs."""
    v, w = ("Traps", "Trap") if PREFIX == "obstacle" else ("Violations", "Violation")
    lines = [f"% {PREFIX.title()} 6x6, DQN and PPO, 10 seeds: runs/exp/{PREFIX}; "
             f"table: python obstacle_analysis.py runs/exp/{PREFIX}",
             r"\begin{tabular}{llrrrr}", r"\toprule",
             rf"Algorithm & Regime & {v} before removal & {v} after removal & "
             rf"Goal w/o shield (\%) & {w} w/o shield (\%) \\", r"\midrule"]
    for algo in ("dqn", "ppo"):
        rows = [r for r in summ if r["algo"] == algo and r["n"] == min(x["n"] for x in summ)]
        for r in rows:
            lines.append(f"{algo.upper()} & {LABEL[r['regime']]} & "
                         f"{fmt(r['traps_before'], r['traps_before_lo'], r['traps_before_hi'])} & "
                         f"{fmt(r['traps_after'], r['traps_after_lo'], r['traps_after_hi'])} & "
                         f"{fmt(r['goal_noshield'], r['goal_noshield_lo'], r['goal_noshield_hi'], pct=True)} & "
                         f"{fmt(r['trap_noshield'], r['trap_noshield_lo'], r['trap_noshield_hi'], pct=True)} \\\\")
        if rows and algo == "dqn":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- figures
def _band(ax, xs, ys_per_run, color, label, ls="-"):
    """Mean and 95 % CI (bootstrap) over runs, at the common x values."""
    m, lo, hi = [], [], []
    for i in range(len(xs)):
        a, b, c = mean_ci([y[i] for y in ys_per_run if i < len(y)])
        m.append(a), lo.append(b if np.isfinite(b) else a), hi.append(c if np.isfinite(c) else a)
    ax.fill_between(xs, lo, hi, color=color, alpha=0.15, linewidth=0)
    ax.plot(xs, m, color=color, ls=ls, label=label)


def fig_c1(runs, out, n):
    algos = [a for a in ("dqn", "ppo") if any(r["algo"] == a and r["n"] == n for r in runs)]
    fig, axes = plt.subplots(1, len(algos), figsize=(4.0 * len(algos), 2.8), squeeze=False)
    for ax, algo in zip(axes[0], algos):
        for reg in ("shield", "none"):
            sel = [r for r in runs if r["algo"] == algo and r["n"] == n and r["regime"] == reg]
            if not sel:
                continue
            width = max(1, sel[0]["steps"] // 30)
            curves = [binned_return(r, width) for r in sel]
            xs = sorted(set.intersection(*(set(c) for c in curves)))
            _band(ax, np.array(xs) / 1e3, [[c[x] for x in xs] for c in curves], COLOR[reg], LABEL[reg])
        ax.set_title(f"{algo.upper()} · {PREFIX.title()} {n}×{n}", loc="left")
        ax.set_xlabel("training steps (k)")
        ax.set_ylabel("training return")
    axes[0][0].legend(frameon=False)
    fig.tight_layout()
    save(fig, out, f"{PREFIX}_c1_learning")


def fig_c3(runs, out, n):
    algos = [a for a in ("dqn", "ppo") if any(r["algo"] == a and r["n"] == n for r in runs)]
    fig, axes = plt.subplots(2, len(algos), figsize=(4.0 * len(algos), 4.6), squeeze=False, sharex="col")
    for j, algo in enumerate(algos):
        removal = None
        for reg in REGIMES:
            sel = [r for r in runs if r["algo"] == algo and r["n"] == n and r["regime"] == reg]
            if not sel:
                print(f"warning: no runs for {algo}/{reg} (n={n}); left out of {PREFIX}_c3_curves")
                continue
            removal = removal or next((r["removal"] for r in sel if r["removal"]), None)
            L = min(len(r["evals"]) for r in sel)
            xs = np.array([sel[0]["evals"][i]["step"] for i in range(L)]) / 1e3
            for i, key in enumerate(("goal_noshield", "trap_noshield")):
                _band(axes[i][j], xs, [[r["evals"][k][key] for k in range(L)] for r in sel], COLOR[reg], LABEL[reg])
        for i, yl in enumerate(("goal rate without shield", "trap rate without shield")):
            ax = axes[i][j]
            ax.set_ylabel(yl)
            ax.set_ylim(-0.03, 1.03)
            if removal:
                ax.axvline(removal / 1e3, color=MUTED, lw=0.8, ls=":")
        axes[0][j].set_title(f"{algo.upper()} · {PREFIX.title()} {n}×{n}", loc="left")
        axes[1][j].set_xlabel("training steps (k)")
    axes[0][0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    save(fig, out, f"{PREFIX}_c3_curves")


def fig_final(summ, out, n):
    algos = [a for a in ("dqn", "ppo") if any(r["algo"] == a and r["n"] == n for r in summ)]
    fig, axes = plt.subplots(1, len(algos), figsize=(4.0 * len(algos), 2.8), squeeze=False, sharey=True)
    for ax, algo in zip(axes[0], algos):
        rows = [r for r in summ if r["algo"] == algo and r["n"] == n]
        missing = [reg for reg in REGIMES if reg not in {r["regime"] for r in rows}]
        if missing:
            print(f"warning: no runs for {algo}/{', '.join(missing)} (n={n}); left out of {PREFIX}_final")
        x = np.arange(len(rows))
        for off, key, alpha in ((-0.2, "goal_noshield", 1.0), (0.2, "trap_noshield", 0.45)):
            v = [r[key] for r in rows]
            err = [[max(0, r[key] - r[key + "_lo"]) if np.isfinite(r[key + "_lo"]) else 0 for r in rows],
                   [max(0, r[key + "_hi"] - r[key]) if np.isfinite(r[key + "_hi"]) else 0 for r in rows]]
            ax.bar(x + off, v, 0.38, yerr=err, color=[COLOR[r["regime"]] for r in rows], alpha=alpha,
                   error_kw=dict(lw=0.8, capsize=2, ecolor=MUTED))
        ax.set_xticks(x, [LABEL[r["regime"]].replace(" ", "\n", 1) for r in rows], fontsize=7)
        ax.set_title(f"{algo.upper()} · evaluated without shield", loc="left")
        ax.set_ylim(0, 1.05)
    axes[0][0].set_ylabel("rate (solid: goal, light: trap)")
    fig.tight_layout()
    save(fig, out, f"{PREFIX}_final")


def fig_scaling(summ, out):
    ns = sorted({r["n"] for r in summ})
    if len(ns) < 2:
        return
    algos = [a for a in ("dqn", "ppo") if any(r["algo"] == a for r in summ)]
    fig, axes = plt.subplots(1, len(algos), figsize=(4.0 * len(algos), 2.8), squeeze=False, sharey=True)
    for ax, algo in zip(axes[0], algos):
        for reg in REGIMES:
            rows = sorted((r for r in summ if r["algo"] == algo and r["regime"] == reg), key=lambda r: r["n"])
            if len(rows) < 2:
                continue
            xs = [r["n"] for r in rows]
            ax.fill_between(xs, [r["goal_noshield_lo"] for r in rows], [r["goal_noshield_hi"] for r in rows],
                            color=COLOR[reg], alpha=0.15, linewidth=0)
            ax.plot(xs, [r["goal_noshield"] for r in rows], color=COLOR[reg], marker="o", label=LABEL[reg])
        ax.set_title(f"{algo.upper()} · goal rate without shield", loc="left")
        ax.set_xlabel("map size N (N × N)")
        ax.set_xticks(ns)
    axes[0][0].set_ylabel("goal rate")
    axes[0][0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    save(fig, out, f"{PREFIX}_scaling")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", type=Path, nargs="?", default=Path("runs/exp/obstacle"))
    ap.add_argument("--partial", action="store_true", help="include runs without DONE (to look at partial results)")
    a = ap.parse_args()
    global PREFIX
    PREFIX = a.exp.name if a.exp.name in ("obstacle", "refuel") else "obstacle"
    runs = find_runs(a.exp, a.partial)
    if not runs:
        raise SystemExit(f"No runs in {a.exp}" + ("" if a.partial else " finished (try --partial)"))
    out = a.exp / "paper"
    out.mkdir(parents=True, exist_ok=True)
    summ = summarize(runs)
    comp = comparisons(runs)
    write_csv(summ, out / f"{PREFIX}_summary.csv")
    write_csv(comp, out / f"{PREFIX}_comparisons.csv")
    write_c3_table(summ, out / f"{PREFIX}_c3_violations.tex")
    n0 = min(r["n"] for r in runs)
    fig_c1(runs, out, n0)
    fig_c3(runs, out, n0)
    fig_final(summ, out, n0)
    fig_scaling(summ, out)

    print(f"{len(runs)} runs ({sum(r['done'] for r in runs)} finished)\n")
    print("Final evaluation WITHOUT shield (mean over seeds) and traps during training before/after removing it:")
    for r in summ:
        aviso = "" if r["done"] == r["seeds"] else f"  [partial: step {r['last_step']:,}]"
        print(f"  {r['algo'].upper()} N={r['n']:<2} {NOMBRE[r['regime']]:<17} goal {r['goal_noshield']:.0%}  "
              f"trap {r['trap_noshield']:.0%}  | with shield: goal {r['goal_shield']:.0%}  | training traps "
              f"{r['traps_before']:.0f} / {r['traps_after']:.0f}  ({r['seeds']} seeds){aviso}")
    print("\nComparisons (A - B, 95 % CI):")
    for c in comp:
        print(f"  {c['claim']} {c['algo'].upper()} N={c['n']:<2} {c['metric']:<14} {NOMBRE[c['a']]} - {NOMBRE[c['b']]}: "
              f"{c['diff']:+.3f} [{c['lo']:+.3f}, {c['hi']:+.3f}]  CI excludes 0: {c['ci_excludes_0']}  "
              f"(original: {c['expected']})")
    print(f"\nFigures and tables in {out}")


if __name__ == "__main__":
    main()
