"""Aggregates the runs of experiments.py and generates figures and tables for the paper
(figure and table text in English, for the paper; console in English).

    python paper_analysis.py runs/exp/quick

Output in <folder>/paper/:
    results_long.csv        one row per (config, seed, n)
    results_table.csv/.tex  summary per (config, n) with 95 % CI
    scaling_fits.csv/.tex   power vs exponential fit of steps-to-win against n
    fig1_steps_to_win       environment steps to master each n
    fig2_cumulative_cost    cumulative cost to master n (curriculum) vs training n from scratch
    fig3_learning_curves    fraction of the board filled against steps, one panel per n
    fig4_game_length        length of the first won game vs Hamiltonian cycle
    fig5_shield_removal     each trained model, evaluated with tail shield, immediate shield and no shield
    shield_eval*.csv/.tex   data of that evaluation ("how much did the network learn and how much does the shield do?")

"Mastering n" = the run passed n with the evaluation criterion of train.py
(win rate without exploration >= threshold). Main metric: ENVIRONMENT
STEPS (hardware-independent); seconds are reported separately. Runs
that do not master n within the limit count as "unsolved" (censored
data): the table shows solved/seeds and the means use only the solved ones.

Figure encoding: color = shield (tail / immediate / none),
solid line = curriculum, dashed = from scratch.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from snake_rl.baselines import cycle_baseline

# Reference categorical palette (colorblind-validated), slots in fixed order.
# Color = shield; line style = curriculum (solid) / from scratch (dashed).
_TAIL, _IMM, _NONE = "#2a78d6", "#eb6834", "#1baf7a"
STYLE = {
    "curriculum_tail":         dict(color=_TAIL, ls="-",  marker="o", label="Curriculum · tail shield"),
    "curriculum_immediate":    dict(color=_IMM,  ls="-",  marker="s", label="Curriculum · immediate shield"),
    "curriculum_none":         dict(color=_NONE, ls="-",  marker="^", label="Curriculum · no shield"),
    "scratch_tail":            dict(color=_TAIL, ls="--", marker="o", label="From scratch · tail shield"),
    "scratch_immediate":       dict(color=_IMM,  ls="--", marker="s", label="From scratch · immediate shield"),
    "scratch_none":            dict(color=_NONE, ls="--", marker="^", label="From scratch · no shield"),
    "curriculum_anneal":       dict(color="#eda100", ls="-",  marker="D", label="Curriculum · shield annealed (eval. no shield)"),
    "scratch_anneal":          dict(color="#eda100", ls="--", marker="D", label="From scratch · shield annealed (eval. no shield)"),
    "curriculum_anneal_slow":  dict(color="#e34948", ls="-",  marker="D", label="Curriculum · shield annealed slowly"),
    "curriculum_tail_1step":   dict(color="#6250d6", ls=":", marker="D", label="Curriculum · tail · γ=0.99, 1-step"),
    "baseline_v0":             dict(color="#e87ba4", ls="-", marker="v", label="Initial version (v0)"),
    "curriculum_tail_starve1": dict(color="#008300", ls="-", marker="P", label="Curriculum · tail · starvation n²"),
    "curriculum_tail_starve4": dict(color="#6250d6", ls="-", marker="X", label="Curriculum · tail · starvation 4n²"),
    # PPO: same colors/styles as its DQN equivalent (they go in their own experiment, runs/exp/ppo)
    "curriculum_tail_ppo":      dict(color=_TAIL, ls="-",  marker="o", label="PPO · Curriculum · tail shield"),
    "curriculum_immediate_ppo": dict(color=_IMM,  ls="-",  marker="s", label="PPO · Curriculum · immediate shield"),
    "curriculum_none_ppo":      dict(color=_NONE, ls="-",  marker="^", label="PPO · Curriculum · no shield"),
    "scratch_tail_ppo":         dict(color=_TAIL, ls="--", marker="o", label="PPO · From scratch · tail shield"),
    "scratch_immediate_ppo":    dict(color=_IMM,  ls="--", marker="s", label="PPO · From scratch · immediate shield"),
    "scratch_none_ppo":         dict(color=_NONE, ls="--", marker="^", label="PPO · From scratch · no shield"),
    "curriculum_anneal_ppo":    dict(color="#eda100", ls="-", marker="D", label="PPO · Curriculum · shield annealed (eval. no shield)"),
    # reproduction of Carr et al. 2023 / Könighofer et al. 2022 (all evaluated without shield)
    "repro_shield":     dict(color=_TAIL, ls="-", marker="o", label="Shield always"),
    "repro_sudden":     dict(color="#e34948", ls="-", marker="v", label="Sudden switch-off"),
    "repro_smooth":     dict(color="#eda100", ls="-", marker="D", label="Smooth switch-off"),
    "repro_informed":   dict(color="#6250d6", ls="-", marker="s", label="Informed shield"),
    "repro_none":       dict(color=_NONE, ls="-", marker="^", label="No shield"),
    "repro_shield_ppo": dict(color=_TAIL, ls="--", marker="o", label="PPO · Shield always"),
    "repro_sudden_ppo": dict(color="#e34948", ls="--", marker="v", label="PPO · Sudden switch-off"),
    "repro_smooth_ppo": dict(color="#eda100", ls="--", marker="D", label="PPO · Smooth switch-off"),
    "repro_none_ppo":   dict(color=_NONE, ls="--", marker="^", label="PPO · No shield"),
    "repro_informed_ppo": dict(color="#6250d6", ls="--", marker="s", label="PPO · Informed shield"),
    # robustness of the informed shield (runs/exp/robust)
    "repro_informed_nt":  dict(color="#6250d6", ls=":", marker="s", label="Informed · non-terminal"),
    "repro_informed_p01": dict(color="#6250d6", ls="-.", marker="s", label="Informed · penalty -0.1"),
    "repro_informed_p10": dict(color="#6250d6", ls=(0, (5, 1)), marker="s", label="Informed · penalty -10"),
}
INK, MUTED, GRID = "#222222", "#6b6b6b", "#e4e4e4"
BOOT = 2000
RNG = np.random.default_rng(0)

plt.rcParams.update({
    "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "legend.fontsize": 7.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "lines.linewidth": 2, "lines.markersize": 5, "savefig.bbox": "tight", "pdf.fonttype": 42,
})


# ---------------------------------------------------------------- loading
def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def find_runs(root: Path) -> list[dict]:
    runs = []
    for cfg in STYLE:
        for d in sorted((root / cfg).rglob("seed*")):
            if not (d / "config.json").exists():
                continue
            seed = int(re.search(r"seed(\d+)", d.name).group(1))
            runs.append(dict(cfg=cfg, seed=seed, dir=d, done=(d / "DONE").exists(),
                             config=json.loads((d / "config.json").read_text())))
    return runs


def long_table(runs: list[dict]) -> list[dict]:
    """One row per (config, seed, n) attempted."""
    rows = []
    for r in runs:
        crit = r["config"].get("advance", "first_win")
        limit = int(r["config"]["max_steps_per_level"])
        levels = {int(x["n"]): x for x in read_csv(r["dir"] / "levels.csv")}
        wins = read_csv(r["dir"] / "wins.csv")
        cum = 0
        for n in sorted(levels):
            lv = levels[n]
            steps = int(lv["env_steps"])
            cum += steps
            wn = sorted((w for w in wins if int(w["n"]) == n), key=lambda w: int(w["win"]))
            solved = lv["won"] == "1"
            first = wn[0] if wn else None
            rows.append(dict(
                cfg=r["cfg"], seed=r["seed"], n=n, criterion=crit, solved=solved, limit=limit,
                steps_first=int(first["env_steps"]) if first else None,
                # steps to master n = steps of the level when the criterion was passed
                steps_k=steps if solved else None,
                seconds_k=float(lv["seconds"]) if solved else None,
                episodes_k=int(lv["episodes"]) if solved else None,
                win_rate=float(lv.get("win_rate") or "nan"),
                game_steps=int(first["game_steps"]) if first else None,
                cum_steps=cum if solved else None,
                best_length=int(lv["best_length"]), cells=n * n,
            ))
    return rows


# ---------------------------------------------------------------- statistics
def geo_ci(x) -> tuple[float, float, float]:
    """Geometric mean with bootstrap 95 % CI (steps vary over orders of magnitude)."""
    x = np.log(np.asarray(x, dtype=float))
    if len(x) == 0:
        return (np.nan,) * 3
    if len(x) == 1:
        v = float(np.exp(x[0]))
        return v, np.nan, np.nan
    bs = RNG.choice(x, size=(BOOT, len(x)), replace=True).mean(1)
    return float(np.exp(x.mean())), float(np.exp(np.percentile(bs, 2.5))), float(np.exp(np.percentile(bs, 97.5)))


def summarize(rows: list[dict]) -> list[dict]:
    out = []
    for cfg in STYLE:
        for n in sorted({r["n"] for r in rows if r["cfg"] == cfg}):
            sel = [r for r in rows if r["cfg"] == cfg and r["n"] == n]
            ok = [r for r in sel if r["steps_k"] is not None]
            seeds = len({r["seed"] for r in rows if r["cfg"] == cfg})
            s, lo, hi = geo_ci([r["steps_k"] for r in ok])
            cs, clo, chi = geo_ci([r["cum_steps"] for r in ok if r["cum_steps"]])
            sec, _, _ = geo_ci([r["seconds_k"] for r in ok])
            g = [r["game_steps"] for r in ok]
            out.append(dict(cfg=cfg, n=n, solved=len(ok), seeds=seeds,
                            steps=s, steps_lo=lo, steps_hi=hi,
                            cum_steps=cs, cum_lo=clo, cum_hi=chi,
                            seconds=sec, game_steps=float(np.mean(g)) if g else np.nan))
    return out


def fit_scaling(rows: list[dict], cfg: str, key: str = "steps_k") -> dict | None:
    """log(steps) = a + b·log(n) (power) versus log(steps) = c + d·n (exponential).
    CI of the exponent b by bootstrap over seeds."""
    pts = [(r["seed"], r["n"], r[key]) for r in rows if r["cfg"] == cfg and r[key]]
    ns = sorted({p[1] for p in pts})
    if len(ns) < 3:
        return None
    seeds = sorted({p[0] for p in pts})

    def fit(pp):
        n = np.array([p[1] for p in pp], float)
        y = np.log([p[2] for p in pp])
        bp, ap = np.polyfit(np.log(n), y, 1)
        be, ae = np.polyfit(n, y, 1)
        r2 = lambda pred: 1 - np.sum((y - pred) ** 2) / max(np.sum((y - y.mean()) ** 2), 1e-12)
        return bp, ap, r2(ap + bp * np.log(n)), be, ae, r2(ae + be * n)

    bp, ap, r2p, be, ae, r2e = fit(pts)
    boots = []
    for _ in range(BOOT):
        pick = RNG.choice(seeds, size=len(seeds), replace=True)
        pp = [p for s in pick for p in pts if p[0] == s]
        if len({p[1] for p in pp}) >= 2:
            boots.append(fit(pp)[0])
    lo, hi = (np.percentile(boots, [2.5, 97.5]) if boots else (np.nan, np.nan))
    return dict(cfg=cfg, metric=key, n_min=ns[0], n_max=ns[-1], points=len(pts),
                power_exp=bp, power_lo=float(lo), power_hi=float(hi), power_r2=r2p,
                exp_rate=be, exp_r2=r2e,
                better="power" if r2p >= r2e else "exponential")


# ---------------------------------------------------------------- figures
def save(fig, out: Path, name: str):
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png", dpi=200)
    plt.close(fig)


def fig_steps(summary, rows, out, key, lo_key, hi_key, row_key, name, ylabel, title):
    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    for cfg, st in STYLE.items():
        s = [x for x in summary if x["cfg"] == cfg and np.isfinite(x[key])]
        if not s:
            continue
        ns = [x["n"] for x in s]
        pts = [r for r in rows if r["cfg"] == cfg and r[row_key]]
        ax.scatter([r["n"] + (list(STYLE).index(cfg) % 6 - 2.5) * 0.05 for r in pts],
                   [r[row_key] for r in pts], s=9, color=st["color"], alpha=0.35, linewidths=0, zorder=2)
        lo = [x[lo_key] if np.isfinite(x[lo_key]) else x[key] for x in s]
        hi = [x[hi_key] if np.isfinite(x[hi_key]) else x[key] for x in s]
        ax.fill_between(ns, lo, hi, color=st["color"], alpha=0.15, linewidth=0, zorder=1)
        ax.plot(ns, [x[key] for x in s], color=st["color"], ls=st["ls"], marker=st["marker"], label=st["label"],
                markeredgecolor="white", markeredgewidth=1, zorder=3)
    ax.set_yscale("log")
    ax.set_xlabel("n (n × n board)")
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left")
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    save(fig, out, name)


def fig_learning(runs, out):
    ns = sorted({int(e["n"]) for r in runs for e in read_csv(r["dir"] / "episodes.csv")})
    if not ns:
        return
    cols = min(3, len(ns))
    nrows = int(np.ceil(len(ns) / cols))
    fig, axes = plt.subplots(nrows, cols, figsize=(2.4 * cols, 2.0 * nrows), squeeze=False, sharey=True)
    eps = {id(r): read_csv(r["dir"] / "episodes.csv") for r in runs}
    for ax, n in zip(axes.flat, ns):
        for cfg, st in STYLE.items():
            curves = []
            for r in (r for r in runs if r["cfg"] == cfg):
                e = [x for x in eps[id(r)] if int(x["n"]) == n]
                if len(e) < 5:
                    continue
                g = np.array([int(x["global_step"]) for x in e], float)
                curves.append(((g - g.min()) / 1e6, np.array([float(x["fill"]) for x in e])))
            if not curves:
                continue
            xmax = max(c[0].max() for c in curves)
            edges = np.linspace(0, xmax, 41)
            mids = (edges[:-1] + edges[1:]) / 2
            per_seed = []
            for x, y in curves:
                idx = np.digitize(x, edges) - 1
                per_seed.append([y[idx == b].mean() if np.any(idx == b) else np.nan for b in range(40)])
            m = np.nanmean(np.array(per_seed), axis=0)
            ax.plot(mids, m, color=st["color"], ls=st["ls"], label=st["label"])
        ax.set_title(f"n = {n}", loc="left")
        ax.set_ylim(0, 1.02)
    for ax in axes.flat[len(ns):]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("board fill")
    for ax in axes[-1]:
        ax.set_xlabel("environment steps on this n (millions)")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
    save(fig, out, "fig3_learning_curves")


def fig_game_length(summary, out, base):
    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    for cfg, st in STYLE.items():
        s = [x for x in summary if x["cfg"] == cfg and np.isfinite(x["game_steps"])]
        if s:
            ax.plot([x["n"] for x in s], [x["game_steps"] for x in s], color=st["color"], ls=st["ls"],
                    marker=st["marker"], markeredgecolor="white", markeredgewidth=1, label=st["label"])
    if base:
        ax.plot([b["n"] for b in base], [b["mean"] for b in base], color=MUTED, ls="--", lw=1.5, marker="D", ms=4,
                label="Hamiltonian cycle (even n)")
    ax.set_xlabel("n (n × n board)")
    ax.set_ylabel("steps of the winning game")
    ax.set_title("Length of the first winning game", loc="left")
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    save(fig, out, "fig4_game_length")


# ---------------------------------------------------------------- tables
def fmt(v, lo=None, hi=None):
    if v is None or not np.isfinite(v):
        return "--"
    s = f"{v:.3g}" if v < 1e4 else f"{v:.2e}"
    if lo is not None and np.isfinite(lo):
        s += f" [{lo:.2e}, {hi:.2e}]"
    return s


METRIC_TEX = {"steps_k": "steps to mastery", "cum_steps": "cumulative steps"}


def tex_label(cfg: str) -> str:
    """Configuration label safe for pdfLaTeX."""
    return (STYLE[cfg]["label"].replace("γ", r"$\gamma$").replace("²", r"$^2$")
            .replace("·", r"\textperiodcentered{}"))


def write_tables(summary, fits, out: Path):
    with open(out / "results_table.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    tex = [r"\begin{tabular}{llrrrr}", r"\toprule",
           r"Configuration & $n$ & Solved & Steps to mastery (95\% CI) & Cumulative steps & Seconds \\",
           r"\midrule"]
    for x in summary:
        tex.append(f"{tex_label(x['cfg'])} & {x['n']} & {x['solved']}/{x['seeds']} & "
                   f"{fmt(x['steps'], x['steps_lo'], x['steps_hi'])} & {fmt(x['cum_steps'])} & "
                   f"{fmt(x['seconds'])} \\\\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    (out / "results_table.tex").write_text("\n".join(tex), encoding="utf-8")

    if fits:
        with open(out / "scaling_fits.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(fits[0].keys()))
            w.writeheader()
            w.writerows(fits)
        tex = [r"\begin{tabular}{llrrrl}", r"\toprule",
               r"Configuration & Metric & Exponent $b$ (95\% CI) & $R^2$ power & $R^2$ exp. & Better fit \\", r"\midrule"]
        for x in fits:
            tex.append(f"{tex_label(x['cfg'])} & {METRIC_TEX[x['metric']]} & {x['power_exp']:.2f} "
                       f"[{x['power_lo']:.2f}, {x['power_hi']:.2f}] & {x['power_r2']:.3f} & "
                       f"{x['exp_r2']:.3f} & {x['better']} \\\\")
        tex += [r"\bottomrule", r"\end{tabular}"]
        (out / "scaling_fits.tex").write_text("\n".join(tex), encoding="utf-8")


# ---------------------------------------------------------------- removing the shield
EVAL_MASKS = ("tail", "immediate", "none")
MASK_LABEL = {"tail": "tail shield", "immediate": "immediate shield", "none": "no shield"}
MASK_COLOR = {"tail": _TAIL, "immediate": _IMM, "none": _NONE}
SHORT = {"curriculum_tail": "Curric.\ntail", "curriculum_immediate": "Curric.\nimmediate",
         "curriculum_none": "Curric.\nnone", "scratch_tail": "Scratch\ntail",
         "scratch_immediate": "Scratch\nimmediate", "scratch_none": "Scratch\nnone",
         "curriculum_anneal": "Curric.\nannealed", "scratch_anneal": "Scratch\nannealed",
         "curriculum_anneal_slow": "Curric.\nann. slow",
         "curriculum_tail_ppo": "PPO cur.\ntail", "curriculum_immediate_ppo": "PPO cur.\nimmediate",
         "curriculum_none_ppo": "PPO cur.\nnone", "scratch_tail_ppo": "PPO scr.\ntail",
         "scratch_immediate_ppo": "PPO scr.\nimmediate", "scratch_none_ppo": "PPO scr.\nnone",
         "curriculum_anneal_ppo": "PPO cur.\nannealed",
         "repro_shield": "Shield\nalways", "repro_sudden": "Sudden\noff", "repro_smooth": "Smooth\noff",
         "repro_informed": "Informed", "repro_none": "No\nshield",
         "repro_shield_ppo": "PPO\nshield", "repro_sudden_ppo": "PPO\nsudden",
         "repro_smooth_ppo": "PPO\nsmooth", "repro_none_ppo": "PPO\nno shield"}


def shield_eval(runs, out: Path, games: int, device: str | None) -> list[dict]:
    """Evaluates each model_n*.pt of each finished run, without exploration, with the three shields
    and always on the same boards. Saves to shield_eval.csv and reuses what was already computed."""
    from snake_rl.env import N_ACTIONS
    from snake_rl.ppo import load_agent  # DQN or PPO depending on the file
    from train import evaluate

    path = out / "shield_eval.csv"
    rows = read_csv(path)
    done = {(r["run"], r["n"], r["eval_mask"]) for r in rows}
    all_true = np.ones(N_ACTIONS, dtype=bool)
    mask_of = {"none": lambda e: all_true, "immediate": lambda e: e.safe_mask(),
               "tail": lambda e: e.tail_safe_mask()}
    fields = ["cfg", "seed", "run", "n", "train_mask", "eval_mask", "dominated", "games",
              "win_rate", "fill_mean", "crash", "starve"]
    todo = []
    for r in runs:
        if not r["done"]:
            continue
        levels = {x["n"]: x for x in read_csv(r["dir"] / "levels.csv")}
        for m in sorted(r["dir"].glob("model_n*.pt")):
            n = m.stem.removeprefix("model_n")
            miss = [k for k in EVAL_MASKS if (str(r["dir"]), n, k) not in done]
            if miss and n in levels:
                todo.append((r, m, int(n), levels[n]["won"], miss))
    if todo:
        print(f"Evaluating {len(todo)} models with/without shield ({games} games each)...")
    for i, (r, m, n, won, miss) in enumerate(todo, 1):
        cfg = r["config"]
        train_mask = cfg.get("mask") or ("none" if cfg.get("no_mask") else "immediate")
        agent = load_agent(m, device=device)
        for k in miss:
            ev = evaluate(agent, n, int(cfg["max_n"]), games, mask_of[k], float(cfg.get("starve_factor", 2.0)))
            rows.append(dict(cfg=r["cfg"], seed=r["seed"], run=str(r["dir"]), n=str(n), train_mask=train_mask,
                             eval_mask=k, dominated=won, games=games, win_rate=round(ev["win_rate"], 4),
                             fill_mean=round(ev["fill_mean"], 4), crash=ev["reasons"].get("crash", 0),
                             starve=ev["reasons"].get("starve", 0)))
        with open(path, "w", newline="", encoding="utf-8") as f:  # save after each model: resumable
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        print(f"  [{i}/{len(todo)}] {r['cfg']} seed {r['seed']} n={n}")
    return rows


def shield_summary(rows: list[dict], out: Path) -> list[dict]:
    """Mean per (config, n, evaluation shield) over seeds, with min and max."""
    summ = []
    for cfg in STYLE:
        for n in sorted({int(r["n"]) for r in rows if r["cfg"] == cfg}):
            for k in EVAL_MASKS:
                sel = [r for r in rows if r["cfg"] == cfg and int(r["n"]) == n and r["eval_mask"] == k]
                if not sel:
                    continue
                fill = np.array([float(r["fill_mean"]) for r in sel])
                win = np.array([float(r["win_rate"]) for r in sel])
                summ.append(dict(cfg=cfg, n=n, eval_mask=k, seeds=len(sel),
                                 fill=fill.mean(), fill_min=fill.min(), fill_max=fill.max(),
                                 win=win.mean(), win_min=win.min(), win_max=win.max()))
    if summ:
        with open(out / "shield_eval_summary.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(summ[0].keys()))
            w.writeheader()
            w.writerows(summ)
        tex = [r"\begin{tabular}{llrrrr}", r"\toprule",
               r"Training & $n$ & Evaluation shield & Seeds & Mean fill & Wins \\",
               r"\midrule"]
        for x in summ:
            tex.append(f"{tex_label(x['cfg'])} & {x['n']} & {MASK_LABEL[x['eval_mask']]} & {x['seeds']} & "
                       f"{x['fill']:.2f} & {100 * x['win']:.0f}\\% \\\\")
        tex += [r"\bottomrule", r"\end{tabular}"]
        (out / "shield_eval_summary.tex").write_text("\n".join(tex), encoding="utf-8")
    return summ


def fig_shield(summ: list[dict], out: Path):
    """Grouped bars: group = how it was trained; color = shield used for evaluation. One panel per n."""
    if not summ:
        return
    ns = sorted({x["n"] for x in summ})
    cfgs = [c for c in STYLE if any(x["cfg"] == c for x in summ)]
    fig, axes = plt.subplots(1, len(ns), figsize=(max(4.4, 2.9 * len(ns)), 3.0), squeeze=False, sharey=True)
    w = 0.26
    for ax, n in zip(axes[0], ns):
        for j, k in enumerate(EVAL_MASKS):
            xs, ys, lo, hi = [], [], [], []
            for i, c in enumerate(cfgs):
                x = next((x for x in summ if x["cfg"] == c and x["n"] == n and x["eval_mask"] == k), None)
                if x:
                    xs.append(i + (j - 1) * w)
                    ys.append(x["fill"])
                    lo.append(x["fill"] - x["fill_min"])
                    hi.append(x["fill_max"] - x["fill"])
            ax.bar(xs, ys, width=w - 0.03, color=MASK_COLOR[k], label=MASK_LABEL[k], zorder=2)
            ax.errorbar(xs, ys, yerr=[lo, hi], fmt="none", ecolor=INK, elinewidth=0.8, capsize=1.5, zorder=3)
        ax.set_xticks(range(len(cfgs)))
        ax.set_xticklabels([SHORT.get(c, c) for c in cfgs], fontsize=6.5)
        ax.set_ylim(0, 1.05)
        ax.set_title(f"n = {n}", loc="left")
        ax.grid(axis="x", visible=False)
    axes[0][0].set_ylabel("board fill")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0),
               title="Evaluated with:", title_fontsize=7.5)
    save(fig, out, "fig5_shield_removal")


# ---------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path, help="experiment folder, e.g. runs/exp/quick")
    p.add_argument("--shield-games", type=int, default=64, help="games per model and shield")
    p.add_argument("--shield-device", default=None, help="cpu/cuda for the with/without-shield evaluation")
    p.add_argument("--no-shield-eval", action="store_true", help="skip the with/without-shield evaluation")
    a = p.parse_args()
    runs = find_runs(a.root)
    if not runs:
        raise SystemExit(f"No runs in {a.root}")
    out = a.root / "paper"
    out.mkdir(exist_ok=True)
    pending = [str(r["dir"]) for r in runs if not r["done"]]
    if pending:
        print(f"WARNING: {len(pending)} unfinished runs (their partial data are used)")

    rows = long_table(runs)
    with open(out / "results_long.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    summary = summarize(rows)
    fits = [f for cfg in STYLE for key in (("steps_k",) if cfg.startswith("scratch") else ("steps_k", "cum_steps"))
            if (f := fit_scaling(rows, cfg, key))]
    ns = sorted({r["n"] for r in rows})
    base = [b for n in ns if (b := cycle_baseline(n))]

    fig_steps(summary, rows, out, "steps", "steps_lo", "steps_hi", "steps_k", "fig1_steps_to_win",
              "steps to mastery (log)", "Cost of mastering each n")
    fig_steps(summary, rows, out, "cum_steps", "cum_lo", "cum_hi", "cum_steps", "fig2_cumulative_cost",
              "cumulative steps from the first n (log)", "Total cost to master n")
    fig_learning(runs, out)
    fig_game_length(summary, out, base)
    write_tables(summary, fits, out)
    if not a.no_shield_eval:
        summ = shield_summary(shield_eval(runs, out, a.shield_games, a.shield_device), out)
        fig_shield(summ, out)
        if summ:
            print("\nMean fill by the shield used for EVALUATION (same network):")
            for x in summ:
                print(f"  {x['cfg']:22s} n={x['n']:>2}  {MASK_LABEL[x['eval_mask']]:17s} "
                      f"fill {x['fill']:.2f}  wins {x['win']:.0%}  ({x['seeds']} seeds)")

    print(f"\n{'config':20s} {'n':>3} {'solved':>9} {'steps (geo mean)':>18} {'cumulative':>12}")
    for x in summary:
        print(f"{x['cfg']:20s} {x['n']:>3} {x['solved']:>4}/{x['seeds']:<4} {fmt(x['steps']):>18} "
              f"{fmt(x['cum_steps']):>12}")
    for f in fits:
        print(f"Scaling {f['cfg']} ({f['metric']}): steps ~ n^{f['power_exp']:.2f} "
              f"[{f['power_lo']:.2f}, {f['power_hi']:.2f}]  R² power {f['power_r2']:.3f} vs exp {f['exp_r2']:.3f}")
    print(f"\nFigures and tables in {out}")


if __name__ == "__main__":
    main()
