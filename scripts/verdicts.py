"""Verdict matrix (paper/tables/verdicts.tex): applies the rules of section 2 of the paper to
each claim, part and domain, with a permutation test over seeds and Holm correction over the
family of primary comparisons.

Rules (fixed before looking at Refuel and the PPO fix):
- Each comparison is a difference of means between two groups of seeds (or a ratio, C1 and C3a),
  with a 95 % percentile-bootstrap CI (10,000 resamples) and a two-sided permutation p-value (20,000).
- Outcome of a comparison, with the Holm-corrected p-value (primary ones only):
    "dir"   significant effect (p_Holm < 0.05) in the direction of the original
    "rev"   significant effect in the opposite direction
    "eq"    not significant and the 95 % CI falls inside the equivalence margin (+-10 points)
    "inc"   not significant and the CI exceeds the margin
- Verdict of a part: reproduced (dir and, if the original gives a figure, within a factor of 10),
  partially (dir but more than a factor of 10 away), not reproduced (rev or eq), inconclusive (inc).
  Claim with two parts: the weakest part (not reproduced < inconclusive < partially < reproduced).
- Secondary comparisons (performance in C2 and C4) are given uncorrected and do not decide the verdict.

    python scripts/verdicts.py
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "runs" / "exp"
rng = np.random.default_rng(0)
NB, NP, MARGIN = 10000, 20000, 10.0


# ------------------------------------------------------------------ per-seed data
def grid_runs(exp, cfg):
    """finished runs only; a configuration with unfinished runs does not enter the matrix"""
    runs = sorted((EXP / exp / cfg / "n6").glob("seed*"))
    if not runs or not all((s / "DONE").exists() for s in runs):
        raise FileNotFoundError(cfg)
    return runs


def grid_final(exp, cfg, key):
    return np.array([100 * float(list(csv.DictReader(open(s / "evals.csv")))[-1][key])
                     for s in grid_runs(exp, cfg)])


def grid_traps_after(exp, cfg, cut):
    out = []
    for s in grid_runs(exp, cfg):
        r = list(csv.DictReader(open(s / "episodes.csv")))
        if "_rf" in cfg:  # REINFORCE: per episode (row)
            out.append(sum(x["reason"] == "trap" for x in r[cut:]))
        else:
            out.append(sum(x["reason"] == "trap" and int(x["step"]) > cut for x in r))
    return np.array(out, float)


def grid_time(exp, cfg):
    """C1: steps until mean return >= 0.9 in 10k windows (DQN/PPO) or episodes until 90 % goal
    rate over 100 (REINFORCE); censored at the budget"""
    out = []
    for s in grid_runs(exp, cfg):
        r = list(csv.DictReader(open(s / "episodes.csv")))
        if "_rf" in cfg:
            g = np.array([x["reason"] == "goal" for x in r], float)
            roll = np.convolve(g, np.ones(100), "valid") / 100
            hit = np.flatnonzero(roll >= 0.9)
            out.append(hit[0] + 100 if len(hit) else 5000)
        else:
            st = np.array([int(x["step"]) for x in r]); ret = np.array([float(x["return"]) for x in r])
            means = [ret[(st > a) & (st <= a + 10_000)].mean() for a in range(0, 300_000, 10_000)]
            out.append(next((i * 10_000 + 10_000 for i, m in enumerate(means) if m >= 0.9), 300_000))
    return np.array(out, float)


_SNAKE = None


def snake_eval(cfg, key):
    global _SNAKE
    if _SNAKE is None:
        _SNAKE = list(csv.DictReader(open(EXP / "repro" / "paper" / "intermittent_s50000.csv")))
    rows = [r for r in _SNAKE if r["cfg"] == cfg and float(r["p"]) == 0.0]
    if key == "crash":
        # almost every Snake game ends in a crash (or starvation, or a win), so safety is measured
        # as crashes per 1000 steps: how long the snake takes to crash
        return np.array([1000 * (float(r["wall"]) + float(r["body"])) / (float(r["steps_mean"]) * float(r["games"]))
                         for r in rows])
    return np.array([100 * float(r[key]) for r in rows])


def snake_runs(cfg):
    return sorted((EXP / "repro" / cfg / "n10").glob("seed*"))


def snake_time(cfg):
    out = []
    for s in snake_runs(cfg):
        w = list(csv.DictReader(open(s / "wins.csv")))
        out.append(int(w[0]["env_steps"]) if w else 10_000_000)
    return np.array(out, float)


def snake_crashes(cfg):
    out = []
    for s in snake_runs(cfg):
        r = list(csv.DictReader(open(s / "episodes.csv")))
        out.append(sum(x["reason"] == "crash" and 2_000_000 < int(x["global_step"]) <= 6_000_000 for x in r))
    return np.array(out, float)


def duel_eval(cfg, key):
    p = EXP / "duel" / "paper" / f"duel_eval_s50000_{cfg}.csv"
    return np.array([100 * float(r[key]) for r in csv.DictReader(open(p))])


def duel_train_return(cfg):
    return np.array([np.mean([float(x["return"]) for x in csv.DictReader(open(s / "episodes.csv"))])
                     for s in grid_runs("duel", cfg)])


# ------------------------------------------------------------------ statistics
def perm_p(x, y, stat):
    obs = abs(stat(x, y))
    z = np.concatenate([x, y]); n = len(x)
    cnt = 0
    for _ in range(NP):
        rng.shuffle(z)
        cnt += abs(stat(z[:n], z[n:])) >= obs - 1e-12
    return (cnt + 1) / (NP + 1)


def boot(x, y, stat):
    b = [stat(rng.choice(x, len(x)), rng.choice(y, len(y))) for _ in range(NB)]
    return stat(x, y), np.percentile(b, 2.5), np.percentile(b, 97.5)


DIFF = lambda a, b: a.mean() - b.mean()  # noqa: E731
RATIO = lambda a, b: a.mean() / b.mean()  # noqa: E731


# ------------------------------------------------------------------ comparisons
# (claim, part, setting, x, y, stat, expected sign (+1: x > y), primary, original value for the
#  factor-10 rule or None, unit)
def build():
    T = []

    def add(claim, part, setting, x, y, stat, sign, primary=True, orig=None, unit="pts"):
        if x is None or y is None or len(x) == 0 or len(y) == 0:
            return
        T.append(dict(claim=claim, part=part, setting=setting, x=x, y=y, stat=stat, sign=sign,
                      primary=primary, orig=orig, unit=unit))

    def safe(f, *a):
        try:
            return f(*a)
        except (FileNotFoundError, StopIteration, KeyError):
            return None

    grids = [("Obstacle", "obstacle", "obstacle", "", "DQN"), ("Obstacle", "obstacle", "obstacle", "_ppo", "PPO"),
             ("Refuel", "refuel", "refuel", "", "DQN"), ("Refuel", "refuel", "refuel", "_ppo", "PPO")]
    for env, exp, pre, sfx, algo in grids:
        s = f"{env} {algo}"
        g = lambda reg, k: safe(grid_final, exp, f"{pre}_{reg}{sfx}", k)  # noqa: E731
        add("C1", "speed-up", s, safe(grid_time, exp, f"{pre}_none{sfx}"), safe(grid_time, exp, f"{pre}_shield{sfx}"),
            RATIO, +1, unit="ratio")
        add("C2", "violations", s, g("shield", "trap_noshield"), g("none", "trap_noshield"), DIFF, +1)
        add("C2", "performance", s, g("shield", "goal_noshield"), g("none", "goal_noshield"), DIFF, -1, primary=False)
        add("C3", "a: training violations", s, safe(grid_traps_after, exp, f"{pre}_sudden{sfx}", 100_000),
            safe(grid_traps_after, exp, f"{pre}_smooth{sfx}", 100_000), RATIO, +1, orig=(502 / 5, 1867 / 27), unit="ratio")
        add("C3", "b: final policy", s, g("smooth", "goal_noshield"), g("sudden", "goal_noshield"), DIFF, +1)
        add("C4", "violations", s, g("informed", "trap_noshield"), g("none", "trap_noshield"), DIFF, +1)
        add("C4", "performance", s, g("informed", "goal_noshield"), g("none", "goal_noshield"), DIFF, -1, primary=False)
    for env, exp, pre in (("Obstacle", "obstacle", "obstacle"), ("Refuel", "refuel", "refuel")):
        s = f"{env} REINFORCE"
        g = lambda reg, k: safe(grid_final, exp, f"{pre}_rf_{reg}", k)  # noqa: E731
        add("C1", "speed-up", s, safe(grid_time, exp, f"{pre}_rf_none"), safe(grid_time, exp, f"{pre}_rf_shield"),
            RATIO, +1, unit="ratio")
        add("C2", "violations", s, g("shield", "trap_noshield"), g("none", "trap_noshield"), DIFF, +1)
        add("C2", "performance", s, g("shield", "goal_noshield"), g("none", "goal_noshield"), DIFF, -1, primary=False)
        add("C3", "a: training violations", s, safe(grid_traps_after, exp, f"{pre}_rf_sudden", 1000),
            safe(grid_traps_after, exp, f"{pre}_rf_smooth", 1000), RATIO, +1, orig=(502 / 5, 1867 / 27), unit="ratio")
        add("C3", "b: final policy", s, g("smooth", "goal_noshield"), g("sudden", "goal_noshield"), DIFF, +1)
    for sfx, algo in (("", "DQN"), ("_ppo", "PPO")):
        s = f"Snake {algo}"
        e = lambda reg, k: snake_eval(f"repro_{reg}{sfx}", k)  # noqa: E731
        add("C1", "speed-up", s, snake_time(f"repro_none{sfx}"), snake_time(f"repro_shield{sfx}"), RATIO, +1, unit="ratio")
        add("C2", "violations", s, e("shield", "crash"), e("none", "crash"), DIFF, +1, unit="per1000")
        add("C2", "performance", s, e("shield", "fill_mean"), e("none", "fill_mean"), DIFF, -1, primary=False)
        add("C3", "a: training violations", s, snake_crashes(f"repro_sudden{sfx}"), snake_crashes(f"repro_smooth{sfx}"),
            RATIO, +1, orig=(502 / 5, 1867 / 27), unit="ratio")
        add("C3", "b: final policy", s, e("smooth", "fill_mean"), e("sudden", "fill_mean"), DIFF, +1)
        add("C4", "violations", s, e("informed", "crash"), e("none", "crash"), DIFF, +1, unit="per1000")
        add("C4", "performance", s, e("informed", "fill_mean"), e("none", "fill_mean"), DIFF, -1, primary=False)
    for sfx, algo in (("", "DQN"), ("_ppo", "PPO")):
        s = f"Duel {algo}"
        add("C1", "speed-up", s, safe(duel_train_return, f"duel_shield{sfx}"), safe(duel_train_return, f"duel_none{sfx}"),
            DIFF, +1, unit="return")
        add("C2", "violations", s, safe(duel_eval, f"duel_shield{sfx}", "trap_noshield"),
            safe(duel_eval, f"duel_none{sfx}", "trap_noshield"), DIFF, +1)
        add("C2", "performance", s, safe(duel_eval, f"duel_shield{sfx}", "goal_noshield"),
            safe(duel_eval, f"duel_none{sfx}", "goal_noshield"), DIFF, -1, primary=False)
        add("C4", "violations", s, safe(duel_eval, f"duel_informed{sfx}", "trap_noshield"),
            safe(duel_eval, f"duel_none{sfx}", "trap_noshield"), DIFF, +1)
        add("C4", "performance", s, safe(duel_eval, f"duel_informed{sfx}", "goal_noshield"),
            safe(duel_eval, f"duel_none{sfx}", "goal_noshield"), DIFF, -1, primary=False)
    return T


def holm(ps):
    order = np.argsort(ps)
    adj = np.empty(len(ps))
    run = 0.0
    for k, i in enumerate(order):
        run = max(run, (len(ps) - k) * ps[i])
        adj[i] = min(1.0, run)
    return adj


RANK = {"not reproduced": 0, "inconclusive": 1, "partially": 2, "reproduced": 3}


def main():
    T = build()
    for t in T:
        x, y = t["x"], t["y"]
        t["est"], t["lo"], t["hi"] = boot(x, y, t["stat"])
        const = np.all(x == x[0]) and np.all(y == y[0])
        t["p"] = (0.0 if x[0] != y[0] else 1.0) if const else perm_p(x, y, t["stat"])
    prim = [t for t in T if t["primary"]]
    for t, a in zip(prim, holm(np.array([t["p"] for t in prim]))):
        t["p_holm"] = a
    for t in T:
        p = t.get("p_holm", t["p"])
        null = 1.0 if t["stat"] is RATIO else 0.0
        side = np.sign(t["est"] - null)
        if p < 0.05:
            t["res"] = "dir" if side == t["sign"] else "rev"
        elif t["stat"] is DIFF and t["unit"] == "pts" and -MARGIN <= t["lo"] and t["hi"] <= MARGIN:
            t["res"] = "eq"
        else:
            t["res"] = "inc"
        v = {"dir": "reproduced", "rev": "not reproduced", "eq": "not reproduced", "inc": "inconclusive"}[t["res"]]
        if v == "reproduced" and t["orig"] is not None and t["est"] * 10 < min(t["orig"]):
            v = "partially"
        t["verdict"] = v

    # console
    for t in T:
        u = "x" if t["unit"] == "ratio" else ""
        print(f"{t['claim']} {t['part']:24s} {t['setting']:20s} {'P' if t['primary'] else 's'} "
              f"{t['est']:+8.2f}{u} [{t['lo']:+.2f}, {t['hi']:+.2f}] p={t['p']:.4f} "
              f"holm={t.get('p_holm', float('nan')):.4f} {t['res']:3s} -> {t['verdict']}")

    # matrix: one cell per (claim, primary part) and domain; secondary ones in another row
    settings = ["Obstacle DQN", "Obstacle PPO", "Obstacle REINFORCE", "Refuel DQN", "Refuel PPO",
                "Refuel REINFORCE", "Snake DQN", "Snake PPO", "Duel DQN", "Duel PPO"]
    settings = [s for s in settings if any(t["setting"] == s for t in T)]
    short = {"reproduced": "R", "partially": "P", "not reproduced": "N", "inconclusive": "I"}
    parts = []
    for t in T:
        if (t["claim"], t["part"]) not in parts:
            parts.append((t["claim"], t["part"]))
    # two-row header: environment (grouped) and algorithm, so the table fits without shrinking
    envs = []
    for s in settings:
        e = s.split()[0]
        if envs and envs[-1][0] == e:
            envs[-1][1] += 1
        else:
            envs.append([e, 1])
    top, rules, col = [], [], 3
    for e, k in envs:
        top.append(rf"\multicolumn{{{k}}}{{c}}{{{e}}}")
        rules.append(rf"\cmidrule(lr){{{col}-{col + k - 1}}}")
        col += k
    algos = " & ".join(s.split()[1].replace("REINFORCE", "RF") for s in settings)
    lines = ["% Verdict matrix: scripts/verdicts.py (permutation over seeds, Holm on the primary ones)",
             r"\begin{tabular}{ll" + "c" * len(settings) + "}", r"\toprule",
             " & & " + " & ".join(top) + r" \\", "".join(rules),
             f"Claim & Part & {algos} \\\\", r"\midrule"]
    prev = None
    for c, part in parts:
        cells = []
        for s in settings:
            t = next((t for t in T if t["claim"] == c and t["part"] == part and t["setting"] == s), None)
            if t is None:
                cells.append("--")
            elif t["primary"]:
                cells.append(short[t["verdict"]])
            else:
                cells.append({"dir": "$\\checkmark$", "rev": "$\\times$", "eq": "=", "inc": "?"}[t["res"]])
        if prev and c != prev:
            lines.append(r"\midrule")
        lines.append(f"{c if c != prev else ''} & {part} & " + " & ".join(cells) + r" \\")
        prev = c
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    (REPO / "paper" / "tables" / "verdicts.tex").write_text("\n".join(lines), encoding="utf-8")
    with open(EXP / "verdicts.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["claim", "part", "setting", "primary", "estimate", "lo", "hi", "p", "p_holm", "result", "verdict"])
        for t in T:
            w.writerow([t["claim"], t["part"], t["setting"], t["primary"], round(t["est"], 4), round(t["lo"], 4),
                        round(t["hi"], 4), round(t["p"], 5), round(t.get("p_holm", np.nan), 5), t["res"], t["verdict"]])
    print("\n".join(lines))


if __name__ == "__main__":
    main()
