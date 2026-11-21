"""P2: evaluate already-trained networks with the shield active with probability p at each step.

    python scripts/intermittent_shield.py runs/exp/quick                 # all finished networks
    python scripts/intermittent_shield.py runs/exp/quick --configs curriculum_tail curriculum_none --games 32

Output in <exp>/paper/: intermittent.csv (one row per network, n and p; resumes if interrupted)
and intermittent_summary.csv (mean and min/max over seeds). Only reads models: it does not train.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from paper_analysis import find_runs, read_csv  # noqa: E402
from snake_rl.intermittent import evaluate_intermittent  # noqa: E402
from snake_rl.ppo import load_agent  # noqa: E402

FIELDS = ["cfg", "seed", "run", "n", "train_mask", "dominated", "shield", "p", "games", "win_rate",
          "fill_mean", "steps_mean", "shield_on", "forbidden_rate", "crash_rate", "win", "wall", "body", "starve"]
METRICS = ["win_rate", "fill_mean", "forbidden_rate", "crash_rate", "wall", "body", "starve"]


def summarize(rows: list[dict], out: Path) -> None:
    keys = sorted({(r["cfg"], int(r["n"]), r["shield"], float(r["p"])) for r in rows})
    summ = []
    for cfg, n, sh, p in keys:
        sel = [r for r in rows if r["cfg"] == cfg and int(r["n"]) == n and r["shield"] == sh and float(r["p"]) == p]
        row = dict(cfg=cfg, n=n, shield=sh, p=p, seeds=len(sel))
        for m in METRICS:
            v = np.array([float(r[m]) for r in sel])
            row[m], row[m + "_min"], row[m + "_max"] = v.mean(), v.min(), v.max()
        summ.append(row)
    with open(out / "intermittent_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0]))
        w.writeheader()
        w.writerows(summ)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", type=Path)
    ap.add_argument("--p", type=float, nargs="+", default=[1.0, 0.75, 0.5, 0.25, 0.0])
    ap.add_argument("--shield", choices=["tail", "immediate"], default="tail")
    ap.add_argument("--games", type=int, default=64)
    ap.add_argument("--configs", nargs="*", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=10_000,
                    help="first board seed; the default is the training evaluation seed "
                         "(the one that decides the 50 %% cutoff), any other gives fresh games")
    a = ap.parse_args()

    out = a.exp / "paper"
    out.mkdir(parents=True, exist_ok=True)
    path = out / ("intermittent.csv" if a.seed == 10_000 else f"intermittent_s{a.seed}.csv")
    rows = read_csv(path)
    done = {(r["run"], r["n"], r["shield"], float(r["p"])) for r in rows}
    found = find_runs(a.exp)
    known = {str(r["dir"]) for r in found}
    # configs not in STYLE of paper_analysis (e.g. the ppofix variants)
    for d in sorted(a.exp.glob("*/n*/seed*")):
        if (d / "config.json").exists() and str(d) not in known:
            found.append(dict(cfg=d.parents[1].name, seed=int(d.name.removeprefix("seed")), dir=d,
                              done=(d / "DONE").exists(), config=json.loads((d / "config.json").read_text())))
    runs = [r for r in found if r["done"] and (not a.configs or r["cfg"] in a.configs)]
    todo = []
    for r in runs:
        levels = {x["n"]: x for x in read_csv(r["dir"] / "levels.csv")}
        for m in sorted(r["dir"].glob("model_n*.pt")):
            n = m.stem.removeprefix("model_n")
            miss = [p for p in a.p if (str(r["dir"]), n, a.shield, p) not in done]
            if miss and n in levels:
                todo.append((r, m, n, levels[n]["won"], miss))
    print(f"{len(todo)} networks to evaluate, {len(a.p)} values of p, {a.games} games each")
    for i, (r, m, n, won, miss) in enumerate(todo, 1):
        cfg = r["config"]
        train_mask = cfg.get("mask") or ("none" if cfg.get("no_mask") else "immediate")
        agent = load_agent(m, device=a.device)
        for p in miss:
            ev = evaluate_intermittent(agent, int(n), int(cfg["max_n"]), a.games, p, a.shield,
                                       float(cfg.get("starve_factor", 2.0)), seed=a.seed)
            rows.append(dict(cfg=r["cfg"], seed=r["seed"], run=str(r["dir"]), n=n, train_mask=train_mask,
                             dominated=won, shield=a.shield, **{k: (round(v, 4) if isinstance(v, float) else v)
                                                               for k, v in ev.items()}))
        with open(path, "w", newline="", encoding="utf-8") as f:  # after each network: resumable
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rows)
        last = [x for x in rows if x["run"] == str(r["dir"]) and x["n"] == n]
        print(f"  [{i}/{len(todo)}] {r['cfg']} seed {r['seed']} n={n}: fill "
              + " ".join(f"p={float(x['p']):g}:{100 * float(x['fill_mean']):.0f}%" for x in last)
              + f" | forbidden {100 * float(last[0]['forbidden_rate']):.0f}%", flush=True)
    if rows and a.seed == 10_000:
        summarize(rows, out)
        print(f"Done: {path} and intermittent_summary.csv")


if __name__ == "__main__":
    main()
