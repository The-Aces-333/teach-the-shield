"""Launches the experiment batch for the paper (configurations x seeds).

Main design (question: how the cost of mastering n×n scales with and without
a shield, and whether the curriculum helps equally): mask/shield × training

                      curriculum (10 -> end_n)   from scratch (each n)
    tail shield       curriculum_tail            scratch_tail
    immediate shield  curriculum_immediate       scratch_immediate
    no shield         curriculum_none            scratch_none

"Mastering n" = winning >= --eval-threshold (50 %) of 64 evaluation games without
exploration. All with gamma 0.999 and 5-step returns.

Extra configurations (not included by default; pass them with --configs):
    curriculum_tail_1step    gamma 0.99 and 1-step (effect of the horizon)
    baseline_v0              initial version: immediate + gamma 0.99 + 1-step
    curriculum_tail_starve1  starvation at n² steps (stricter)
    curriculum_tail_starve4  starvation at 4·n² steps (more permissive)
    curriculum_anneal        gradual withdrawal of the tail shield (1 -> 0 over 4M steps per n);
                             mastery is measured WITHOUT the shield
    scratch_anneal           same, each n from scratch
    curriculum_anneal_slow   withdrawal over 10M steps per n

PPO (second algorithm, train_ppo.py): the same configurations with the _ppo suffix
(curriculum_tail_ppo, ..., scratch_none_ppo, curriculum_anneal_ppo).
    python experiments.py --preset quick --name ppo --algo ppo --seeds 10 --jobs 5

Reproduction of Carr et al. 2023 and Könighofer et al. 2022 (n = 10, 10 seeds, 10M steps,
all evaluated WITHOUT the shield): always-on shield, sudden switch-off at 2M steps, smooth switch-off
(2M shielded and withdrawal over 4M), informed shield (-1 per blocked action) and no shield.
    python experiments.py --preset repro --name repro --algo repro --jobs 5
    python experiments.py --preset repro --name repro --algo repro_ppo --jobs 5   # with informed

Obstacle, Carr's original environment (train_obstacle.py; DQN and PPO, 300k steps, ~12 min per run):
    python experiments.py --name obstacle --algo obstacle --seeds 10 --jobs 5
    python experiments.py --name obstacle --algo obstacle --seeds 10 --jobs 5 --obstacle-n 8 10 12   # scaling

Robustness of the informed shield (non-terminal penalty; penalty -0.1 and -10) and Carr's protocol
(REINFORCE, 5000 episodes, table 1):
    python experiments.py --preset repro --name robust --algo robust_snake --seeds 5 --jobs 5
    python experiments.py --name duel --algo duel --seeds 10 --jobs 5   # 2-player Snake
    python experiments.py --name obstacle --algo robust_obstacle --seeds 10 --jobs 5
    python experiments.py --name obstacle --algo carr --seeds 10 --jobs 5

Withdrawal pilot:
    python experiments.py --preset quick --name anneal --configs curriculum_anneal scratch_anneal

All use the same --max-n (same view size and same network), so the
results are comparable. It is resumable: runs with DONE are skipped.

    python experiments.py --preset quick --dry-run      # see what it will launch
    python experiments.py --preset quick                # n 10..12, 3 seeds
    python experiments.py --preset full --jobs 2        # n 10..15, 5 seeds
    python paper_analysis.py runs/exp/quick             # figures and tables
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PRESETS = {
    # start n, end n, seeds, win threshold in evaluation, step limit per n
    "smoke": dict(start_n=10, end_n=10, seeds=2, threshold=0.5, max_steps=150_000),
    "quick": dict(start_n=10, end_n=12, seeds=3, threshold=0.5, max_steps=20_000_000),
    "full":  dict(start_n=10, end_n=15, seeds=5, threshold=0.5, max_steps=60_000_000),
    # reproduction of Carr et al. 2023 / Könighofer et al. 2022: a single size, fixed budget
    "repro": dict(start_n=10, end_n=10, seeds=10, threshold=0.5, max_steps=10_000_000),
}
# configuration -> (mode, extra train.py arguments)
CONFIG_SPECS = {
    "curriculum_tail":         ("curriculum", ["--mask", "tail"]),
    "curriculum_immediate":    ("curriculum", ["--mask", "immediate"]),
    "curriculum_none":         ("curriculum", ["--mask", "none"]),
    "scratch_tail":            ("scratch", ["--mask", "tail"]),
    "scratch_immediate":       ("scratch", ["--mask", "immediate"]),
    "scratch_none":            ("scratch", ["--mask", "none"]),
    # extras
    "curriculum_tail_1step":   ("curriculum", ["--mask", "tail", "--gamma", "0.99", "--n-step", "1"]),
    "baseline_v0":             ("curriculum", ["--mask", "immediate", "--gamma", "0.99", "--n-step", "1"]),
    "curriculum_tail_starve1": ("curriculum", ["--mask", "tail", "--starve-factor", "1"]),
    "curriculum_tail_starve4": ("curriculum", ["--mask", "tail", "--starve-factor", "4"]),
    # gradual shield withdrawal: tail with probability 1 -> 0 over 4M steps per n; mastery is judged WITHOUT the shield
    "curriculum_anneal":       ("curriculum", ["--mask", "tail", "--shield-anneal-steps", "4000000",
                                               "--anneal-to", "none", "--eval-mask", "none"]),
    "scratch_anneal":          ("scratch", ["--mask", "tail", "--shield-anneal-steps", "4000000",
                                            "--anneal-to", "none", "--eval-mask", "none"]),
    "curriculum_anneal_slow":  ("curriculum", ["--mask", "tail", "--shield-anneal-steps", "10000000",
                                               "--anneal-to", "none", "--eval-mask", "none"]),
    # second algorithm: PPO (train_ppo.py), same protocol
    "curriculum_tail_ppo":      ("curriculum", ["--mask", "tail"], "train_ppo.py"),
    "curriculum_immediate_ppo": ("curriculum", ["--mask", "immediate"], "train_ppo.py"),
    "curriculum_none_ppo":      ("curriculum", ["--mask", "none"], "train_ppo.py"),
    "scratch_tail_ppo":         ("scratch", ["--mask", "tail"], "train_ppo.py"),
    "scratch_immediate_ppo":    ("scratch", ["--mask", "immediate"], "train_ppo.py"),
    "scratch_none_ppo":         ("scratch", ["--mask", "none"], "train_ppo.py"),
    "curriculum_anneal_ppo":    ("curriculum", ["--mask", "tail", "--shield-anneal-steps", "4000000",
                                                "--anneal-to", "none", "--eval-mask", "none"], "train_ppo.py"),
    # reproduction (repro preset): all are evaluated WITHOUT the shield; mastery = winning without the shield
    "repro_shield":    ("scratch", ["--mask", "tail", "--eval-mask", "none"]),
    "repro_sudden":    ("scratch", ["--mask", "tail", "--shield-off-after", "2000000", "--eval-mask", "none"]),
    "repro_smooth":    ("scratch", ["--mask", "tail", "--shield-warmup-steps", "2000000",
                                    "--shield-anneal-steps", "4000000", "--eval-mask", "none"]),
    "repro_informed":  ("scratch", ["--mask", "tail", "--informed-penalty", "-1", "--eval-mask", "none"]),
    "repro_none":      ("scratch", ["--mask", "none"]),
    "repro_shield_ppo": ("scratch", ["--mask", "tail", "--eval-mask", "none"], "train_ppo.py"),
    "repro_sudden_ppo": ("scratch", ["--mask", "tail", "--shield-off-after", "2000000", "--eval-mask", "none"],
                         "train_ppo.py"),
    "repro_smooth_ppo": ("scratch", ["--mask", "tail", "--shield-warmup-steps", "2000000",
                                     "--shield-anneal-steps", "4000000", "--eval-mask", "none"], "train_ppo.py"),
    "repro_none_ppo":   ("scratch", ["--mask", "none"], "train_ppo.py"),
    # informed shield in PPO: −c·log(1 − Σ π_unshielded(blocked action)) in the loss (snake_rl/ppo.py)
    "repro_informed_ppo": ("scratch", ["--mask", "tail", "--informed-penalty", "-1", "--eval-mask", "none"],
                           "train_ppo.py"),
    # fix for the informed PPO (paper/ppo_diagnosis.md): coefficient 10, term only on critical
    # states, and c = 1 with 20M steps (the latter: --max-steps 20000000)
    "fix_informed_ppo_c10":  ("scratch", ["--mask", "tail", "--informed-penalty", "-10", "--eval-mask", "none"],
                              "train_ppo.py"),
    "fix_informed_ppo_crit": ("scratch", ["--mask", "tail", "--informed-penalty", "-1", "--informed-critical",
                                          "--eval-mask", "none"], "train_ppo.py"),
    "fix_informed_ppo_long": ("scratch", ["--mask", "tail", "--informed-penalty", "-1", "--eval-mask", "none"],
                              "train_ppo.py"),
    # Obstacle, the original environment of Carr et al. 2023 (train_obstacle.py, 300k steps):
    # switch-off at 100k; smooth = 100k shielded and withdrawal over 100k
    "obstacle_shield":    ("single", ["--algo", "dqn", "--shield"], "train_obstacle.py"),
    "obstacle_sudden":    ("single", ["--algo", "dqn", "--shield", "--shield-off-after", "100000"], "train_obstacle.py"),
    "obstacle_smooth":    ("single", ["--algo", "dqn", "--shield", "--shield-warmup-steps", "100000",
                                      "--shield-anneal-steps", "100000"], "train_obstacle.py"),
    "obstacle_informed":  ("single", ["--algo", "dqn", "--shield", "--informed-penalty", "-1"], "train_obstacle.py"),
    "obstacle_none":      ("single", ["--algo", "dqn"], "train_obstacle.py"),
    "obstacle_shield_ppo": ("single", ["--algo", "ppo", "--shield"], "train_obstacle.py"),
    "obstacle_sudden_ppo": ("single", ["--algo", "ppo", "--shield", "--shield-off-after", "100000"],
                            "train_obstacle.py"),
    "obstacle_smooth_ppo": ("single", ["--algo", "ppo", "--shield", "--shield-warmup-steps", "100000",
                                       "--shield-anneal-steps", "100000"], "train_obstacle.py"),
    "obstacle_none_ppo":   ("single", ["--algo", "ppo"], "train_obstacle.py"),
    "obstacle_informed_ppo": ("single", ["--algo", "ppo", "--shield", "--informed-penalty", "-1"],
                              "train_obstacle.py"),
    # robustness (--algo robust): non-terminal penalty ablation and penalty size (-0.1, -10)
    "repro_informed_nt":   ("scratch", ["--mask", "tail", "--informed-penalty", "-1", "--informed-nonterminal",
                                        "--eval-mask", "none"]),
    "repro_informed_p01":  ("scratch", ["--mask", "tail", "--informed-penalty", "-0.1", "--eval-mask", "none"]),
    "repro_informed_p10":  ("scratch", ["--mask", "tail", "--informed-penalty", "-10", "--eval-mask", "none"]),
    "obstacle_informed_nt":  ("single", ["--algo", "dqn", "--shield", "--informed-penalty", "-1",
                                         "--informed-nonterminal"], "train_obstacle.py"),
    "obstacle_informed_p01": ("single", ["--algo", "dqn", "--shield", "--informed-penalty", "-0.1"],
                              "train_obstacle.py"),
    "obstacle_informed_p10": ("single", ["--algo", "dqn", "--shield", "--informed-penalty", "-10"],
                              "train_obstacle.py"),
    # REINFORCE with the protocol of table 1 of Carr et al. 2023 (--algo carr): 5000 episodes,
    # sudden switch-off after 1000; smooth = 1000 shielded and withdrawal over 1000 episodes
    "obstacle_rf_shield": ("single", ["--algo", "reinforce", "--lr", "1e-3", "--gamma", "1", "--envs", "2", "--ent-coef", "0", "--shield"], "train_obstacle.py"),
    "obstacle_rf_sudden": ("single", ["--algo", "reinforce", "--lr", "1e-3", "--gamma", "1", "--envs", "2", "--ent-coef", "0", "--shield",
                                      "--shield-off-after", "1000"], "train_obstacle.py"),
    "obstacle_rf_smooth": ("single", ["--algo", "reinforce", "--lr", "1e-3", "--gamma", "1", "--envs", "2", "--ent-coef", "0", "--shield",
                                      "--shield-warmup-steps", "1000", "--shield-anneal-steps", "1000"],
                           "train_obstacle.py"),
    "obstacle_rf_none":   ("single", ["--algo", "reinforce", "--lr", "1e-3", "--gamma", "1", "--envs", "2", "--ent-coef", "0"], "train_obstacle.py"),
    # 2-player Snake with an online shield (Könighofer et al. 2022; --algo duel): 270k steps,
    # strict shield lambda = 0.01 or permissive 0.5, penalty -1 (= -100/100) per blocked action
    "duel_none":          ("single", ["--env", "duel", "--steps", "270000", "--eval-every", "10000", "--algo", "dqn"], "train_obstacle.py"),
    "duel_shield":        ("single", ["--env", "duel", "--steps", "270000", "--eval-every", "10000", "--algo", "dqn", "--shield", "--lam", "0.01"], "train_obstacle.py"),
    "duel_informed":      ("single", ["--env", "duel", "--steps", "270000", "--eval-every", "10000", "--algo", "dqn", "--shield", "--lam", "0.01",
                                      "--informed-penalty", "-1"], "train_obstacle.py"),
    "duel_informed_l05":  ("single", ["--env", "duel", "--steps", "270000", "--eval-every", "10000", "--algo", "dqn", "--shield", "--lam", "0.5",
                                      "--informed-penalty", "-1"], "train_obstacle.py"),
    "duel_informed_nt":   ("single", ["--env", "duel", "--steps", "270000", "--eval-every", "10000", "--algo", "dqn", "--shield", "--lam", "0.01",
                                      "--informed-penalty", "-1", "--informed-nonterminal"], "train_obstacle.py"),
    "duel_none_ppo":      ("single", ["--env", "duel", "--steps", "270000", "--eval-every", "10000", "--algo", "ppo"], "train_obstacle.py"),
    "duel_shield_ppo":    ("single", ["--env", "duel", "--steps", "270000", "--eval-every", "10000", "--algo", "ppo", "--shield", "--lam", "0.01"], "train_obstacle.py"),
    "duel_informed_ppo":  ("single", ["--env", "duel", "--steps", "270000", "--eval-every", "10000", "--algo", "ppo", "--shield", "--lam", "0.01",
                                      "--informed-penalty", "-1"], "train_obstacle.py"),
}
ROBUST_SNAKE = ["repro_informed_nt", "repro_informed_p01", "repro_informed_p10"]
DUEL_CONFIGS = [c for c in CONFIG_SPECS if c.startswith("duel_")]
ROBUST_OBSTACLE = ["obstacle_informed_nt", "obstacle_informed_p01", "obstacle_informed_p10"]
CARR_CONFIGS = ["obstacle_rf_shield", "obstacle_rf_sudden", "obstacle_rf_smooth", "obstacle_rf_none"]
# REINFORCE with an entropy bonus of 0.01: without it the policy saturates under the shield
# (entropy 0) and the gradient is zero after the withdrawal; with it the unshielded agent learns
# (without normalising the advantages, --no-adv-norm, not even the unshielded agent learns)
for _c in list(CARR_CONFIGS):
    _k, _args, _script = CONFIG_SPECS[_c]
    _args = list(_args); _args[_args.index("--ent-coef") + 1] = "0.01"
    CONFIG_SPECS[_c.replace("obstacle_rf_", "obstacle_rf2_")] = (_k, _args, _script)
CARR2_CONFIGS = [c.replace("obstacle_rf_", "obstacle_rf2_") for c in CARR_CONFIGS]
# Refuel (Carr et al. 2023, snake_rl/refuel.py): the same 10 regimes as Obstacle, with --env refuel
for _c in [c for c in list(CONFIG_SPECS) if c.startswith("obstacle_") and c.split("_")[1] in
           ("shield", "sudden", "smooth", "informed", "none") and c.count("_") <= 2
           and not c.endswith(("_nt", "_p01", "_p10"))]:
    _k, _args, _script = CONFIG_SPECS[_c]
    CONFIG_SPECS[_c.replace("obstacle_", "refuel_")] = (_k, ["--env", "refuel", *_args], _script)
# and REINFORCE with Carr's protocol (that of his Table 1), as in Obstacle
for _c in CARR_CONFIGS:
    _k, _args, _script = CONFIG_SPECS[_c]
    CONFIG_SPECS[_c.replace("obstacle_", "refuel_")] = (_k, ["--env", "refuel", *_args], _script)
REFUEL_CONFIGS = [c for c in CONFIG_SPECS if c.startswith("refuel_")]
PPO_CONFIGS = [c for c in CONFIG_SPECS if c.endswith("_ppo")]
REPRO_CONFIGS = [c for c in CONFIG_SPECS if c.startswith("repro_") and not c.endswith("_ppo")]
OBSTACLE_CONFIGS = [c for c in CONFIG_SPECS if c.startswith("obstacle_")
                    and c not in ROBUST_OBSTACLE and c not in CARR_CONFIGS and c not in CARR2_CONFIGS]
REPRO_PPO_CONFIGS = [c for c in CONFIG_SPECS if c.startswith("repro_") and c.endswith("_ppo")]
REPRO_CONFIGS = [c for c in REPRO_CONFIGS if c not in ROBUST_SNAKE]
MAIN_CONFIGS = list(CONFIG_SPECS)[:6]


def build_jobs(a) -> list[dict]:
    common = ["--max-n", str(a.max_n), "--advance", "eval", "--eval-threshold", str(a.threshold),
              "--max-steps-per-level", str(a.max_steps), "--envs", str(a.envs),
              "--log-every", "60"]
    jobs = []
    for seed in range(a.seed0, a.seed0 + a.seeds):  # seed first: useful partial results sooner
        for cfg in a.configs:
            mode, extra, *rest = CONFIG_SPECS[cfg]
            script = rest[0] if rest else "train.py"
            if mode == "single":  # Obstacle: without the common Snake arguments, one run per size
                for on in a.obstacle_n:
                    run = f"exp/{a.name}/{cfg}/n{on}/seed{seed}"
                    scale = (on / 6) ** 2  # budget and phases proportional to the number of cells
                    jobs.append(dict(cfg=cfg, seed=seed, script=script, run=run, single=True,
                                     args=[*extra, "--n", str(on), "--scale", f"{scale:.4g}",
                                           "--seed", str(seed), "--run", run]))
            elif mode == "scratch":
                for n in range(a.start_n, a.end_n + 1):
                    jobs.append(dict(cfg=cfg, seed=seed, script=script, run=f"exp/{a.name}/{cfg}/n{n}/seed{seed}",
                                     args=["--start-n", str(n), "--end-n", str(n), *extra]))
            else:
                jobs.append(dict(cfg=cfg, seed=seed, script=script, run=f"exp/{a.name}/{cfg}/seed{seed}",
                                 args=["--start-n", str(a.start_n), "--end-n", str(a.end_n), *extra]))
    for j in jobs:
        if not j.get("single"):
            j["args"] = [*j["args"], *common, "--seed", str(j["seed"]), "--run", j["run"]]
    return jobs


def run_job(j: dict, idx: int, total: int) -> tuple[str, int, float]:
    out = Path("runs") / j["run"]
    out.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-u", j.get("script", "train.py"), *j["args"]]
    t0 = time.perf_counter()
    print(f"[{idx}/{total}] start   {j['run']}", flush=True)
    with open(out / "log.txt", "w", encoding="utf-8") as log:
        rc = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT)
    dt = time.perf_counter() - t0
    print(f"[{idx}/{total}] {'ok ' if rc == 0 else f'ERROR rc={rc}'} {j['run']}  ({dt / 60:.1f} min)", flush=True)
    return j["run"], rc, dt


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preset", choices=PRESETS, default="quick")
    p.add_argument("--name", default=None, help="folder in runs/exp/ (default: the preset)")
    p.add_argument("--configs", nargs="+", choices=list(CONFIG_SPECS), default=None,
                   help="by default the 6 main ones (DQN); with --algo ppo, their PPO equivalents")
    p.add_argument("--algo", choices=["dqn", "ppo", "repro", "repro_ppo", "obstacle", "robust_snake",
                                      "robust_obstacle", "carr", "carr2", "duel", "refuel"], default="dqn",
                   help="only changes the default --configs")
    p.add_argument("--start-n", type=int)
    p.add_argument("--end-n", type=int)
    p.add_argument("--seeds", type=int, help="number of seeds")
    p.add_argument("--seed0", type=int, default=0, help="first seed")
    p.add_argument("--threshold", type=float, help="evaluation win rate needed to master an n")
    p.add_argument("--max-steps", type=int, help="step limit per n")
    p.add_argument("--max-n", type=int, default=15, help="fixes the network; the same in all runs")
    p.add_argument("--envs", type=int, default=64)
    p.add_argument("--jobs", type=int, default=1, help="simultaneous runs (they share the GPU)")
    p.add_argument("--obstacle-n", type=int, nargs="+", default=[6],
                   help="Obstacle sizes (6 = the original); the budget scales with (N/6)^2")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    for k, v in PRESETS[a.preset].items():
        if getattr(a, k, None) is None:
            setattr(a, k, v)
    if a.configs is None:
        a.configs = {"dqn": MAIN_CONFIGS, "ppo": [f"{c}_ppo" for c in MAIN_CONFIGS],
                     "repro": REPRO_CONFIGS, "repro_ppo": REPRO_PPO_CONFIGS,
                     "obstacle": OBSTACLE_CONFIGS, "robust_snake": ROBUST_SNAKE,
                     "robust_obstacle": ROBUST_OBSTACLE, "carr": CARR_CONFIGS, "carr2": CARR2_CONFIGS, "refuel": REFUEL_CONFIGS,
                     "duel": DUEL_CONFIGS}[a.algo]
    a.name = a.name or a.preset
    if a.end_n > a.max_n:
        raise SystemExit("--end-n cannot exceed --max-n")

    jobs = build_jobs(a)
    todo = [j for j in jobs if not (Path("runs") / j["run"] / "DONE").exists()]
    root = Path("runs") / "exp" / a.name
    print(f"Experiment '{a.name}': n {a.start_n}..{a.end_n}, {a.seeds} seeds, configs {a.configs}, "
          f"mastery = {a.threshold:.0%} wins in evaluation, limit {a.max_steps:,} steps/n")
    print(f"{len(jobs)} runs in total, {len(jobs) - len(todo)} already done, {len(todo)} pending")
    if a.dry_run:
        for j in todo:
            print(f"  python {j['script']} " + " ".join(j["args"]))
        return
    root.mkdir(parents=True, exist_ok=True)
    (root / "manifest.json").write_text(json.dumps(
        {k: v for k, v in vars(a).items() if k != "dry_run"}, indent=2))

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=a.jobs) as ex:
        results = list(ex.map(lambda ij: run_job(ij[1], ij[0] + 1, len(todo)), enumerate(todo)))
    bad = [r for r in results if r[1] != 0]
    print(f"Finished in {(time.perf_counter() - t0) / 3600:.2f} h. Failed: {len(bad)}")
    for r in bad:
        print(f"  {r[0]} (rc={r[1]}) -> see runs/{r[0]}/log.txt")
    print(f"Next: python paper_analysis.py {root}")


if __name__ == "__main__":
    main()
