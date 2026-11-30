# Teach the Shield, Don't Remove It

Code for the paper *Teach the Shield, Don't Remove It: A Multi-Seed Reproducibility Study of
Shield Dependency in Deep Reinforcement Learning* (preprint:
[doi:10.5281/zenodo.24699930](https://doi.org/10.5281/zenodo.24699930)).

A **shield** blocks unsafe actions while a reinforcement-learning agent trains. It keeps
training safe and speeds up learning, but what happens when the agent has to run
**without** the shield? Two papers disagree:

- Carr et al. (AAAI 2023) report that shielded agents stay safe once the shield is
  disabled, especially if it is faded out gradually (about 100 times fewer violations
  than switching it off at once).
- Könighofer et al. (2022) report that shielded agents commit more violations without
  the shield, also when the actions it blocks are penalised (an *informed* shield).

We test four of their claims under one protocol: 10 seeds per configuration; DQN, PPO and
REINFORCE; and four environments (Obstacle and Refuel from Carr et al., single-player
Snake, and the two-player Snake of Könighofer et al.). Verdict rules were fixed in
advance, and the primary comparisons use permutation tests with a Holm correction.

| Claim | Verdict |
|---|---|
| C1. Shields speed up learning | Reproduced (all settings except PPO in two-player Snake) |
| C2. A shielded policy depends on its shield | Reproduced (inconclusive only for REINFORCE in Refuel) |
| C3. Fading the shield out beats switching it off | Not reproduced: 1–2× fewer violations, not 70–100×, and mostly because fewer steps are played without the shield |
| C4. An informed shield does not remove the dependency | Not reproduced with DQN anywhere; with PPO it holds only in Snake, and a 10× larger penalty fixes it |

In short: if the shield will not be available at deployment, **teach it to the agent**
(penalise every blocked action while still blocking it) instead of removing it during
training. The agent trains with no violations, and without the shield it is at least as
safe as an agent that never had one.

## Repository layout

```
snake_rl/            environments, shields and agents
  env.py             single-player Snake (vectorised) and its shields (tail reachability, immediate)
  obstacle.py        Obstacle (port of Carr et al.'s PRISM model) + belief-support shield
  refuel.py          Refuel (port of Carr et al.'s PRISM model) + belief-support shield
  duel.py            two-player Snake (re-implementation of Könighofer et al.) + online expectimax shield
  agent.py, ppo.py   Double/Dueling DQN and PPO, both with action masking and the informed shield
train.py             Snake, DQN (curriculum or single board size)
train_ppo.py         Snake, PPO
train_obstacle.py    Obstacle, Refuel and two-player Snake (DQN, PPO, REINFORCE)
experiments.py       launches whole batteries of runs (resumable)
obstacle_analysis.py, paper_analysis.py, scripts/   evaluation and analysis -> paper tables and figures
paper/               LaTeX source of the paper (TMLR template), tables and figures
docs/research_log.md research log: every design decision and preliminary result
tests/               pytest suite
```

## Installation

Python 3.11+ (tested with 3.14) and PyTorch 2.6+ (tested with 2.14).

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# GPU build of PyTorch (recommended), e.g. CUDA 13:
pip install torch --index-url https://download.pytorch.org/whl/cu130
pytest                             # quick check
```

No model checker is needed: the shields of Carr et al. (computed with Storm in the
original) and of Könighofer et al. are re-implemented in Python.

## Reproducing the paper

Every number in the paper comes from the commands below. Run them from the repository
root. Each run writes to `runs/exp/<name>/<config>/n<N>/seed<s>/`: its full
configuration (`config.json`), training episodes (`episodes.csv`), periodic evaluations
(`evals.csv`), the final network (`model_*.pt`) and a `DONE` marker. Batteries are
resumable: runs with `DONE` are skipped. Add `--dry-run` to any `experiments.py` command
to print the exact training commands without running them. `--jobs` sets how many runs
share the GPU at once.

### 1. Training

| Paper | Command |
|---|---|
| Obstacle 6×6, DQN and PPO (C1–C4) | `python experiments.py --name obstacle --algo obstacle --seeds 10 --jobs 5` |
| Obstacle, REINFORCE, protocol of Carr et al. (C1–C3) | `python experiments.py --name obstacle --algo carr --seeds 10 --jobs 5` |
| Obstacle, REINFORCE with entropy bonus 0.01 | `python experiments.py --name obstacle --algo carr2 --seeds 10 --jobs 5` |
| Obstacle, REINFORCE on new seeds 10–19 | `python experiments.py --name rf_fresh --algo carr --seeds 10 --seed0 10 --jobs 5` |
| Obstacle, informed-shield ablations | `python experiments.py --name obstacle --algo robust_obstacle --seeds 10 --jobs 5` |
| Refuel 6×6, DQN, PPO and REINFORCE (C1–C4) | `python experiments.py --name refuel --algo refuel --seeds 10 --jobs 5` |
| Snake 10×10, DQN (C1–C4) | `python experiments.py --preset repro --name repro --algo repro --jobs 5` |
| Snake 10×10, PPO (C1–C4) | `python experiments.py --preset repro --name repro --algo repro_ppo --jobs 5` |
| Snake, informed-shield ablations (DQN, 5 seeds) | `python experiments.py --preset repro --name robust --algo robust_snake --seeds 5 --jobs 5` |
| Snake, PPO post-hoc fix (penalty coefficient 10, new seeds) | `python experiments.py --preset repro --name ppofix --configs fix_informed_ppo_c10 --seeds 10 --seed0 10 --jobs 5` |
| Two-player Snake, DQN and PPO (C1, C2, C4) | `python experiments.py --name duel --algo duel --seeds 10 --jobs 5` |

On one RTX 5080, an Obstacle or Refuel run takes about 10–40 minutes; a Snake run takes up
to about 1.5 hours (10M steps).

### 2. Evaluation on new games

These scripts load the final networks and play them on games that training never saw
(seed 50000), with and without the shield.

```bash
python scripts/intermittent_shield.py runs/exp/repro  --p 1 0 --games 128 --seed 50000
python scripts/intermittent_shield.py runs/exp/robust --p 0   --games 128 --seed 50000
python scripts/intermittent_shield.py runs/exp/ppofix --p 1 0 --games 128 --seed 50000 --configs fix_informed_ppo_c10
python scripts/duel_eval.py                  # two-player Snake, 1000 games per network
python scripts/ppo_diagnosis.py              # errors in critical states (Table "diagnosis")
python scripts/tail_fatality.py --games 32   # how conservative the tail shield is
```

Obstacle and Refuel need no extra step: their final evaluation (100 episodes, with and
without the shield) is part of training.

### 3. Tables, figures and verdicts

All tables and figures come from the logs alone, without a GPU or retraining. One command
regenerates them in about a minute and checks that every table matches the one in the paper:

```bash
python scripts/reproduce_tables.py          # regenerate and compare (paper/ is left unchanged)
python scripts/reproduce_tables.py --keep   # keep the regenerated files in paper/
```

It runs, in this order: `obstacle_analysis.py` on `runs/exp/obstacle` and `runs/exp/refuel`,
then `scripts/c1_survival.py`, `scripts/c3_exposure.py` (Obstacle and Refuel),
`scripts/snake_final_tables.py`, `scripts/robustness_table.py`, `scripts/duel_table.py`,
`scripts/ppo_diagnosis_table.py` and `scripts/verdicts.py`. The first lines of every file in
`paper/tables/` name the script that generated it. Only the two tables of the preliminary
experiment (appendix of the TMLR version) are not regenerated: its runs are not archived.

### 4. The paper

```bash
cd paper
pdflatex main && bibtex main && pdflatex main && pdflatex main     # anonymous TMLR version
pdflatex -jobname=main_preprint "\def\tmlroption{preprint}\input{main}"   # preprint version
cd ..
python scripts/export_arxiv.py                                     # arXiv source -> paper/arxiv_source.zip
git clone https://github.com/ReScience/template ../rescience-template
python scripts/export_rescience.py --template ../rescience-template   # ReScience C -> paper/rescience/build/article.pdf
```

## Raw results

The training logs, evaluation CSVs and configurations behind every table (about 300 MB,
65 MB zipped) are too large for git and are archived on Zenodo:
[doi:10.5281/zenodo.24638145](https://doi.org/10.5281/zenodo.24638145). Unzip `runs_logs.zip`
at the repository root (it creates `runs/exp/...`) to rerun steps 3–4 without retraining.
Step 2 also needs the final networks (about 2.7 GB), which are available from the author on
request.

## Using the code directly

```bash
python train.py --start-n 10 --max-n 15                       # Snake, DQN, board-size curriculum
python train.py --watch                                       # watch training games live
python play.py --n 10 --model runs/<run>/model_n10.pt         # watch a trained agent
python play.py --n 10 --human                                 # play yourself (arrow keys)
python train_obstacle.py --help                               # Obstacle / Refuel / two-player Snake
```

The main training options are `--mask tail|immediate|none` (shield), `--informed-penalty`
(informed shield), and `--shield-warmup-steps` / `--shield-anneal-steps` (sudden or smooth
removal). `--help` on each script lists everything.

## Citation

```bibtex
@misc{teachtheshield2026,
  title   = {Teach the Shield, Don't Remove It: A Multi-Seed Reproducibility Study of
             Shield Dependency in Deep Reinforcement Learning},
  author  = {del Campo Monta{\~n}a, Jaime},
  year    = {2026},
  publisher = {Zenodo},
  doi     = {10.5281/zenodo.24699930},
  note    = {Preprint}
}
```

## License

MIT; see [LICENSE](LICENSE). Obstacle and Refuel are ported from the PRISM models
published by Carr et al. (2023).
