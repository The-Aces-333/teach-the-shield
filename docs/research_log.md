# Research log — snake-rl

Chronological record of decisions, experiments and results for the paper.
Each entry: date, what changed, why, what was measured. "Preliminary" results
come from a single seed and are **not** valid as final evidence:
the paper's figures must come from `experiments.py` + `paper_analysis.py`.

Hardware: NVIDIA RTX 5080 (16 GB), Windows 11, Python 3.14.7, PyTorch 2.14.1+cu130.

---

## Research question

How does the cost (environment steps) for an RL agent to **win** Snake
—fill the whole board— grow when the board goes from n×n to (n+1)×(n+1), and how much
does a curriculum that reuses the same network across sizes reduce that cost?

## Fixed design (does not change between configurations)

- Minimum board 10×10. Identical start in every game: snake of
  length 4 in the middle row, on the left, facing right; first
  apple fixed in the same row to the right. Subsequent apples random.
- Relative actions (straight, left, right).
- Rewards: +1 apple, +10 win, −1 crash, −0.5 starvation (> 2·n² steps without eating).
- Egocentric observation (2·max_n−1)², rotated according to the heading; outside the
  board = wall. With `max_n = 15` the network is identical for all n ≤ 15,
  which allows transferring weights between sizes.
- Agent: Double DQN + dueling, replay quantised to uint8, target with soft update (τ = 0.005).

---

## 2026-11-17 — Prototype (small boards, CPU)

- First version: boards from 3×3, one game at a time, CPU.
- Curriculum 3→6, 1 win to advance, 1 seed:

  | n | episodes | steps | seconds |
  |---|---|---|---|
  | 3 | 7,516 | 29,959 | 45 |
  | 4 | 2,346 | 35,437 | 60 |
  | 5 | 2,478 | 86,396 | 140 |
  | 6 | 2,034 | 101,695 | 166 |

- Decision: boards < 10×10 are dropped (too trivial) and the
  "Google-style" start is fixed so that all games are comparable.

## 2026-11-17 — GPU

- `train_step` (batch 128, 29×29 view): **31.1 ms on CPU → 5.2 ms on GPU** (~6×).

## 2026-11-17 — v0: parallel boards + immediate mask

Changes:
- 64 boards in parallel with a single network pass: **~370 → ~4,600 steps/s** (~12×).
- "immediate" mask: the agent only chooses moves that do not crash on the next
  step (also when exploring and in the argmax of the Q target).
- γ = 0.99, 1-step returns, 2 updates of batch 256 per step of the 64 boards.

Preliminary result (run `paralelo-10x10`, 1 seed, 1 win to advance):

| n | episodes | steps | seconds | result |
|---|---|---|---|---|
| 10 | 5,962 | 2,193,408 | 427 | won |
| 11 | 8,039 | 4,631,168 | 853 | won |
| 12 | 9,500+ | 6.8 M+ | 1,440+ | **not won** (stopped by hand), best 135/144 |

Independent replica (run `20261117-202945`, seed 0, `--watch`):
10×10 won in 2,152,832 steps (611 s), 11×11 in 2,138,880 steps (669 s).
Note the variability between runs (11×11: 2.1 M vs 4.6 M steps) → several seeds are needed.

### Stall at 12×12 (v0)

Run `20261117-202945`, n = 12, in blocks of 1,000 episodes:

| episodes | mean fill | max length |
|---|---|---|
| 0–1,000 | 0.207 | 78 |
| 1,000–2,000 | 0.394 | 110 |
| 2,000–3,000 | 0.438 | 133 |
| 3,000–10,823 | 0.440–0.457 | 116–122 |

Flat at ~45% from ~8 min (episode ~2,000) to 31 min (11.9 M steps).

Diagnosis (observed in the live window): the policy chases the
apple by the short path and leaves **isolated holes** of free cells
surrounded by body, which it then cannot fill. Hypotheses:
1. **Short horizon**: with γ = 0.99 the effective horizon is ~100 steps,
   but a winning 12×12 game lasts thousands; the cost of creating a hole
   arrives too late to weigh on Q.
2. **The immediate mask does not prevent self-trapping**: it only looks one step ahead.

## 2026-11-17 — v1: long horizon + "tail" mask

Changes (these are now the defaults of `train.py`):
1. **γ = 0.999 (horizon ~1,000 steps) and 5-step returns** (`--gamma`, `--n-step`).
   The target becomes R⁽ᵏ⁾ + γᵏ·Q_target(s_{t+k}, argmax_{a valid} Q(s_{t+k}, a)),
   with k < 5 at the end of the game.
2. **"tail" mask** (`--mask tail`): besides not crashing, it forbids the moves
   after which the head can no longer reach its tail (BFS over the free
   cells of the resulting body). If the tail is reachable an exit
   always exists (follow it), so the snake cannot die by crashing; only by
   starvation or by winning. Fallback: if no move satisfies it, the
   immediate one is used; if none does either, any move.

Methodological warning: the "tail" mask introduces domain knowledge.
In the paper it must be presented as such, with its ablations
(`curriculum_immediate`, `curriculum_nomask`).

### How much does the mask contribute alone? (random policy, 30 games)

`snake_rl.baselines.random_masked_baseline`:

| n | mask | mean fill | max fill | wins | ending |
|---|---|---|---|---|---|
| 10 | immediate | 0.060 | 0.10 | 0/30 | 15 starvation, 15 crash |
| 10 | tail | 0.092 | 0.40 | 0/30 | 30 starvation |
| 12 | immediate | 0.043 | 0.08 | 0/30 | 10 starvation, 20 crash |
| 12 | tail | 0.063 | 0.23 | 0/30 | 30 starvation |

The mask alone neither wins nor comes close: learning is necessary.

### First v1 test (preliminary)

Initial weights from `20261117-202945/model_n11.pt` (v0, won 11×11), starting
at 12×12 with initial ε 0.1 and v1 (tail mask + γ 0.999 + 5-step), while
another training run shared the GPU:
**12×12 won in episode 3, 183,050 steps, 48 s.** With v0 it was not won in 11.9 M steps.
It is a single test, with transfer from v0 → it only indicates that v1 deserves the
full battery; it is not a result.

### Continuation of the v0 run with v1 (`continua-12x12`) — be careful when interpreting it

The v0 run `20261117-202945` was stopped with Ctrl+C at 12×12 (without winning) and continued
with v1 by loading its weights (`--init-model model_interrupted.pt`, initial ε 0.1).

- What the new run shows: 12×12 won in **12 episodes, 187,764 steps, 99 s**.
- **That figure is not the cost of winning 12×12.** The weights already carried
  13,592,337 steps in total, of which **9,300,625 steps and 13,005 episodes at 12×12** (2,280 s) with v0.
- Real accumulated cost at 12×12: **≈ 9.49 M steps, ≈ 2,378 s**, mixing two methods
  (v0 up to 9.30 M, v1 after) → it is not a clean measure of either.
- "Episodes" is not a reliable metric with 64 parallel boards and the tail mask:
  there are almost no deaths, each game lasts thousands of steps (the winning one: 2,934 steps;
  187,764 / 64 ≈ 2,934), so the win came in the first batch of games.
  **Main metric: environment steps.**

Derived change: from now on `train.py --init-model` saves in `config.json`
(`init_model_prior`) the previous steps/episodes/seconds per n of the source run,
and warns on the console. Useful reading: v1 unlocked in ~0.19 M steps a stall
of v0 that had lasted ~7 M steps — evidence in favour of v1, to be confirmed with `experiments.py`.

### 13×13 "almost on the first try" (`continua-12x12`) — why and what it implies

- The run went on to 13×13 and won it in 6 episodes, 282,432 steps, 148 s. Winning game
  of 4,413 steps = 282,432 / 64 → the win came in the **first batch** of the 64 boards.
- At 12×12 that run had **no crashes at all**: 11 games by starvation and 1 win, mean fill 0.83.

Evaluation of the model `model_n13.pt` without exploration (ε = 0), 10 games at 13×13,
same weights and a different mask (`scripts/eval_masks.py`, checking game invariants
at every step: contiguous body, no repeated cells, inside the board, 169/169 on winning):

| mask | wins | mean fill | endings |
|---|---|---|---|
| tail | 1/10 | 0.860 | 9 starvation, 1 win |
| immediate | 0/10 | 0.326 | 10 crashes |
| none | 0/10 | 0.047 | 10 crashes |

Conclusions:
1. **It is not a bug**: the invariants hold and the wins fill the board.
2. **Quick win = ~10% wins per game × 64 parallel boards.** With
   p ≈ 0.1, ~6 wins are expected in the first batch. "Steps to 1st win"
   stops measuring mastery of the board when p > 0 and there are many boards.
3. **The tail mask does almost all the work of not trapping itself**: with the same network,
   removing it lowers fill from 0.86 to 0.33. The network mainly contributes going for the apple
   (random + tail only fills 0.06–0.09). The remaining limit is **starvation** (2·n² steps without eating):
   when following the tail safely, it sometimes takes too long to reach the apple.
4. For the paper: (a) win criterion by **win rate in evaluation without
   exploration** (e.g. ≥ 50% of 64 games), not "first win"; (b) present tail
   as a domain heuristic, with the ablations as the central result; (c) study the
   starvation limit as a variable (2·n² vs n² vs no limit).

### End of `continua-12x12` (old criterion: 1st win in training)

The same continued run went on to 15×15 (exploratory, with prior weights, shared the GPU part of the time):

| n | episodes | steps | seconds |
|---|---|---|---|
| 14 | 56 | 505,280 | 216 |
| 15 | 201 | 1,833,216 | 536 |

At 15×15 the mean fill in training stabilised at ~0.90 (best 222/225 before winning).
With the 1st-win criterion these figures do not measure mastery (see the 13×13 section).

## 2026-11-17 — Paper approach: shield × curriculum

Decision: the paper focuses on **how much of the mastery of the game is contributed by the shield
(mask) and how much by learning, and how that changes as n grows**. The "tail" mask
is a *shield* in the sense of *shielded RL* (Alshiekh et al., 2018,
"Safe Reinforcement Learning via Shielding"). Questions:

1. How does the cost of **mastering** n×n scale with tail shield, immediate and no shield?
   Does the scaling exponent change?
2. Does the curriculum (10→11→…) save the same with and without a shield?
3. With a shield, what limits the agent? (hypothesis: starvation, not crashes).

Method changes:
- **"Master n" criterion** (`--advance eval`, default): win rate ≥ 50% in
  64 evaluation games without exploration, always on the same boards
  (seeds 10000–10063). It is evaluated at most every 500,000 steps and only if there was
  some win in training since the previous evaluation. Logged in `evals.csv`;
  `levels.csv` adds `win_rate`, `evals`, `eval_seconds`. Evaluation steps
  do not count as training steps.
- `--starve-factor` configurable (previously fixed at 2·n²).
- `experiments.py`: design of 3 shields × {curriculum, from scratch} (6 main
  configurations) + optional extras (1-step, v0, starvation n² and 4·n²). Presets:
  `quick` n 10–12, 3 seeds, 20 M steps/n; `full` n 10–15, 5 seeds, 60 M steps/n.
- Figures: colour = shield, solid line = curriculum, dashed = from scratch.

Test of the criterion (exploratory, weights from `continua-12x12/model_n12.pt`, threshold
lowered to 5% only to test the code):

| n | evaluation without exploration | fill | endings |
|---|---|---|---|
| 12 | 6% wins (4/64) | 0.948 | 60 starvation, 4 wins |
| 13 | 20% wins (13/64) | 0.955 | 51 starvation, 13 wins |

With the tail shield the agent fills ~95% of the board but **starves** almost always:
this supports hypothesis 3 and justifies the `--starve-factor` experiment.

## 2026-11-17 — Automated "removing the shield" evaluation (RQ3)

`paper_analysis.py` now evaluates every `model_n*.pt` of every finished run, without
exploration, with the three shields (tail, immediate, none), always on the same
64 boards. Outputs: `shield_eval.csv` (raw, resumable), `shield_eval_summary.csv/.tex`
and `fig5_shield_removal`. It is skipped with `--no-shield-eval`.

First data (`quick/curriculum_tail/seed0`, 16 games per model, only a code test):

| n | evaluated with tail | with immediate | no shield |
|---|---|---|---|
| 10 | 0.86 | 0.25 | 0.09 |
| 11 | 0.92 | 0.22 | 0.08 |
| 12 | 0.89 (62% wins) | 0.23 (0%) | 0.08 (0%) |

(mean board fill). The network trained with the tail shield depends almost entirely on it.

## 2026-11-18 — Gradual shield removal (shield annealing)

Motivation: the first `quick` runs (seed 0) confirm the expected order
(tail masters 10–12; immediate masters 10 and not 11 in 20 M; no shield does not master 10 in 20 M,
with no wins at all) and the fig. 5 evaluation indicates that the network trained with tail
barely learns not to trap itself (fill 0.89 with tail, 0.23 immediate, 0.08 no shield).
If the result is "the shield does the work", the natural question is whether the network can be made to
**internalise** it. That is the proposed method contribution.

Implementation (`train.py`):
- `--shield-anneal-steps S`: at each n, the probability of applying the `--mask` shield
  drops linearly from 1 to 0 over S steps; if it is not applied, `--anneal-to` is used
  (`none` by default). It is sampled per board and step, and the same mask is used to
  act and in the argmax of the Q target.
- `--eval-mask`: shield used in the mastery evaluations. For the removal, it is
  evaluated **without a shield** (`--eval-mask none`): mastering means winning ≥ 50% without help.
- `evals.csv` adds the column `shield_p` and the log shows `escudo p=…`.
- By default (S = 0, `--eval-mask same`) the behaviour is identical to the previous one;
  the `quick` runs launched after this change use this code with no difference.

Checks: with a huge S (p ≈ 1) all games end by starvation, none by
crash; with a small S, p drops to 0 and crashes appear.

New configurations in `experiments.py`: `curriculum_anneal`, `scratch_anneal`
(S = 4 M) and `curriculum_anneal_slow` (S = 10 M). Pilot planned after `quick`:
`python experiments.py --preset quick --name anneal --configs curriculum_anneal scratch_anneal`.

Agreed plan: after the removal pilot the design is **frozen** and `full` is launched.

## 2026-11-18 — `quick` extended to 10 seeds and 5 parallel runs

- `quick` was stopped (7 finished runs of seed 0) and relaunched with `--seeds 10 --jobs 5`
  in its own PowerShell window (not dependent on VS Code). Runs with `DONE` are
  kept; the one that was half done (`scratch_immediate/n11/seed0`) is repeated.
- Hardware: Ryzen 9 9950X3D (16 cores), 61 GB RAM, RTX 5080 16 GB. The integrated GPU
  (Radeon) is no use for PyTorch CUDA.
- Measured throughput (steady state): 1 run ≈ 6,900 steps/s; 5 runs ≈ 1,760 steps/s each
  ≈ 8,800 steps/s in total (×1.3). Bottleneck: GPU at 90% with 5.1 GB used;
  more parallel runs do not speed things up. Pending idea: speed up `train_step` (e.g.
  `torch.compile`/CUDA graphs) without changing the algorithm.
- **Methodological consequence:** with parallel runs, the *seconds* of each run depend
  on the load; the main metric remains environment steps (not affected).
- Seed 0 complete before the relaunch: curriculum tail YYY, immediate YN, none N;
  from scratch tail YYY (10, 11 and 12 mastered separately), immediate 10 = Y.

## 2026-11-18 (early hours) — With/without shield evaluation of the 7 seed-0 runs

Mean fill without exploration (64 fixed games, mean over the n of each run):

| trained with | full eval. | immediate eval. | no-shield eval. |
|---|---|---|---|
| curriculum, full | 90% | 22% | 8% |
| curriculum, immediate | 88% | 74% | 11% |
| curriculum, no shield | 76% | 64% | **60%** |
| from scratch, full | 93% | 22% | 8% |
| from scratch, immediate | 76% | 75% | 7% |

Finding: the network trained **without** a shield fills 60% playing without a shield (although it does not win),
against 8% for the one trained with the full shield → the shield creates dependence. A single
seed: to be confirmed with all 10.

Also: presentation in `slides/` (Beamer), regenerable with `python slides/make_slides.py`.
The battery was relaunched from the VS Code terminal (`--seeds 10 --jobs 5`).

## 2026-11-18 — Second algorithm: PPO

- Reason: with a single algorithm, the shield dependence might be specific to DQN
  (value learning with replay). PPO is on-policy and policy-gradient.
- Implementation in new files so as not to touch `train.py` while the battery runs:
  `snake_rl/ppo.py` (separate actor and critic, same conv trunk; mask = logits at -inf
  when acting and when updating; GAE-λ; PPO-clip) and `train_ppo.py` (same protocol and same
  CSVs as `train.py`). `load_agent()` loads DQN or PPO according to the file (`algo` field).
- Standard hyperparameters, untuned: rollout 128 × 64 boards, 4 epochs, minibatch
  1024, γ 0.999, λ 0.95, clip 0.2, entropy 0.01, vf 0.5 (Huber), lr 2.5e-4, grad clip 0.5.
  "Without exploration" in evaluation = most probable action.
- Configurations: the 6 main ones with suffix `_ppo` + `curriculum_anneal_ppo`.
  Launch when DQN finishes: `python experiments.py --preset quick --name ppo --algo ppo --seeds 10 --jobs 5`.
- Test (1 seed, 10x10, tail, 600k steps, sharing the GPU with the DQN battery):
  first win ~0.55M steps; evaluation 20% wins, fill 81% (does not master yet,
  DQN mastered 10x10 in 0.81M). When the shield is removed: fill 67% (tail) / 24% (immediate) /
  9% (no shield) in 16 games: same dependence pattern as DQN.

## 2026-11-18 — New approach and P2: intermittent shield

- Professor's critique: if everything is trained in simulation, "exploring without danger" is not a
  motivation; and that the network sinks without a shield is to be expected. New approach: the shield
  speeds up learning in simulation but creates dependence; at deployment it may be missing or
  fail. P1 = does it help learning? (current battery), P2 = does it create dependence? (evaluation),
  P3 = is it avoided by training with a random shield (dropout) or annealing? (contribution).
- `snake_rl/intermittent.py` + `scripts/intermittent_shield.py`: the shield acts with
  probability p at each step. It measures fill, wins, cause of ending (wall, body, starvation)
  and, at every step, the network's "free choice" (argmax without a mask):
  `forbidden_rate` (it chooses it even though the tail shield forbids it) and `crash_rate` (it already crashes).
  Careful: the rates are computed over the states it visits, which change with p.
- Test (seed 0, 10x10, 32 games), fill with p = 1 / 0.75 / 0: full shield
  89 / 14 / 10%; immediate 80 / 22 / 12%; no shield 73 / 61 / 60%. With p = 1 the network
  trained with the full shield chooses a forbidden action in 41% of steps (no shield:
  13%). It is a cliff, not a slope: failing 1 step in 4 is enough.

## 2026-11-18 — Turn to reproduction: Carr et al. 2023 and Könighofer et al. 2022

- The literature search shows that the core idea is already published; the work becomes a
  reproduction. Reading notes in `docs/lectura_carr_konighofer.md`.
- New options (DQN and PPO): `--shield-warmup-steps` (phase with shield before the smooth
  removal), `--shield-off-after` (sudden switch-off and training continues). DQN only:
  `--informed-penalty` (informed shield: each blocked action is added to the buffer
  as a terminal transition with that reward, without being executed).
- Preset `repro` (n = 10, 10 seeds, 10M steps) and configurations `repro_shield`,
  `repro_sudden` (switch-off at 2M), `repro_smooth` (2M with shield + removal at 4M),
  `repro_informed` (-1 per blocked action, same as crashing), `repro_none`; `_ppo` versions
  without the informed one. All are evaluated without a shield (mastering = winning without a shield).
- Key question: does Carr's smooth switch-off work because the agent suffers the real
  consequence, whereas Könighofer's informed shield only simulates it?
- 60k-step tests (DQN with sudden switch-off + informed; PPO with phase + smooth removal):
  they run, the shield goes to p = 0 when due and config.json records the options.

## 2026-11-18 — Obstacle (Carr's original environment) and rewritten paper

- `snake_rl/obstacle.py`: Obstacle reimplemented from the PRISM model
  `POMDP/gridstorm/models/files/obstacle.nm` of github.com/stevencarrau/shield_rl_gridworlds
  (GPL-3.0), N = 6: 5 fixed traps, 4 exit cells, slips (advances 2) with prob. 0.1,
  observation = belief support (Carr's BELIEF_SUPPORT configuration), 100 steps.
- Shield: winning region over belief supports (77 supports) for "reach with prob. 1
  without stepping on traps", by fixed point; no Storm. Random agent: 1942/2000 traps without
  shield, 0/2000 with it (reaches the goal 29%).
- `DQNAgent`/`PPOAgent` accept another number of channels and actions (by default, those of Snake;
  old models still load).
- `train_obstacle.py` (DQN and PPO, same shield options) and 9 `obstacle_*` configurations
  in `experiments.py` (300k steps, switch-off at 100k, smooth removal at 100k):
  `python experiments.py --name obstacle --algo obstacle --seeds 10 --jobs 5` (~12 min per run,
  about 4 h in total). It evaluates with and without shield every 10k steps (100 episodes).
- Test: DQN with shield, 0% traps with shield; PPO with smooth switch-off: 0 traps in the phase
  with shield, 205 during the removal.
- `paper/main.tex` rewritten as a reproduction study (claims C1–C4, two environments,
  table of differences with the originals); 9 pages, pending figures in blue.

## 2026-11-18 — Obstacle with larger maps

- The PRISM model defines traps and exits as a function of N, so `obstacle.py` accepts N.
  Winning region: 77 supports (N=6), 1081 (8), 7531 (10), 39,059 (12, ~11 s), 185,481 (14,
  ~80 s): it grows ~5–7 times with each +2. Random agent without shield: ~97% traps at all
  sizes; with shield: 0 traps and it has a harder time reaching the goal (30% → 19% from N=6 to N=14).
- `train_obstacle.py --n N --scale S`: S multiplies budget, shield phases, evaluation frequency
  and epsilon decay. Episodes of 100 steps with N=6 (original) and 4·N² with others.
- `experiments.py --obstacle-n 6 8 10 12`: one run per size with S = (N/6)²
  (N=10: ~830k steps, ~40 min per run; N=12: 1.2M, ~1 h).

## 2026-11-19 — Obstacle analysis

- `obstacle_analysis.py runs/exp/obstacle [--partial]`: final evaluation with and without shield,
  traps in training before/after removing it (Carr's Table 1), key differences with 95% CI
  by bootstrap (C2: shield vs none; C3: smooth vs sudden; C4: informed vs shield and vs none) and
  figures `obstacle_c1_learning`, `obstacle_c3_curves`, `obstacle_final`, `obstacle_scaling`.
- Careful when reading it: "no shield" with goal 0% and trap 0% = it keeps going round until the 100
  steps (timeout); it does not mean it plays well.
- First look (1 seed, halfway, only indicative): the Obstacle shield is so strong that
  with it the untrained network already reaches the goal 100%; the "always shield" network without shield falls
  into a trap 39%; sudden switch-off 375 traps in training after removal, smooth 46.

## 2026-11-19 — Obstacle 6×6 results (10 seeds) and intermittent (5 seeds)

- Obstacle, final evaluation without shield (goal / trap):
  - DQN: always shield 48/19%, sudden 90/0, smooth 100/0, informed 90/0, no shield 88/0.
  - PPO: always shield 0/81% (all seeds the same), sudden 11/69, smooth 30/49, no shield 50/0.
- C1 confirmed: return 0.9 in training at 40k steps with shield (10/10 seeds) against 185k
  without it (8/10), with DQN. With PPO: 20k (10/10) against 5/10 seeds.
- C2 confirmed with both algorithms.
- C3 half confirmed:
  - traps after removing the shield, smooth vs sudden: 795 vs 1146 (DQN) and 2713 vs 5330 (PPO);
    Carr reports 5 vs 502;
  - in the final result the difference is not significant;
  - DQN recovers fully with either switch-off.
- C4 is NOT reproduced in Obstacle: the informed one ends up the same as no shield. Hypothesis: with only
  77 belief states, the penalty teaches all the dangerous actions. Snake will tell.
- Intermittent, Snake 10×10, 5 seeds: the network trained with tail goes from 91% (p=1) to 14%
  (0.75) and 9% (0); the one trained without shield, from 74% to 64% and 61%. Forbidden free action:
  40% against 11%.
- Entered into `paper/main.tex` (C1–C4 results and extensions) and into the slides.

## 2026-11-19 — Snake repro results (DQN, 10×10, 10 seeds)

- The repro `evals.csv` files are no use for the final evaluation:
  - it is only evaluated after a win, so "no shield" has none;
  - the informed one stopped at ~3.6M steps on exceeding 50% wins without shield.
- Final evaluation with `scripts/intermittent_shield.py runs/exp/repro --p 1 0` (64 games),
  in `runs/exp/repro/paper/intermittent.csv`. Fill with / without shield and wins without shield:
  - always shield: 98 / 9%;
  - sudden: 68 / 55;
  - smooth: 72 / 56;
  - **informed: 96 / 87%, wins 59% without shield**;
  - no shield: 71 / 58.
- Crashes in training after 2M steps: sudden 34,100, smooth 30,200 (12% fewer); no
  shield 32,600. When the shield is removed, fill in training falls from 99% to 28%, the same level
  as without shield: what was learned with the shield does not transfer.
- Verdicts:
  - C1 and C2 yes;
  - C3 half;
  - C4 no, the opposite (same as in Obstacle): the informed one is the best without shield. Penalising
    each blocked action amounts to teaching the shield to the network, and our shields are exact.
- Table `paper/tables/snake_final.tex` written by hand with these figures.

## 2026-11-19 — Scope frozen and paper reordered

- Decision: no more experiments are added. The only thing left to run is PPO on Snake.
- Scaling (Obstacle N=8–12) is removed: it moves to limitations and future work.
- New headline: "Teach the Shield, Don't Remove It". The main result goes first: C4 (the
  informed one works) and then C3 (switching the shield off barely helps). C1 and C2 stay as context.
- To finish the paper: PPO figures, professor's review and arXiv.

---

## Pending for the paper

- [ ] Run `python experiments.py --preset quick` (6 main configurations × 3 seeds, n 10–12; 36 runs).
- [ ] If `quick` is informative, `--preset full` (n 10–15, 5 seeds).
- [ ] `python paper_analysis.py runs/exp/quick` → figures/tables in `runs/exp/quick/paper/`.
- [ ] Add the "random + tail mask" reference line to the figures.
- [x] Automated "removing the shield" evaluation (fig5).
- [ ] Idea not implemented: penalise creating isolated zones (reward shaping) as a separate configuration.
- [ ] Review prior work: RL in Snake, curriculum learning, scaling laws in RL, action masking.
- [ ] The "continued" runs with `--init-model` are exploratory: do not mix them with those of `experiments.py`.
