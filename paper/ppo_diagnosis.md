# Diagnosis: informed shield with PPO in Snake (2026-11-21)

Script: `scripts/ppo_diagnosis.py`. Data: `runs/exp/repro/paper/ppo_diagnosis.csv`.
Final networks `model_n10.pt`, 10 seeds, 64 fresh games (seed 50000), with and without
the tail shield.

## What is measured

- **Critical state:** the tail shield blocks at least one action.
- **Free choice:** the network's argmax without a mask.
- **Error types in a critical state:**
  - **imm:** the free choice crashes on the next step.
  - **trap:** the free choice does not crash yet, but the shield forbids it because it leaves
    the tail unreachable.

## Results (without shield, all fill ranges)

| Configuration | err_imm | err_trap | Errors per game | Final fill |
|---|---|---|---|---|
| DQN informed | 0.01% | 0.09% | 0.8 | 87% |
| PPO informed | 0.11% | 0.68% | 2.5 | 51% |
| PPO no shield | 0.05% | 0.06% | 1.0 | 82% |
| PPO smooth removal | 0.05% | 0.03% | 0.7 | 82% |
| PPO always shield | 8.5% | 0.6% | — | 10% |

## Findings

1. **The informed PPO does learn not to crash.** Its immediate error is low (0.1%), compared
   with 8.5% for PPO trained with the always-on shield. The penalty removes the dependence on
   the actions that crash.
2. **It does not learn to avoid traps.** It picks a trap action in 0.7% of critical states,
   7 to 20 times more than the informed DQN or the PPOs trained without a shield. The error is
   higher early in the game: 0.9% below 50% fill.
3. **That error explains the difference.** About 2.5 errors per game cut the game short around
   mid-board.
   - Across seeds, more trap error means less fill: r = −0.66.
   - Without the shield, 46% of states are critical in the first quarter of the game and
     77% in the second; with ~450 steps per game, 0.7% is enough.
4. **PPO does learn traps with real consequences.** The PPOs without shield or with
   removal have a trap error of 0.01–0.03%. What fails is the penalty signal, not the
   network's capacity.
5. **The informed PPO was still improving when the budget ran out.** All 10 seeds reach
   10M steps without stopping. Its fill without shield goes from ~25% at 3M steps to ~50% at
   10M. The informed DQN stops between 1.3M and 8.9M steps in 9 of the 10 seeds.

## Hypotheses for the fix

- **Diluted signal.** The term `−c·log(1−Σπ_blocked)` is averaged over the whole minibatch.
  On a trap action, the mean blocked mass is ~1% and its gradient barely weighs against that
  of the policy (normalised advantages). DQN inserts each penalised transition as its own
  example with its full TD error.
- **Budget.** At 10M steps the informed PPO has not yet converged.
- **Proposed experiment (3 seeds, ~1.5 h each):**
  - c = 10;
  - the term averaged only over critical states;
  - 20M steps with c = 1.
