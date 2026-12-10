## Main comparison (final return, mean ± std over 5 seeds)

| Arm | CartPole-v1 | Pendulum-v1 | wall-clock (train s) |
|---|---|---|---|
| PPO baseline (GAE, fixed window) | 480.0 ± 32.0 | -159.5 ± 6.6 | 33 / 117 |
| PPO + GAE, episodic groups (control) | 416.3 ± 32.7 | -198.0 ± 34.1 | 41 / 140 |
| GRPO-episode (critic-free) | 493.0 ± 4.9 | -538.3 ± 122.6 | 16 / 79 |
| GRPO-rtg (critic-free) | 492.6 ± 3.7 | -300.3 ± 59.2 | 17 / 79 |

## GAE λ sweep (baseline PPO)

| λ | CartPole-v1 | Pendulum-v1 |
|---|---|---|
| 0.8 | 389.8 ± 135.5 | -160.0 ± 6.4 |
| 0.9 | 399.9 ± 110.5 | -159.3 ± 7.9 |
| 0.95 | 480.0 ± 32.0 | -159.5 ± 6.6 |
| 0.99 | 451.7 ± 63.6 | -158.0 ± 7.0 |

## Pendulum normalization ablation (baseline PPO)

| obs + reward norm | Pendulum-v1 |
|---|---|
| ON | -159.5 ± 6.6 |
| OFF | -163.0 ± 5.6 |
