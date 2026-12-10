# PPO vs. GRPO-style advantages in pure JAX

A pure-JAX PPO-Clip (PureJaxRL style: the whole training loop under `jax.jit`, seeds in parallel with `jax.vmap`), extended with **GRPO-style critic-free, group-relative advantages** (Shao et al. 2024). The study tests one claim: *PPO and GRPO share the clipped objective, and PPO's edge on sequential control comes from the step-level credit assignment of critic + GAE.*

Four arms per env, all with the same real-env-step budget:

1. **PPO baseline**: GAE with a critic, a fixed 128-step window and auto-reset (the original tuned presets, unchanged).
2. **PPO + GAE on episodic groups (control)**: the same data pipeline as the GRPO arms, but with a critic.
3. **GRPO-episode**: one group-normalized return per episode; every step gets the same credit.
4. **GRPO-rtg**: the reward-to-go, normalized per timestep over the group members still alive.

Write-up: [`report/report.pdf`](report/report.pdf) (4 pages; source [`report/report.tex`](report/report.tex)). Task spec and plan: [`GRPO_TASK.md`](GRPO_TASK.md).

## Results (5 seeds, final return = mean over the last 10 updates of each seed, mean ± std)

| Arm | CartPole-v1 (500k steps) | Pendulum-v1 (1M steps) |
|---|---|---|
| PPO baseline | 480.0 ± 32.0 | **−159.5 ± 6.6** |
| PPO + GAE, episodic groups (control) | 416.3 ± 32.7 | −198.0 ± 34.1 |
| GRPO-episode (critic-free) | **493.0 ± 4.9** | −538.3 ± 122.6 |
| GRPO-rtg (critic-free) | **492.6 ± 3.7** | −300.3 ± 59.2 |

On the same data (the control vs. the GRPO arms), critic + GAE wins clearly on Pendulum, where rewards are dense and credit assignment matters. On CartPole it loses: the outcome there is the objective, and GRPO stops updating once a group has solved the task. The episodic pipeline itself costs the GAE arm performance on both envs (control vs. baseline).

- **GAE λ sweep** (baseline PPO, λ ∈ {0.8, 0.9, 0.95, 0.99}): λ = 0.95 is best and the most stable on CartPole (390 / 400 / **480** / 452). Pendulum is insensitive (−160 / −159 / −160 / −158).
- **Pendulum normalization** (obs + reward): the final return is unchanged within noise (−159.5 ± 6.6 on vs. −163.0 ± 5.6 off), but the run reaches −250 twice as fast (median 62k vs. 125k steps).

Figures (`results/figures/`):
[returns CartPole](results/figures/returns_CartPole-v1.png) ·
[returns Pendulum](results/figures/returns_Pendulum-v1.png) ·
[advantage diagnostic](results/figures/advantage_diagnostic.png) ·
[diagnostics CartPole](results/figures/diagnostics_CartPole-v1.png) ·
[diagnostics Pendulum](results/figures/diagnostics_Pendulum-v1.png) ·
[λ sweep](results/figures/lambda_sweep.png) ·
[normalization ablation](results/figures/norm_ablation.png).
All tables: [`results/tables.md`](results/tables.md).

## Install

Tested with **Python 3.13** on macOS arm64 (Apple M2), **CPU only**.

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt        # pinned: jax/jaxlib 0.11.2, flax 0.12.10, optax 0.2.8, gymnax 0.0.9, ...
```

GPU: replace `jax` with `jax[cuda12]==0.11.2` in `requirements.txt`. The experiments are small, and CPU is fast enough: all the results above take about 25 minutes on an M2.

## Run

One command per experiment. Each one writes `results/<experiment>/<arm>/<env>_{metrics.npz,summary.json}`:

```bash
python experiments.py main      # 4 arms x 2 envs                          (~9 min)
python experiments.py lambda    # GAE lambda sweep, baseline PPO, 2 envs    (~11 min)
python experiments.py norm      # Pendulum normalization on / off           (~4 min)
python experiments.py advdiag   # advantages of the 3 estimators on one batch (~1 min)
python experiments.py figures   # results/figures/*.png + results/tables.{md,json} (seconds)
python experiments.py all       # all of the above, in order                (~25 min)
python experiments.py main --smoke   # a few updates per arm, into results/smoke/
```

Single runs and overrides go through the original CLI. Every config field is a flag:

```bash
python ppo_jax.py --env CartPole-v1 --num-seeds 5                       # baseline PPO
python ppo_jax.py --env Pendulum-v1 --rollout-mode episodic --num-envs 8 \
    --advantage-mode grpo_rtg --no-use-critic --out results/my_run      # GRPO-rtg
```

Build the report: `report/build.sh`. It uses LaTeX if one is installed; otherwise pandoc converts the LaTeX to HTML and headless Google Chrome prints it to PDF.

## Outputs

| Path | Contents |
|---|---|
| `results/<experiment>/<arm>/<env>_metrics.npz` | per-update metrics, shape (seeds, updates); episodic runs are NaN-padded after their last update |
| `results/<experiment>/<arm>/<env>_summary.json` | config, final return per seed / mean / std, timing |
| `results/advdiag/<env>_advdiag.{npz,json}` | the diagnostic batch and its advantages under all 3 estimators, plus correlations |
| `results/figures/` | all PNGs (`report_*.png` are the compact versions used in the report) |
| `results/tables.{md,json}` | every result table |
| `results/logs/all.log` | the log of the run that produced these results |
| `results/*_{metrics.npz,summary.json,*.png}` | the original 3-seed baseline results (kept unchanged) |

## Tests

```bash
pytest                 # all 74 tests, ~2.5 min (includes the slow CartPole learning test)
pytest -m "not slow"   # ~1.5 min
```

The GRPO tests cover: group statistics of `grpo_episode` (mean 0, std 1, constant within an episode); a hand-computed `grpo_rtg` example (2 groups × 3, one member ending early); zero gradient for masked samples; identical initial states within a group and different ones across groups; `env_steps` counting only real steps; and a **bit-identical regression test**, in which `advantage_mode="gae"` with the default rollout reproduces metrics and params saved from the code before the extension (`tests/data/gae_regression.npz`).

## Reproducibility

- Seeds: `PRNGKey(0)` split into 5 vmapped seeds for every experiment (`experiments.SEED`, `NUM_SEEDS`). The baseline's seeds 0–2 are the same 3 seeds as the original `results/` run, with identical per-seed returns.
- Runs are deterministic on the same machine and software: running `main` twice gave byte-identical `metrics.npz` files.
- Budgets count **real** env steps (padded steps after an episode ends are excluded): 500k for CartPole and 1M for Pendulum in every arm.
- Groups: G = 8 episodes per group with a shared start state, 1 group per update (the closest to the baseline's real steps per update; see `experiments.py`).
- Wall-clock (5 seeds together, compile excluded): CartPole 16–41 s per arm, Pendulum 79–140 s per arm (see `results/tables.md`).

## Code map

- `ppo_jax.py`: everything, in paper-ordered sections. The new parts are `EpisodicWrapper`, grouped `VecEnv` resets, masked `RunningMeanStd`, section **6b** (`grpo_episode_advantages`, `reward_to_go`, `grpo_rtg_advantages`), the masked `ppo_loss` / `ppo_update`, and `make_train_episodic`.
- `experiments.py`: arms, suites, figures and tables.
- `tests/test_ppo.py`: unit tests and sanity checks.
