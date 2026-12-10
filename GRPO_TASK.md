# Task: add a GRPO-style critic-free advantage to my PPO-JAX repo, compare it with the PPO baseline, and write it up

## Context
This repo (`ppo_jax.py`, `tests/test_ppo.py`, `results/`) is a working pure-JAX PPO-Clip in the PureJaxRL style:
- The whole training loop is under `jax.jit`, and seeds run in parallel with `jax.vmap`.
- Envs: Gymnax CartPole-v1 (discrete) and Pendulum-v1 (continuous).
- Advantages use GAE with a learned critic (`calculate_gae`). Truncation is handled correctly with `bootstrap_value`.
- Baseline results (3 seeds) are in `results/`. CartPole reaches about 496, Pendulum about −156.

This is a course project. The assignment says: "Implement your proposed modification, compare it with the original baseline, and analyze the results. Submit code + results, a 2–4 page PDF report (background, modification, experimental setup, results, discussion), and a README with install/run instructions, dependencies and reproducibility details. The idea does NOT need to outperform the baseline; we expect thoughtful analysis and evidence explaining successes or failures."

My video argues: "PPO and GRPO share the clipped objective. The difference is the advantage estimator. PPO's edge on sequential control tasks is step-level credit assignment from the critic + GAE. GRPO trades that for efficiency (no critic)." This project tests that claim directly.

## The modification: GRPO-style advantages for control
Replace critic + GAE with group-relative advantages computed from Monte Carlo returns, as in GRPO (Shao et al. 2024, DeepSeekMath). Keep everything else the same: the clipped surrogate, K epochs × minibatches, Adam, grad-norm clipping, normalization wrappers and LR annealing.

Add a config field `advantage_mode: str = "gae"` with these values:
- `"gae"`: the current behaviour (the baseline). Do not change its results.
- `"grpo_episode"`: pure GRPO. Each episode gets one scalar return R_i. Every step of episode i gets A = (R_i − mean_group(R)) / (std_group(R) + 1e-8).
- `"grpo_rtg"`: critic-free, but with time information. Each step gets its reward-to-go G_t = Σ_{k≥t} γ^{k−t} r_k (within the episode). It is normalized against the other members of the group at the same timestep t, using only members still alive at t.

### Rollout and group design (read carefully)
GRPO needs complete episodes and a group of samples from the same starting point. The current rollout uses a fixed 128-step window with auto-reset, so episodes cross rollout boundaries. For the GRPO modes:
- Add an episodic rollout mode. Each update resets all envs, then runs exactly one episode per env for `max_episode_steps` steps (CartPole 500, Pendulum 200, read from the gymnax env params).
  - Do NOT auto-reset during this rollout.
  - Keep a `valid` mask that is 1 up to and including the step where the episode ends, and 0 after.
  - Masked steps must not contribute to the loss: masked mean in the surrogate, the entropy and the advantage stats.
  - Masked steps must not count as environment steps in `env_steps`. Count only real steps, so the x-axes are comparable.
- Groups: `num_envs = num_groups × group_size`. All envs in a group reset from the SAME reset key, so they share the initial state, like G completions of one prompt. Only the action sampling differs. Defaults: group_size = 8. Choose num_groups so the real env steps per update are about the same as the baseline. Document the choice.
- With `grpo_*` modes there is no critic. Add an option for the network to skip the critic (or ignore it, with vf_coef = 0). The value loss and explained variance must not be in the loss or the logs for these runs (log NaN).
- Do not add a KL-to-reference penalty by default. We train from scratch, so there is no pretrained reference. Add `grpo_kl_coef: float = 0.0` and a KL to the initial policy as an option only if it is simple; otherwise skip it. Say in the report that the KL term was dropped and why.
- Per-minibatch advantage normalization must still happen as in the baseline. Check that it does not undo the group normalization in a harmful way, and note your decision.
- Minibatching must work with the mask. Shuffle only valid samples, or use a masked loss over padded minibatches. Pick the simpler correct option and explain it in a code comment.

### Control experiment (important)
The episodic rollout changes the data pipeline, not only the advantage. To isolate the effect of the advantage estimator, also run:
- `"gae"` + episodic rollout + same groups (PPO with a critic on exactly the same data as the GRPO runs).

So the main comparison has 4 arms per env:
1. Baseline PPO (current preset, unchanged).
2. PPO + GAE on episodic group rollouts (control).
3. GRPO-episode.
4. GRPO-rtg.

All arms use the same real-env-step budget per env (CartPole 500k, Pendulum 1M) and 5 seeds (seed 0, vmapped). Use the existing tuned presets for everything that is not about the advantage.

## Add-on experiments (answer two questions my reviewers asked)
1. λ sweep for baseline PPO: λ ∈ {0.8, 0.9, 0.95, 0.99}, 5 seeds, both envs. Question: "Why λ = 0.95?"
2. Normalization ablation on Pendulum: baseline preset with obs + reward normalization ON vs OFF, 5 seeds. Question: "How much did normalization help Pendulum?"

## Implementation rules
- Keep everything inside `jit`/`vmap`. No Python loops over time in the training loop; use `lax.scan`, including reverse scans for reward-to-go.
- Keep the code style of `ppo_jax.py`: comments that name the paper and equation, a clear section per part. Add a section "6b. Group-relative advantages (GRPO, Shao et al. 2024)".
- Add an `experiments.py` (or a `--suite` CLI flag) that runs every arm and sweep above and saves `results/<experiment>/<arm>/<env>_{metrics.npz,summary.json}`. It must be reproducible with one command per experiment.
- Do not overwrite the existing baseline files in `results/`.

## Tests (add to tests/test_ppo.py; all old tests must still pass)
- grpo_episode: advantages have mean ≈ 0 and std ≈ 1 within each group, and are constant within an episode.
- grpo_rtg: hand-computed example with 2 groups × 3 members, one member ending early. Check the reward-to-go, the per-timestep normalization over alive members only, and the mask.
- Masked steps get zero gradient (use jax.grad on the loss with a modified masked sample, and check the gradient does not change).
- Envs in one group start from an identical initial state, and different groups start from different states.
- With `advantage_mode="gae"` and the default rollout, the results are bit-identical to the current code for a short run (regression test).
- `env_steps` counts only valid steps in episodic mode.

## Plots (keep the existing matplotlib style in ppo_jax.py)
- Per env: return vs real env steps, mean ± std over 5 seeds, all 4 arms on one figure, one colour per arm, with a legend.
- Advantage diagnostic per env: for one fixed batch late in training, a scatter or histogram of the advantages each method gives to the same steps. This shows that GRPO-episode gives every step in an episode the same credit. Keep it simple; one figure is enough.
- λ sweep: final return vs λ per env (point + error bar).
- Normalization ablation: two learning curves on one figure.
- Save PNGs to `results/figures/`.

## Report
Write `report/report.tex` and build `report/report.pdf`: 2–4 pages, NeurIPS-style single column is fine. Use pandoc or LaTeX, whichever is installed; tell me if neither is. Sections:
1. Background: PPO clipped objective, GAE, GRPO, and the claim being tested.
2. Modification: the two GRPO variants, the group/rollout design, and what was dropped (KL to reference) and why.
3. Experimental setup: envs, arms, budgets, seeds, hyperparameters (a table), hardware, wall-clock time.
4. Results: the figures above and a results table (final return mean ± std per arm per env, averaged over the last 10 updates of each seed).
5. Discussion: explain WHY each arm did what it did, with evidence from the logged diagnostics (clip fraction, KL, entropy, advantage plots). Cover where GRPO-rtg recovers some of the gap and why GRPO-episode cannot. Cover what the control arm shows about the data pipeline vs the advantage estimator. Answer the λ and normalization questions. Cover limitations (small envs, 5 seeds, no reference KL, CPU only).
Report only numbers that the runs actually produced. If a result goes against my hypothesis, report it as it is.

## README
Rewrite README.md to include: project summary, install (Python version, requirements.txt with pinned versions, CPU/GPU note), one command per experiment, where outputs go, how to run tests, the seeds used, the expected runtime, and a short results table with links to the figures and the report.

## Final deliverable for my video slide
At the end, print a short summary I can put on one slide:
- the results table (4 arms × 2 envs, mean ± std),
- one sentence for the main finding,
- the λ-sweep and normalization answers in one line each,
- the paths of the 2 best figures for the slide.

## Working method
- First, read ppo_jax.py and the tests completely and write a short plan. Then implement in small steps and run the tests after each step.
- Run a short smoke test (a few updates) for every arm before the full runs.
- Commit on a new branch `grpo-advantage` with clear commit messages. Do not push until I say so.

---

# Implementation plan (written after reading ppo_jax.py and tests/test_ppo.py)

0. **Regression fixture first.** Before touching the code, run a 3-update, 2-seed `make_train` on both envs and save the metrics and final params to `tests/data/gae_regression.npz`. The regression test compares against it with `assert_array_equal`. The baseline code path is kept separate from the new path through Python-level branches, so the baseline jaxpr does not change.
1. **Config.** New fields: `advantage_mode` (`gae|grpo_episode|grpo_rtg`), `rollout_mode` (`fixed|episodic`), `group_size=8`, `use_critic=True`, `grpo_kl_coef=0.0`, `minibatch_adv_norm=True`. GRPO modes require the episodic rollout and no critic. A `max_episode_steps` value is read from the gymnax params.
2. **Env.** `EpisodicWrapper` replaces `AutoResetWrapper` in episodic mode. It freezes the env after `done` (so obs stay finite) and emits `info["valid"]`. `VecEnv(group_size)` repeats each reset key `group_size` times; with group_size=1 it splits keys exactly as before. `reset_keep_stats` resets the envs but keeps the obs/reward normalization statistics. `RunningMeanStd.update(x, mask)` ignores invalid steps.
3. **Section 6b.** `grpo_episode_advantages` and `grpo_rtg_advantages` (a reverse `lax.scan` for the reward-to-go, then per-timestep masked group statistics).
4. **Loss.** `Batch.mask` (None for the baseline). Masked means in the surrogate, entropy, KL, clip fraction, value loss and the minibatch advantage stats. With no critic, v_loss is logged as NaN and left out of the loss. Optional KL to the initial policy (k3 estimator, as in GRPO).
5. **Minibatching.** A masked loss over padded minibatches: shuffle all T×N slots, split into equal minibatches, and average over the valid slots in each. Shapes stay static under jit.
6. **Training loop.** In episodic mode the number of real steps per update varies, so the loop is a `lax.while_loop` that runs until the real-step budget is spent. Metrics go into a NaN-padded buffer of static size. LR annealing is linear in real env steps (`inject_hyperparams`).
7. **Tests** (the list above). Then smoke-test every arm.
8. **experiments.py**: suites `main`, `lambda`, `norm`, `advdiag`, and `figures` (plots + tables).
9. Full runs, then figures, report (pandoc is installed but no LaTeX engine was found; will check alternatives), README.
