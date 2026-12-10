# PPO in Pure JAX — Implementation Plan

Step-by-step plan for implementing `Spec.md`. Each phase ends with a **checkpoint** that must pass before moving on. Section numbers in brackets (e.g. `[Spec §5]`) refer to `Spec.md`.

---

## 0. Target layout

```
PPO-Jax/
├── Spec.md
├── PLAN.md                 # this file
├── README.md               # how to run each env / change configs        [Spec §9]
├── requirements.txt        # pinned versions
├── ppo_jax.py              # the single implementation file               [Spec §9]
├── tests/
│   └── test_ppo.py         # unit tests + sanity checks                   [Spec §8]
└── results/
    ├── cartpole.png        # mean ± std return curves, ≥3 seeds
    ├── pendulum.png
    └── brax_<env>.png
```

`ppo_jax.py` is organised top-to-bottom in this order, each section headed by a comment naming the part of the paper it implements:

1. Imports & config (`[Paper §6 / Table 3–5 hyperparameters]`)
2. Distributions (Categorical, diagonal Gaussian)
3. Networks (`ActorCritic`)
4. Environment wrappers (Gymnax + Brax adapters, LogWrapper, AutoReset, VecEnv, normalization)
5. `Transition` pytree
6. GAE (`[Paper eq. 11–12]`)
7. PPO loss (`[Paper eq. 7, 9]`)
8. `make_train(config)` → `train(rng)` (`[Paper Algorithm 1]`)
9. Metrics/plotting/CLI (`if __name__ == "__main__":`)

---

## Phase 1 — Project setup

1. Create `requirements.txt`, pinning mutually compatible versions (gymnax and brax are sensitive to the JAX version — check them together before pinning):
   - `jax`, `jaxlib`, `flax`, `optax`, `distrax`, `gymnax`, `brax`, `matplotlib`, `pytest`, `numpy`
2. Create a virtualenv and install. On macOS this is CPU-only JAX; Brax at 5e7 steps will be slow on CPU, so plan to run the Brax experiments on a GPU box (or reduce `total_timesteps` locally just to smoke-test).
3. Skeleton `ppo_jax.py` with the section headers above and empty functions.

**Checkpoint:** `python -c "import jax, flax, optax, distrax, gymnax, brax"` succeeds.

---

## Phase 2 — Config `[Spec §6]`

1. A frozen `@dataclass` (or `dict`) `PPOConfig` with every field:
   `env_name, env_backend ("gymnax"|"brax"), continuous (bool), lr, num_envs, num_steps, total_timesteps, update_epochs, num_minibatches, gamma, gae_lambda, clip_eps, vf_coef, ent_coef, max_grad_norm=0.5, anneal_lr, clip_vloss (bool), normalize_obs, normalize_reward, hidden_size, num_layers=2, shared_trunk (bool), num_seeds, debug_print (bool)`.
2. Two presets:
   - `GYMNAX_DEFAULTS`: lr 2.5e-4, num_envs 4, num_steps 128, total 5e5, epochs 4, minibatches 4, γ 0.99, λ 0.95, ε 0.2, c1 0.5, c2 0.01, anneal_lr True, hidden 64.
   - `BRAX_DEFAULTS`: lr 3e-4, num_envs 2048, num_steps 10, total 5e7, epochs 4, minibatches 32, γ 0.99, λ 0.95, ε 0.2, c1 0.5, c2 0.0, normalize_obs/reward True, hidden 256.
   - Per-env overrides (e.g. Pendulum usually needs obs/reward normalization + more steps; tune in Phase 11, keep defaults otherwise).
3. Derived values computed in `make_train` (Python-side, before jit):
   - `num_updates = total_timesteps // (num_steps * num_envs)`
   - `batch_size = num_steps * num_envs`; `minibatch_size = batch_size // num_minibatches`
   - `assert batch_size % num_minibatches == 0` and `num_updates > 0`.

**Checkpoint:** derived values print correctly for both presets.

---

## Phase 3 — Distributions `[Spec §4, §8]`

Use `distrax` (`Categorical`, `MultivariateNormalDiag`), or hand-write them — either way expose `sample(seed)`, `log_prob(a)`, `entropy()`.

- Categorical from logits.
- Diagonal Gaussian: `log_prob` **summed over action dims** (distrax `MultivariateNormalDiag` does this; if hand-written, `sum(axis=-1)` explicitly). Entropy likewise summed.

**Checkpoint (test):** for a 3-D Gaussian, `log_prob(a)` equals the sum of three 1-D Normal log-probs; output shape is `(batch,)`, not `(batch, act_dim)`.

---

## Phase 4 — Network `[Spec §4]`

`ActorCritic(nn.Module)` with fields `action_dim, continuous, hidden_size, num_layers, shared_trunk, activation=tanh`.

- Default: **separate** actor and critic MLPs (`num_layers × hidden_size`, tanh).
- `shared_trunk=True`: one MLP trunk, two heads.
- Init: `orthogonal(√2)` for hidden layers, `orthogonal(0.01)` for policy output, `orthogonal(1.0)` for value output, `constant(0)` biases.
- Continuous: `log_std = self.param("log_std", zeros, (action_dim,))` — state-independent; `pi = MultivariateNormalDiag(mean, exp(log_std))`.
- `__call__(obs) -> (pi, value)` with `value` squeezed to shape `(batch,)`.

**Checkpoint:** init on CartPole/Pendulum obs shapes; check param shapes, that the output-layer weights are small (policy init ≈ 0.01 scale), and that `log_std` exists only in continuous mode.

---

## Phase 5 — Environment wrappers `[Spec §1]`

All wrappers share one functional interface so they compose (env params are bound inside the adapter, so Gymnax and Brax look identical):
`reset(key) -> (obs, state)` and `step(key, state, action) -> (obs, state, reward, done, info)`. `VecEnv` takes a single key and splits it per env.
State is always a pytree (`@struct.dataclass`) — no mutable state.

Wrapper stack (inner → outer):

```
BaseEnv (Gymnax or BraxGymnaxAdapter)
 └─ FlattenObservation          (if obs is not 1-D)
 └─ ClipAction                  (continuous only: clip to env bounds before stepping)
 └─ AutoResetWrapper            (exposes terminal obs + terminated/truncated)
 └─ LogWrapper                  (episodic return/length in state, exposed in info)
 └─ VecEnv                      (jax.vmap of reset/step over num_envs)
 └─ NormalizeVecObservation     (running mean/var, clip ±10; stats shared across envs)
 └─ NormalizeVecReward          (scale by running std of discounted return, clip ±10)
```

Normalization wrappers sit **outside** the vmap so statistics are shared across all envs; their stats live inside the wrapper's state, which is part of `env_state` in the runner state (satisfies "stats live in env state" and "runner state contains normalization stats").

### 5.1 Brax adapter
- `brax.envs.create(env_name, episode_length=1000, auto_reset=False, batch_size=None)` wrapped in `brax.envs.wrappers.training.EpisodeWrapper` (adds `info["truncation"]`), but **not** Brax's own AutoReset/Vmap wrappers — we use ours so Gymnax and Brax go through identical code.
- Map `reset(key)` / `step(state, action)` to the shared interface; expose `observation_space`/`action_space` (size + bounds −1..1).
- `truncated = state.info["truncation"]`, `terminated = done & ~truncated`.

### 5.2 Auto-reset & terminated vs truncated (the key correctness point)
Gymnax's `env.step` auto-resets and merges termination and time-limit into a single `done`. To bootstrap correctly we write our own `AutoResetWrapper` using the underlying `env.step_env` / `env.reset_env`:

```
obs_st, state_st, r, done, info = env.step_env(k1, state, action, params)   # pre-reset
obs_re, state_re = env.reset_env(k2, params)
# gymnax's is_terminal includes the time limit; re-evaluate it with the limit disabled
terminated = done & env.is_terminal(state_st, params.replace(max_steps_in_episode=INT_MAX))
truncated  = done & ~terminated
info["terminal_obs"] = obs_st                                               # for bootstrapping
state = tree_map(lambda a, b: where(done, a, b), state_re, state_st)
obs   = where(done, obs_re, obs_st)
```

Edge case where an episode both terminates *and* hits the time limit on the same step (CartPole): the re-evaluated `is_terminal` classifies it as terminated, exactly. Pendulum *never* terminates — every episode end is truncation, so getting this right matters there.

`NormalizeVecObservation` must also normalize `info["terminal_obs"]` with the same stats (without updating them twice).

### 5.3 LogWrapper
State fields: `episode_returns, episode_lengths, returned_episode_returns, returned_episode_lengths, timestep`. On `done`, copy the running values into `returned_*` and reset; expose `info["returned_episode_returns"]`, `info["returned_episode_lengths"]`, `info["returned_episode"] = done`. Logs **raw** (un-normalized) reward, so it must sit inside `NormalizeVecReward`.

### 5.4 Normalization
- Running mean/var with the parallel (Chan et al.) update: `count, mean, var`, init `count=1e-4`.
- Obs: `clip((obs - mean) / sqrt(var + 1e-8), -10, 10)`.
- Reward: maintain per-env discounted return `R = R * γ * (1 - done) + r`, update running var of `R`, emit `clip(r / sqrt(var + 1e-8), -10, 10)`.

**Checkpoints:**
- Random-policy rollout of 1000 steps through the full stack runs under `jax.jit` for CartPole, Pendulum, and one Brax env.
- `returned_episode_returns` for CartPole random policy ≈ 20; Pendulum episodes always length 200 with `truncated=True, terminated=False`.
- After many steps, normalized obs have mean ≈ 0, std ≈ 1.

---

## Phase 6 — Transition & rollout `[Spec §2]`

```python
class Transition(NamedTuple):
    obs; action; log_prob; reward; value
    done          # terminated | truncated   (episode boundary — resets GAE accumulation)
    terminated    # true termination         (zeros the bootstrap)
    bootstrap_value  # V(terminal_obs), used only where truncated
    info
```

Implemented as a standalone `collect_rollout(env, apply_fn, params, env_state, last_obs, rng, num_steps)` (testable on its own; `make_train` calls it). Its `_env_step` runs inside `jax.lax.scan(length=num_steps)`:
1. Split rng → `act_key`, `step_key`.
2. `pi, value = network.apply(params, last_obs)`; `action = pi.sample(seed=act_key)`; `log_prob = pi.log_prob(action)`.
3. `obs, env_state, reward, done, info = env.step(step_key, env_state, action)` (`VecEnv` splits `step_key` per env).
4. `bootstrap_value = network.apply(params, info["terminal_obs"])[1]` (extra critic pass; fine for clarity).
5. Emit `Transition(...)`; carry `(train_state, env_state, obs, rng)`.

Result: a `Transition` with leading dims `(num_steps, num_envs)`.

**Checkpoint:** shapes correct; `log_prob` is `(num_steps, num_envs)` for both action types.

---

## Phase 7 — GAE `[Spec §3]` (paper eq. 11–12)

```python
def calculate_gae(traj, last_val, gamma, lam):
    def step(carry, t):
        gae, next_value = carry
        # where an episode ended, the "next value" is V(terminal obs) for truncation, 0 for termination
        nv = jnp.where(t.done, t.bootstrap_value * (1 - t.terminated), next_value)
        delta = t.reward + gamma * nv - t.value
        gae = delta + gamma * lam * (1 - t.done) * gae
        return (gae, t.value), gae
    _, adv = jax.lax.scan(step, (jnp.zeros_like(last_val), last_val), traj, reverse=True)
    return adv, adv + traj.value          # advantages, targets
```

- `last_val = V(last_obs)` after the rollout.
- Wrap advantages/targets in `jax.lax.stop_gradient` (they are constants for the loss).
- Use `reverse=True` rather than manually flipping arrays.

**Checkpoint (unit test, Phase 10):** matches a hand-computed 4–5 step example with a `done` in the middle (both terminated and truncated variants).

---

## Phase 8 — PPO loss & update `[Spec §5]` (paper eq. 7, 9, Algorithm 1)

### 8.1 Loss (pure function, testable in isolation)

```python
def ppo_loss(params, apply_fn, batch, config):
    obs, action, old_logp, old_value, adv, targets = batch
    pi, value = apply_fn(params, obs)
    logp = pi.log_prob(action)
    adv  = (adv - adv.mean()) / (adv.std() + 1e-8)          # per-minibatch normalization
    log_ratio = logp - stop_gradient(old_logp)
    ratio = jnp.exp(log_ratio)
    pg_loss = -jnp.minimum(ratio * adv, jnp.clip(ratio, 1-ε, 1+ε) * adv).mean()
    if config.clip_vloss:
        v_clipped = old_value + jnp.clip(value - old_value, -ε, ε)
        v_loss = 0.5 * jnp.maximum((value-targets)**2, (v_clipped-targets)**2).mean()
    else:
        v_loss = 0.5 * ((value - targets) ** 2).mean()
    entropy = pi.entropy().mean()
    total = pg_loss + c1 * v_loss - c2 * entropy
    approx_kl = ((ratio - 1) - log_ratio).mean()
    clip_frac = (jnp.abs(ratio - 1) > ε).mean()
    return total, dict(pg_loss=..., v_loss=..., entropy=..., approx_kl=..., clip_frac=...)
```

Factor out `clipped_surrogate(logp, old_logp, adv, eps)` so the gradient test in Phase 10 can call it directly with respect to `logp`.

### 8.2 Optimizer & TrainState
- `optax.chain(optax.clip_by_global_norm(0.5), optax.adam(lr, eps=1e-5))`.
- If `anneal_lr`: `optax.linear_schedule(lr, 0.0, transition_steps=num_updates * epochs * num_minibatches)`; for logging, recompute the current lr from the step count.
- `flax.training.train_state.TrainState.create(apply_fn, params, tx)`.

### 8.3 Update epochs & minibatches
```
_update_epoch(carry, _):            # lax.scan over update_epochs
    train_state, traj, adv, targets, rng = carry
    rng, perm_key = split(rng)
    batch = (traj.obs, traj.action, traj.log_prob, traj.value, adv, targets)
    batch = tree_map(lambda x: x.reshape((batch_size,) + x.shape[2:]), batch)   # flatten (T, N)
    perm = jax.random.permutation(perm_key, batch_size)
    shuffled = tree_map(lambda x: x[perm], batch)
    minibatches = tree_map(lambda x: x.reshape((num_minibatches, -1) + x.shape[1:]), shuffled)
    train_state, losses = lax.scan(_update_minibatch, train_state, minibatches)

_update_minibatch(train_state, mb):
    (loss, aux), grads = jax.value_and_grad(ppo_loss, has_aux=True)(train_state.params, ...)
    train_state = train_state.apply_gradients(grads=grads)
```

Explained variance (once per update, on the full batch): `1 - var(targets - values) / var(targets)`.

**Checkpoint:** a single update step runs un-jitted and jitted, losses are finite.

---

## Phase 9 — `make_train` and the outer loop `[Spec "Overall structure", §7]`

```python
def make_train(config):
    # derived values, env construction, network construction (Python side)
    def train(rng):
        rng, init_key, reset_key = split(rng, 3)
        params = network.init(init_key, dummy_obs)
        train_state = TrainState.create(...)
        obs, env_state = env.reset(split(reset_key, num_envs), env_params)   # normalization stats inside env_state
        runner_state = (train_state, env_state, obs, rng)

        def _update_step(runner_state, _):
            runner_state, traj = lax.scan(_env_step, runner_state, None, num_steps)
            last_val = V(last_obs)
            adv, targets = calculate_gae(traj, last_val, ...)
            (train_state, ..., rng), loss_info = lax.scan(_update_epoch, ..., None, update_epochs)
            metrics = {...}   # see below
            if config.debug_print: jax.debug.callback(print_fn, metrics)
            return runner_state, metrics

        runner_state, metrics = lax.scan(_update_step, runner_state, None, num_updates)
        return runner_state, metrics
    return train
```

Notes:
- PRNG keys split explicitly for: network init, env reset, each action sample, each env step (one key per env), each epoch's permutation. Never reuse a key.
- No Python loops inside `train`; all iteration is `lax.scan`.
- Multi-seed: `jax.jit(jax.vmap(make_train(config)))(jax.random.split(rng, num_seeds))`.

**Per-update metrics** (stacked by scan → shape `(num_updates, ...)`, or `(num_seeds, num_updates, ...)` under vmap):
- `episodic_return`, `episodic_length`: mean of `returned_episode_returns` over steps where `returned_episode` is true (use a masked mean: `sum(x * mask) / max(sum(mask), 1)`; carry forward the previous value if no episode finished, or store NaN and handle in plotting).
- `pg_loss`, `v_loss`, `entropy`, `approx_kl`, `clip_frac`: mean over epochs × minibatches.
- `explained_variance`, `learning_rate`, `env_steps = (update_idx + 1) * batch_size`.

**Checkpoint:** `train` jit-compiles for CartPole and runs end-to-end; metrics have the expected shapes.

---

## Phase 10 — Tests `[Spec §8]` (`tests/test_ppo.py`, pytest)

| # | Test | How |
|---|------|-----|
| 1 | Ratio = 1 on first minibatch of first epoch, approx_kl ≈ 0 | Run one rollout + first minibatch loss under `jax.disable_jit()`; assert `ratio == 1` (exact, or `atol=1e-6` if batch-shape differences cause float noise — document which) and `|approx_kl| < 1e-7`. |
| 2 | GAE hand-computed | 5-step, 1-env trajectory with known rewards/values, `done` at t=2. Compute expected advantages by hand in the test. Variants: terminated (bootstrap 0) and truncated (bootstrap `bootstrap_value`). |
| 3 | Clipped-loss gradients | `jax.grad(clipped_surrogate)` w.r.t. `logp` for a single sample: **zero** for (A>0, r>1+ε) and (A<0, r<1−ε); **non-zero** for (A>0, r<1−ε), (A<0, r>1+ε) and r inside [1−ε, 1+ε]. Construct `logp = old_logp + log(r)`. |
| 4 | Continuous log_prob summed | 3-D Gaussian log_prob equals sum of per-dim Normal log_probs; shape `(batch,)`. |
| 5 | Seeds differ | `vmap(train)` over 2–3 keys on a tiny config (e.g. 2 updates); assert final params / returns differ across seeds and are identical when the same key is repeated. |
| 6 | Wrapper checks | Pendulum: all episode ends are truncations; terminal_obs ≠ reset obs; normalization stats update. |
| 7 | CartPole learns (slow, `@pytest.mark.slow`) | 5e5 steps, 3 seeds; assert final mean return ≥ ~475. On failure print diagnostics (approx_kl, clip_frac, entropy, explained_variance trajectory). |

**Checkpoint:** `pytest tests/ -m "not slow"` passes; then the slow test passes.

---

## Phase 11 — Experiments, plotting, timing `[Spec §7, §9]`

1. CLI in `ppo_jax.py`: `python ppo_jax.py --env CartPole-v1 --seeds 3 [--total-timesteps ...] [--debug-print] [--out results/]`, preset chosen by env name/backend, any config field overridable from the command line.
2. Timing: call the jitted function once to compile (time it separately), then time the real run with `jax.block_until_ready`; report compile time, wall-clock time, and `steps/sec = num_seeds * total_timesteps / runtime`.
3. Plot: mean ± std of `episodic_return` vs `env_steps` across seeds (matplotlib, `fill_between`), saved to `results/<env>.png`. Optionally a second figure with the diagnostics (KL, clip frac, entropy, EV).
4. Runs (≥3 seeds each):
   - CartPole-v1 — target ~500 by 5e5 steps.
   - Pendulum-v1 — continuous; expect returns approaching ~−200 (may need normalization, more steps, larger num_envs; record whatever config was used).
   - One Brax env (halfcheetah or ant) at 5e7 steps — GPU recommended.
5. Debug order if something doesn't learn: (a) approx_kl/clip_frac exploding → lr too high or a ratio bug; (b) explained variance stuck ≤ 0 → value target / GAE bug; (c) entropy collapsing immediately → init scale or sign bug in entropy term; (d) Pendulum flat → check truncation bootstrapping and normalization.

**Checkpoint:** three plots in `results/`, timings recorded.

**Status (2026-10-18):** CartPole (496 ± 5) and Pendulum (−156 ± 7, tuned preset: normalization on, ent_coef 0, γ 0.95, 16 envs × 128 steps, 10 epochs, 32 minibatches, 1e6 steps) done on CPU. Brax deferred to a GPU machine: CPU throughput is ~3.7k steps/s (5e7 × 3 seeds ≈ 11.5 h). Command: `python ppo_jax.py --env halfcheetah --num-seeds 3` with `jax[cuda12]`.

---

## Phase 12 — README `[Spec §9]`

- Install instructions (requirements, GPU note for Brax).
- How to run each env, with exact commands.
- How to change config (presets, CLI overrides, `shared_trunk`, `clip_vloss`, `anneal_lr`, normalization flags, `debug_print`).
- How truncation vs termination is handled (Gymnax and Brax).
- How to run tests.
- Results: embed the plots, the configs used, wall-clock time and steps/sec, and the hardware.
- Acknowledge PureJaxRL as the reference (code written independently).

---

## Implementation order summary

| Step | Deliverable | Gate |
|------|-------------|------|
| 1 | Setup, requirements | imports work |
| 2 | Config + derived values | asserts pass |
| 3 | Distributions | log_prob-sum test |
| 4 | ActorCritic | init/shape check |
| 5 | Wrappers (Gymnax first, Brax after CartPole learns) | random rollout under jit |
| 6 | Rollout scan | shapes |
| 7 | GAE | hand-computed test |
| 8 | Loss + update | gradient-clipping test, ratio = 1 test |
| 9 | make_train / outer scan / vmap seeds | CartPole end-to-end, seeds differ |
| 10 | Full test suite | pytest green |
| 11 | CartPole → Pendulum → Brax runs, plots, timing | curves in `results/` |
| 12 | README | — |

Suggested practical ordering: get CartPole fully working through Phase 9 with only the Gymnax path, then add continuous actions (Pendulum), then normalization wrappers, then the Brax adapter.
