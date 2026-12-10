# How `ppo_jax.py` works: a guided walkthrough

This document follows one CartPole training run from the command line to the saved plot, stopping at each piece of code as the data passes through it. Then it repeats the parts that differ for Pendulum (continuous actions, normalization, time-limit truncation).

**Every number below is real.** It was captured by instrumenting an actual run with seed 0, so you can reproduce it.

Line references (`ppo_jax.py:627`) point at the definition being discussed. They may drift slightly as the file changes, so the function names are given too.

---

## 0. The big picture

PPO alternates between two things:
1. **Collecting experience** with the current policy.
2. **Improving the policy** on that experience. It takes several gradient steps, but the clipped objective stops any single update from moving the policy too far.

Here is the whole program as one picture. Everything inside the dashed box is a single compiled XLA program: no Python runs during training.

```
python ppo_jax.py --env CartPole-v1 --num-seeds 3
        │
        ▼
main ─► parse_args ─► make_config ─────────────► PPOConfig (all numbers)
        │
        ▼
run_experiment ─► jax.jit(jax.vmap(make_train(config)))(keys)
                                      │
                 make_train builds:   │  env stack, network, optimizer   (Python, runs once)
                                      ▼
 ┌ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ train(rng) ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ┐
   init: split keys, env.reset, network.init, TrainState
 │                                                                         │
   lax.scan over 976 updates:   ──────────────── _update_step ───────────
 │   1. collect_rollout    lax.scan over 128 steps × 4 envs → Transition  │
     2. calculate_gae      reverse lax.scan             → advantages, targets
 │   3. ppo_update         lax.scan over 4 epochs                         │
                             └ shuffle, lax.scan over 4 minibatches
 │                               └ ppo_loss → grads → Adam step          │
     4. metrics            dict of scalars for this update
 └ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ┘
        │
        ▼
metrics arrays (3 seeds × 976 updates) ─► save_results (.npz, .json) ─► plot_results (.png)
```

### Five JAX ideas you need

| Idea | What it means here |
|---|---|
| **Pytree** | Any nested tuple/dict/dataclass of arrays. Env states, network params, `Transition`, `RunnerState` are all pytrees, so JAX can carry them through loops and `vmap` them. |
| **`jax.jit`** | The Python function is run **once** with abstract placeholder values ("tracing") to record the computation; XLA then compiles that recording. So Python `print`s and `if`s inside `train` only happen during tracing. |
| **`jax.lax.scan`** | A compiled `for` loop: `scan(f, carry, xs)` calls `f(carry, x) -> (new_carry, y)` for each step and stacks the `y`s. Every loop in training is a scan. |
| **`jax.vmap`** | Turns a function on one example into a function on a batch. Used twice: over envs (`VecEnv`) and over seeds (`run_experiment`). |
| **PRNG keys** | No global random state. A key is an explicit value; you `split` it to get new independent keys, and the same key always gives the same random numbers. |

---

## 1. Starting the run: config

```
python ppo_jax.py --env CartPole-v1 --num-seeds 3
```

`main` (`ppo_jax.py:1128`) calls `parse_args` (`:1103`). `parse_args` generated a `--flag` for every field of `PPOConfig` and passes only the flags you set to `make_config` (`:164`). `make_config` starts from `GYMNAX_DEFAULTS` (`:113`), applies the CartPole entry in `ENV_PRESETS` (`:152`, empty for CartPole), then your overrides.

`PPOConfig` (`:42`) is frozen and validates itself (`__post_init__`, `:83`). For CartPole it derives:

| Quantity | Formula | CartPole value |
|---|---|---|
| `num_envs` (N) | preset | 4 parallel environments |
| `num_steps` (T) | preset | 128 steps per env per rollout |
| `batch_size` | N × T | **512** transitions per update |
| `num_minibatches` | preset | 4 → `minibatch_size` = **128** |
| `num_updates` | 500,000 // 512 | **976** iterations of the outer loop |
| gradient steps | 976 × 4 epochs × 4 minibatches | **15,616** Adam steps in total |

---

## 2. `make_train`: building things vs running things

`run_experiment` (`:966`) does:

```python
keys  = jax.random.split(jax.random.PRNGKey(config.seed), config.num_seeds)  # 3 keys
train = jax.jit(jax.vmap(make_train(config)))
compiled = train.lower(keys).compile()      # timed separately ("compile 1.4s")
_, metrics = compiled(keys)                 # the actual training ("train 8.4s")
```

`make_train` (`:853`) has two halves:

- **Python-side setup (runs once, normally):** `make_env`, `make_network`, `make_optimizer`. These objects hold no arrays that change. They are just "how to compute."
- **`train(rng)` (traced once, then compiled):** the pure function that does all of training. Given the same `rng` it always produces the same result.

### 2a. The environment stack: `make_env` (`:586`)

For CartPole, `make_env` produces this stack (outermost first):

```
VecEnv  →  LogWrapper  →  AutoResetWrapper  →  GymnaxAdapter  →  gymnax CartPole
```

There is no `FlattenObservation` because the obs is already 1-D, no `ClipAction` because actions are discrete, and no normalization because it's off for CartPole. Every layer has the same two functions:

```python
reset(key)                -> (obs, state)
step(key, state, action)  -> (obs, state, reward, done, info)
```

Each wrapper calls the one inside it and adds one feature. **A wrapper's state wraps the inner state**, so the env state is a nested pytree (`LogEnvState(env_state=CartPole EnvState(...), episode_returns=..., ...)`).

### 2b. The network: `make_network` (`:297`) → `ActorCritic` (`:258`)

Two separate MLPs (`shared_trunk=False`):

```
obs (4) ─► actor_trunk: Dense 4→64, tanh, Dense 64→64, tanh ─► actor_head: Dense 64→2  ─► logits
obs (4) ─► critic_trunk: Dense 4→64, tanh, Dense 64→64, tanh ─► critic_head: Dense 64→1 ─► value
```

That's 9,155 parameters in total. The orthogonal init (`_dense`, `:234`) uses gain 0.01 on the actor head, so the initial logits are almost exactly 0 and the initial policy is almost exactly 50/50.

### 2c. The optimizer: `make_optimizer` (`:764`)

`clip_by_global_norm(0.5)` then `adam(lr, eps=1e-5)`, with the lr annealed linearly from 2.5e-4 to 0 over the 15,616 Adam steps.

---

## 3. `train(rng)`: initialization

Inside `train` (`:880`), with seed 0:

**Key splitting.** `rng, init_key, reset_key = split(rng, 3)`. Every random decision in the run descends from this one key:

```
rng ─┬─ init_key   → network weights
     ├─ reset_key  → VecEnv splits into 4 → each CartPole's random start state
     └─ rng        → carried through training; split again every step for
                     action sampling, env stepping, and minibatch shuffling
```

**`env.reset(reset_key)`** flows down the stack. `VecEnv.reset` (`:497`) splits the key into 4 and `vmap`s the inner reset. Each `GymnaxAdapter.reset` calls gymnax's `reset_env`, which draws the 4 state variables uniformly from [−0.05, 0.05]. Each `LogWrapper.reset` adds zeroed episode counters. The result:

```
obs (4 envs × [cart x, cart velocity, pole angle, pole angular velocity]):
[[-0.0431 -0.0305 -0.0250 -0.0025]     ← env 0
 [ 0.0246 -0.0155  0.0250 -0.0232]     ← env 1
 [ 0.0243 -0.0289 -0.0033 -0.0085]     ← env 2
 [ 0.0061  0.0414 -0.0355 -0.0098]]    ← env 3
state: LogEnvState(env_state=EnvState(x=(4,), ..., time=[0 0 0 0]), episode_returns=(4,), ...)
```

The leading dimension of 4 is on *every* leaf of the state, because `vmap` batched it.

**`network.init(init_key, obs)`** creates the weights, and `TrainState.create(...)` (from Flax) bundles `params`, the `apply_fn`, the optimizer and its state, plus a `step` counter.

**`RunnerState(train_state, env_state, last_obs, rng)`** (`:822`) is everything that changes between updates. That is the complete list. There is no other state anywhere.

---

## 4. One update, step by step

`lax.scan(_update_step, runner_state, jnp.arange(976))` now runs `_update_step` 976 times. Here is the first one.

### 4a. Rollout step 1: `collect_rollout` (`:627`), inner function `_env_step`

The rollout is `lax.scan(_env_step, (env_state, last_obs, rng), length=128)`. On step 1:

**1. Split keys:** `rng, act_key, step_key = split(rng, 3)`.

**2. Forward pass:** `pi, value = apply_fn(params, last_obs)` on all 4 obs at once:

```
logits = [[ 0.0001 -0.0001] [-0.0001 0.0000] [0.0000 -0.0002] [-0.0000 0.0001]]
probs  ≈ [[0.5 0.5] ...]          values = [-0.0011  0.0116  0.0082 -0.0117]
```

`pi` is a `Categorical` (`:184`). Since the network is untrained, the policy is uniform and the values are about 0.

**3. Sample an action:** `action = pi.sample(act_key)` gives `[1 1 1 0]` (1 = push right, 0 = push left). `log_prob = pi.log_prob(action)` gives `[-0.6932 -0.6931 -0.6933 -0.6932]`, which is ≈ log 0.5. **This `log_prob` is the "old" log-probability.** PPO divides by it later to form the ratio.

**4. Step the environments:** `env.step(step_key, env_state, action)`. The call goes *down* the stack and the results come back *up*:

```
VecEnv.step          split step_key into 4, vmap the rest over envs
 └ LogWrapper.step     (passes through, waits for the result)
    └ AutoResetWrapper.step   split key → key_step, key_reset
       └ GymnaxAdapter.step   physics: CartPole.step_env (no reset!)
                              terminated = is_terminal with time limit disabled
                              truncated  = done & ~terminated
       ◄ obs_st, state_st, reward=1, done=False
       AutoReset: also computes reset_env(key_reset), keeps the reset version only
                  where done (nowhere, yet); info["terminal_obs"] = obs_st
    ◄ LogWrapper: episode_returns += 1, episode_lengths += 1
◄ obs (4,4), state, reward [1 1 1 1], done [F F F F],
  info {terminated, truncated, terminal_obs, returned_episode*, ...}
```

New obs for env 0: `[-0.0437 0.1649 -0.0251 -0.3029]`. The cart now moves right (velocity +0.16) because we pushed right. The env's step counter is now `time = 1`.

**5. Bootstrap value:** `_, bootstrap_value = apply_fn(params, info["terminal_obs"])`. This is V of the true next state *before* any reset. It's only needed at time-limit truncations (section 6), but it's cheap to compute every step.

**6. Store a `Transition`** (`:613`): `obs` (the obs we acted on), `action`, `log_prob`, `value`, `reward`, `done`, `terminated`, `bootstrap_value`, `info`. The carry becomes `(new env_state, new obs, rng)`.

### 4b. After 128 steps: the trajectory

`scan` stacks the 128 `Transition`s, so every field gets a leading time axis:

| Field | Shape | Meaning |
|---|---|---|
| `obs` | (128, 4, 4) | [time, env, obs feature] |
| `action`, `log_prob`, `value`, `reward`, `done`, `terminated`, `bootstrap_value` | (128, 4) | [time, env] |

With a random policy, CartPole episodes are short. In this rollout, env 0 finished episodes at steps 8, 48, 77, 88 and 127 (lengths 9, 40, 29, 11, 39). Here is env 0 around its first episode end:

| t | obs (x, ẋ, θ, θ̇) | action | reward | done | terminated | V(s_t) |
|---|---|---|---|---|---|---|
| 6 | (0.012, 0.754, −0.116, −1.258) | 1 | 1 | F | F | −0.0034 |
| 7 | (0.027, 0.950, −0.141, −1.585) | 1 | 1 | F | F | 0.0042 |
| 8 | (0.046, 1.146, **−0.173**, −1.918) | 1 | 1 | **T** | **T** | 0.0156 |
| 9 | (−0.033, −0.032, −0.049, 0.004) | 1 | 1 | F | F | −0.0042 |

The pole was falling to the left (θ more and more negative), and after the step at t = 8 it passed the 12° (0.2095 rad) limit, so the episode **terminated**. `AutoResetWrapper` swapped in a fresh start state, which is why t = 9 shows a small, calm obs. That is the first state of episode 2.

### 4c. Advantages: `calculate_gae` (`:670`)

After the rollout, `_update_step` computes `last_val = V(last_obs)` (the value of the state *after* step 127) and calls `calculate_gae(traj, last_val, γ=0.99, λ=0.95)`.

GAE runs **backwards** in time (`lax.scan(..., reverse=True)`). Each step computes:

```
next_value = 0                    if this step terminated
           = bootstrap_value      if this step was truncated (time limit)
           = V(s_{t+1})           otherwise (carried from the step after)
δ_t   = r_t + γ · next_value − V(s_t)                     "TD error": was this step better than expected?
A_t   = δ_t + γ · λ · (1 − done_t) · A_{t+1}               add the discounted future surprises
target_t = A_t + V(s_t)                                    what V(s_t) should have been
```

Here is that calculation on the table above (γλ = 0.9405):

- **t = 8** (terminated): next_value = 0, so δ = 1 + 0 − 0.0156 = **0.9844**. The `(1 − done)` factor cuts off A₉, which belongs to the next episode. A₈ = **0.9844**, target = **1.0**. That's correct: one reward of 1 and then nothing.
- **t = 7:** δ = 1 + 0.99 × 0.0156 − 0.0042 = 1.0112. A₇ = 1.0112 + 0.9405 × 0.9844 = **1.9371**.
- **t = 6:** A₆ = **2.8294**, and so on back to the start of the episode.
- **t = 9**, the first step of the 40-step episode 2: A₉ = **15.37**. The critic predicted ≈ 0, but 40 rewards of 1 followed. The sum Σ 0.9405ᵏ over 40 steps ≈ 15.4.

The advantages and targets come back as (128, 4) arrays, wrapped in `stop_gradient`. They're constants for the loss.

### 4d. Learning: `ppo_update` (`:791`)

**1. Flatten.** The `Transition` becomes a `Batch` (`:700`) of 512 samples: `(128, 4, ...)` → `(512, ...)`. Time order no longer matters, because GAE already used it.

**2. Epoch loop:** `lax.scan(_update_epoch, ..., length=4)`. Each epoch:
- splits a new `perm_key` and calls `make_minibatches` (`:781`), which shuffles all 512 samples with one permutation and reshapes them to (4 minibatches, 128, ...);
- runs `lax.scan(_update_minibatch, train_state, minibatches)`.

**3. Minibatch step** (`_update_minibatch`):

```python
(loss, aux), grads = jax.value_and_grad(ppo_loss, has_aux=True)(params, apply_fn, minibatch, config)
train_state = train_state.apply_gradients(grads=grads)   # grad-clip + Adam, step += 1
```

**4. The loss, `ppo_loss` (`:724`),** on 128 samples:

```
pi, V        = network(obs)                       # NEW policy & values (params being trained)
log_prob     = pi.log_prob(action)                # new log-prob of the OLD actions
advantages   = (A − mean A) / std A               # normalized within this minibatch
ratio        = exp(log_prob − old_log_prob)       # π_new(a|s) / π_old(a|s)
pg_loss      = −mean(min(ratio·A, clip(ratio, 0.8, 1.2)·A))     clipped_surrogate (:711)
v_loss       = 0.5 · mean((V − target)²)
entropy      = mean(pi.entropy())
total        = pg_loss + 0.5·v_loss − 0.01·entropy
```

**What the clip does:** for a sample with A > 0 (better than expected), increasing its probability lowers the loss, but only until the ratio reaches 1.2. Beyond that the clipped term is selected and the gradient becomes exactly 0. A < 0 works the same way in the other direction, with a floor at 0.8. So no single update can move the policy far from the one that collected the data.

These are the real metrics from this first update (rows are epochs, columns are minibatches):

```
approx_kl  [[0.0     0.0     0.00001 0.00002]     ← epoch 1: first minibatch is EXACTLY 0
            [0.00005 0.00006 0.00008 0.00011]       (params unchanged → ratio = 1;
            [0.00015 0.00022 0.00023 0.00033]        this is the Spec §8 sanity test)
            [0.00038 0.00040 0.00058 0.00052]]    ← KL grows as params drift from π_old
clip_frac  all 0.0                                ← drift still far below the ±20% clip
v_loss     ~54 → ~48                              ← targets up to ~15 vs V ≈ 0: big error
pg_loss    0.0 → −0.0077                          ← surrogate improving
entropy    0.69314 → 0.69270                      ← policy just starting to commit
total      ≈ 27  (= pg + 0.5·54 − 0.01·0.69)
```

After these 16 Adam steps, the action probabilities on the 4 starting states have moved from 0.500 to between 0.5006 and 0.5020, and V has gone from ≈ 0 to ≈ 0.07. Those are tiny changes, which is the point. The lr is now 2.5e-4 × (1 − 16/15616) = 2.4974e-4.

> **A subtle point about `c1`.** The actor and critic are separate networks, so the value loss's gradient only reaches critic weights. But `clip_by_global_norm(0.5)` measures the norm over **all** parameters together. Early on, the critic's gradient is large (v_loss ≈ 50), so it dominates that norm, and clipping then scales the *actor's* gradient down as well. So `vf_coef` still matters even without a shared trunk.

### 4e. Metrics, and the next update

Back in `_update_step` (`:880` onwards), the per-update metrics are assembled:

- `episode_stats` (`:833`): this rollout finished 18 episodes with a mean return of **25.7**. That uses `info["returned_episode"]` as a mask, so only completed episodes count.
- Each loss metric averaged over the 4×4 minibatch steps.
- `explained_variance` (`:846`): **0.0004** right now (the critic knows nothing yet).
- `learning_rate`, and `env_steps` = 512.

`_update_step` returns `(new RunnerState, metrics)`, and `scan` stacks the metrics into arrays of length 976. The next update starts from the new `env_state` and `last_obs`. **Episodes continue across rollout boundaries:** env 0's episode that was still running at step 127 just keeps going.

---

## 5. How the run evolves (CartPole)

See `results/CartPole-v1_returns.png` and `results/CartPole-v1_diagnostics.png`:

- **Returns** climb from about 23 to about 450 within 100k steps. There are some mid-run dips (that's normal for CartPole), and all seeds are at about 500 by 400k steps. The final result is 496.2 ± 5.4.
- **Entropy** falls from ln 2 = 0.693 to about 0.5: the policy becomes more decisive but stays stochastic.
- **KL and clip fraction** stay tiny (KL < 0.002). These updates are gentle, and they decay towards 0 as the lr anneals.
- **Explained variance** is near 0 at the end, which looks bad but isn't. Once the policy never fails, every state is worth exactly 1/(1−γ) = 100, so the targets barely vary (std ≈ 0.001), and EV is the ratio of two near-zero numbers. The trained critic outputs 100.00 everywhere. That's only possible because time-limit endings are bootstrapped rather than treated as terminal (section 6).

---

## 6. What's different for Pendulum

```
python ppo_jax.py --env Pendulum-v1 --num-seeds 3
```

### Config

The preset (`ENV_PRESETS`, `:152`) gives 16 envs × 128 steps = 2048 per batch, 32 minibatches of 64, 10 epochs, γ = 0.95, no entropy bonus, normalization on, and 1e6 steps, which is 488 updates.

### The stack is longer

```
NormalizeVecReward → NormalizeVecObservation → VecEnv → LogWrapper → AutoResetWrapper → ClipAction → GymnaxAdapter → Pendulum
```

So the state nests four deep: `NormRewardState → NormObsState → LogEnvState → Pendulum EnvState`.

The normalizers sit **outside** `VecEnv`, so they see all 16 envs at once and keep **one** set of statistics shared across envs. The Log wrapper sits **inside** the reward normalizer, so the logged episode returns are in raw, human-meaningful units.

### Continuous actions: `DiagGaussian` (`:205`)

The actor head now outputs a **mean** (1 number, the torque), and there is a learnable `log_std` parameter that starts at 0 (std = 1) and is the same in every state. At init:

```
mean ≈ [-0.003, 0.002, 0.002]     std = 1      entropy = ½·ln(2πe) = 1.4189 per sample
sampled actions [0.448, 1.956, -0.515]   log_probs [-1.021, -2.827, -1.052]
```

`log_prob` is **summed** over action dimensions. Pendulum has only 1 dimension, but Brax halfcheetah has 6, and summing is what makes the ratio a ratio of joint probabilities.

### Action clipping: `ClipAction` (`:425`)

The Gaussian is unbounded, but Pendulum torque must lie in [−2, 2]. In one rollout the policy sampled **2.508**:
- `ClipAction` sent **2.0** to the physics.
- The `Transition` stores **2.508**, and its log-prob is the density at 2.508.

That's deliberate. The ratio must compare the probability of what the policy *sampled*, not what the env received.

### Observation normalization: `NormalizeVecObservation` (`:533`)

A `RunningMeanStd` (`:506`) tracks a running mean and variance of every obs feature, updated with each batch of 16 obs. After `reset` it has seen 16 obs (count = 16.0001; the 0.0001 is a prior that avoids dividing by zero). The obs `[cos θ, sin θ, θ̇]` become `(obs − mean) / √var`, clipped to ±10. For example, env 0's first obs is normalized to `[-1.057 -0.521 -1.077]`. After 210 steps the stats have seen 3,376 obs.

The stats live in the env state (`NormObsState.obs_rms`). So they travel through `lax.scan` like everything else, and each seed under `vmap` has its own.

### Reward normalization: `NormalizeVecReward` (`:563`)

Each env tracks a discounted running return R ← γR + r, and the wrapper divides every reward by the running std of R. Raw Pendulum rewards are around −7.5 per step early on (one episode's raw return was −1508 over 200 steps). The running Var[R] ≈ 1868, so its std is about 43, and the agent sees rewards like **−0.17**. Only the scale changes; the sign is kept. This keeps value targets around O(1), so the critic isn't chasing values in the hundreds.

### Truncation and bootstrapping: the key correctness point

Pendulum never *terminates*. Every episode is cut off at 200 steps by the time limit. The episode didn't end because the pendulum reached a terminal state; we just stopped watching. Env 0's first episode ends at t = 199:

| t | done | terminated | V(s_t) | bootstrap_value = V(s_{t+1} before reset) |
|---|---|---|---|---|
| 198 | F | F | 0.2954 | 0.2641 (= V at t = 199, as expected) |
| **199** | **T** | **F** | 0.2641 | **0.2310** ← value of the real 201st state |
| 200 | F | F | 0.3082 | ← first state of the new episode |

At t = 199, GAE uses `next_value = bootstrap_value` (0.2310), **not** 0, and **not** V(t = 200), which belongs to a different episode:

```
δ₁₉₉ = r + γ·0.2310 − 0.2641 = −0.1875 + 0.95·0.2310 − 0.2641 = −0.2321
```

If truncation were treated as termination (`next_value = 0`), the critic would learn that states near step 200 are worth 0. But nothing in the obs says "step 200 is near", so it would just learn noisy, wrong values everywhere. On CartPole this is also what makes the critic converge to exactly 100.

How `terminated` is distinguished from `truncated` (`GymnaxAdapter.step`, `:374`): gymnax's `is_terminal` includes the time-limit check. The adapter calls `is_terminal` a second time with `max_steps_in_episode` set to infinity, which leaves only the true termination conditions. For Brax, `info["truncation"]` from Brax's `EpisodeWrapper` provides the same information.

### Why Pendulum needed tuning

With CartPole's settings it reached only about −1066 (random play is about −1200). The changes:
- **Normalization:** raw rewards in the hundreds per episode made the value loss dominate.
- **No entropy bonus:** Pendulum needs a precise, low-noise torque.
- **More, smaller minibatch steps:** 10 epochs × 32 minibatches instead of 4 × 4.
- **γ = 0.95:** a ~20-step horizon is plenty to swing up and balance, and it gives lower-variance targets.

The result is −156 ± 7.

---

## 7. Multiple seeds: `vmap`

`jax.vmap(train)` over 3 keys means every array inside `train` gets an extra leading dimension of 3. Params become `(3, 4, 64)`, obs `(3, 4, 4)`, and so on. This is **one** compiled program that trains 3 independent agents in lockstep. Because each seed's key differs, their initial weights, env starts, actions and shuffles all differ (verified in `test_vmapped_seeds_differ`). The output metrics have shape `(3 seeds, 976 updates)`.

---

## 8. After training

Back in `main`:

1. **`save_results`** (`:1085`) writes `results/<env>_metrics.npz` (all raw metric arrays) and `<env>_summary.json` (the config, compile/train time, steps/sec, and each seed's final return, averaged over the last 10 updates).
2. **`diagnostics_table`** (`:947`) prints 10 evenly spaced rows, averaged over seeds. It uses `ffill_nan` (`:926`) because updates where no episode finished have a NaN return.
3. **`plot_results`** (`:1039`) smooths each seed with a trailing moving average (`smooth`, `:996`; window = 1% of updates), then plots mean ± std across seeds.

---

## 9. Cheat sheet

### Shapes (CartPole default; Pendulum in brackets)

| Thing | Shape |
|---|---|
| `last_obs` | (4, 4) — [(16, 3)] |
| one `Transition` field (per step) | (4,) or (4, 4) |
| `traj` after rollout | (128, 4, …) — [(128, 16, …)] |
| `advantages`, `targets` | (128, 4) — [(128, 16)] |
| flat `Batch` | (512, …) — [(2048, …)] |
| minibatches | (4, 128, …) — [(32, 64, …)] |
| per-update metrics from `ppo_update` | (4 epochs, 4 minibatches) — [(10, 32)] |
| final metrics from `run_experiment` | (3 seeds, 976 updates) — [(3, 488)] |

### Where to look

| Question | Code |
|---|---|
| What numbers am I training with? | `PPOConfig` `:42`, `ENV_PRESETS` `:152` |
| How are actions sampled / scored? | `Categorical` `:184`, `DiagGaussian` `:205` |
| What does the network look like? | `ActorCritic` `:258` |
| How does an env step flow? | wrappers `:330`–`:586`, assembled in `make_env` `:586` |
| Terminated vs truncated? | `GymnaxAdapter.step` `:374`, `BraxAdapter.step` `:403`, `calculate_gae` `:670` |
| What's stored per step? | `Transition` `:613`, `collect_rollout` `:627` |
| How are advantages computed? | `calculate_gae` `:670` |
| What's the loss? | `clipped_surrogate` `:711`, `ppo_loss` `:724` |
| How are epochs/minibatches run? | `make_minibatches` `:781`, `ppo_update` `:791` |
| What's carried between updates? | `RunnerState` `:822` |
| The full loop? | `make_train` `:853` |
| Timing, saving, plotting, CLI? | `run_experiment` `:966`, `save_results` `:1085`, `plot_results` `:1039`, `main` `:1128` |

### Reproduce the numbers in this document

All traces above come from seed 0 with the default presets. For example:

```python
import jax, ppo_jax as P
c = P.make_config("CartPole-v1")
env, net = P.make_env(c), P.make_network(c, 2)
rng, init_key, reset_key = jax.random.split(jax.random.PRNGKey(0), 3)
obs, state = env.reset(reset_key)            # the obs matrix in section 3
params = net.init(init_key, obs)
_, _, _, traj = P.collect_rollout(env, net.apply, params, state, obs, rng, c.num_steps)
traj.done[:, 0].nonzero()                    # → steps 8, 48, 77, 88, 127 (section 4b)
```
