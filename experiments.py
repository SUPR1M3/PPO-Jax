"""Experiment suites for the PPO-vs-GRPO advantage study (see GRPO_TASK.md, README.md).

One command per experiment (each is deterministic: seed 0, 5 vmapped seeds):

    python experiments.py main      # 4 arms x 2 envs: PPO baseline, PPO+GAE episodic control,
                                    #   GRPO-episode, GRPO-rtg
    python experiments.py lambda    # GAE lambda sweep {0.8, 0.9, 0.95, 0.99}, baseline PPO, 2 envs
    python experiments.py norm      # Pendulum: obs + reward normalization on vs off
    python experiments.py advdiag   # advantages of the 3 estimators on one fixed late batch
    python experiments.py figures   # all figures (results/figures/) + tables (results/tables.md)
    python experiments.py all       # everything above, in order

    --smoke   tiny budget (a few updates per arm) into results/smoke/, to check every arm runs

Outputs: results/<experiment>/<arm>/<env>_{metrics.npz,summary.json}. The original baseline
files directly in results/ are never touched.
"""

import argparse
import dataclasses
import json
import os
import time

import jax
import jax.numpy as jnp
import numpy as np

import ppo_jax as P

RESULTS = "results"
SEED, NUM_SEEDS = 0, 5
BUDGET = {"CartPole-v1": 500_000, "Pendulum-v1": 1_000_000}  # real env steps per run
ENVS = tuple(BUDGET)

# Groups (GRPO_TASK.md "Rollout and group design"): G = 8 episodes per group share one start
# state. num_groups = 1 for both envs -- the smallest batch available, and the closest to
# the baseline's real steps per update:
#   CartPole: baseline 4 x 128 = 512.  1 group = 8 episodes = 8 x [~9 .. 500] = ~70 .. 4000
#             (2 groups would double that).
#   Pendulum: baseline 16 x 128 = 2048. 1 group = 8 x 200 = 1600 (2 groups = 3200).
GROUP_SIZE, NUM_GROUPS = 8, 1

ARMS = ("ppo_baseline", "ppo_gae_episodic", "grpo_episode", "grpo_rtg")
ARM_LABELS = {
    "ppo_baseline": "PPO baseline (GAE, fixed window)",
    "ppo_gae_episodic": "PPO + GAE, episodic groups (control)",
    "grpo_episode": "GRPO-episode (critic-free)",
    "grpo_rtg": "GRPO-rtg (critic-free)",
}
LAMBDAS = (0.8, 0.9, 0.95, 0.99)

# Categorical slots, validated with the dataviz validator (all pairs, light surface
# #fcfcfb): ALL CHECKS PASS; the orange/green pair sits in the 6-8 CVD band, so every arm
# also gets its own line style (secondary encoding).
ARM_COLORS = dict(zip(ARMS, ("#1f5fbf", "#f08c00", "#0f9d58", "#c0399a")))
ARM_STYLES = dict(zip(ARMS, ("-", "--", "-.", ":")))


def arm_config(arm: str, env: str, smoke: bool = False, **extra) -> P.PPOConfig:
    """Config for one arm. Everything not about the advantage estimator comes from the
    env's tuned preset (lr, epochs, minibatches, gamma, normalization, entropy, ...)."""
    budget = BUDGET[env] if not smoke else (8 * P.max_episode_steps(env) * 3 if arm != "ppo_baseline" else None)
    common = dict(seed=SEED, num_seeds=NUM_SEEDS if not smoke else 2)
    if arm == "ppo_baseline":
        cfg = P.make_config(env, **common, **extra)
        steps = BUDGET[env] if not smoke else cfg.batch_size * 3
        return dataclasses.replace(cfg, total_timesteps=steps)
    episodic = dict(rollout_mode="episodic", group_size=GROUP_SIZE, num_envs=GROUP_SIZE * NUM_GROUPS,
                    total_timesteps=budget)
    mode = {"ppo_gae_episodic": "gae", "grpo_episode": "grpo_episode", "grpo_rtg": "grpo_rtg"}[arm]
    return P.make_config(env, **common, **episodic, advantage_mode=mode, use_critic=(mode == "gae"), **extra)


def out_dir(experiment: str, arm: str, smoke: bool) -> str:
    return os.path.join(RESULTS, "smoke", experiment, arm) if smoke else os.path.join(RESULTS, experiment, arm)


def run_arm(experiment: str, arm: str, config: P.PPOConfig, smoke: bool) -> dict:
    print(f"\n=== {experiment} / {arm} / {config.env_name} "
          f"({config.num_seeds} seeds, {config.total_timesteps:,} real steps) ===", flush=True)
    metrics, timing = P.run_experiment(config)
    summary = P.save_results(metrics, timing, config, out_dir(experiment, arm, smoke))
    print(P.diagnostics_table(metrics, num_rows=6))
    print(f"final return {summary['final_return_mean']:.2f} ± {summary['final_return_std']:.2f} "
          f"per seed {summary['final_return_per_seed']} | train {timing['train_seconds']:.1f}s "
          f"(compile {timing['compile_seconds']:.1f}s)", flush=True)
    return summary


def suite_main(smoke=False):
    for env in ENVS:
        for arm in ARMS:
            run_arm("main", arm, arm_config(arm, env, smoke), smoke)


def suite_lambda(smoke=False):
    for env in ENVS:
        for lam in LAMBDAS:
            run_arm("lambda", f"lambda_{lam}", arm_config("ppo_baseline", env, smoke, gae_lambda=lam), smoke)


def suite_norm(smoke=False):
    env = "Pendulum-v1"
    run_arm("norm", "norm_on", arm_config("ppo_baseline", env, smoke, normalize_obs=True, normalize_reward=True), smoke)
    run_arm("norm", "norm_off", arm_config("ppo_baseline", env, smoke, normalize_obs=False, normalize_reward=False), smoke)


# -----------------------------------------------------------------------------
# Advantage diagnostic: the three estimators on the SAME steps
# -----------------------------------------------------------------------------
DIAG_GROUPS = 16  # groups in the diagnostic batch; the one with the largest return spread is plotted


def suite_advdiag(smoke=False):
    """Train the control arm (PPO + GAE on episodic groups; it has a critic) for seed 0 to the
    full budget, then collect ONE fresh batch of DIAG_GROUPS groups x 8 episodes with the
    final policy and compute all three advantages on exactly those steps."""
    os.makedirs(os.path.join(RESULTS, "advdiag"), exist_ok=True)
    for env in ENVS:
        config = dataclasses.replace(arm_config("ppo_gae_episodic", env, smoke), num_seeds=1)
        key = jax.random.split(jax.random.PRNGKey(SEED), NUM_SEEDS)[0]  # seed 0 of the main run
        runner_state, metrics = jax.jit(P.make_train(config))(key)
        params, norm_state = runner_state.train_state.params, runner_state.env_state

        big = dataclasses.replace(config, num_envs=GROUP_SIZE * DIAG_GROUPS)
        env_ = P.make_env(big)
        net = P.make_network(config, env_.action_dim)

        @jax.jit
        def batch(rng):
            k_reset, k_roll = jax.random.split(rng)
            # Reuse the trained obs/reward normalization statistics (they do not depend on N).
            obs, state = env_.reset(k_reset)
            state = _copy_norm_stats(state, norm_state)
            obs, state = env_.reset_keep_stats(k_reset, state)
            _, _, _, traj = P.collect_rollout(env_, net.apply, params, state, obs, k_roll, config.num_steps)
            valid = traj.info["valid"]
            gae, _ = P.calculate_gae(traj, jnp.zeros(traj.reward.shape[1:]), config.gamma, config.gae_lambda)
            ep = P.grpo_episode_advantages(traj.reward, valid, GROUP_SIZE)
            rtg = P.grpo_rtg_advantages(traj.reward, traj.done, valid, GROUP_SIZE, config.gamma)
            return dict(valid=valid, gae=gae, grpo_episode=ep, grpo_rtg=rtg,
                        returns=traj.info["returned_episode_returns"][-1], reward=traj.reward)

        out = {k: np.asarray(v) for k, v in batch(jax.random.PRNGKey(1234)).items()}
        v = out["valid"].astype(bool)
        # The minibatch normalization the loss applies, for a like-for-like scale.
        norm = lambda a: (a - a[v].mean()) / (a[v].std() + 1e-8)
        stats = {
            "env": env,
            "trained_real_steps": float(np.nanmax(np.asarray(metrics["env_steps"]))),
            "batch_episodes": int(v.shape[1]),
            "batch_real_steps": int(v.sum()),
            "mean_episode_return": float(out["returns"].mean()),
            "groups_with_zero_return_spread": int((out["returns"].reshape(-1, GROUP_SIZE).std(1) < 1e-6).sum()),
            "num_groups": DIAG_GROUPS,
            "corr_gae_vs_grpo_episode": float(np.corrcoef(norm(out["gae"])[v], out["grpo_episode"][v])[0, 1]),
            "corr_gae_vs_grpo_rtg": float(np.corrcoef(norm(out["gae"])[v], out["grpo_rtg"][v])[0, 1]),
            # Within-episode spread of advantages (GAE batch-normalized like the loss does, so
            # all three are on a unit scale): 0 = one credit value for the whole episode.
            "mean_within_episode_std": {
                m: float(np.mean([a[v[:, n], n].std() for n in range(v.shape[1])]))
                for m, a in (("gae", norm(out["gae"])), ("grpo_episode", out["grpo_episode"]),
                             ("grpo_rtg", out["grpo_rtg"]))
            },
        }
        stats = json.loads(json.dumps(stats).replace("NaN", "null"))
        np.savez_compressed(os.path.join(RESULTS, "advdiag", f"{env}_advdiag.npz"), **out)
        with open(os.path.join(RESULTS, "advdiag", f"{env}_advdiag.json"), "w") as f:
            json.dump(stats, f, indent=2)
        print(json.dumps(stats, indent=2))


def _copy_norm_stats(state, trained):
    """Put the trained normalization statistics into a freshly reset (bigger) env state."""
    if isinstance(state, P.NormRewardState):
        return state.replace(env_state=_copy_norm_stats(state.env_state, trained.env_state),
                             return_rms=trained.return_rms)
    if isinstance(state, P.NormObsState):
        return state.replace(obs_rms=trained.obs_rms)
    return state


# -----------------------------------------------------------------------------
# Figures and tables
# -----------------------------------------------------------------------------
def load(experiment, arm, env):
    d = os.path.join(RESULTS, experiment, arm)
    m = dict(np.load(os.path.join(d, f"{env}_metrics.npz")))
    with open(os.path.join(d, f"{env}_summary.json")) as f:
        return m, json.load(f)


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _legend(ax):
    leg = ax.legend(frameon=False, fontsize=8, labelcolor=P.TEXT_PRIMARY)
    return leg


def _curve(ax, grid, values, color, style, label):
    with np.errstate(all="ignore"):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mean, std = np.nanmean(values, 0), np.nanstd(values, 0)
    ax.fill_between(grid, mean - std, mean + std, color=color, alpha=0.14, linewidth=0)
    ax.plot(grid, mean, color=color, linestyle=style, linewidth=2, label=label)


def fig_returns(env, figdir):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7.5, 4.4), facecolor=P.SURFACE)
    for arm in ARMS:
        m, _ = load("main", arm, env)
        grid, y = P.curve_on_grid(m, "episodic_return", BUDGET[env])
        _curve(ax, grid, y, ARM_COLORS[arm], ARM_STYLES[arm], ARM_LABELS[arm])
    P._style_axes(ax, f"{env}: episodic return vs real env steps\nmean ± std over {NUM_SEEDS} seeds",
                  "episodic return")
    ax.set_xlabel("real environment steps", color=P.TEXT_SECONDARY, fontsize=9)
    _legend(ax)
    fig.tight_layout()
    path = os.path.join(figdir, f"returns_{env}.png")
    fig.savefig(path, dpi=150, facecolor=P.SURFACE)
    plt.close(fig)
    return path


DIAG_PANELS = (
    ("approx_kl", "Approx. KL (old || new)"),
    ("clip_frac", "Clip fraction"),
    ("entropy", "Policy entropy"),
    ("adv_sign_flip_frac", "Adv. sign flips from minibatch norm."),
    ("adv_zero_frac", "Fraction of steps with zero advantage"),
    ("real_steps_per_update", "Real env steps per update"),
)


def fig_diagnostics(env, figdir):
    plt = _plt()
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.8), facecolor=P.SURFACE)
    for ax, (key, title) in zip(axes.flat, DIAG_PANELS):
        for arm in ARMS:
            m, _ = load("main", arm, env)
            if key not in m:
                if key == "real_steps_per_update":  # baseline: constant batch
                    m[key] = np.where(np.isnan(m["env_steps"]), np.nan, float(np.diff(m["env_steps"][0])[0]))
                else:
                    continue  # metric only exists for episodic arms
            grid, y = P.curve_on_grid(m, key, BUDGET[env])
            _curve(ax, grid, y, ARM_COLORS[arm], ARM_STYLES[arm], ARM_LABELS[arm])
        P._style_axes(ax, title, key)
        ax.set_xlabel("real environment steps", color=P.TEXT_SECONDARY, fontsize=9)
        if key != "entropy":
            ax.set_ylim(bottom=0)
    _legend(axes.flat[0])
    fig.suptitle(f"{env}: training diagnostics (mean ± std over {NUM_SEEDS} seeds)",
                 x=0.01, ha="left", fontsize=12, color=P.TEXT_PRIMARY)
    fig.tight_layout()
    path = os.path.join(figdir, f"diagnostics_{env}.png")
    fig.savefig(path, dpi=150, facecolor=P.SURFACE)
    plt.close(fig)
    return path


def fig_lambda(figdir):
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), facecolor=P.SURFACE)
    for ax, env in zip(axes, ENVS):
        means, stds = [], []
        for lam in LAMBDAS:
            _, s = load("lambda", f"lambda_{lam}", env)
            means.append(s["final_return_mean"])
            stds.append(s["final_return_std"])
        ax.errorbar(LAMBDAS, means, yerr=stds, color=ARM_COLORS["ppo_baseline"], marker="o", markersize=7,
                    linewidth=2, capsize=4)
        P._style_axes(ax, f"{env}", "final return (last 10 updates)")
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:g}")
        ax.set_xticks(LAMBDAS)
        ax.set_xlabel("GAE λ", color=P.TEXT_SECONDARY, fontsize=9)
    fig.suptitle(f"Baseline PPO: final return vs GAE λ (mean ± std over {NUM_SEEDS} seeds)",
                 x=0.01, ha="left", fontsize=12, color=P.TEXT_PRIMARY)
    fig.tight_layout()
    path = os.path.join(figdir, "lambda_sweep.png")
    fig.savefig(path, dpi=150, facecolor=P.SURFACE)
    plt.close(fig)
    return path


def fig_norm(figdir):
    plt = _plt()
    env = "Pendulum-v1"
    fig, ax = plt.subplots(figsize=(7, 4.2), facecolor=P.SURFACE)
    for arm, color, style, label in (("norm_on", ARM_COLORS["ppo_baseline"], "-", "obs + reward normalization ON"),
                                     ("norm_off", ARM_COLORS["ppo_gae_episodic"], "--", "normalization OFF")):
        m, _ = load("norm", arm, env)
        grid, y = P.curve_on_grid(m, "episodic_return", BUDGET[env])
        _curve(ax, grid, y, color, style, label)
    P._style_axes(ax, f"{env}: baseline PPO, normalization ablation\nmean ± std over {NUM_SEEDS} seeds",
                  "episodic return")
    _legend(ax)
    fig.tight_layout()
    path = os.path.join(figdir, "norm_ablation.png")
    fig.savefig(path, dpi=150, facecolor=P.SURFACE)
    plt.close(fig)
    return path


def fig_advdiag(figdir):
    """Rows: envs. Columns: estimators. Each panel: advantage vs timestep for the 8
    episodes of the group with the largest return spread in one fixed late batch."""
    plt = _plt()
    methods = (("gae", "PPO + GAE (critic)", "ppo_gae_episodic"),
               ("grpo_episode", "GRPO-episode", "grpo_episode"),
               ("grpo_rtg", "GRPO-rtg", "grpo_rtg"))
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.6), facecolor=P.SURFACE, sharey="row")
    for row, env in enumerate(ENVS):
        d = dict(np.load(os.path.join(RESULTS, "advdiag", f"{env}_advdiag.npz")))
        v = d["valid"].astype(bool)
        R = d["returns"].reshape(-1, GROUP_SIZE)
        g = int(np.argmax(R.std(1)))
        cols = range(g * GROUP_SIZE, (g + 1) * GROUP_SIZE)
        for col, (key, title, arm) in enumerate(methods):
            ax = axes[row, col]
            a = d[key]
            if key == "gae":  # minibatch-style normalization, for a comparable scale
                a = (a - a[v].mean()) / (a[v].std() + 1e-8)
            for n in cols:
                t = np.where(v[:, n])[0]
                ax.plot(t, a[t, n], color=ARM_COLORS[arm], linewidth=1.1, alpha=0.75)
            ax.axhline(0, color=P.TEXT_SECONDARY, linewidth=0.8)
            P._style_axes(ax, f"{env}: {title}", "advantage" if col == 0 else "")
            ax.set_xlabel("timestep t in episode", color=P.TEXT_SECONDARY, fontsize=9)
            ax.xaxis.set_major_formatter(lambda x, _: f"{x:g}")
        axes[row, 0].text(0.99, 0.02, "returns in group: " + ", ".join(f"{r:.0f}" for r in R[g]),
                          transform=axes[row, 0].transAxes, ha="right", va="bottom", fontsize=7,
                          color=P.TEXT_SECONDARY)
    fig.suptitle("Advantages each estimator assigns to the SAME steps (one group of 8 episodes, "
                 "one batch from the trained control policy; GAE normalized per batch)",
                 x=0.01, ha="left", fontsize=11, color=P.TEXT_PRIMARY)
    fig.tight_layout()
    path = os.path.join(figdir, "advantage_diagnostic.png")
    fig.savefig(path, dpi=150, facecolor=P.SURFACE)
    plt.close(fig)
    return path


# Compact multi-panel versions for the 4-page report (same data as the figures above).
def fig_report_returns(figdir):
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.9), facecolor=P.SURFACE)
    for ax, env in zip(axes, ENVS):
        for arm in ARMS:
            m, _ = load("main", arm, env)
            grid, y = P.curve_on_grid(m, "episodic_return", BUDGET[env])
            _curve(ax, grid, y, ARM_COLORS[arm], ARM_STYLES[arm], ARM_LABELS[arm])
        P._style_axes(ax, env, "episodic return")
        ax.set_xlabel("real environment steps", color=P.TEXT_SECONDARY, fontsize=9)
    _legend(axes[1])
    fig.tight_layout()
    path = os.path.join(figdir, "report_returns.png")
    fig.savefig(path, dpi=200, facecolor=P.SURFACE)
    plt.close(fig)
    return path


def fig_report_diagnostics(figdir):
    plt = _plt()
    panels = (("Pendulum-v1", "approx_kl", "Pendulum: approx. KL (old || new)"),
              ("Pendulum-v1", "clip_frac", "Pendulum: clip fraction"),
              ("Pendulum-v1", "entropy", "Pendulum: policy entropy"),
              ("CartPole-v1", "adv_zero_frac", "CartPole: steps with zero advantage"))
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.4), facecolor=P.SURFACE)
    for ax, (env, key, title) in zip(axes, panels):
        for arm in ARMS:
            m, _ = load("main", arm, env)
            if key not in m:
                continue
            grid, y = P.curve_on_grid(m, key, BUDGET[env])
            _curve(ax, grid, y, ARM_COLORS[arm], ARM_STYLES[arm], ARM_LABELS[arm])
        P._style_axes(ax, title, key)
        ax.set_xlabel("real environment steps", color=P.TEXT_SECONDARY, fontsize=9)
        if key != "entropy":
            ax.set_ylim(bottom=0)
    _legend(axes[0])
    axes[0].get_legend().set_visible(True)
    for t in axes[0].get_legend().get_texts():
        t.set_fontsize(7)
    fig.tight_layout()
    path = os.path.join(figdir, "report_diagnostics.png")
    fig.savefig(path, dpi=200, facecolor=P.SURFACE)
    plt.close(fig)
    return path


def fig_report_ablations(figdir):
    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.4), facecolor=P.SURFACE)
    for ax, env in zip(axes[:2], ENVS):
        stats = [load("lambda", f"lambda_{lam}", env)[1] for lam in LAMBDAS]
        ax.errorbar(LAMBDAS, [s["final_return_mean"] for s in stats], yerr=[s["final_return_std"] for s in stats],
                    color=ARM_COLORS["ppo_baseline"], marker="o", markersize=7, linewidth=2, capsize=4)
        P._style_axes(ax, f"{env}: final return vs GAE λ", "final return")
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:g}")
        ax.set_xticks(LAMBDAS)
        ax.set_xlabel("GAE λ", color=P.TEXT_SECONDARY, fontsize=9)
    ax = axes[2]
    for arm, color, style, label in (("norm_on", ARM_COLORS["ppo_baseline"], "-", "normalization ON"),
                                     ("norm_off", ARM_COLORS["ppo_gae_episodic"], "--", "normalization OFF")):
        m, _ = load("norm", arm, "Pendulum-v1")
        grid, y = P.curve_on_grid(m, "episodic_return", BUDGET["Pendulum-v1"])
        _curve(ax, grid, y, color, style, label)
    P._style_axes(ax, "Pendulum-v1: obs + reward normalization", "episodic return")
    _legend(ax)
    fig.tight_layout()
    path = os.path.join(figdir, "report_ablations.png")
    fig.savefig(path, dpi=200, facecolor=P.SURFACE)
    plt.close(fig)
    return path


def tables():
    """Markdown + JSON tables of every result (final return = mean over the last 10 updates
    of each seed, then mean ± std over seeds)."""
    fmt = lambda s: f"{s['final_return_mean']:.1f} ± {s['final_return_std']:.1f}"
    rows, data = [], {"main": {}, "lambda": {}, "norm": {}}
    rows += ["## Main comparison (final return, mean ± std over 5 seeds)", "",
             "| Arm | " + " | ".join(ENVS) + " | wall-clock (train s) |", "|---|---|---|---|"]
    for arm in ARMS:
        cells, secs = [], []
        for env in ENVS:
            _, s = load("main", arm, env)
            data["main"].setdefault(arm, {})[env] = s
            cells.append(fmt(s))
            secs.append(f"{s['train_seconds']:.0f}")
        rows.append(f"| {ARM_LABELS[arm]} | " + " | ".join(cells) + f" | {' / '.join(secs)} |")
    rows += ["", "## GAE λ sweep (baseline PPO)", "", "| λ | " + " | ".join(ENVS) + " |", "|---|---|---|"]
    for lam in LAMBDAS:
        cells = []
        for env in ENVS:
            _, s = load("lambda", f"lambda_{lam}", env)
            data["lambda"].setdefault(str(lam), {})[env] = s
            cells.append(fmt(s))
        rows.append(f"| {lam} | " + " | ".join(cells) + " |")
    rows += ["", "## Pendulum normalization ablation (baseline PPO)", "", "| obs + reward norm | Pendulum-v1 |",
             "|---|---|"]
    for arm in ("norm_on", "norm_off"):
        _, s = load("norm", arm, "Pendulum-v1")
        data["norm"][arm] = s
        rows.append(f"| {arm.replace('norm_', '').upper()} | {fmt(s)} |")
    text = "\n".join(rows) + "\n"
    with open(os.path.join(RESULTS, "tables.md"), "w") as f:
        f.write(text)
    slim = lambda s: {k: s[k] for k in ("final_return_mean", "final_return_std", "final_return_per_seed",
                                        "train_seconds", "compile_seconds", "env_steps_total")}
    data = {e: {a: ({k: slim(v) for k, v in x.items()} if "final_return_mean" not in x else slim(x))
                for a, x in d.items()} for e, d in data.items()}
    with open(os.path.join(RESULTS, "tables.json"), "w") as f:
        json.dump(data, f, indent=2)
    print(text)


def suite_figures(smoke=False):
    figdir = os.path.join(RESULTS, "figures")
    os.makedirs(figdir, exist_ok=True)
    paths = [fig_returns(e, figdir) for e in ENVS] + [fig_diagnostics(e, figdir) for e in ENVS]
    paths += [fig_lambda(figdir), fig_norm(figdir), fig_advdiag(figdir)]
    paths += [fig_report_returns(figdir), fig_report_diagnostics(figdir), fig_report_ablations(figdir)]
    for p in paths:
        print("saved", p)
    tables()


SUITES = {"main": suite_main, "lambda": suite_lambda, "norm": suite_norm, "advdiag": suite_advdiag,
          "figures": suite_figures}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("suite", choices=[*SUITES, "all"])
    parser.add_argument("--smoke", action="store_true", help="tiny budgets into results/smoke/")
    args = parser.parse_args()
    print(f"JAX {jax.__version__} on {jax.devices()}")
    t0 = time.perf_counter()
    for name in (SUITES if args.suite == "all" else [args.suite]):
        if args.smoke and name in ("figures", "advdiag"):
            print(f"(--smoke: skipping {name})")
            continue
        SUITES[name](smoke=args.smoke)
    print(f"\ntotal wall-clock: {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
