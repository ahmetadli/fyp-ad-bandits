"""Make every figure for the FYP report from the saved results.

Run from the repo root:   python plots.py
All figures are written to figures/ as 300-dpi PNGs, ready to insert in Word.
The floor-gap figures need the trained model and take about a minute the first
time; the numbers are then cached in results/floor_gap/ so later runs are fast.
"""
import json
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

from experiment import load_results

# ---------------------------------------------------------------- style
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 300, "savefig.bbox": "tight"})

# One name and one colour per agent, used in every figure.
NAMES = {"oracle": "Oracle TS", "shared_nig": "Shared NIG TS", "nig": "Per-arm NIG TS",
         "fixed_0.1": "TS (σ = 0.1)", "fixed_0.5": "TS (σ = 0.5)", "fixed_2.0": "TS (σ = 2.0)",
         "random": "Random", "ad_mixed_v1": "AD v1 (mixed σ)", "ad_mixed_v2": "AD (mixed σ)",
         "ad_fixed05": "AD (σ = 0.5 only)"}
COLORS = {"oracle": "C0", "shared_nig": "C1", "nig": "C2", "fixed_0.5": "C3",
          "random": "C7", "ad_mixed_v2": "C4", "ad_mixed_v1": "C5", "ad_fixed05": "C6"}

FIG_DIR = "figures"
FLOOR_CACHE = "results/floor_gap/per_step.npz"
SIGMA_GROUPS = [("Low σ (0.10–0.27)", 0.0, 0.27),
                ("Medium σ (0.27–0.74)", 0.27, 0.74),
                ("High σ (0.74–2.00)", 0.74, 10.0)]


# ---------------------------------------------------------------- helpers
def mean_and_ci(x, axis=0):
    """Mean and 95% confidence half-width along an axis (the seeds axis)."""
    n = x.shape[axis]
    return x.mean(axis=axis), 1.96 * x.std(axis=axis, ddof=1) / np.sqrt(n)


def save(fig, name):
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path)
    plt.close(fig)
    print("saved", path)


def top_legend(fig, ax, ncol=4, y=1.12):
    """One legend above all the panels, so it never hides a curve."""
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=ncol,
               bbox_to_anchor=(0.5, y), frameon=False)


def regret_curve_panels(config, results, agents, filename, figsize):
    """One panel per noise level: mean cumulative regret with a 95% CI band."""
    steps = np.arange(1, config.steps + 1)
    n = len(config.env_sigmas)
    fig, axes = plt.subplots(1, n, figsize=figsize, layout="constrained")
    for s, sigma in enumerate(config.env_sigmas):
        ax = axes[s]
        for name in agents:
            a = config.agents.index(name)
            mean, ci = mean_and_ci(results[a, s])          # (seeds, steps) -> (steps,)
            ax.plot(steps, mean, color=COLORS[name], label=NAMES[name])
            ax.fill_between(steps, mean - ci, mean + ci, color=COLORS[name], alpha=0.2, lw=0)
        ax.set_title(f"σ = {sigma}")
        ax.set_xlabel("Step")
    axes[0].set_ylabel("Cumulative regret")
    top_legend(fig, axes[0], ncol=len(agents))
    save(fig, filename)


# ---------------------------------------------------------------- figures
def fig_loss_curve():
    """Chapter 4: training and test loss of ad_mixed_v2, with the oracle floor."""
    history = json.load(open("models/ad_mixed_v2_repro/history.json"))
    epochs = [row["epoch"] + 1 for row in history]
    train = [row["train_loss"] for row in history]
    test = [row["test_loss"] for row in history]

    fig, ax = plt.subplots(figsize=(4.5, 3))
    ax.plot(epochs, train, color="C0", label="Train")
    ax.plot(epochs, test, color="C1", label="Test")
    ax.axhline(0.285, ls="--", color="k", label="Oracle floor (test set)")
    ax.set_ylim(0.27, 0.45)       # the first training point (0.69) is off the top on purpose
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-entropy loss")
    ax.legend(frameon=False)
    save(fig, "loss_curve.png")


def fig_sigma_grid_heatmap():
    """Chapter 3: final regret when the assumed σ differs from the true σ."""
    config, results = load_results("sigma_grid")             # (agents, sigmas, seeds, steps)
    rows = ["fixed_0.1", "fixed_0.5", "fixed_2.0"]            # oracle would repeat the diagonal
    grid = np.array([results[config.agents.index(r), :, :, -1].mean(axis=1) for r in rows])

    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    im = ax.imshow(grid, cmap="Blues", norm=LogNorm(vmin=5, vmax=70))
    labels = [str(s) for s in config.env_sigmas]
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(rows)), [r.split("_")[1] for r in rows])
    ax.set_xlabel("True noise level σ")
    ax.set_ylabel("Assumed noise level σ")
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            v = grid[i, j]
            ax.text(j, i, f"{v:.1f}", ha="center", va="center",
                    color="white" if v > 30 else "black",
                    fontweight="bold" if i == j else "normal")
    cb = fig.colorbar(im, ax=ax)
    cb.set_ticks([5, 10, 20, 40, 60], labels=["5", "10", "20", "40", "60"])
    cb.minorticks_off()
    cb.set_label("Mean final regret (log scale)")
    save(fig, "sigma_grid_heatmap.png")


def fig_regret_curves_baselines():
    """Chapter 6.1: regret curves of the baselines at each noise level."""
    config, results = load_results("baselines_per_sigma")
    agents = ["oracle", "shared_nig", "nig", "fixed_0.5"]       # random would squash the rest
    regret_curve_panels(config, results, agents, "regret_curves_baselines.png", (7.5, 2.6))


def fig_final_regret_vs_sigma():
    """Chapter 6.1: final regret against σ for every baseline (replaces the table)."""
    config, results = load_results("baselines_per_sigma")
    final = results[..., -1]                                  # (agents, sigmas, seeds)
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    for name in ["oracle", "shared_nig", "nig", "fixed_0.5"]:
        a = config.agents.index(name)
        mean, ci = mean_and_ci(final[a], axis=1)
        ax.errorbar(config.env_sigmas, mean, yerr=ci, marker="o", ms=4, capsize=3,
                    color=COLORS[name], label=NAMES[name])
    ax.set_xscale("log")
    ax.set_xticks(config.env_sigmas, [str(s) for s in config.env_sigmas])
    ax.minorticks_off()
    ax.set_xlabel("Noise level σ (log scale)")
    ax.set_ylabel("Final regret after 200 steps")
    ax.legend(frameon=False)
    save(fig, "final_regret_vs_sigma.png")


def fig_boxplot_high_noise():
    """Chapter 6.2: distribution of final regret at σ = 1 and 2 (shows the heavy tail)."""
    config, results = load_results("baselines_per_sigma")
    final = results[..., -1]
    agents = ["oracle", "shared_nig", "nig", "fixed_0.5"]
    fig, axes = plt.subplots(1, 2, figsize=(7, 3), layout="constrained")
    for ax, sigma in zip(axes, [1.0, 2.0]):
        s = config.env_sigmas.index(sigma)
        data = [final[config.agents.index(n), s] for n in agents]
        box = ax.boxplot(data, tick_labels=[NAMES[n] for n in agents], patch_artist=True,
                         medianprops={"color": "k"}, flierprops={"ms": 3, "alpha": 0.5})
        for patch, n in zip(box["boxes"], agents):
            patch.set_facecolor(COLORS[n])
            patch.set_alpha(0.5)
        means = [d.mean() for d in data]
        ax.scatter(range(1, len(agents) + 1), means, marker="D", s=18, color="k",
                   zorder=3, label="Mean")
        ax.set_title(f"σ = {sigma}")
        ax.tick_params(axis="x", rotation=20)
    axes[0].set_ylabel("Final regret after 200 steps")
    axes[0].legend(frameon=False, loc="upper left")
    save(fig, "boxplot_high_noise.png")


def fig_regret_curves_ad():
    """Chapter 6.4: AD against oracle and shared NIG at each noise level."""
    config, results = load_results("ad_v1_vs_v2_eval")
    agents = ["oracle", "shared_nig", "ad_mixed_v2"]   # v1 (regret ~36) would squash the rest
    regret_curve_panels(config, results, agents, "regret_curves_ad.png", (7, 2.6))


def fig_paired_difference_ad():
    """Chapter 6.4: paired difference in final regret from oracle (0 = matches oracle)."""
    config, results = load_results("ad_v1_vs_v2_eval")
    final = results[..., -1]
    oracle = final[config.agents.index("oracle")]
    x = np.arange(len(config.env_sigmas))
    fig, ax = plt.subplots(figsize=(4.5, 3))
    for i, name in enumerate(["shared_nig", "ad_mixed_v2"]):
        diff = final[config.agents.index(name)] - oracle      # same tasks, so pair them
        mean, ci = mean_and_ci(diff, axis=1)
        ax.errorbar(x + (i - 0.5) * 0.15, mean, yerr=ci, fmt="o", ms=4, capsize=3,
                    color=COLORS[name], label=NAMES[name])
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x, [f"σ = {s}" for s in config.env_sigmas])
    ax.set_ylabel("Final regret minus oracle's\n(paired, 95% CI)")
    ax.legend(frameon=False)
    save(fig, "paired_difference_ad.png")


def fig_h1_fixed05():
    """Chapter 6.4: the in-distribution check at σ = 0.5 (300 seeds)."""
    config, results = load_results("h1_fixed05")
    final = results[:, 0, :, -1]                              # only one σ
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    for i, name in enumerate(config.agents):
        mean, ci = mean_and_ci(final[i])
        ax.errorbar(i, mean, yerr=ci, fmt="o", ms=5, capsize=4, color=COLORS[name])
    ax.set_xticks(range(len(config.agents)), [NAMES[n] for n in config.agents])
    ax.tick_params(axis="x", rotation=15)
    ax.set_ylabel("Final regret (mean, 95% CI)")
    ax.set_title("σ = 0.5")
    save(fig, "h1_fixed05.png")


# ---------------------------------------------------------------- floor gap
def compute_floor_gap(model_path="models/ad_mixed_v2.pt", n_samples=1000):
    """Per-step cross-entropy of AD and of the oracle floor on test_oracle_1k.

    Same method as floor.py, but kept per step instead of averaged, so we can
    plot how the gap changes during a task. Cached after the first run.
    """
    if os.path.exists(FLOOR_CACHE):
        cached = np.load(FLOOR_CACHE)
        return cached["floor"], cached["ad"], cached["sigmas"]

    import torch
    from ad import ADModel, make_inputs
    from data import load_dataset
    from floor import counts_and_sums, posterior, oracle_probs

    data_config, actions, rewards, sigmas, means = load_dataset("test_oracle_1k")
    k, steps = data_config.k, data_config.steps

    # oracle floor, per task and per step
    rng = np.random.default_rng(0)
    floor = np.zeros((len(actions), steps))
    for i in range(len(actions)):
        N, R = counts_and_sums(actions[i], rewards[i], k)
        centre, std = posterior(N, R, sigmas[i])
        probs = oracle_probs(centre, std, rng, n_samples)
        chosen = np.maximum(probs[np.arange(steps), actions[i]], 1 / n_samples)
        floor[i] = -np.log(chosen)

    # AD loss, per task and per step
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = ADModel(k, max_len=steps).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    inputs, targets = make_inputs(actions, rewards, k)
    ad = np.zeros((len(actions), steps))
    with torch.no_grad():
        for start in range(0, len(actions), 100):
            x = torch.tensor(inputs[start:start + 100], dtype=torch.float32, device=device)
            y = torch.tensor(targets[start:start + 100], dtype=torch.long, device=device)
            logits = model(x)
            loss = torch.nn.functional.cross_entropy(logits.reshape(-1, k), y.reshape(-1),
                                                     reduction="none")
            ad[start:start + 100] = loss.reshape(-1, steps).cpu().numpy()

    os.makedirs(os.path.dirname(FLOOR_CACHE), exist_ok=True)
    np.savez(FLOOR_CACHE, floor=floor, ad=ad, sigmas=sigmas)
    print(f"floor {floor.mean():.4f}   AD {ad.mean():.4f}   gap {ad.mean() - floor.mean():.4f}")
    return floor, ad, sigmas


def fig_floor_gap_by_sigma(floor, ad, sigmas):
    """Chapter 6.3: AD loss next to the floor for low, medium and high σ."""
    labels, f_means, a_means = [], [], []
    for label, lo, hi in SIGMA_GROUPS:
        mask = (sigmas >= lo) & (sigmas < hi)
        labels.append(f"{label}\n{mask.sum()} tasks")
        f_means.append(floor[mask].mean())
        a_means.append(ad[mask].mean())
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(4.8, 3))
    ax.bar(x - 0.18, f_means, 0.36, color="0.7", label="Oracle floor")
    ax.bar(x + 0.18, a_means, 0.36, color=COLORS["ad_mixed_v2"], label="AD (mixed σ)")
    for i in range(len(x)):
        ax.text(x[i] + 0.18, a_means[i] + 0.01, f"+{a_means[i] - f_means[i]:.3f}",
                ha="center", fontsize=8)
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylabel("Cross-entropy per step")
    ax.legend(frameon=False)
    save(fig, "floor_gap_by_sigma.png")


def fig_floor_gap_by_step(floor, ad, sigmas, window=10):
    """Chapter 6.3: how far AD is above the floor at each step of a task."""
    steps = np.arange(1, floor.shape[1] + 1)
    kernel = np.ones(window) / window                 # moving average to smooth the noise
    fig, ax = plt.subplots(figsize=(4.8, 3))
    for (label, lo, hi), color in zip(SIGMA_GROUPS, ["C9", "C4", "C3"]):
        mask = (sigmas >= lo) & (sigmas < hi)
        gap = (ad[mask] - floor[mask]).mean(axis=0)
        smooth = np.convolve(gap, kernel, mode="valid")
        ax.plot(steps[window - 1:], smooth, color=color, label=label)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("Step")
    ax.set_ylabel(f"AD loss minus floor\n({window}-step moving average)")
    ax.legend(frameon=False)
    save(fig, "floor_gap_by_step.png")


# ---------------------------------------------------------------- main
if __name__ == "__main__":
    os.makedirs(FIG_DIR, exist_ok=True)
    fig_loss_curve()
    fig_sigma_grid_heatmap()
    fig_regret_curves_baselines()
    fig_final_regret_vs_sigma()
    fig_boxplot_high_noise()
    fig_regret_curves_ad()
    fig_paired_difference_ad()
    fig_h1_fixed05()
    floor, ad, sigmas = compute_floor_gap()          # slow the first time only
    fig_floor_gap_by_sigma(floor, ad, sigmas)
    fig_floor_gap_by_step(floor, ad, sigmas)
