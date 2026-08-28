"""Figure generation.

All figures use a single style definition so that the set is visually
consistent, and every function returns the matplotlib figure so it can be
further customised or saved by the caller.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .analysis import metric_mean_std, separation_over_rounds
from .config import Config
from .data import Federation
from .runner import run_experiment

STYLE = {
    "fedavg":  dict(color="#888888", ls="--", marker="o"),
    "median":  dict(color="#4C9F70", ls="-",  marker="s"),
    "trimmed": dict(color="#3B7EA1", ls="-",  marker="^"),
    "krum":    dict(color="#C25E5E", ls=":",  marker="v"),
    "mkrum":   dict(color="#D89B4A", ls=":",  marker="D"),
    "fltrust": dict(color="#8B6BB1", ls="-.", marker="P"),
    "trust":   dict(color="#1A1A1A", ls="-",  marker="o", lw=2.2, ms=6),
}


def apply_style() -> None:
    """Set global matplotlib defaults used by every figure in the paper."""
    mpl.rcParams.update({
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "legend.fontsize": 8, "figure.dpi": 130, "savefig.dpi": 300,
        "savefig.bbox": "tight", "axes.grid": True, "grid.alpha": 0.25,
        "axes.spines.top": False, "axes.spines.right": False,
    })


def _save(fig, cfg: Config, name: Optional[str]):
    if name:
        cfg.figures_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(cfg.figures_dir / f"{name}.png")
    return fig


def plot_heterogeneity(stats: pd.DataFrame, global_rate: float,
                       cfg: Config, save: Optional[str] = "heterogeneity"):
    """Client sizes and per-client positive rate, coloured by natural domain."""
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.4))
    domains = sorted(stats.domain.unique())
    palette = ["#C25E5E", "#D89B4A", "#4C9F70", "#3B7EA1",
               "#8B6BB1", "#7A7A7A", "#B08968", "#5B8C85"]
    colours = {d: palette[i % len(palette)] for i, d in enumerate(domains)}

    ax[0].barh(range(len(stats)), stats.n, color=[colours[d] for d in stats.domain])
    ax[0].set_yticks(range(len(stats)))
    ax[0].set_yticklabels(stats.client, fontsize=6.5)
    ax[0].set_xlabel("samples")
    ax[0].set_title(f"Client sizes ({stats.n.max() / stats.n.min():.1f}x imbalance)")

    for d in domains:
        sub = stats[stats.domain == d]
        ax[1].scatter(sub.n, sub.positive_rate, color=colours[d], label=d, s=42, zorder=3)
    ax[1].axhline(global_rate, color="k", ls=":", lw=0.8)
    ax[1].set_xlabel("client size")
    ax[1].set_ylabel("P(person present)")
    ax[1].set_title("Label skew arises naturally from conditions")
    ax[1].legend(fontsize=6.5, frameon=False, ncol=2)

    fig.tight_layout()
    return _save(fig, cfg, save)


def plot_adversary_sweep(fed: Federation, cfg: Config, aggregators: Sequence[str],
                         fractions: Sequence[float], attack: str = "label_flip",
                         save: Optional[str] = "adversary_sweep"):
    """Robustness as the adversary share grows toward the Byzantine limit."""
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for agg in aggregators:
        means, stds = [], []
        for frac in fractions:
            m, s = metric_mean_std(fed, cfg, agg, attack, mal_frac=frac)
            means.append(m)
            stds.append(s)
        ax.errorbar([f * 100 for f in fractions], means, yerr=stds,
                    capsize=2.5, label=agg, **STYLE[agg])
    ax.axhline(0.5, color="k", ls=":", lw=0.8)
    ax.set_xlabel("malicious clients (%)")
    ax.set_ylabel("balanced accuracy")
    ax.set_title("Robustness as adversary share grows")
    ax.legend(loc="lower left", frameon=False)
    return _save(fig, cfg, save)


def plot_size_bias(bias: Dict, cfg: Config, save: Optional[str] = "krum_size_bias"):
    """The two correlations that establish the size-bias mechanism."""
    table = bias["table"]
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.2))

    ax[0].scatter(table.n, table.update_norm, color="#3B7EA1", s=34, zorder=3)
    ax[0].set_xlabel("client dataset size")
    ax[0].set_ylabel("update L2 norm")
    ax[0].set_title(f"Smaller clients produce smaller updates\n"
                    f"rho = {bias['rho_norm']:+.2f}, p = {bias['p_norm']:.3g}")

    ax[1].scatter(table.n, table.selected_total, color="#C25E5E", s=34, zorder=3)
    ax[1].set_xlabel("client dataset size")
    ax[1].set_ylabel("rounds selected by Krum")
    ax[1].set_title(f"Krum selects the smallest client\n"
                    f"rho = {bias['rho_selection_mean']:+.2f}")

    fig.tight_layout()
    return _save(fig, cfg, save)


def plot_signal_decay(fed: Federation, cfg: Config, attack: str = "label_flip",
                      save: Optional[str] = "signal_decay"):
    """Alignment separation over rounds, and the reputation that preserves it."""
    sep = separation_over_rounds(fed, cfg, attack=attack)
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.2))

    ax[0].plot(sep["round"], sep.alignment_honest, color="#4C9F70", label="honest")
    ax[0].plot(sep["round"], sep.alignment_malicious, color="#C25E5E", label="malicious")
    ax[0].axhline(0, color="k", lw=0.7, ls=":")
    ax[0].set_xlabel("round")
    ax[0].set_ylabel("cosine alignment with server")
    ax[0].set_title("The signal decays as the model converges")
    ax[0].legend(frameon=False)

    ax[1].plot(sep["round"], sep.reputation_honest, color="#4C9F70", label="honest")
    ax[1].plot(sep["round"], sep.reputation_malicious, color="#C25E5E", label="malicious")
    ax[1].axvline(cfg.trust_warmup, color="gray", lw=0.8, ls="--")
    ax[1].set_xlabel("round")
    ax[1].set_ylabel("reputation")
    ax[1].set_title("Reputation preserves the early decision")
    ax[1].legend(frameon=False)

    fig.tight_layout()
    return _save(fig, cfg, save)


def plot_cost_vs_robustness(summary: pd.DataFrame, cfg: Config,
                            save: Optional[str] = "cost_vs_robustness"):
    """Clean accuracy against worst case. Top right is best."""
    fig, ax = plt.subplots(figsize=(4.8, 3.8))
    for _, row in summary.iterrows():
        agg = row.aggregator
        ax.scatter(row.clean, row.worst_case, s=90, zorder=3,
                   color=STYLE[agg]["color"], edgecolor="white", linewidth=1.2)
        ax.annotate(agg, (row.clean, row.worst_case),
                    textcoords="offset points", xytext=(7, -3), fontsize=8)
    lim = [summary.worst_case.min() - 0.03, summary.clean.max() + 0.03]
    ax.plot(lim, lim, ls=":", color="gray", lw=0.9)
    ax.set_xlabel("clean balanced accuracy (no attacker)")
    ax.set_ylabel("worst-case balanced accuracy")
    ax.set_title("Top right is best: no clean cost, no worst-case loss")
    return _save(fig, cfg, save)


def plot_heatmap(table: pd.DataFrame, cfg: Config, vmin: float = 0.45,
                 vmax: float = 0.72, save: Optional[str] = "heatmap"):
    """Aggregators by attacks, as a colour-coded grid of balanced accuracy."""
    values = table.astype(float).values
    fig, ax = plt.subplots(figsize=(8.0, 3.6))
    im = ax.imshow(values, cmap="RdYlGn", vmin=vmin, vmax=vmax, aspect="auto")

    ax.set_xticks(range(len(table.columns)))
    ax.set_xticklabels(table.columns, rotation=32, ha="right")
    ax.set_yticks(range(len(table.index)))
    ax.set_yticklabels(table.index)

    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            ax.text(j, i, f"{values[i, j]:.3f}", ha="center", va="center",
                    fontsize=7.5, color="black" if values[i, j] > 0.55 else "white")

    ax.grid(False)
    fig.colorbar(im, ax=ax, label="balanced accuracy")
    ax.set_title("Balanced accuracy across aggregators and attacks")
    fig.tight_layout()
    return _save(fig, cfg, save)


def plot_convergence(fed: Federation, cfg: Config, aggregators: Sequence[str],
                     attacks: Sequence[str], seed: int = 0,
                     save: Optional[str] = "convergence"):
    """Learning curves under a selection of attacks."""
    fig, axes = plt.subplots(1, len(attacks), figsize=(3.5 * len(attacks), 3.2),
                             sharey=True)
    axes = np.atleast_1d(axes)
    for ax, atk in zip(axes, attacks):
        for agg in aggregators:
            hist = pd.DataFrame(run_experiment(fed, cfg, aggregator=agg,
                                               attack=atk, seed=seed)["history"])
            style = {k: v for k, v in STYLE[agg].items() if k != "marker"}
            ax.plot(hist["round"], hist.balanced_accuracy, label=agg, **style)
        ax.axhline(0.5, color="k", ls=":", lw=0.7)
        ax.set_title(atk)
        ax.set_xlabel("round")
    axes[0].set_ylabel("balanced accuracy")
    axes[0].legend(loc="lower right", frameon=False)
    fig.tight_layout()
    return _save(fig, cfg, save)


def plot_miss_rate(fed: Federation, cfg: Config, aggregators: Sequence[str],
                   attacks: Sequence[str], save: Optional[str] = "miss_rate"):
    """Pedestrian miss rate across attacks. Stability matters more than level."""
    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    for agg in aggregators:
        means = [metric_mean_std(fed, cfg, agg, atk, metric="miss_rate")[0]
                 for atk in attacks]
        ax.plot(range(len(attacks)), means, label=agg, **STYLE[agg])
    ax.set_xticks(range(len(attacks)))
    ax.set_xticklabels(attacks, rotation=25, ha="right")
    ax.set_ylabel("pedestrian miss rate")
    ax.set_title("A defence must be predictable, not only accurate")
    ax.legend(frameon=False, ncol=3, fontsize=7.5)
    fig.tight_layout()
    return _save(fig, cfg, save)
