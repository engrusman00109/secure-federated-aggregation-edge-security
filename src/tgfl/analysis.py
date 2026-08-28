"""Result tables, statistical analysis and figures.

Every function here reads cached runs through :func:`tgfl.runner.run_experiment`
and therefore recomputes nothing once the grid has been executed.
"""

from __future__ import annotations

from collections import Counter
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd
import torch

from .config import Config
from .data import Federation
from .models import init_vector, local_train
from .runner import final_window, run_experiment

# --------------------------------------------------------------------------- #
# Tables
# --------------------------------------------------------------------------- #


def metric_mean_std(fed: Federation, cfg: Config, aggregator: str, attack: str,
                    metric: str = "balanced_accuracy",
                    seeds: Optional[Iterable[int]] = None, **kwargs):
    """Return ``(mean, std)`` of a metric across seeds over the final window."""
    values = [final_window(run_experiment(fed, cfg, aggregator=aggregator,
                                          attack=attack, seed=s, **kwargs), cfg)[metric]
              for s in (seeds or cfg.seeds)]
    return float(np.mean(values)), float(np.std(values))


def results_table(fed: Federation, cfg: Config, aggregators: Sequence[str],
                  attacks: Sequence[str], metric: str = "balanced_accuracy",
                  seeds: Optional[Iterable[int]] = None,
                  with_std: bool = True) -> pd.DataFrame:
    """Aggregators by attacks, as mean (and standard deviation) across seeds."""
    rows = []
    for agg in aggregators:
        row = {"aggregator": agg}
        for atk in attacks:
            mean, std = metric_mean_std(fed, cfg, agg, atk, metric, seeds)
            row[atk] = f"{mean:.3f} +/- {std:.3f}" if with_std else round(mean, 3)
        rows.append(row)
    return pd.DataFrame(rows).set_index("aggregator")


def robustness_summary(fed: Federation, cfg: Config, aggregators: Sequence[str],
                       attacks: Sequence[str], metric: str = "balanced_accuracy",
                       seeds: Optional[Iterable[int]] = None) -> pd.DataFrame:
    """Clean performance against worst case, the headline comparison.

    An operator chooses an aggregator by trading a certain, continuous clean
    cost against a contingent robustness benefit, so both must be reported
    together.
    """
    attack_only = [a for a in attacks if a != "none"]
    rows = []
    for agg in aggregators:
        clean, _ = metric_mean_std(fed, cfg, agg, "none", metric, seeds)
        per_attack = {a: metric_mean_std(fed, cfg, agg, a, metric, seeds)[0]
                      for a in attack_only}
        worst_attack = min(per_attack, key=per_attack.get)
        rows.append({
            "aggregator": agg,
            "clean": round(clean, 3),
            "worst_case": round(per_attack[worst_attack], 3),
            "worst_attack": worst_attack,
            "gap": round(clean - per_attack[worst_attack], 3),
        })
    return pd.DataFrame(rows).sort_values("worst_case", ascending=False).reset_index(drop=True)


def adversary_sweep(fed: Federation, cfg: Config, aggregators: Sequence[str],
                    fractions: Sequence[float], attack: str = "label_flip",
                    metric: str = "balanced_accuracy") -> pd.DataFrame:
    """Performance as the fraction of compromised clients increases."""
    rows = []
    for frac in fractions:
        row = {"mal_frac": frac}
        for agg in aggregators:
            mean, _ = metric_mean_std(fed, cfg, agg, attack, metric, mal_frac=frac)
            row[agg] = round(mean, 3)
        rows.append(row)
    return pd.DataFrame(rows).set_index("mal_frac")


def ablation_table(fed: Federation, cfg: Config, attacks: Sequence[str],
                   metric: str = "balanced_accuracy") -> pd.DataFrame:
    """Contribution of each component of the proposed method."""
    variants = [
        ({}, "full"),
        ({"use_gate": False}, "no trust gate"),
        ({"use_clip": False}, "no norm clipping"),
        ({"use_gate": False, "use_clip": False}, "neither"),
        ({"beta": 0.0}, "no reputation memory"),
        ({"use_consistency": True}, "with temporal consistency"),
    ]
    rows = []
    for kwargs, label in variants:
        row = {"variant": label}
        for atk in attacks:
            mean, std = metric_mean_std(fed, cfg, "trust", atk, metric,
                                        extra={"ablation": label}, **kwargs)
            row[atk] = f"{mean:.3f} +/- {std:.3f}"
        rows.append(row)
    return pd.DataFrame(rows).set_index("variant")


# --------------------------------------------------------------------------- #
# Size-bias analysis
# --------------------------------------------------------------------------- #


def krum_size_bias(fed: Federation, cfg: Config,
                   seeds: Optional[Iterable[int]] = None) -> Dict:
    """Measure the interaction between client size and Krum selection.

    Returns a table of client size, update norm and selection count, together
    with the two Spearman correlations that establish the mechanism:

    - client size to update norm, because fewer local steps produce a shorter
      parameter delta;
    - client size to selection frequency, because a shorter vector lies closer
      to every other vector and therefore minimises Krum's distance score.
    """
    from scipy.stats import spearmanr

    seeds = list(seeds or cfg.seeds)
    table = pd.DataFrame({"client": fed.names,
                          "n": [fed.sizes[n] for n in fed.names]})

    correlations = []
    for seed in seeds:
        run = run_experiment(fed, cfg, aggregator="krum", attack="none", seed=seed)
        counts = Counter(name for step in run["log"].get("selected", []) for name in step)
        table[f"selected_seed{seed}"] = table.client.map(lambda k: counts.get(k, 0))
        rho, p = spearmanr(table.n, table[f"selected_seed{seed}"])
        correlations.append((seed, float(rho), float(p)))

    table["selected_total"] = table[[f"selected_seed{s}" for s in seeds]].sum(axis=1)

    # Update norms measured from a common initialisation.
    base = init_vector(cfg, fed.feature_dim, 0)
    table["update_norm"] = table.client.map({
        name: float(local_train(base, fed.client_loaders[name], cfg, fed.feature_dim).norm())
        for name in fed.names
    })
    rho_norm, p_norm = spearmanr(table.n, table.update_norm)

    never = table[table.selected_total == 0]
    table = table.sort_values("n").reset_index(drop=True)

    return {
        "table": table,
        "rho_selection_per_seed": correlations,
        "rho_selection_mean": float(np.mean([c[1] for c in correlations])),
        "rho_norm": float(rho_norm),
        "p_norm": float(p_norm),
        "clients_never_selected": int(len(never)),
        "data_excluded_fraction": float(never.n.sum() / table.n.sum()),
    }


def separation_over_rounds(fed: Federation, cfg: Config, attack: str = "label_flip",
                           seed: int = 0) -> pd.DataFrame:
    """Track how the alignment signal separates honest from malicious clients.

    The gap narrows sharply as the global model converges, which is why the
    proposed method scores on relative standing rather than an absolute cosine
    threshold, and why it accumulates reputation rather than deciding afresh
    each round.
    """
    run = run_experiment(fed, cfg, aggregator="trust", attack=attack, seed=seed)
    malicious = set(run["meta"]["malicious"])

    alignment = pd.DataFrame(run["log"]["alignment"])
    reputation = pd.DataFrame(run["log"]["reputation"])

    honest_cols = [c for c in alignment.columns if c not in malicious]
    mal_cols = [c for c in alignment.columns if c in malicious]

    out = pd.DataFrame({
        "round": range(1, len(alignment) + 1),
        "alignment_honest": alignment[honest_cols].mean(axis=1).round(3),
        "alignment_malicious": alignment[mal_cols].mean(axis=1).round(3),
        "reputation_honest": reputation[honest_cols].mean(axis=1).round(4),
        "reputation_malicious": reputation[mal_cols].mean(axis=1).round(4),
    })
    out["alignment_gap"] = (out.alignment_honest - out.alignment_malicious).round(3)
    return out


def reputation_table(fed: Federation, cfg: Config, attack: str = "label_flip",
                     seed: int = 0) -> pd.DataFrame:
    """Final-round reputation per client, with malicious clients marked.

    Two properties are checked: that compromised clients occupy the lowest
    positions, and that the smallest honest client is *not* among them, since
    penalising honest outliers is the failure mode the method exists to avoid.
    """
    run = run_experiment(fed, cfg, aggregator="trust", attack=attack, seed=seed)
    malicious = set(run["meta"]["malicious"])
    reputation = run["log"]["reputation"][-1]
    alignment = run["log"]["alignment"][-1]

    return pd.DataFrame({
        "client": fed.names,
        "n": [fed.sizes[n] for n in fed.names],
        "malicious": [n in malicious for n in fed.names],
        "alignment": [alignment[n] for n in fed.names],
        "reputation": [reputation[n] for n in fed.names],
    }).sort_values("reputation").reset_index(drop=True)
