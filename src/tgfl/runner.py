"""Experiment runner.

A single entry point, :func:`run_experiment`, executes one federated training
run and caches the result under a hash of its complete configuration. Repeating
an identical configuration returns the stored result rather than recomputing,
which makes the full experimental grid reproducible end to end and guarantees
that reported numbers are not affected by incidental interpreter state.
"""

from __future__ import annotations

import hashlib
import json
import time
from itertools import product
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set

import numpy as np
import pandas as pd
import torch

from .aggregators import AGGREGATORS
from .attacks import ATTACKS, DATA_ATTACKS
from .config import Config
from .data import Federation
from .models import evaluate, init_vector, local_train, set_seed


def _cache_key(cfg: Config, aggregator: str, attack: str, mal_frac: float,
               seed: int, rounds: int, extra: Dict) -> str:
    payload = json.dumps([
        aggregator, attack, round(mal_frac, 4), seed, rounds,
        cfg.local_epochs, cfg.lr, cfg.batch, cfg.hidden,
        list(cfg.class_weights), extra,
    ], sort_keys=True)
    return hashlib.md5(payload.encode()).hexdigest()[:12]


def select_malicious(names: Sequence[str], seed: int, mal_frac: float) -> Set[str]:
    """Choose compromised clients uniformly at random for a given seed."""
    n = int(round(mal_frac * len(names)))
    if n == 0:
        return set()
    rng = np.random.default_rng(1000 + seed)
    return set(rng.choice(list(names), n, replace=False))


def select_malicious_smallest(names: Sequence[str], sizes: Dict[str, int],
                              seed: int, mal_frac: float) -> Set[str]:
    """Targeted placement: compromise the smallest clients first.

    Matched on total poisoned sample count to the random baseline, so that the
    comparison isolates *placement* from *volume of data controlled*. See
    Section 5.5 of the paper, including the caveat that the match is
    approximate.
    """
    target = sum(sizes[k] for k in select_malicious(names, seed, mal_frac))
    chosen, total = [], 0
    for name in sorted(names, key=lambda k: sizes[k]):
        if total >= target:
            break
        chosen.append(name)
        total += sizes[name]
    return set(chosen)


def run_experiment(
    fed: Federation,
    cfg: Config,
    aggregator: str = "fedavg",
    attack: str = "none",
    mal_frac: Optional[float] = None,
    seed: int = 0,
    rounds: Optional[int] = None,
    force: bool = False,
    verbose: bool = False,
    extra: Optional[Dict] = None,
    malicious_selector: Optional[Callable] = None,
    **aggregator_kwargs,
) -> Dict:
    """Run one federated experiment, or load it from cache.

    Args:
        fed: The loaded federation.
        cfg: Experiment configuration.
        aggregator: Key into :data:`tgfl.aggregators.AGGREGATORS`.
        attack: Key into :data:`tgfl.attacks.ATTACKS`.
        mal_frac: Fraction of compromised clients. Forced to 0 when ``attack``
            is ``"none"``.
        seed: Training seed. Also determines which clients are compromised.
        rounds: Overrides ``cfg.rounds``.
        force: Recompute even if a cached result exists.
        verbose: Print per-round metrics.
        extra: Additional key material, so that variants which differ only in
            global state (for example an ablation label) do not collide.
        malicious_selector: Overrides random placement.
        **aggregator_kwargs: Forwarded to the aggregator constructor and
            included in the cache key.

    Returns:
        ``{"meta": ..., "history": [...], "log": {...}}``.
    """
    mal_frac = cfg.mal_frac if mal_frac is None else mal_frac
    if attack == "none":
        mal_frac = 0.0
    rounds = rounds or cfg.rounds
    extra = dict(extra or {})

    # Attack hyperparameters are global state; they must enter the cache key or
    # a sweep over them would silently return the same cached result each time.
    if attack == "stealth":
        extra["alpha"] = cfg.stealth_alpha
    if attack == "shrink":
        extra["shrink"] = cfg.shrink_factor

    key = _cache_key(cfg, aggregator, attack, mal_frac, seed, rounds,
                     {**extra, **aggregator_kwargs})
    path = cfg.runs_dir / f"{key}.json"
    if path.exists() and not force:
        return json.loads(path.read_text())

    set_seed(seed)
    agg = AGGREGATORS[aggregator](cfg, **aggregator_kwargs)
    agg.reset()

    selector = malicious_selector or (lambda: select_malicious(fed.names, seed, mal_frac))
    malicious = selector()
    family = ATTACKS[attack]["family"]
    attack_fn = ATTACKS[attack]["fn"]

    global_vec = init_vector(cfg, fed.feature_dim, seed)
    ctx = {
        "names": fed.names,
        "server_loader": fed.server_loader,
        "feature_dim": fed.feature_dim,
        "log": {},
        "round": 0,
    }
    history: List[Dict] = []

    for rnd in range(1, rounds + 1):
        ctx["round"] = rnd
        updates = []

        for name in fed.names:
            compromised = name in malicious
            loader = fed.client_loaders[name]

            if compromised and attack in DATA_ATTACKS:
                poisoned = local_train(global_vec, loader, cfg, fed.feature_dim,
                                       flip_labels=True)
                if attack == "shrink":
                    update = poisoned * cfg.shrink_factor
                elif attack == "stealth":
                    honest = local_train(global_vec, loader, cfg, fed.feature_dim)
                    a = cfg.stealth_alpha
                    update = a * poisoned + (1 - a) * honest
                else:
                    update = poisoned
            else:
                update = local_train(global_vec, loader, cfg, fed.feature_dim)
                if compromised and family == "update":
                    update = attack_fn(update, cfg)

            updates.append(update)

        V = torch.stack(updates)
        global_vec = agg(global_vec, V, [fed.sizes[n] for n in fed.names], ctx)

        metrics = evaluate(global_vec, fed.test_loader, cfg, fed.feature_dim)
        metrics["round"] = rnd
        history.append(metrics)

        if verbose:
            print(f"round {rnd:02d}  bal_acc={metrics['balanced_accuracy']:.3f}  "
                  f"f1={metrics['f1']:.3f}  miss={metrics['miss_rate']:.3f}  "
                  f"pos_rate={metrics['positive_rate']:.3f}")

    result = {
        "meta": {
            "aggregator": aggregator, "attack": attack, "mal_frac": mal_frac,
            "seed": seed, "rounds": rounds, "aggregator_kwargs": aggregator_kwargs,
            "extra": extra, "malicious": sorted(malicious), "key": key,
        },
        "history": history,
        "log": dict(ctx["log"]),
    }
    path.write_text(json.dumps(result))
    return result


def final_window(run: Dict, cfg: Config, last: Optional[int] = None) -> pd.Series:
    """Mean of each metric over the final ``last`` rounds."""
    window = run["history"][-(last or cfg.report_last):]
    return pd.DataFrame(window).mean(numeric_only=True)


def run_grid(
    fed: Federation,
    cfg: Config,
    aggregators: Iterable[str],
    attacks: Iterable[str],
    seeds: Optional[Iterable[int]] = None,
    force: bool = False,
) -> None:
    """Execute the full cross-product of aggregators, attacks and seeds.

    Cached runs are returned immediately, so interrupting and restarting this
    function costs nothing for work already completed.
    """
    seeds = list(seeds or cfg.seeds)
    todo = list(product(list(aggregators), list(attacks), seeds))
    start = time.time()

    for i, (agg, atk, seed) in enumerate(todo, 1):
        run_experiment(fed, cfg, aggregator=agg, attack=atk, seed=seed, force=force)
        if i % 10 == 0 or i == len(todo):
            elapsed = time.time() - start
            eta = elapsed / i * (len(todo) - i)
            print(f"  {i}/{len(todo)}   elapsed {elapsed:.0f}s   eta {eta:.0f}s")

    print(f"grid complete: {len(todo)} runs")
