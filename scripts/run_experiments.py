"""Reproduce the full experimental grid and print every table in the paper.

Usage::

    python scripts/run_experiments.py --root artifacts
    python scripts/run_experiments.py --root artifacts --quick   # 1 seed, 10 rounds

Runs are cached by configuration hash, so this script can be interrupted and
restarted without repeating completed work.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tgfl import (Config, load_federation, run_grid, results_table,  # noqa: E402
                  robustness_summary, adversary_sweep, ablation_table,
                  krum_size_bias, separation_over_rounds, reputation_table,
                  metric_mean_std, run_experiment, select_malicious_smallest)

AGGREGATORS = ["fedavg", "median", "trimmed", "krum", "mkrum", "fltrust", "trust"]
ATTACKS = ["none", "label_flip", "sign_flip", "gaussian", "scale", "shrink", "stealth"]
SWEEP_AGGREGATORS = ["fedavg", "median", "trimmed", "fltrust", "trust"]
ADVERSARY_FRACTIONS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.45]


def banner(text: str) -> None:
    print("\n" + "=" * 78 + f"\n{text}\n" + "=" * 78)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", default="artifacts")
    parser.add_argument("--quick", action="store_true",
                        help="single seed and 10 rounds, for a fast smoke test")
    parser.add_argument("--skip-grid", action="store_true",
                        help="only print tables from already cached runs")
    args = parser.parse_args()

    cfg = Config(root=args.root).ensure_dirs()
    if args.quick:
        cfg.seeds = (0,)
        cfg.rounds = 10

    fed = load_federation(cfg)
    print(fed.describe())
    print(cfg.summary())

    if not args.skip_grid:
        banner("Running experiment grid")
        run_grid(fed, cfg, AGGREGATORS, ATTACKS)

    banner(f"Table: balanced accuracy (adversary fraction {cfg.mal_frac})")
    table = results_table(fed, cfg, AGGREGATORS, ATTACKS)
    print(table.to_string())
    table.to_csv(cfg.path("table_balanced_accuracy.csv"))

    banner("Table: pedestrian miss rate")
    miss = results_table(fed, cfg, AGGREGATORS, ATTACKS, metric="miss_rate")
    print(miss.to_string())
    miss.to_csv(cfg.path("table_miss_rate.csv"))

    banner("Table: clean cost against worst case")
    summary = robustness_summary(fed, cfg, AGGREGATORS, ATTACKS)
    print(summary.to_string(index=False))
    summary.to_csv(cfg.path("table_robustness.csv"), index=False)

    banner("Table: adversary fraction sweep (label flipping)")
    for frac in ADVERSARY_FRACTIONS:
        for agg in SWEEP_AGGREGATORS:
            for seed in cfg.seeds:
                run_experiment(fed, cfg, aggregator=agg, attack="label_flip",
                               mal_frac=frac, seed=seed)
    sweep = adversary_sweep(fed, cfg, SWEEP_AGGREGATORS, ADVERSARY_FRACTIONS)
    print(sweep.to_string())
    sweep.to_csv(cfg.path("table_adversary_sweep.csv"))

    banner("Table: component ablation")
    ablation = ablation_table(fed, cfg, ["none", "label_flip", "scale", "stealth"])
    print(ablation.to_string())
    ablation.to_csv(cfg.path("table_ablation.csv"))

    banner("Analysis: Krum size bias")
    bias = krum_size_bias(fed, cfg)
    for seed, rho, p in bias["rho_selection_per_seed"]:
        print(f"  seed {seed}: rho(size, selections) = {rho:+.3f}, p = {p:.4g}")
    print(f"  rho(size, update norm)   = {bias['rho_norm']:+.3f}, "
          f"p = {bias['p_norm']:.4g}")
    print(f"  never selected           = {bias['clients_never_selected']}/{len(fed)} "
          f"clients, {bias['data_excluded_fraction']:.0%} of all training data")
    bias["table"].to_csv(cfg.path("krum_size_bias.csv"), index=False)

    banner("Analysis: targeted adversary placement")
    rows = []
    for agg in AGGREGATORS:
        random_score, _ = metric_mean_std(fed, cfg, agg, "label_flip")
        targeted = []
        for seed in cfg.seeds:
            run = run_experiment(
                fed, cfg, aggregator=agg, attack="label_flip", seed=seed,
                extra={"placement": "smallest_matched"},
                malicious_selector=lambda s=seed: select_malicious_smallest(
                    fed.names, fed.sizes, s, cfg.mal_frac),
            )
            targeted.append(pd.DataFrame(
                run["history"][-cfg.report_last:]).balanced_accuracy.mean())
        rows.append({"aggregator": agg,
                     "random": round(random_score, 3),
                     "targeted": round(float(sum(targeted) / len(targeted)), 3)})
    placement = pd.DataFrame(rows)
    placement["change"] = (placement.targeted - placement["random"]).round(3)
    print(placement.to_string(index=False))
    placement.to_csv(cfg.path("table_placement.csv"), index=False)

    banner("Analysis: alignment signal decay")
    separation = separation_over_rounds(fed, cfg)
    print(separation.to_string(index=False))
    separation.to_csv(cfg.path("separation_over_rounds.csv"), index=False)

    banner("Analysis: final reputation per client")
    reputation = reputation_table(fed, cfg)
    print(reputation.to_string(index=False))
    reputation.to_csv(cfg.path("trust_reputation.csv"), index=False)

    print(f"\nAll tables written to {cfg.root_path}/")


if __name__ == "__main__":
    main()
