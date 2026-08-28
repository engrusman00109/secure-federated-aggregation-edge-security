"""Trust-Gated Aggregation for robust federated perception.

A reference implementation accompanying the paper *Trust as a Gate, Not a
Weight: Robust Federated Aggregation for Safety-Critical Perception under
Natural Heterogeneity*.

Typical use::

    from tgfl import Config, load_federation, run_grid, results_table

    cfg = Config(root="artifacts").ensure_dirs()
    fed = load_federation(cfg)
    run_grid(fed, cfg, ["fedavg", "krum", "trust"], ["none", "label_flip"])
    print(results_table(fed, cfg, ["fedavg", "krum", "trust"], ["none", "label_flip"]))
"""

from .config import Config, cfg
from .data import Federation, load_federation, client_statistics
from .models import DEVICE, build_model, evaluate, init_vector, local_train, set_seed
from .attacks import ATTACKS, DATA_ATTACKS
from .aggregators import (AGGREGATORS, Aggregator, FedAvg, CoordinateMedian,
                          TrimmedMean, Krum, FLTrust, TrustGated)
from .runner import (run_experiment, run_grid, final_window,
                     select_malicious, select_malicious_smallest)
from .analysis import (results_table, robustness_summary, adversary_sweep,
                       ablation_table, krum_size_bias, separation_over_rounds,
                       reputation_table, metric_mean_std)

__version__ = "1.0.0"
__author__ = "Ahsan Tariq, Usman Akram"

__all__ = [
    "Config", "cfg", "Federation", "load_federation", "client_statistics",
    "DEVICE", "build_model", "evaluate", "init_vector", "local_train", "set_seed",
    "ATTACKS", "DATA_ATTACKS", "AGGREGATORS", "Aggregator", "FedAvg",
    "CoordinateMedian", "TrimmedMean", "Krum", "FLTrust", "TrustGated",
    "run_experiment", "run_grid", "final_window", "select_malicious",
    "select_malicious_smallest", "results_table", "robustness_summary",
    "adversary_sweep", "ablation_table", "krum_size_bias",
    "separation_over_rounds", "reputation_table", "metric_mean_std",
]
