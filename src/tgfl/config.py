"""Experiment configuration.

Every tunable value in the project lives here. Nothing downstream hard-codes a
constant, so an experiment is fully described by a `Config` instance plus the
arguments passed to `run_experiment`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Tuple


@dataclass
class Config:
    """Configuration for data preparation, training and experiment sweeps."""

    # --- paths ---------------------------------------------------------------
    root: str = "artifacts"
    """Directory holding cached artefacts (features, partition, runs, figures).

    On Colab this is typically set to a Google Drive path so that artefacts
    survive between sessions.
    """
    zip_name: str = "BDD100K.zip"

    # --- dataset construction (used only by scripts/prepare_data.py) ----------
    img_size: int = 128
    n_test: int = 1500
    """Frames held out as the global test set, drawn before any client is formed."""
    n_server: int = 300
    """Frames held out as the server reference set used by FLTrust and TAG."""
    max_per_client: int = 400
    """Cap on client size, so that one large domain cannot dominate."""
    min_domain: int = 100
    """Domains smaller than this are dropped rather than forming a degenerate client."""
    partition_seed: int = 0
    """Fixed so that every method is compared on an identical client split."""

    # --- federated training --------------------------------------------------
    rounds: int = 30
    local_epochs: int = 1
    lr: float = 0.005
    batch: int = 32
    hidden: int = 128
    dropout: float = 0.2
    class_weights: Tuple[float, float] = (1.0, 2.0)
    """Missing a pedestrian is treated as twice as costly as a false alarm."""

    # --- experiment sweeps ---------------------------------------------------
    seeds: Tuple[int, ...] = (0, 1, 2)
    mal_frac: float = 0.30
    report_last: int = 10
    """Results are averaged over the final N rounds rather than a best round.

    Under attack the global model oscillates; reporting the best round selects
    the round in which the attack happened to be least effective. A deployed
    server also has no clean test set with which to identify a best round.
    """

    # --- Trust-Gated Aggregation --------------------------------------------
    trust_beta: float = 0.7
    """Exponential moving average factor for client reputation."""
    trust_warmup: int = 5
    """Rounds during which all clients are trusted equally.

    Early in training the global model is near-random and update directions
    carry little information, so scoring on them would penalise clients on
    uninformative evidence.
    """
    trust_server_epochs: int = 3
    """Local epochs the server runs to obtain its reference direction.

    More than one because the reference set is small and a single epoch yields
    an unacceptably noisy direction.
    """

    # --- attack hyperparameters ---------------------------------------------
    shrink_factor: float = 0.05
    """Scale applied by the norm-suppression attack (Section 5.4 of the paper)."""
    stealth_alpha: float = 0.80
    """Poison fraction in the blended adaptive attack (Section 7.6)."""
    scale_factor: float = 10.0
    gaussian_sigma_mult: float = 3.0

    # --- derived paths -------------------------------------------------------
    @property
    def root_path(self) -> Path:
        return Path(self.root)

    @property
    def runs_dir(self) -> Path:
        return self.root_path / "runs"

    @property
    def figures_dir(self) -> Path:
        return self.root_path / "figures"

    def path(self, name: str) -> Path:
        return self.root_path / name

    @property
    def features_path(self) -> Path:
        return self.path("features.npz")

    @property
    def partition_path(self) -> Path:
        return self.path("partition.json")

    @property
    def index_path(self) -> Path:
        return self.path("index.csv")

    @property
    def images_path(self) -> Path:
        return self.path(f"images_{self.img_size}.npz")

    def ensure_dirs(self) -> "Config":
        for p in (self.root_path, self.runs_dir, self.figures_dir):
            p.mkdir(parents=True, exist_ok=True)
        return self

    def summary(self) -> str:
        keys = ["rounds", "local_epochs", "lr", "batch", "hidden",
                "class_weights", "seeds", "mal_frac", "report_last"]
        d = asdict(self)
        return " | ".join(f"{k}={d[k]}" for k in keys)


#: Default configuration used by the notebook and scripts.
cfg = Config()
