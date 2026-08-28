"""Dataset loading and federation construction.

The expensive preparation steps (unzipping BDD100K, reading JPEGs, extracting
frozen ResNet-18 features) are performed once by ``scripts/prepare_data.py``.
This module loads the resulting artefacts and builds PyTorch data loaders.

The federation is constructed from *recorded physical conditions* rather than a
synthetic Dirichlet partition. Each client corresponds to a (weather,
time-of-day) domain observed in the dataset, so clients differ in both feature
distribution and label distribution without any artificial partitioning step.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from .config import Config

#: Weather annotations are merged into three groups. `foggy` appears on only
#: thirteen frames in the validation split, too few to support a client.
WEATHER_GROUPS = {
    "clear": "clear",
    "overcast": "overcast",
    "partly cloudy": "overcast",
    "rainy": "adverse",
    "snowy": "adverse",
    "foggy": "adverse",
}

TIME_OF_DAY_KEEP = {"daytime", "night", "dawn/dusk"}

#: Positive class: a frame is labelled 1 if it contains a person or a rider.
PERSON_CATEGORIES = {"person", "rider"}


@dataclass
class Federation:
    """A loaded federation: clients, held-out splits and their data loaders."""

    names: List[str]
    sizes: Dict[str, int]
    client_loaders: Dict[str, DataLoader]
    test_loader: DataLoader
    server_loader: DataLoader
    pooled_loader: DataLoader
    feature_dim: int

    def __len__(self) -> int:
        return len(self.names)

    def describe(self) -> str:
        s = np.array([self.sizes[n] for n in self.names])
        return (f"{len(self.names)} clients | sizes {s.min()}-{s.max()} "
                f"({s.max() / s.min():.1f}x imbalance) | feature dim {self.feature_dim}")


def load_federation(cfg: Config, device: str = "cpu") -> Federation:
    """Load cached features and the fixed partition into data loaders.

    Args:
        cfg: Experiment configuration.
        device: Unused for loader construction; tensors stay on CPU and are
            moved per batch, which is cheaper for a model of this size.

    Returns:
        A :class:`Federation` with one loader per client plus the held-out
        test, server-reference and pooled-centralised loaders.
    """
    if not cfg.features_path.exists():
        raise FileNotFoundError(
            f"{cfg.features_path} not found. Run scripts/prepare_data.py first."
        )

    blob = np.load(cfg.features_path)
    features = torch.tensor(blob["F"])
    labels = blob["y"]
    used = blob["used"]
    position = {int(ix): i for i, ix in enumerate(used)}

    # Standardise features once, globally. Per-client standardisation would leak
    # distributional information the server is not supposed to have.
    mu = features.mean(0, keepdim=True)
    sd = features.std(0, keepdim=True) + 1e-6
    features = (features - mu) / sd

    partition = json.loads(cfg.partition_path.read_text())
    client_index = partition["clients"]
    names = list(client_index)

    def make_loader(indices: Sequence[int], batch: int | None = None,
                    shuffle: bool = True) -> DataLoader:
        rows = [position[int(i)] for i in indices]
        dataset = TensorDataset(features[rows], torch.tensor(labels[rows]))
        return DataLoader(dataset, batch_size=batch or cfg.batch, shuffle=shuffle)

    pooled = [i for v in client_index.values() for i in v]

    return Federation(
        names=names,
        sizes={k: len(v) for k, v in client_index.items()},
        client_loaders={k: make_loader(v) for k, v in client_index.items()},
        test_loader=make_loader(partition["test_idx"], batch=1024, shuffle=False),
        server_loader=make_loader(partition["server_idx"], batch=1024, shuffle=False),
        pooled_loader=make_loader(pooled),
        feature_dim=features.shape[1],
    )


def client_statistics(cfg: Config, index) -> "np.ndarray":
    """Return a table of client size and positive rate, for Table 2 / Figure 1.

    Args:
        cfg: Experiment configuration.
        index: The ``index.csv`` DataFrame produced by ``prepare_data.py``.
    """
    import pandas as pd

    partition = json.loads(cfg.partition_path.read_text())
    rows = []
    for name, idx in partition["clients"].items():
        sub = index.loc[idx]
        rows.append({
            "client": name,
            "domain": name.rsplit("_", 1)[0],
            "n": len(idx),
            "positive_rate": round(float(sub.has_person.mean()), 3),
        })
    return pd.DataFrame(rows).sort_values("n").reset_index(drop=True)
