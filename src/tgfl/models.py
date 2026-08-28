"""Model definition, local training and evaluation.

Design note: a client update is represented as a single **flat vector**, not as
a ``state_dict``. Every aggregation rule then reduces to a tensor operation over
a matrix ``V`` of shape ``[n_clients, d]``, which is why the aggregators in
:mod:`tgfl.aggregators` are two or three lines each.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils import parameters_to_vector, vector_to_parameters
from torch.utils.data import DataLoader

from .config import Config

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed: int) -> None:
    """Seed numpy and torch, including CUDA if available."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model(cfg: Config, feature_dim: int) -> nn.Module:
    """Classifier head trained on top of frozen ResNet-18 features.

    The backbone is frozen and its features are cached, so federated training
    operates only on this head. See Section 4.2 of the paper for the rationale
    and the limitation it implies.
    """
    return nn.Sequential(
        nn.Linear(feature_dim, cfg.hidden),
        nn.ReLU(),
        nn.Dropout(cfg.dropout),
        nn.Linear(cfg.hidden, 2),
    ).to(DEVICE)


def init_vector(cfg: Config, feature_dim: int, seed: int = 0) -> torch.Tensor:
    """Return freshly initialised parameters as a flat vector."""
    set_seed(seed)
    return parameters_to_vector(build_model(cfg, feature_dim).parameters()).detach().clone()


def model_from_vector(vec: torch.Tensor, cfg: Config, feature_dim: int) -> nn.Module:
    """Materialise a model whose parameters are a *copy* of ``vec``.

    The ``.detach().clone()`` is essential. ``vector_to_parameters`` makes the
    model parameters a view onto the supplied tensor, so without cloning the
    optimiser would mutate the caller's global vector in place. Every computed
    update would then be exactly zero, and because no error is raised, every
    aggregation rule would silently produce identical results.
    """
    model = build_model(cfg, feature_dim)
    vector_to_parameters(vec.detach().clone().to(DEVICE), model.parameters())
    return model


def local_train(
    global_vec: torch.Tensor,
    loader: DataLoader,
    cfg: Config,
    feature_dim: int,
    flip_labels: bool = False,
    epochs: Optional[int] = None,
    lr: Optional[float] = None,
) -> torch.Tensor:
    """Run local SGD from ``global_vec`` and return the update as a flat vector.

    Args:
        global_vec: Current global parameters.
        loader: The client's data loader.
        cfg: Experiment configuration.
        feature_dim: Input dimensionality of the classifier head.
        flip_labels: If True, train honestly on inverted labels. This implements
            the label-flipping attack: the resulting update has an ordinary norm
            and ordinary per-coordinate statistics because it was produced by
            genuine optimisation. Only its direction is wrong, which makes it the
            hard case for any defence that filters on magnitude.
        epochs: Overrides ``cfg.local_epochs``.
        lr: Overrides ``cfg.lr``.

    Returns:
        ``w_local - w_global`` as a flat tensor.
    """
    model = model_from_vector(global_vec, cfg, feature_dim)
    model.train()

    optimiser = torch.optim.SGD(model.parameters(), lr=lr or cfg.lr, momentum=0.9)
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(cfg.class_weights, dtype=torch.float32).to(DEVICE)
    )

    for _ in range(epochs or cfg.local_epochs):
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            if flip_labels:
                yb = 1 - yb
            optimiser.zero_grad()
            criterion(model(xb), yb).backward()
            optimiser.step()

    trained = parameters_to_vector(model.parameters()).detach()
    return (trained - global_vec.to(DEVICE)).clone()


@torch.no_grad()
def evaluate(
    vec: torch.Tensor,
    loader: DataLoader,
    cfg: Config,
    feature_dim: int,
) -> Dict[str, float]:
    """Evaluate a parameter vector and return the full metric set.

    ``balanced_accuracy`` is the primary metric: plain accuracy is degenerate at
    this base rate, since always predicting the negative class scores 0.660
    without learning anything.

    ``positive_rate`` is a collapse indicator and must be read alongside
    ``miss_rate``. A poisoned model that predicts the positive class for every
    frame attains a miss rate of zero while being useless, so a recall-based
    safety metric cannot be interpreted on its own.
    """
    model = model_from_vector(vec, cfg, feature_dim)
    model.eval()

    tp = fp = fn = tn = 0
    for xb, yb in loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        pred = model(xb).argmax(1)
        tp += int(((pred == 1) & (yb == 1)).sum())
        fp += int(((pred == 1) & (yb == 0)).sum())
        fn += int(((pred == 0) & (yb == 1)).sum())
        tn += int(((pred == 0) & (yb == 0)).sum())

    total = tp + fp + fn + tn
    recall = tp / (tp + fn + 1e-9)
    specificity = tn / (tn + fp + 1e-9)
    precision = tp / (tp + fp + 1e-9)

    return {
        "accuracy": (tp + tn) / total,
        "balanced_accuracy": (recall + specificity) / 2,
        "f1": 2 * precision * recall / (precision + recall + 1e-9),
        "precision": precision,
        "recall": recall,
        "miss_rate": 1 - recall,
        "false_alarm_rate": 1 - specificity,
        "positive_rate": (tp + fp) / total,
    }
