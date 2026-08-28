"""Poisoning attacks.

Attacks are grouped by the stage at which corruption is introduced:

``data``
    The client trains honestly on corrupted data. The resulting update is
    structurally ordinary and only its direction is wrong.
``update``
    The honest update is transformed after local training.

Two attacks are introduced in this work and are derived from measured properties
of the defences rather than taken from a generic catalogue, following the
adaptive-evaluation standard of Fang et al. (2020):

``shrink``
    A label-flipped update scaled down so that it has the smallest norm in the
    round. Because distance-based selection favours small-norm updates
    (Section 5.2), this makes selection by Krum effectively guaranteed.
``stealth``
    A convex blend of the poisoned and honest update, parameterised by alpha.
    Sweeping alpha traces the trade-off between damage and detectability.
"""

from __future__ import annotations

from typing import Callable, Dict

import torch

from .config import Config

#: Registry mapping attack name to ``{"family": str, "fn": callable | None}``.
#: Entries with family ``"data"`` have ``fn is None``; they are handled inside
#: the runner because they change how local training is performed.
ATTACKS: Dict[str, Dict] = {}


def register(name: str, family: str) -> Callable:
    """Decorator registering an attack under ``name``."""
    def decorator(fn):
        ATTACKS[name] = {"family": family, "fn": fn if family == "update" else None}
        return fn
    return decorator


@register("none", "update")
def no_attack(update: torch.Tensor, cfg: Config) -> torch.Tensor:
    """Identity. Used so that the clean case flows through the same code path."""
    return update


@register("label_flip", "data")
def label_flip(*_args, **_kwargs) -> None:
    """Client trains on inverted labels. Handled in the runner."""
    return None


@register("sign_flip", "update")
def sign_flip(update: torch.Tensor, cfg: Config) -> torch.Tensor:
    """Negate the honest update."""
    return -update


@register("gaussian", "update")
def gaussian(update: torch.Tensor, cfg: Config) -> torch.Tensor:
    """Replace the update with noise scaled to the honest update's spread."""
    sigma = update.std() * cfg.gaussian_sigma_mult + 1e-9
    return torch.randn_like(update) * sigma


@register("scale", "update")
def scale(update: torch.Tensor, cfg: Config) -> torch.Tensor:
    """Model-replacement style magnitude attack."""
    return cfg.scale_factor * update


@register("shrink", "data")
def shrink(*_args, **_kwargs) -> None:
    """Label flip combined with norm suppression. Handled in the runner.

    Introduced in this work. Exploits the size bias measured in Section 5.2:
    since Krum selects the smallest-norm update, an adversary can guarantee its
    own selection by shrinking. The attack is harmless against plain FedAvg,
    which dilutes a 0.05-scaled update to irrelevance, so it damages only the
    *defended* system.
    """
    return None


@register("stealth", "data")
def stealth(*_args, **_kwargs) -> None:
    """Blend of poisoned and honest directions. Handled in the runner.

    Introduced in this work as an adaptive attack against alignment-based
    gating. Sweeping ``cfg.stealth_alpha`` from 0 to 1 traces the trade-off
    between the damage the attack causes and how far it is misaligned with the
    server reference, and therefore how visible it is.
    """
    return None


#: Attacks that require altering local training rather than the update.
DATA_ATTACKS = {"label_flip", "shrink", "stealth"}
