"""Aggregation rules.

Every aggregator receives the current global vector, a matrix ``V`` of shape
``[n_clients, d]`` containing the client updates, the client sample counts, and
a context dictionary, and returns the new global vector.

Stateful aggregators implement :meth:`Aggregator.reset`, which the runner calls
before every run. This removes a class of bug in which reputation state leaks
between experiments and silently changes results.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Sequence

import numpy as np
import torch

from .config import Config
from .models import local_train

EPS = 1e-12


def _normalise(weights: np.ndarray) -> np.ndarray:
    weights = np.asarray(weights, dtype=np.float64)
    return weights / (weights.sum() + EPS)


class Aggregator:
    """Base class. Subclasses implement :meth:`__call__`."""

    name = "base"

    def __init__(self, cfg: Config, **kwargs: Any) -> None:
        self.cfg = cfg

    def reset(self) -> None:
        """Clear any state carried between rounds. Called before every run."""

    def __call__(self, global_vec: torch.Tensor, V: torch.Tensor,
                 sizes: Sequence[int], ctx: Dict) -> torch.Tensor:
        raise NotImplementedError

    def __repr__(self) -> str:
        return f"<{self.name}>"


class FedAvg(Aggregator):
    """Sample-count weighted mean (McMahan et al., 2017). The undefended baseline."""

    name = "fedavg"

    def __call__(self, global_vec, V, sizes, ctx):
        w = torch.tensor(_normalise(sizes), dtype=V.dtype, device=V.device)
        return global_vec + (w[:, None] * V).sum(0)


class CoordinateMedian(Aggregator):
    """Per-parameter median (Yin et al., 2018)."""

    name = "median"

    def __call__(self, global_vec, V, sizes, ctx):
        return global_vec + V.median(dim=0).values


class TrimmedMean(Aggregator):
    """Per-parameter mean after discarding the extreme values (Yin et al., 2018)."""

    name = "trimmed"

    def __init__(self, cfg: Config, beta: float = 0.2, **kwargs):
        super().__init__(cfg)
        self.beta = beta

    def __call__(self, global_vec, V, sizes, ctx):
        n = V.shape[0]
        t = int(self.beta * n)
        ordered, _ = torch.sort(V, dim=0)
        return global_vec + ordered[t:n - t].mean(0)


class Krum(Aggregator):
    """Krum and Multi-Krum (Blanchard et al., 2017).

    Selects the update minimising the summed squared distance to its
    ``n - f - 2`` nearest neighbours. ``m > 1`` gives Multi-Krum, which averages
    the ``m`` best-scoring updates.

    The selected client names are recorded in ``ctx["log"]["selected"]``, which
    is what the size-bias analysis in :mod:`tgfl.analysis` consumes.
    """

    name = "krum"

    def __init__(self, cfg: Config, n_malicious: int | None = None, m: int = 1, **kwargs):
        super().__init__(cfg)
        self.n_malicious = n_malicious
        self.m = m

    def __call__(self, global_vec, V, sizes, ctx):
        n = V.shape[0]
        f = self.n_malicious if self.n_malicious is not None else max(1, int(0.2 * n))
        k = max(1, n - f - 2)

        distances = torch.cdist(V, V) ** 2
        # Skip the self-distance at index 0 after sorting.
        scores = torch.stack([torch.sort(distances[i]).values[1:k + 1].sum()
                              for i in range(n)])
        selected = torch.argsort(scores)[:self.m]

        ctx["log"].setdefault("selected", []).append(
            [ctx["names"][int(i)] for i in selected]
        )
        return global_vec + V[selected].mean(0)


class FLTrust(Aggregator):
    """FLTrust (Cao et al., 2021).

    Scores clients by ReLU cosine similarity to a server-computed update, clips
    every client update to the server's norm, and aggregates with weights equal
    to the trust scores. Sample-count weighting is discarded, which is the
    source of its persistent clean-accuracy cost.
    """

    name = "fltrust"

    def __call__(self, global_vec, V, sizes, ctx):
        server_update = local_train(
            global_vec, ctx["server_loader"], self.cfg, ctx["feature_dim"],
            epochs=self.cfg.trust_server_epochs,
        )
        server_norm = server_update.norm() + EPS
        server_dir = server_update / server_norm

        norms = V.norm(dim=1, keepdim=True) + EPS
        trust = torch.clamp((V / norms) @ server_dir, min=0)
        if trust.sum() <= 0:
            return global_vec

        clipped = V * (server_norm / norms)
        ctx["log"].setdefault("fltrust_score", []).append(trust.tolist())
        return global_vec + (trust[:, None] * clipped).sum(0) / trust.sum()


class TrustGated(Aggregator):
    """Trust-Gated Aggregation (this work).

    Trust *gates* the standard aggregation rather than replacing it. The final
    weight is the ordinary sample-count weight multiplied by a trust value in
    [0, 1], so an honest client, including a small and unusual one, keeps its
    normal FedAvg influence while a misaligned client is gated toward zero.

    Three properties, each addressing a measured failure mode:

    1. **Size invariance.** Scores are computed on unit-length directions, so a
       client with less data is not automatically the most central one. This is
       the bias that makes Krum collapse (Section 5.2).
    2. **Relative standing.** Absolute alignment decays for every client as the
       model converges (Section 8.2.3), so a fixed cosine threshold is
       meaningless across rounds. Scores use position within the round's
       distribution, estimated with the median and median absolute deviation.
    3. **Gating rather than replacement.** Sample-count weighting is retained,
       so clean-data behaviour is identical to FedAvg by construction.

    Args:
        use_gate: Disable to ablate the alignment gate.
        use_clip: Disable to ablate norm clipping.
        use_consistency: Enable the temporal-consistency term. Retained for the
            ablation only; it is measured to be counterproductive, because
            poisoned gradients are *more* self-consistent than converged honest
            ones (Section 8.2.1).
    """

    name = "trust"

    def __init__(self, cfg: Config, beta: float | None = None,
                 warmup: int | None = None, server_epochs: int | None = None,
                 use_gate: bool = True, use_clip: bool = True,
                 use_consistency: bool = False, **kwargs):
        super().__init__(cfg)
        self.beta = cfg.trust_beta if beta is None else beta
        self.warmup = cfg.trust_warmup if warmup is None else warmup
        self.server_epochs = cfg.trust_server_epochs if server_epochs is None else server_epochs
        self.use_gate = use_gate
        self.use_clip = use_clip
        self.use_consistency = use_consistency
        self.reset()

    def reset(self) -> None:
        self.reputation: Dict[str, float] = {}
        self.previous_direction: Dict[str, torch.Tensor] = {}
        self.round = 0

    def __call__(self, global_vec, V, sizes, ctx):
        self.round += 1
        names: List[str] = ctx["names"]

        # Step 1: server reference direction.
        server_update = local_train(
            global_vec, ctx["server_loader"], self.cfg, ctx["feature_dim"],
            epochs=self.server_epochs,
        )
        server_dir = server_update / (server_update.norm() + EPS)

        # Step 2: size-invariant alignment.
        norms = V.norm(dim=1, keepdim=True) + EPS
        directions = V / norms
        alignment = (directions @ server_dir).cpu().numpy()

        # Step 3: relative standing within this round.
        median = np.median(alignment)
        mad = np.median(np.abs(alignment - median)) + 1e-9
        score = 1.0 / (1.0 + np.exp(-(alignment - median) / (1.5 * mad)))
        # A client actively opposing the server reference is excluded outright.
        score = np.where(alignment <= 0, 0.0, score)

        if self.use_consistency:
            dirs_cpu = directions.detach().cpu()
            for i, name in enumerate(names):
                if name in self.previous_direction:
                    agreement = float(torch.clamp(
                        torch.dot(dirs_cpu[i], self.previous_direction[name]), min=0))
                    score[i] *= 0.5 + 0.5 * agreement
                self.previous_direction[name] = dirs_cpu[i].clone()

        # Step 4: reputation, frozen during warm-up.
        if self.round > self.warmup:
            for i, name in enumerate(names):
                prior = self.reputation.get(name, float(score[i]))
                self.reputation[name] = self.beta * prior + (1 - self.beta) * float(score[i])
        else:
            for name in names:
                self.reputation[name] = 1.0

        trust = np.array([self.reputation[n] for n in names])
        trust = np.clip(trust / (trust.max() + EPS), 0.0, 1.0)
        if not self.use_gate:
            trust = np.ones_like(trust)

        # Step 5: gate the standard size weighting.
        weights = torch.tensor(
            _normalise(np.asarray(sizes, dtype=np.float64) * trust),
            dtype=V.dtype, device=V.device,
        )

        # Step 6: clip to the *client* median norm, not the server norm. The
        # server holds few samples and produces a small update; clipping to it
        # shrinks every client update and stalls training.
        clip = (torch.clamp(norms.median() / norms, max=1.0)
                if self.use_clip else torch.ones_like(norms))

        ctx["log"].setdefault("reputation", []).append(
            {n: round(self.reputation[n], 4) for n in names})
        ctx["log"].setdefault("alignment", []).append(
            {n: round(float(alignment[i]), 4) for i, n in enumerate(names)})

        # Step 7: aggregate.
        return global_vec + (weights[:, None] * clip * V).sum(0)


def _multi_krum(cfg: Config, **kwargs) -> Krum:
    kwargs.setdefault("m", 5)
    return Krum(cfg, **kwargs)


#: Name to constructor. Every entry accepts ``(cfg, **kwargs)``.
AGGREGATORS: Dict[str, Callable[..., Aggregator]] = {
    "fedavg": FedAvg,
    "median": CoordinateMedian,
    "trimmed": TrimmedMean,
    "krum": Krum,
    "mkrum": _multi_krum,
    "fltrust": FLTrust,
    "trust": TrustGated,
}
