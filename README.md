# Trust as a Gate, Not a Weight

**Robust Federated Aggregation for Autonomous Vehicle Perception under Real-World Environmental Domain Shifts**

**Authors:** Muhammad Usman Akram   and Ahsan tariq
*Department of Computer Systems Engineering, The Islamia University of Bahawalpur*

---

## Abstract & Problem Statement

Standard Byzantine-robust federated learning (FL) algorithms operate on the assumption that malicious model updates exhibit statistically anomalous distributions compared to benign ones, allowing servers to identify and discard them. However, in **on-device perception and autonomous driving applications**, edge devices experience **physical heterogeneity** (e.g., severe weather variations, day-to-night lighting transitions, and varying geographical sensor dynamics) rather than artificial label skew (such as synthetic Dirichlet partitions).

Under these real-world environmental domain shifts, conventional defensive aggregation techniques fail in two critical ways:

1. **False Positives:** Legitimate model updates from edge nodes operating under rare physical environments (e.g., heavy snow, fog, or low-light night driving) are incorrectly flagged as adversarial updates and discarded.
2. **Adversarial Exploitation:** Sophisticated model poisoning attacks masked as natural physical distribution shifts successfully bypass distance- and cosine-based anomaly filters.

---

## Proposed Solution

To resolve this trade-off, we propose a **Trust-Gated Aggregation Framework**. Instead of using soft metric weighting (which allows malicious updates to continuously degrade global model performance over multiple communication rounds), our defense establishes an absolute **Trust Gate**. 

By combining local feature-map representation alignment with behavioral consistency verification, our framework reliably segregates natural environmental domain shifts from true adversarial perturbations—ensuring robust perception models for safety-critical autonomous systems.
---
## Findings

**1. Distance-based selection has a size bias.**

A client holding less data performs fewer optimisation steps, so its update has a smaller norm and therefore lies closer to every other update. Krum consequently selects the smallest client in the federation.

| Measurement | Value |
|---|---|
| Spearman rho, client size to update norm | **+0.68** (p = 0.001) |
| Spearman rho, client size to Krum selection count | **-0.53** (p = 0.017) |
| Clients never selected across 30 rounds | **18 of 20** |
| Training data never used | **95%** |
| Balanced accuracy lost, **with no adversary present** | **9.2 points** |

**2. The bias is exploitable.** An attacker that shrinks its poisoned update guarantees selection. Multi-Krum falls to **0.497**, below chance. Undefended FedAvg is unaffected by the same attack, so the defence is what makes the system vulnerable. Under targeted placement in the smallest clients, Krum falls to **0.460**.

**3. Trust should gate the aggregation, not replace it.** Retaining sample-count weighting and multiplying it by a size-invariant alignment gate preserves clean accuracy exactly while remaining flat under attack.

| Aggregator | Clean | Worst case | Gap |
|---|---|---|---|
| **Trust-Gated (ours)** | **0.710** | **0.706** | **0.004** |
| FLTrust | 0.686 | 0.686 | 0.000 |
| Coordinate median | 0.714 | 0.656 | 0.057 |
| Trimmed mean | 0.713 | 0.651 | 0.063 |
| FedAvg | 0.711 | 0.605 | 0.106 |
| Krum | 0.619 | 0.520 | 0.099 |
| Multi-Krum | 0.697 | 0.497 | 0.200 |

Balanced accuracy, 30% compromised clients, mean of three seeds over the final ten rounds. FLTrust is also flat, but pays a permanent 2.4-point clean cost whether or not an attack occurs.

At a 45% adversary fraction, approaching the theoretical Byzantine limit, the proposed method retains **0.708** where coordinate median has fallen to 0.574.

## Negative results

Reported because each eliminates a design direction a reader would otherwise expect this work to have taken.

- **Temporal consistency inverts as a signal.** Malicious clients are *more* self-consistent than honest ones (0.91–0.97 against 0.67–0.83), because poisoning supplies a coherent gradient while converged honest clients produce noise. Used as a scoring term it rewards the attacker.
- **Reputation memory is unnecessary** once a hard misalignment rule is present. Setting the EMA factor to zero changes nothing measurable.
- **The alignment signal decays by 88%** over training. Any defence relying on it must commit early and must score on relative rather than absolute quantities.

## Quickstart

```bash
git clone https://github.com/AhsanTariq/trust-gated-aggregation.git
cd trust-gated-aggregation
pip install -r requirements.txt

# One time. Downloads nothing; expects the BDD100K archive locally.
python scripts/prepare_data.py --root artifacts --bdd-zip /path/to/BDD100K.zip

# Full grid plus every table in the paper.
python scripts/run_experiments.py --root artifacts
```

Or open [`notebooks/trust_gated_aggregation.ipynb`](notebooks/trust_gated_aggregation.ipynb), which runs on a free Colab T4 and clones this repository automatically.

As a library:

```python
from tgfl import Config, load_federation, run_grid, robustness_summary

cfg = Config(root="artifacts").ensure_dirs()
fed = load_federation(cfg)

run_grid(fed, cfg, ["fedavg", "krum", "trust"], ["none", "label_flip", "shrink"])
print(robustness_summary(fed, cfg, ["fedavg", "krum", "trust"],
                         ["none", "label_flip", "shrink"]))
```

## Method

Existing defences either discard unusual updates, which cannot separate unusual from malicious, or replace the aggregation weights entirely with trust scores, which distorts clean aggregation. We do neither. The final weight is

```
w_i  =  normalise( sample_count_i  x  trust_i )
```

so an honest client, including a small and unusual one, keeps its ordinary FedAvg influence, while a misaligned client is gated toward zero. Clean behaviour is identical to FedAvg by construction rather than by tuning.

Each round:

| Step | Operation |
|---|---|
| 1 | Server trains on its own small clean set to obtain a reference direction |
| 2 | Score each client by cosine alignment of the **unit-normalised** update against that reference |
| 3 | Convert to relative standing using median and MAD; hard zero for negative alignment |
| 4 | Accumulate reputation as an EMA, frozen during warm-up |
| 5 | Multiply trust into the sample-count weighting |
| 6 | Clip updates exceeding the **client median** norm |
| 7 | Aggregate |

Steps 2 and 3 address the size bias directly: normalising removes magnitude from the score, and relative standing survives the decay of absolute alignment over training. Step 6 references the client median rather than the server norm, because the server holds few samples and clipping to it shrinks every update by roughly 88% and stalls training.

Implementation: [`src/tgfl/aggregators.py`](src/tgfl/aggregators.py).

## Repository structure

```
src/tgfl/
    config.py        every tunable value; nothing downstream hard-codes a constant
    data.py          federation construction from recorded weather and time of day
    models.py        classifier head, local training, evaluation
    attacks.py       attack registry, including the two introduced here
    aggregators.py   FedAvg, median, trimmed mean, Krum, FLTrust, Trust-Gated
    runner.py        experiment execution with configuration-hash caching
    analysis.py      result tables and the size-bias analysis
    plots.py         all paper figures

scripts/
    prepare_data.py     one-time artefact construction
    run_experiments.py  full grid plus every table

notebooks/
    trust_gated_aggregation.ipynb
```

Client updates are handled as flat vectors rather than `state_dict` objects, so every aggregation rule reduces to a tensor operation over a matrix of shape `[n_clients, d]`. Aggregators are two to four lines each.

## Experimental setup

| Component | Value |
|---|---|
| Dataset | BDD100K validation split, 10,000 frames |
| Federation | 20 clients across 8 natural weather and time-of-day domains |
| Client sizes | 108 to 439 frames (4.1x imbalance) |
| Per-client positive rate | 0.197 to 0.441 (global rate 0.340) |
| Task | Binary: does the frame contain a person or rider? |
| Backbone | Frozen ImageNet ResNet-18, 512-d features cached once |
| Trained model | 512 to 128 to 2 MLP, 65,922 parameters |
| Rounds | 30, one local epoch, full participation |
| Attacks | label flip, sign flip, Gaussian, scale, shrink, stealth |
| Seeds | 3 |
| Reporting | Mean over the final 10 rounds, never a best round |

**On the frozen backbone.** This is a deliberate restriction. The contribution concerns aggregation, not representation learning, and the rules under study were themselves introduced on models of comparable scale. Freezing reduces a 30-round run to about 20 seconds, which is what makes a 7 x 7 x 3 grid plus sweeps and ablations feasible on free-tier compute. Feature skew survives the restriction: a night frame and a daylight frame produce different ResNet activations, so clients remain distinct in the space where aggregation happens. It is reported as a limitation.

**On metric choice.** Balanced accuracy is primary because plain accuracy is degenerate at this base rate: always predicting the negative class scores 0.660 without learning anything. The positive prediction rate is logged throughout as a collapse indicator, since a poisoned model that predicts the positive class everywhere attains a miss rate of zero while being useless.

**On reporting.** Results average the final ten rounds rather than the best round. Under attack the model oscillates, and best-round selection picks the round where the attack happened to be least effective. A deployed server also has no clean test set with which to identify a best round.

## Reproducibility

Every run is cached under a hash of its complete configuration, including attack hyperparameters, so the full grid is reproducible end to end and interrupting the sweep costs nothing for completed work. The client partition is fixed by a single seed and every aggregator is evaluated on an identical split, test set and server reference set.

## Citation

```bibtex
@misc{tariq2025trustgate,
  title  = {Trust as a Gate, Not a Weight: Robust Federated Aggregation for
            Safety-Critical Perception under Natural Heterogeneity},
  author = {Tariq, Ahsan and Akram, Usman},
  year   = {2025},
  note   = {Department of Computer Systems Engineering,
            The Islamia University of Bahawalpur}
}
```

## References

The baselines implemented here are due to McMahan et al. (2017) for FedAvg, Blanchard et al. (2017) for Krum, Yin et al. (2018) for coordinate median and trimmed mean, and Cao et al. (2021) for FLTrust. The dataset is BDD100K (Yu et al., 2020). Full references are in the paper.

## License

MIT. See [LICENSE](LICENSE).
