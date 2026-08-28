"""One-time data preparation.

Builds every artefact the experiments depend on, in four stages, each of which
is skipped if its output already exists:

1. ``index.csv``       filename, weather, time of day, scene, label
2. ``partition.json``  natural client split plus held-out test and server sets
3. ``images_N.npz``    uint8 image cache at the configured resolution
4. ``features.npz``    frozen ResNet-18 features (the only artefact the
                       experiments actually load)

Usage::

    python scripts/prepare_data.py --root artifacts --bdd-zip /path/to/BDD100K.zip

On Colab, point ``--root`` at a Google Drive directory so the artefacts survive
between sessions. Once ``features.npz`` exists (18 MB), the original dataset is
no longer needed.
"""

from __future__ import annotations

import argparse
import glob
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tgfl.config import Config  # noqa: E402
from tgfl.data import PERSON_CATEGORIES, TIME_OF_DAY_KEEP, WEATHER_GROUPS  # noqa: E402


def stage_extract(cfg: Config, zip_path: Path, work_dir: Path) -> Path:
    """Extract only the frames and labels needed, skipping video and segmentation."""
    if any(work_dir.glob("**/images/100k/val")):
        print(f"[1/4] already extracted at {work_dir}")
    else:
        if not zip_path.exists():
            raise FileNotFoundError(f"dataset archive not found: {zip_path}")
        work_dir.mkdir(parents=True, exist_ok=True)
        print(f"[1/4] extracting {zip_path.name} (excluding seg, 10k, train, test)")
        subprocess.run([
            "unzip", "-q", str(zip_path),
            "-x", "*/seg/*", "*/10k/*", "*100k/train/*", "*100k/test/*",
            "-d", str(work_dir),
        ], check=True)

    matches = glob.glob(str(work_dir / "**/images/100k/val"), recursive=True)
    if not matches:
        raise FileNotFoundError("could not locate images/100k/val in the archive")
    return Path(matches[0])


def stage_index(cfg: Config, work_dir: Path) -> pd.DataFrame:
    """Parse scene attributes and the person/rider label for every frame."""
    if cfg.index_path.exists():
        print(f"[2/4] loading cached {cfg.index_path.name}")
        return pd.read_csv(cfg.index_path)

    candidates = (glob.glob(str(work_dir / "**/bdd100k_labels_images_val.json"), recursive=True)
                  + glob.glob(str(work_dir / "**/det_val.json"), recursive=True))
    if not candidates:
        raise FileNotFoundError("could not locate the validation label JSON")

    print(f"[2/4] parsing {Path(candidates[0]).name}")
    with open(candidates[0]) as fh:
        raw = json.load(fh)

    rows = []
    for entry in raw:
        attrs = entry.get("attributes", {})
        categories = {lab["category"] for lab in (entry.get("labels") or [])}
        rows.append({
            "name": entry["name"],
            "weather": attrs.get("weather", "undefined"),
            "timeofday": attrs.get("timeofday", "undefined"),
            "scene": attrs.get("scene", "undefined"),
            "has_person": int(bool(categories & PERSON_CATEGORIES)),
        })

    index = pd.DataFrame(rows)
    index.to_csv(cfg.index_path, index=False)
    print(f"      {len(index)} frames, positive rate {index.has_person.mean():.3f}")
    return index


def stage_partition(cfg: Config, index: pd.DataFrame) -> dict:
    """Build the federation from recorded weather and time-of-day attributes.

    Held-out test and server sets are drawn *before* any client is formed, so no
    frame is shared between a client and an evaluation split.
    """
    if cfg.partition_path.exists():
        print(f"[3/4] loading cached {cfg.partition_path.name}")
        return json.loads(cfg.partition_path.read_text())

    print("[3/4] building the natural client partition")
    subset = index[index.weather.isin(WEATHER_GROUPS)
                   & index.timeofday.isin(TIME_OF_DAY_KEEP)].copy()
    subset["domain"] = (subset.weather.map(WEATHER_GROUPS) + "_"
                        + subset.timeofday.str.replace("/", "", regex=False))

    rng = np.random.default_rng(cfg.partition_seed)
    order = rng.permutation(subset.index.values)

    test_idx = order[:cfg.n_test]
    server_idx = order[cfg.n_test:cfg.n_test + cfg.n_server]
    pool = subset.loc[order[cfg.n_test + cfg.n_server:]]

    clients = {}
    for domain, group in pool.groupby("domain"):
        if len(group) < cfg.min_domain:
            print(f"      skipping {domain}: only {len(group)} frames")
            continue
        shuffled = rng.permutation(group.index.values)
        n_clients = max(1, round(len(shuffled) / cfg.max_per_client))
        for i, chunk in enumerate(np.array_split(shuffled, n_clients)):
            clients[f"{domain}_{i}"] = [int(v) for v in chunk]

    partition = {
        "clients": clients,
        "test_idx": [int(v) for v in test_idx],
        "server_idx": [int(v) for v in server_idx],
    }
    cfg.partition_path.write_text(json.dumps(partition))

    sizes = np.array([len(v) for v in clients.values()])
    print(f"      {len(clients)} clients, sizes {sizes.min()}-{sizes.max()} "
          f"({sizes.max() / sizes.min():.1f}x imbalance)")
    return partition


def stage_features(cfg: Config, index: pd.DataFrame, partition: dict,
                   image_dir: Path) -> None:
    """Cache images, then extract and cache frozen ResNet-18 features."""
    if cfg.features_path.exists():
        print(f"[4/4] {cfg.features_path.name} already exists, nothing to do")
        return

    used = sorted(set(i for v in partition["clients"].values() for i in v)
                  | set(partition["test_idx"]) | set(partition["server_idx"]))

    if cfg.images_path.exists():
        blob = np.load(cfg.images_path)
        images, labels = blob["X"], blob["y"]
        if "used" in blob and list(blob["used"]) != used:
            raise ValueError(
                f"{cfg.images_path.name} does not match the current partition. "
                "Delete it and rerun so the two are regenerated together."
            )
        print(f"[4/4] loaded image cache {images.shape}")
    else:
        from PIL import Image
        from tqdm.auto import tqdm

        print(f"[4/4] reading {len(used)} frames at {cfg.img_size}px")
        size = cfg.img_size
        images = np.zeros((len(used), size, size, 3), dtype=np.uint8)
        labels = np.zeros(len(used), dtype=np.int64)
        for i, ix in enumerate(tqdm(used, desc="      reading")):
            row = index.loc[ix]
            img = Image.open(image_dir / row["name"]).convert("RGB").resize((size, size))
            images[i] = np.array(img)
            labels[i] = row["has_person"]
        np.savez_compressed(cfg.images_path, X=images, y=labels, used=np.array(used))

    import torch
    import torch.nn as nn
    from torchvision import models
    from tqdm.auto import tqdm

    device = "cuda" if torch.cuda.is_available() else "cpu"
    backbone = models.resnet18(weights="IMAGENET1K_V1")
    backbone.fc = nn.Identity()
    backbone = backbone.to(device).eval()

    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(device)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(device)

    print(f"      extracting features on {device}")
    chunks = []
    with torch.no_grad():
        for i in tqdm(range(0, len(images), 128), desc="      extracting"):
            batch = torch.tensor(images[i:i + 128]).permute(0, 3, 1, 2)
            batch = batch.float().to(device) / 255.0
            chunks.append(backbone((batch - mean) / std).cpu())

    features = torch.cat(chunks)
    np.savez_compressed(cfg.features_path, F=features.numpy(), y=labels,
                        used=np.array(used))
    print(f"      saved {tuple(features.shape)}, "
          f"{features.numpy().nbytes / 1e6:.0f} MB")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", default="artifacts",
                        help="directory for cached artefacts")
    parser.add_argument("--bdd-zip", default="BDD100K.zip",
                        help="path to the BDD100K archive")
    parser.add_argument("--work-dir", default="/tmp/bdd100k",
                        help="scratch directory for extraction")
    parser.add_argument("--img-size", type=int, default=None)
    args = parser.parse_args()

    cfg = Config(root=args.root)
    if args.img_size:
        cfg.img_size = args.img_size
    cfg.ensure_dirs()

    if cfg.features_path.exists():
        print(f"{cfg.features_path} already exists. Nothing to do.")
        return

    work_dir = Path(args.work_dir)
    image_dir = stage_extract(cfg, Path(args.bdd_zip), work_dir)
    index = stage_index(cfg, work_dir)
    partition = stage_partition(cfg, index)
    stage_features(cfg, index, partition, image_dir)

    print(f"\nPreparation complete. Artefacts in {cfg.root_path}/")


if __name__ == "__main__":
    main()
