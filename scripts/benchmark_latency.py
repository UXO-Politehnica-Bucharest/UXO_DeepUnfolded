#!/usr/bin/env python3
"""Benchmark per-query inference latency for implemented baselines."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
import sys

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from uxo_unfolded.baselines import (
    BaselineImageDataset,
    build_label_mapping,
    prepare_shape_set,
    rank_single_query_shape,
)
from uxo_unfolded.baselines.models import build_encoder
from uxo_unfolded.config import load_config
from uxo_unfolded.data import build_datasets
from uxo_unfolded.evaluation import compute_theta_stats, encode_dataset, load_checkpoint_model, standardize
from uxo_unfolded.models import extract_theta_numpy
from uxo_unfolded.data import preprocess_mask
from uxo_unfolded.utils.io import load_torch_checkpoint, save_json
from uxo_unfolded.utils.seed import seed_everything


def _parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Latency benchmark for baseline methods")
    parser.add_argument("--config", required=True, type=str)
    parser.add_argument("--benchmark-results", required=True, type=str, help="Path to benchmark_results.json")
    parser.add_argument("--num-queries", type=int, default=100)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-json", type=str, default=None)
    parser.add_argument("--unfolded-checkpoint", type=str, default=None)
    parser.add_argument("--unfolded-theta-stats", type=str, default=None)
    return parser.parse_args()


def _resolve_device(cfg_device: str) -> torch.device:
    """Resolve and return the execution device."""
    if cfg_device.startswith("cuda") and torch.cuda.is_available():
        return torch.device(cfg_device)
    return torch.device("cpu")


def _stats_ms(samples: list[float]) -> dict[str, float]:
    """Compute mean, std, and quantile latency statistics in milliseconds."""
    arr = np.asarray(samples, dtype=np.float64)
    if arr.size == 0:
        return {"mean_ms": 0.0, "std_ms": 0.0, "p95_ms": 0.0, "num_queries": 0}
    return {
        "mean_ms": float(np.mean(arr)),
        "std_ms": float(np.std(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
        "num_queries": int(arr.size),
    }


def _load_encoder_from_checkpoint(checkpoint_path: str | Path, method: str, device: torch.device):
    """Load a baseline encoder from a benchmark results JSON and its saved checkpoint."""
    ckpt = load_torch_checkpoint(checkpoint_path, map_location=device)

    if method in {"prototypical", "siamese"}:
        cfg = ckpt.get("config", {})
        backbone = cfg.get("backbone", "resnet18")
        emb_dim = int(cfg.get("embedding_dim", 128))
        model = build_encoder(backbone=backbone, embedding_dim=emb_dim, pretrained=False).to(device)
        model.load_state_dict(ckpt["model_state"])
        model.eval()
        return model, emb_dim

    if method == "cnn_cosine":
        cfg = ckpt.get("config", {})
        backbone = cfg.get("backbone", "resnet50")
        emb_dim = int(cfg.get("embedding_dim", 256))
        model = build_encoder(backbone=backbone, embedding_dim=emb_dim, pretrained=False).to(device)
        model.load_state_dict(ckpt["encoder_state"])
        model.eval()
        return model, emb_dim

    raise ValueError(f"Unsupported method for checkpoint loading: {method}")


def _embed_dataset(model, dataset: BaselineImageDataset, device: torch.device) -> tuple[np.ndarray, list[str], list[str]]:
    """Encode a dataset through a model, returning embeddings and labels."""
    embs: list[np.ndarray] = []
    labels: list[str] = []
    ids: list[str] = []

    with torch.no_grad():
        for i in range(len(dataset)):
            sample = dataset[i]
            x = sample["image"].unsqueeze(0).to(device)
            emb = model(x).squeeze(0)
            embs.append(emb.cpu().numpy().astype(np.float32))
            labels.append(str(sample["label"]))
            ids.append(str(sample["sample_id"]))

    if embs:
        arr = np.stack(embs, axis=0)
    else:
        arr = np.zeros((0, 1), dtype=np.float32)
    return arr, labels, ids


def _build_prototypes_from_ids(
    ref_embeddings: np.ndarray,
    ref_labels: list[str],
    ref_ids: list[str],
    prototype_reference_ids: dict[str, list[str]] | None,
    refs_per_class: int,
    seed: int,
) -> tuple[list[str], np.ndarray]:
    """Build per-class prototypes by averaging embeddings of selected reference IDs."""
    class_names = sorted(set(ref_labels))
    if not class_names:
        return [], np.zeros((0, ref_embeddings.shape[1]), dtype=np.float32)

    id_to_idx = {sid: i for i, sid in enumerate(ref_ids)}
    rng = np.random.default_rng(seed)

    protos: list[np.ndarray] = []
    for cls in class_names:
        cls_indices = [i for i, c in enumerate(ref_labels) if c == cls]
        chosen_idx: list[int] = []

        if prototype_reference_ids and cls in prototype_reference_ids:
            for sid in prototype_reference_ids[cls]:
                if sid in id_to_idx:
                    chosen_idx.append(id_to_idx[sid])

        if len(chosen_idx) < refs_per_class:
            remaining = [i for i in cls_indices if i not in set(chosen_idx)]
            need = refs_per_class - len(chosen_idx)
            if remaining:
                picks = rng.choice(remaining, size=min(need, len(remaining)), replace=False)
                chosen_idx.extend([int(i) for i in np.atleast_1d(picks)])

        if not chosen_idx:
            chosen_idx = cls_indices

        proto = ref_embeddings[chosen_idx].mean(axis=0)
        protos.append(proto.astype(np.float32))

    return class_names, np.stack(protos, axis=0)


def main() -> None:
    """Benchmark per-query inference latency for all methods."""
    args = _parse_args()
    cfg = load_config(args.config)
    seed_everything(args.seed)

    device = _resolve_device(cfg.device)

    with Path(args.benchmark_results).open("r", encoding="utf-8") as handle:
        benchmark_payload = json.load(handle)

    methods = benchmark_payload.get("methods", [])
    method_results = benchmark_payload.get("results", {})

    datasets = build_datasets(cfg.data, seed=cfg.seed)
    field_test = datasets["field_test"]
    reference = datasets["reference"]

    max_q = min(args.num_queries, len(field_test))
    rng = np.random.default_rng(args.seed)
    chosen_q = rng.choice(len(field_test), size=max_q, replace=False) if max_q > 0 else np.array([], dtype=np.int64)

    latency: dict[str, dict[str, float]] = {}

    if "direct_shape" in methods:
        query_subset = [field_test[int(i)] for i in chosen_q.tolist()]

        class _ListDataset:
            def __init__(self, rows):
                """Initialize the instance."""
                self.rows = rows

            def __len__(self):
                """Return the number of items."""
                return len(self.rows)

            def __getitem__(self, idx):
                """Return one item by index."""
                return self.rows[idx]

        query_ds = _ListDataset(query_subset)
        query_shapes = prepare_shape_set(query_ds, n_points=256)
        ref_shapes = prepare_shape_set(reference, n_points=256)

        times = []
        for q_shape in query_shapes.points:
            t0 = time.perf_counter()
            _ = rank_single_query_shape(q_shape, ref_shapes)
            times.append((time.perf_counter() - t0) * 1000.0)

        latency["direct_shape"] = _stats_ms(times)

    learned = [m for m in methods if m in {"prototypical", "siamese", "cnn_cosine"}]
    if learned:
        label_map = build_label_mapping([field_test, reference])

        class _Subset:
            def __init__(self, dataset, idxs):
                """Initialize the instance."""
                self.dataset = dataset
                self.indices = idxs

            def __len__(self):
                """Return the number of items."""
                return len(self.indices)

            def __getitem__(self, i):
                """Return one item by index."""
                return self.dataset[int(self.indices[i])]

        query_subset = _Subset(field_test, chosen_q.tolist())

        query_img_ds = BaselineImageDataset(
            base_dataset=query_subset,
            image_size=args.image_size,
            label_to_idx=label_map,
            augment=False,
            seed=args.seed + 11,
        )
        ref_img_ds = BaselineImageDataset(
            base_dataset=reference,
            image_size=args.image_size,
            label_to_idx=label_map,
            augment=False,
            seed=args.seed + 13,
        )

        for method in learned:
            entry = method_results.get(method, {})
            ckpt_path = entry.get("checkpoint")
            if not ckpt_path:
                continue

            model, _ = _load_encoder_from_checkpoint(ckpt_path, method, device)
            ref_embeddings, ref_labels, ref_ids = _embed_dataset(model, ref_img_ds, device)

            if method == "cnn_cosine":
                ref_embeddings = ref_embeddings / np.clip(np.linalg.norm(ref_embeddings, axis=1, keepdims=True), 1e-8, None)

            proto_class_names: list[str] = []
            proto_vectors = None
            if method == "prototypical":
                proto_ids = entry.get("prototype_reference_ids")
                shots = int(entry.get("prototype_refs_per_class", 5))
                proto_class_names, proto_vectors = _build_prototypes_from_ids(
                    ref_embeddings=ref_embeddings,
                    ref_labels=ref_labels,
                    ref_ids=ref_ids,
                    prototype_reference_ids=proto_ids,
                    refs_per_class=shots,
                    seed=args.seed + 101,
                )

            times = []
            with torch.no_grad():
                for i in range(len(query_img_ds)):
                    sample = query_img_ds[i]
                    x = sample["image"].unsqueeze(0).to(device)

                    t0 = time.perf_counter()
                    q = model(x).squeeze(0).cpu().numpy().astype(np.float32)

                    if method == "cnn_cosine":
                        q = q / max(np.linalg.norm(q), 1e-8)
                        _ = np.argsort(-(ref_embeddings @ q))
                    elif method == "prototypical" and proto_vectors is not None and len(proto_class_names) > 0:
                        class_d = np.linalg.norm(proto_vectors - q[None, :], axis=1)
                        class_order = np.argsort(class_d)

                        ordered_refs = []
                        for cls_idx in class_order:
                            cls = proto_class_names[int(cls_idx)]
                            ref_idx = [j for j, c in enumerate(ref_labels) if c == cls]
                            if not ref_idx:
                                continue
                            within = np.linalg.norm(ref_embeddings[ref_idx] - q[None, :], axis=1)
                            ordered = np.array(ref_idx, dtype=np.int64)[np.argsort(within)]
                            ordered_refs.extend(ordered.tolist())
                        _ = ordered_refs
                    else:
                        d = np.linalg.norm(ref_embeddings - q[None, :], axis=1)
                        _ = np.argsort(d)

                    times.append((time.perf_counter() - t0) * 1000.0)

            latency[method] = _stats_ms(times)

    if args.unfolded_checkpoint:
        ckpt, unfolded_model = load_checkpoint_model(args.unfolded_checkpoint, device=device)
        mean_ld = float(ckpt.get("mean_length_diameter", 2.5))

        if args.unfolded_theta_stats:
            loaded = np.load(args.unfolded_theta_stats)
            stats = type("_Stats", (), {"mean": loaded["mean"].astype(np.float32), "std": loaded["std"].astype(np.float32)})()
        else:
            enc_train = encode_dataset(
                unfolded_model,
                datasets["field_train"],
                cfg,
                mean_length_diameter=mean_ld,
                device=device,
            )
            s = compute_theta_stats(enc_train.theta)
            stats = type("_Stats", (), {"mean": s.mean, "std": s.std})()

        enc_ref = encode_dataset(
            unfolded_model,
            reference,
            cfg,
            mean_length_diameter=mean_ld,
            device=device,
        )
        ref_std = standardize(enc_ref.theta, stats)

        times = []
        with torch.no_grad():
            for qi in chosen_q.tolist():
                sample = field_test[int(qi)]
                mask = np.asarray(sample["mask"], dtype=np.bool_)

                t0 = time.perf_counter()

                prep = preprocess_mask(mask, cfg.preprocess)
                if prep.valid_bins == 0:
                    r_obs = unfolded_model.prior_profile.detach().cpu().numpy().astype(np.float32)
                    validity = np.zeros_like(r_obs, dtype=np.float32)
                    ld = mean_ld
                    eig_ratio = cfg.preprocess.isotropy_threshold
                else:
                    r_obs = prep.profile
                    validity = prep.validity
                    ld = prep.length_diameter
                    eig_ratio = prep.eigen_ratio

                profile_t = torch.from_numpy(r_obs).float().unsqueeze(0).to(device)
                validity_t = torch.from_numpy(validity).float().unsqueeze(0).to(device)
                pred = unfolded_model(profile_t, validity_t).squeeze(0).cpu().numpy().astype(np.float32)

                theta = extract_theta_numpy(
                    profile=pred,
                    validity=validity,
                    length_diameter=ld,
                    eigen_ratio=eig_ratio,
                    mean_length_diameter=mean_ld,
                    preprocess_cfg=cfg.preprocess,
                    model_cfg=cfg.model,
                )
                q_std = standardize(theta[None, :], stats)
                _ = np.argsort(np.linalg.norm(ref_std - q_std, axis=1))

                times.append((time.perf_counter() - t0) * 1000.0)

        latency["unfolded"] = _stats_ms(times)

    payload = {
        "num_queries": int(max_q),
        "methods": methods,
        "latency_ms": latency,
    }

    output_path = Path(args.output_json) if args.output_json else Path(args.benchmark_results).resolve().parent / "latency_results.json"
    save_json(output_path, payload)
    print(json.dumps({"output_json": str(output_path), "latency_ms": latency}, indent=2))


if __name__ == "__main__":
    main()
