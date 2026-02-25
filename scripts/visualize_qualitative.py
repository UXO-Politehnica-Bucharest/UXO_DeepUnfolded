#!/usr/bin/env python3
"""Generate qualitative visualizations for preprocessing, augmentation, and retrieval."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from uxo_unfolded.config import load_config
from uxo_unfolded.data import augment_mask, build_datasets, preprocess_mask, preprocess_mask_with_debug
from uxo_unfolded.evaluation import compute_theta_stats, encode_dataset, load_checkpoint_model, standardize
from uxo_unfolded.models import extract_theta_numpy
from uxo_unfolded.utils.io import ensure_dir, save_json
from uxo_unfolded.utils.seed import seed_everything


def _parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Qualitative visualization for mask processing and retrieval")
    parser.add_argument("--config", required=True, type=str)
    parser.add_argument("--split", default="field_test", choices=["field_train", "field_val", "field_test", "reference"])
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, default="outputs/qualitative")

    parser.add_argument("--checkpoint", type=str, default=None, help="Optional unfolded model checkpoint for profile prediction/retrieval")
    parser.add_argument("--theta-stats", type=str, default=None, help="Optional theta_stats.npz path")
    parser.add_argument("--topk", type=int, default=3)
    return parser.parse_args()


def _resolve_device(device_name: str) -> torch.device:
    """Resolve and return the execution device."""
    if device_name.startswith("cuda") and torch.cuda.is_available():
        return torch.device(device_name)
    return torch.device("cpu")


def _stack_masks(masks: list[np.ndarray]) -> np.ndarray:
    """Horizontally concatenate a list of binary masks into a single image."""
    if not masks:
        return np.zeros((1, 1), dtype=np.uint8)

    h = max(m.shape[0] for m in masks)
    padded = []
    for m in masks:
        m_u8 = (m.astype(np.uint8) * 255)
        if m_u8.shape[0] < h:
            pad = np.zeros((h - m_u8.shape[0], m_u8.shape[1]), dtype=np.uint8)
            m_u8 = np.vstack([m_u8, pad])
        padded.append(m_u8)
    return np.concatenate(padded, axis=1)


def _compute_single_theta(
    sample_mask: np.ndarray,
    cfg,
    model,
    mean_ld: float,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run the unfolded network on a single mask and return its theta vector and profile."""
    prep = preprocess_mask(sample_mask, cfg.preprocess)

    if prep.valid_bins == 0:
        r_obs = model.prior_profile.detach().cpu().numpy().astype(np.float32)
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
    with torch.no_grad():
        pred = model(profile_t, validity_t).squeeze(0).cpu().numpy().astype(np.float32)

    theta = extract_theta_numpy(
        profile=pred,
        validity=validity,
        length_diameter=ld,
        eigen_ratio=eig_ratio,
        mean_length_diameter=mean_ld,
        preprocess_cfg=cfg.preprocess,
        model_cfg=cfg.model,
    )
    return theta, r_obs, pred, validity


def main() -> None:
    """Generate qualitative visualisation panels for selected samples."""
    args = _parse_args()
    cfg = load_config(args.config)
    seed_everything(args.seed)
    rng = np.random.default_rng(args.seed)

    out_dir = ensure_dir(args.output_dir)

    datasets = build_datasets(cfg.data, seed=cfg.seed)
    dataset = datasets[args.split]

    sample_count = min(args.num_samples, len(dataset))
    if sample_count == 0:
        raise ValueError(f"Dataset split {args.split} is empty")

    picked = rng.choice(len(dataset), size=sample_count, replace=False)

    model = None
    mean_ld = 2.5
    stats_obj = None
    ref_std = None
    ref_labels: list[str] = []
    ref_ids: list[str] = []
    reference_dataset = datasets["reference"]
    device = _resolve_device(cfg.device)

    if args.checkpoint:
        ckpt, model = load_checkpoint_model(args.checkpoint, device=device)
        mean_ld = float(ckpt.get("mean_length_diameter", 2.5))

        stats_path = Path(args.theta_stats) if args.theta_stats else Path(args.checkpoint).resolve().parent.parent / "theta_stats.npz"
        if stats_path.exists():
            loaded = np.load(stats_path)
            stats_obj = type("_Stats", (), {"mean": loaded["mean"].astype(np.float32), "std": loaded["std"].astype(np.float32)})()
        else:
            encoded_train = encode_dataset(
                model=model,
                dataset=datasets["field_train"],
                cfg=cfg,
                mean_length_diameter=mean_ld,
                device=device,
            )
            stats = compute_theta_stats(encoded_train.theta)
            stats_obj = type("_Stats", (), {"mean": stats.mean, "std": stats.std})()

        encoded_ref = encode_dataset(
            model=model,
            dataset=reference_dataset,
            cfg=cfg,
            mean_length_diameter=mean_ld,
            device=device,
        )
        ref_std = standardize(encoded_ref.theta, stats_obj)
        ref_labels = encoded_ref.labels
        ref_ids = encoded_ref.sample_ids

    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        raise RuntimeError("matplotlib is required for qualitative visualization") from exc

    records = []
    for rank, idx in enumerate(picked.tolist()):
        sample = dataset[int(idx)]
        mask = np.asarray(sample["mask"], dtype=np.bool_)
        label = str(sample["label"])
        sample_id = str(sample.get("sample_id", sample.get("image_id", idx)))

        prep, dbg = preprocess_mask_with_debug(mask, cfg.preprocess)

        aug = augment_mask(mask, cfg.augmentation, seed=args.seed + rank * 17)
        aug_prep, aug_dbg = preprocess_mask_with_debug(aug, cfg.preprocess)

        q_theta = None
        r_obs = None
        pred_profile = None
        validity = None
        top_matches = []

        if model is not None and stats_obj is not None and ref_std is not None:
            q_theta, r_obs, pred_profile, validity = _compute_single_theta(mask, cfg, model, mean_ld, device)
            q_std = standardize(q_theta[None, :], stats_obj)
            dists = np.linalg.norm(ref_std - q_std, axis=1)
            order = np.argsort(dists)
            for j in order[: max(1, args.topk)]:
                ref_sample = reference_dataset[int(j)]
                top_matches.append(
                    {
                        "reference_id": ref_ids[int(j)],
                        "reference_label": ref_labels[int(j)],
                        "distance": float(dists[int(j)]),
                        "mask": np.asarray(ref_sample["mask"], dtype=np.bool_),
                    }
                )

        fig, axes = plt.subplots(2, 4, figsize=(14, 7))
        for ax in axes.flat:
            ax.axis("off")

        axes[0, 0].imshow(dbg.original_mask, cmap="gray")
        axes[0, 0].set_title("Original")

        axes[0, 1].imshow(dbg.largest_component_mask, cmap="gray")
        axes[0, 1].set_title("Largest Component")

        axes[0, 2].imshow(dbg.closed_mask, cmap="gray")
        axes[0, 2].set_title("Morphological Closing")

        axes[0, 3].imshow(dbg.aligned_mask, cmap="gray")
        axes[0, 3].set_title("PCA-Aligned")

        axes[1, 0].imshow(aug, cmap="gray")
        axes[1, 0].set_title("Augmented Mask")

        axes[1, 1].imshow(aug_dbg.aligned_mask, cmap="gray")
        axes[1, 1].set_title("Augmented + Aligned")

        ax_profile = axes[1, 2]
        ax_profile.axis("on")
        x = np.linspace(0.0, 1.0, cfg.preprocess.profile_bins)
        ax_profile.plot(x, prep.profile, label="r_obs", linewidth=2)
        if pred_profile is not None:
            ax_profile.plot(x, pred_profile, label="p^(T)", linewidth=2)
        ax_profile.plot(x, prep.validity, label="validity", linestyle="--")
        ax_profile.set_ylim(-0.05, 1.05)
        ax_profile.set_title("Profiles")
        ax_profile.grid(alpha=0.3)
        ax_profile.legend(fontsize=8)

        ax_retr = axes[1, 3]
        if top_matches:
            montage = _stack_masks([m["mask"] for m in top_matches])
            ax_retr.imshow(montage, cmap="gray")
            labels_txt = "\n".join(
                [f"{i+1}. {m['reference_label']} ({m['distance']:.3f})" for i, m in enumerate(top_matches)]
            )
            ax_retr.set_title("Top Retrievals")
            ax_retr.text(
                0.02,
                -0.15,
                labels_txt,
                transform=ax_retr.transAxes,
                fontsize=8,
                va="top",
            )
        else:
            ax_retr.text(0.05, 0.5, "No retrieval\n(checkpoint not provided)", fontsize=9)
            ax_retr.set_title("Retrieval")

        fig.suptitle(f"Sample: {sample_id} | Label: {label}", fontsize=12)
        fig.tight_layout()

        out_path = out_dir / f"qual_{rank:03d}_{sample_id}.png"
        fig.savefig(out_path, dpi=180)
        plt.close(fig)

        rec = {
            "sample_id": sample_id,
            "label": label,
            "image_path": str(out_path),
            "valid_bins": int(prep.valid_bins),
            "length_diameter": float(prep.length_diameter) if np.isfinite(prep.length_diameter) else None,
            "top_matches": [
                {
                    "reference_id": m["reference_id"],
                    "reference_label": m["reference_label"],
                    "distance": m["distance"],
                }
                for m in top_matches
            ],
        }
        records.append(rec)

    save_json(out_dir / "metadata.json", {"items": records})
    print(json.dumps({"output_dir": str(out_dir), "num_items": len(records)}, indent=2))


if __name__ == "__main__":
    main()
