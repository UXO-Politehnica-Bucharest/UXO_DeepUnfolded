#!/usr/bin/env python3
"""Generate the qualitative evaluation figure for the paper (fig:quali).

Each output figure contains three panels:
  Left   — CTX-UXO test query (binary mask)
  Centre — CAT-UXO R@1 correct match (binary mask)
  Right  — UMAP embedding space: all references + query, with a Euclidean
           distance line connecting the query to the correct R@1 reference.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from uxo_unfolded.config import load_config
from uxo_unfolded.data import build_datasets
from uxo_unfolded.evaluation import (
    ThetaStats,
    encode_dataset,
    load_checkpoint_model,
    standardize,
)
from uxo_unfolded.utils.io import ensure_dir
from uxo_unfolded.utils.seed import seed_everything


CLASS_COLOURS = {
    "projectile": "#2196F3",
    "mortar_bomb": "#FF9800",
    "grenade": "#4CAF50",
}

CLASS_DISPLAY = {
    "projectile": "Projectile",
    "mortar_bomb": "Mortar Bomb",
    "grenade": "Grenade",
}


def _parse_args() -> argparse.Namespace:
    """Parse command-line arguments for qualitative figure generation."""
    parser = argparse.ArgumentParser(
        description="Generate qualitative retrieval figure for the paper"
    )
    parser.add_argument("--config", required=True, type=str)
    parser.add_argument("--checkpoint", required=True, type=str)
    parser.add_argument("--theta-stats", type=str, default=None)
    parser.add_argument("--num-samples", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, default="outputs/qualitative_figure")
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def _find_correct_r1_indices(
    query_std: np.ndarray,
    ref_std: np.ndarray,
    query_labels: list[str],
    ref_labels: list[str],
) -> list[int]:
    """Return query indices where R@1 is a correct-class match."""
    ref_labels_arr = np.array(ref_labels)
    correct_indices: list[int] = []
    for qi in range(query_std.shape[0]):
        dists = np.linalg.norm(ref_std - query_std[qi], axis=1)
        nearest = int(np.argmin(dists))
        if ref_labels_arr[nearest] == query_labels[qi]:
            correct_indices.append(qi)
    return correct_indices


def _get_r1_match(
    query_vec: np.ndarray,
    ref_std: np.ndarray,
) -> tuple[int, float]:
    """Return the index and Euclidean distance of the nearest reference."""
    dists = np.linalg.norm(ref_std - query_vec, axis=1)
    idx = int(np.argmin(dists))
    return idx, float(dists[idx])


def _crop_instance(rgb: np.ndarray, mask: np.ndarray, pad: int = 10) -> np.ndarray:
    """Crop an RGB image to the bounding box of the mask with padding.

    Pixels outside the mask are set to white so only the segmented object
    is visible.
    """
    mask_bool = mask.astype(bool)
    if not np.any(mask_bool):
        return rgb

    canvas = np.full_like(rgb, 255)
    canvas[mask_bool] = rgb[mask_bool]

    ys, xs = np.nonzero(mask_bool)
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(rgb.shape[0], int(ys.max()) + 1 + pad)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(rgb.shape[1], int(xs.max()) + 1 + pad)

    return canvas[y0:y1, x0:x1]


def main() -> None:
    """Generate qualitative three-panel figures for correctly retrieved test queries."""
    args = _parse_args()
    cfg = load_config(args.config)
    seed_everything(args.seed)
    rng = np.random.default_rng(args.seed)

    device = torch.device(
        cfg.device if cfg.device.startswith("cuda") and torch.cuda.is_available() else "cpu"
    )

    ckpt, model = load_checkpoint_model(args.checkpoint, device=device)
    mean_ld = float(ckpt.get("mean_length_diameter", 2.5))

    stats_path = (
        Path(args.theta_stats)
        if args.theta_stats
        else Path(args.checkpoint).resolve().parent.parent / "theta_stats.npz"
    )
    if not stats_path.exists():
        raise FileNotFoundError(f"theta_stats not found: {stats_path}")

    loaded = np.load(stats_path)
    stats = ThetaStats(
        mean=loaded["mean"].astype(np.float32),
        std=loaded["std"].astype(np.float32),
    )

    datasets = build_datasets(cfg.data, seed=cfg.seed)
    test_ds = datasets["field_test"]
    ref_ds = datasets["reference"]

    encoded_test = encode_dataset(model, test_ds, cfg, mean_ld, device)
    encoded_ref = encode_dataset(model, ref_ds, cfg, mean_ld, device)

    test_std = standardize(encoded_test.theta, stats)
    ref_std = standardize(encoded_ref.theta, stats)

    correct_qi = _find_correct_r1_indices(
        test_std, ref_std, encoded_test.labels, encoded_ref.labels
    )
    if not correct_qi:
        raise RuntimeError("No correct R@1 matches found in the test set.")

    num = min(args.num_samples, len(correct_qi))
    selected = rng.choice(correct_qi, size=num, replace=False)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
        import umap
    except ImportError as exc:
        raise RuntimeError("matplotlib and umap-learn are required") from exc

    all_embeddings = np.vstack([test_std, ref_std])
    all_source = ["test"] * test_std.shape[0] + ["ref"] * ref_std.shape[0]
    all_labels = encoded_test.labels + encoded_ref.labels

    reducer = umap.UMAP(n_components=2, random_state=args.seed, n_neighbors=20, min_dist=0.2)
    coords_2d = reducer.fit_transform(all_embeddings)

    test_coords = coords_2d[: test_std.shape[0]]
    ref_coords = coords_2d[test_std.shape[0] :]

    out_dir = ensure_dir(args.output_dir)

    for rank, qi in enumerate(selected):
        r1_idx, r1_dist = _get_r1_match(test_std[qi], ref_std)
        query_label = encoded_test.labels[qi]
        ref_label = encoded_ref.labels[r1_idx]

        query_sample = test_ds[int(qi)]
        ref_sample = ref_ds[int(r1_idx)]

        query_mask = np.asarray(query_sample["mask"], dtype=np.bool_)
        ref_mask = np.asarray(ref_sample["mask"], dtype=np.bool_)
        query_rgb = query_sample.get("rgb")
        ref_rgb = ref_sample.get("rgb")

        if query_rgb is not None:
            query_img = _crop_instance(np.asarray(query_rgb, dtype=np.uint8), query_mask)
        else:
            query_img = np.asarray(query_mask, dtype=np.uint8) * 255

        if ref_rgb is not None:
            ref_img = _crop_instance(np.asarray(ref_rgb, dtype=np.uint8), ref_mask)
        else:
            ref_img = np.asarray(ref_mask, dtype=np.uint8) * 255

        fig, axes = plt.subplots(1, 3, figsize=(16, 5), gridspec_kw={"width_ratios": [1, 1, 1.6]})

        axes[0].imshow(query_img, interpolation="bilinear")
        axes[0].set_title(f"CTX-UXO Query\n({CLASS_DISPLAY.get(query_label, query_label)})", fontsize=11, fontweight="bold")
        axes[0].axis("off")

        axes[1].imshow(ref_img, interpolation="bilinear")
        axes[1].set_title(f"CAT-UXO R@1 Match\n({CLASS_DISPLAY.get(ref_label, ref_label)})", fontsize=11, fontweight="bold")
        axes[1].axis("off")

        ax_emb = axes[2]
        ref_classes = sorted(set(encoded_ref.labels))
        for cls in ref_classes:
            cls_mask_ref = [j for j, l in enumerate(encoded_ref.labels) if l == cls]
            colour = CLASS_COLOURS.get(cls, "#9E9E9E")
            ax_emb.scatter(
                ref_coords[cls_mask_ref, 0],
                ref_coords[cls_mask_ref, 1],
                c=colour,
                s=18,
                alpha=0.45,
                label=CLASS_DISPLAY.get(cls, cls),
                edgecolors="none",
            )

        qx, qy = float(test_coords[qi, 0]), float(test_coords[qi, 1])
        ax_emb.scatter(
            [qx], [qy],
            c="red",
            s=200,
            marker="*",
            zorder=10,
            edgecolors="black",
            linewidths=0.6,
            label="Test Query",
        )

        rx, ry = float(ref_coords[r1_idx, 0]), float(ref_coords[r1_idx, 1])
        ax_emb.plot(
            [qx, rx], [qy, ry],
            color="red",
            linewidth=1.8,
            linestyle="--",
            zorder=5,
        )
        mid_x = 0.5 * (qx + rx)
        low_y = min(qy, ry)
        ax_emb.annotate(
            f"d = {r1_dist:.2f}",
            xy=(mid_x, low_y),
            xytext=(0, -18),
            textcoords="offset points",
            fontsize=24,
            fontweight="bold",
            color="red",
            ha="center",
            va="top",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="red", alpha=0.85),
        )

        ax_emb.scatter(
            [rx], [ry],
            c=CLASS_COLOURS.get(ref_label, "#9E9E9E"),
            s=120,
            marker="D",
            zorder=9,
            edgecolors="red",
            linewidths=1.5,
        )

        ax_emb.set_title("Embedding Space (UMAP)", fontsize=36, fontweight="bold")
        ax_emb.set_xlabel("UMAP-1", fontsize=36)
        ax_emb.set_ylabel("UMAP-2", fontsize=36)

        legend_handles = []
        for cls in ref_classes:
            colour = CLASS_COLOURS.get(cls, "#9E9E9E")
            legend_handles.append(
                Line2D([0], [0], marker="o", color="w", markerfacecolor=colour,
                       markersize=7, label=CLASS_DISPLAY.get(cls, cls))
            )
        legend_handles.append(
            Line2D([0], [0], marker="*", color="w", markerfacecolor="red",
                   markersize=12, markeredgecolor="black", label="Test Query")
        )
        legend_handles.append(
            Line2D([0], [0], marker="D", color="w", markerfacecolor="gray",
                   markersize=7, markeredgecolor="red", markeredgewidth=1.5,
                   label="R@1 Match")
        )
        legend_handles.append(
            Line2D([0], [0], color="red", linestyle="--", linewidth=1.5,
                   label="Euclidean Distance")
        )
        ax_emb.legend(handles=legend_handles, fontsize=7, loc="best", framealpha=0.8)

        fig.tight_layout()
        out_path = out_dir / f"qualitative_{rank:03d}_{encoded_test.sample_ids[qi]}.png"
        fig.savefig(out_path, dpi=args.dpi, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved: {out_path}")

    print(f"\nGenerated {num} qualitative figures in {out_dir}")


if __name__ == "__main__":
    main()
