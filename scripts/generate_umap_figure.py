#!/usr/bin/env python3
"""Generate UMAP convergence visualisation for Grenade class (T=0..3).

Shows all reference (green) and test (red) embeddings in a shared 2D UMAP
space at T=0 (raw profile), T=1, T=2, and T=3.  Each depth panel has a
convex-hull outline encircling all points; legend contains only
"Reference" and "Field test".

Output: images/umap_grenade_convergence.pdf + .png
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.spatial import ConvexHull


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from uxo_unfolded.config import load_config
from uxo_unfolded.data import build_datasets, preprocess_mask
from uxo_unfolded.models import extract_theta_numpy
from uxo_unfolded.evaluation.retrieval import (
    encode_dataset,
    load_checkpoint_model,
    compute_theta_stats,
    standardize,
)

import torch


CONFIG_PATH = ROOT / "configs" / "paper_default.yaml"

CHECKPOINTS = {
    1: ROOT / "outputs_final" / "ablation_depth_T1" / "checkpoints" / "best.pt",
    2: ROOT / "outputs_final" / "ablation_depth_T2" / "checkpoints" / "best.pt",
    3: ROOT / "outputs_final" / "ablation_depth_T3" / "checkpoints" / "best.pt",
}


T5_THETA_STATS = ROOT / "outputs_final" / "16feb" / "theta_stats.npz"
T5_CHECKPOINT  = ROOT / "outputs_final" / "16feb" / "checkpoints" / "best.pt"

OUTPUT_PATH = ROOT / "images" / "umap_grenade_convergence.pdf"
TARGET_CLASS = "grenade"

RANDOM_SEED = 42
UMAP_N_NEIGHBORS = 20
UMAP_MIN_DIST = 0.3


HULL_COLORS = {
  #  0: "#4B0082",   # dark indigo
    1: "#8B4513",   # saddle brown
    2: "#888888",   # grey
    3: "#000000",   # black
}
HULL_LW = 1.8
HULL_ALPHA = 0.7


REF_COLOR  = "#2ca02c"  # green
TEST_COLOR = "#d62728"  # red



def filter_class(dataset, class_name: str):
    """Return only instances whose label matches *class_name*."""
    items = []
    for idx, rec in enumerate(dataset.records):
        if str(rec.label).lower() == class_name.lower():
            try:
                items.append(dataset[idx])
            except FileNotFoundError:
                continue
    return items


def encode_raw(samples: list, cfg, mean_ld: float) -> np.ndarray:
    """Encode samples using raw observed profiles (T=0: no unfolding)."""
    theta_list = []
    for sample in samples:
        mask = np.asarray(sample["mask"], dtype=np.bool_)
        prep = preprocess_mask(mask, cfg.preprocess)
        if prep.valid_bins == 0:
            r_obs = np.zeros(cfg.model.profile_bins, dtype=np.float32)
            validity = np.zeros_like(r_obs, dtype=np.float32)
            ld = mean_ld
            eig_ratio = cfg.preprocess.isotropy_threshold
        else:
            r_obs = prep.profile
            validity = prep.validity
            ld = prep.length_diameter
            eig_ratio = prep.eigen_ratio

        theta = extract_theta_numpy(
            profile=r_obs, validity=validity,
            length_diameter=ld, eigen_ratio=eig_ratio,
            mean_length_diameter=mean_ld,
            preprocess_cfg=cfg.preprocess, model_cfg=cfg.model,
        )
        theta_list.append(theta)

    if not theta_list:
        return np.zeros((0, cfg.model.embedding_dim), dtype=np.float32)
    return np.stack(theta_list, axis=0)


def draw_hull_outline(ax, points_2d, color, linewidth, alpha, zorder=2):
    """Draw convex-hull outline (no legend entry)."""
    if len(points_2d) < 3:
        return
    try:
        hull = ConvexHull(points_2d)
        verts = points_2d[hull.vertices]
        verts = np.vstack([verts, verts[0]])
        ax.plot(verts[:, 0], verts[:, 1], color=color,
                linewidth=linewidth, alpha=alpha, zorder=zorder)
    except Exception:
        pass


def main() -> None:
    try:
        import umap
    except ImportError:
        print("Installing umap-learn...")
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "umap-learn"])
        import umap

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    cfg = load_config(str(CONFIG_PATH))
    datasets = build_datasets(cfg.data, seed=RANDOM_SEED)
    test_ds = datasets["field_test"]
    ref_ds  = datasets["reference"]

    test_items = filter_class(test_ds, TARGET_CLASS)
    ref_items  = filter_class(ref_ds, TARGET_CLASS)
    print(f"Grenade — test: {len(test_items)}, reference: {len(ref_items)}")

    if not test_items or not ref_items:
        print("ERROR: no data found. Run prepare_real_data.py first.")
        return

    # Get mean L/D from T=5 checkpoint
    ckpt5, _ = load_checkpoint_model(T5_CHECKPOINT, device)
    mean_ld = float(ckpt5.get("mean_length_diameter", 3.0))

 
    models = {}
    for T, path in CHECKPOINTS.items():
        print(f"Loading T={T} checkpoint...")
        ckpt, model = load_checkpoint_model(path, device)
        models[T] = (ckpt, model)


    from uxo_unfolded.evaluation.retrieval import ThetaStats
    if T5_THETA_STATS.exists():
        sd = np.load(str(T5_THETA_STATS))
        stats = ThetaStats(mean=sd["mean"], std=sd["std"])
    else:
        stats = compute_theta_stats(
            encode_dataset(models[3][1], ref_items, cfg, mean_ld, device).theta
        )


    depths = [1, 2, 3]
    thetas: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    print("Encoding T=0 (raw)...")
    # thetas[0] = (encode_raw(test_items, cfg, mean_ld),
    #              encode_raw(ref_items, cfg, mean_ld))

    for T, (ckpt, model) in models.items():
        print(f"Encoding T={T}...")
        mld = float(ckpt.get("mean_length_diameter", mean_ld))
        thetas[T] = (
            encode_dataset(model, test_items, cfg, mld, device).theta,
            encode_dataset(model, ref_items,  cfg, mld, device).theta,
        )

    # Standardise
    for T in depths:
        thetas[T] = (standardize(thetas[T][0], stats),
                     standardize(thetas[T][1], stats))

 
    all_blocks, block_info = [], []
    for T in depths:
        for role, arr in [("test", thetas[T][0]), ("ref", thetas[T][1])]:
            all_blocks.append(arr)
            block_info.append((T, role, arr.shape[0]))

    all_theta = np.vstack(all_blocks)
    print(f"Total points for UMAP: {all_theta.shape[0]}")

    print("Running UMAP...")
    reducer = umap.UMAP(
        n_neighbors=UMAP_N_NEIGHBORS, min_dist=UMAP_MIN_DIST,
        n_components=2, random_state=RANDOM_SEED, metric="euclidean",
    )
    emb_2d = reducer.fit_transform(all_theta)

    pts = {}
    offset = 0
    for T, role, n in block_info:
        pts[(T, role)] = emb_2d[offset: offset + n]
        offset += n

    fig, axes = plt.subplots(1, 3, figsize=(28, 7), dpi=150)

    for ax, T in zip(axes, depths):
        p_test = pts[(T, "test")]
        p_ref  = pts[(T, "ref")]

      
        ax.scatter(p_ref[:, 0], p_ref[:, 1],
                   s=20, c=REF_COLOR, edgecolors="none", alpha=0.6, zorder=3)
        ax.scatter(p_test[:, 0], p_test[:, 1],
                   s=20, c=TEST_COLOR, edgecolors="none", alpha=0.6, zorder=3)

 
        all_pts = np.vstack([p_test, p_ref])
        draw_hull_outline(ax, all_pts, HULL_COLORS[T], HULL_LW, HULL_ALPHA, zorder=4)

        ax.set_title(f"$T = {T}$", fontsize=50, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("UMAP-1", fontsize=36)
        if T == 1:
            ax.set_ylabel("UMAP-2", fontsize=36)

 
    legend_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=REF_COLOR,
               markersize=50, label="Reference"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=TEST_COLOR,
               markersize=50, label="Field test"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=2,
               fontsize=50, frameon=True, edgecolor="gray", framealpha=0.9,
               bbox_to_anchor=(0.5, -0.2))

    plt.tight_layout()
    fig.subplots_adjust(bottom=0.12)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(OUTPUT_PATH), bbox_inches="tight")
    fig.savefig(str(OUTPUT_PATH).replace(".pdf", ".png"), bbox_inches="tight", dpi=200)
    print(f"Saved: {OUTPUT_PATH}")
    print(f"Saved: {str(OUTPUT_PATH).replace('.pdf', '.png')}")
    plt.close(fig)


if __name__ == "__main__":
    main()
