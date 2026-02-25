# Deep Unfolded UXO Retrieval

## License
Code is released under Creative Commons Attribution 4.0 International (CC BY 4.0).
Some third‑party models and tools referenced here are licensed separately.
Please review and follow those licenses when using this code or any pre‑trained weights.


## Install

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

## Prepare Masks

**CTX-UXO field instances** (requires YOLO annotations in `datasets/ctxuxo`):

```bash
python scripts/prepare_ctxuxo_instances.py --ctx-root datasets/ctxuxo
```

**CAT-UXO reference instances** (requires images in `datasets/catuxo`):

```bash
python scripts/prepare_catuxo_sam2_instances.py \
  --cat-root datasets/catuxo \
  --backend transformers \
  --device cuda
```

Or prepare both at once:

```bash
python scripts/prepare_real_data.py \
  --ctx-root datasets/ctxuxo \
  --cat-root datasets/catuxo \
  --prepared-root prepared \
  --manifest-dir data \
  --sam2-model-id facebook/sam2-hiera-small \
  --backend transformers \
  --device cuda
```

This produces `data/ctx_{train,val,test}.csv`, `data/catuxo_reference.csv`, and mask images in `prepared/`.

## Train

```bash
python scripts/train_unfolded.py \
  --config configs/paper_default.yaml \
  --run-name unfolded_shape_paper
```

## Evaluate (Tables 1–2)

```bash
python scripts/eval_retrieval.py \
  --config configs/paper_default.yaml \
  --checkpoint outputs/unfolded_shape_paper/checkpoints/best.pt \
  --theta-stats outputs/unfolded_shape_paper/theta_stats.npz
```

## Baselines (Tables 1–2)

```bash
python scripts/run_benchmarks.py \
  --config configs/paper_default.yaml \
  --run-name baseline_benchmarks \
  --methods direct_shape,prototypical,siamese,cnn_cosine
```

## Ablations (Table 3, Figure 3)

```bash
python scripts/run_unfolded_ablation.py \
  --config configs/paper_default.yaml \
  --mode all \
  --checkpoint outputs/unfolded_shape_paper/checkpoints/best.pt \
  --theta-stats outputs/unfolded_shape_paper/theta_stats.npz \
  --output-dir outputs/ablations
```

## Qualitative Figure (Figure 2)

```bash
python scripts/generate_qualitative_figure.py \
  --config configs/paper_default.yaml \
  --checkpoint outputs/unfolded_shape_paper/checkpoints/best.pt \
  --theta-stats outputs/unfolded_shape_paper/theta_stats.npz \
  --num-samples 5 \
  --output-dir outputs/qualitative_figure
```

## UMAP Visualisation (Figure 4)

```bash
python scripts/generate_umap_figure.py \
  --config configs/paper_default.yaml \
  --checkpoint outputs/unfolded_shape_paper/checkpoints/best.pt \
  --theta-stats outputs/unfolded_shape_paper/theta_stats.npz
```
