# Prompted Segmentation for Drywall QA

Text-conditioned binary segmentation using CLIPSeg + SAM. Given an image and a natural-language prompt, the model produces a binary mask for either wall cracks or drywall taping areas.

---

## Task

| Prompt | Target |
|---|---|
| `segment crack` | Wall cracks (thin, high-contrast structures) |
| `segment taping area` | Drywall joint tape (low-contrast, often invisible when finished) |

Output masks are single-channel PNG files, values `{0, 255}`, same spatial size as the source image. Filenames follow the pattern `{image_id}__{prompt}.png`, e.g. `123__segment_crack.png`.

---

## Approach

**CLIPSeg** handles the text-visual grounding. The CLIP backbone encodes both the image and the text prompt; a lightweight transformer decoder cross-attends text features to visual patch embeddings and produces a segmentation heatmap. This was chosen over heavier alternatives (Mask2Former, direct SAM fine-tuning) because it provides stable text grounding without requiring large pixel-annotated datasets — important given only ~800 labeled drywall images.

**SAM vit_b** is used at inference time only for boundary refinement. After CLIPSeg produces a coarse probability map, connected components are extracted and each one's bounding box is passed to SAM, which returns a sharper mask. SAM is never used during training, so it adds no noise to the training signal.

**Partial CLIP unfreezing:** The bottom 10 CLIP transformer layers stay frozen. The top 2 (indices 10 and 11) are fine-tuned at lr=1e-5 to adapt visual representations to construction-domain textures without losing the text grounding CLIP learned at scale.

---

## Data

| Split | Crack Images | Drywall Images | Total |
|---|---|---|---|
| Train | 5,164 | 936 | 6,100 |
| Validation | 201 | 250 | 451 |
| Test | 4 | — | 4 |

**Crack masks** come from COCO polygon annotations, rasterized to binary PNGs using pycocotools. Ground truth is exact.

**Drywall masks** are SAM pseudo-labels generated from bounding box annotations (the dataset has no pixel masks). SAM segments the most salient region inside each box, which for well-finished joint tape is often a wall texture or shadow rather than the tape itself. This introduces label inconsistency — not just noise — and is the main reason drywall performance lags behind cracks.

**Augmentation:** horizontal/vertical flip, rotation ±15°, random resized crop (scale 0.5–1.0), color jitter. A `WeightedRandomSampler` balances the 5.5:1 crack-to-drywall size ratio.

---

## Results

| Prompt | mIoU | Dice | Threshold |
|---|---|---|---|
| segment crack | 0.4734 | 0.6184 | 0.70 |
| segment taping area | 0.3221 | 0.4658 | 0.70 |
| **Average** | **0.3978** | **0.5421** | — |

The 15-point gap between crack and drywall is a label quality issue, not a model capacity issue. Every architectural intervention tested (CLIP unfreezing, clDice loss, morphological mask cleaning, dataset rebalancing) left crack performance roughly flat while degrading drywall further whenever the small drywall training set was disturbed.

| Model footprint | Value |
|---|---|
| CLIPSeg params | 150.7M |
| SAM vit_b params | 93.7M |
| Total | 244.4M |
| Training time | ~12 min (20 epochs, 1x H100) |
| Avg inference | ~10 ms/image |

---

## Training

```bash
python train_new.py
```

Seed **42** is set globally for `random`, `numpy`, `torch`, and `torch.cuda` before any data loading or model initialization. `torch.backends.cudnn.deterministic = True`.

Loss: `0.4 * BCE(pos_weight=10) + 0.4 * Dice + 0.2 * Boundary`

Optimizer: AdamW with two param groups — decoder at lr=1e-4, CLIP top-2 layers at lr=1e-5. CosineAnnealingLR over 20 epochs. Gradient clipping at 1.0.

---

## Setup

```bash
pip install torch torchvision transformers pycocotools opencv-python segment-anything
```

SAM checkpoint: `sam_vit_b_01ec64.pth` — place in `/home/prjgnn/` or update `SAM_CKPT` in `train_new.py`.

Datasets expected at:
- `/home/prjgnn/cracks-1/` (train / valid / test splits with `_annotations.coco.json`)
- `/home/prjgnn/Drywall-Join-Detect-1/` (train / valid splits)

---

## Files

| File | Description |
|---|---|
| `train_new.py` | Main training script — mask generation, training loop, threshold tuning, inference, visuals |
| `sam2train.py` | GroundedSAM2 zero-shot evaluation (reference experiment) |
| `predictions/` | Output masks: `{id}__{prompt}.png` |
| `training_curves.png` | Loss and mIoU curves over 20 epochs |
| `visuals_crack_predictions.png` | 4-sample visual: original, GT, prediction |
| `visuals_drywall_predictions.png` | 4-sample visual: original, GT, prediction |

---

## Datasets

- Drywall: https://universe.roboflow.com/objectdetect-pu6rn/drywall-join-detect
- Cracks: https://universe.roboflow.com/fyp-ny1jt/cracks-3ii36
