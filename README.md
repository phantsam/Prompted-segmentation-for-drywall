# Prompted Segmentation for Drywall QA

Text conditioned binary segmentation using CLIPSeg + SAM. Give it an image and a prompt, it returns a binary mask.

---

## Task

| Prompt | Target |
|---|---|
| `segment crack` | Wall cracks |
| `segment taping area` | Drywall joint tape |

Output masks are single channel PNGs, values `{0, 255}`, same size as the source image. Filenames: `{image_id}__{prompt}.png`, e.g. `123__segment_crack.png`.

---

## How it works

**CLIPSeg** does the text to mask part. The CLIP backbone encodes both the image and the prompt; a small transformer decoder produces a heatmap from that. It was picked over heavier options like Mask2Former because it doesn't need large pixel annotated datasets to work, which matters when you only have ~800 labeled drywall images.

**SAM vit_b** runs at inference only, sharpening the coarse CLIPSeg output. Connected components get extracted from the probability map, each bounding box goes to SAM, SAM returns cleaner boundaries. It's not involved in training at all.

**CLIP unfreezing:** bottom 10 layers stay frozen, top 2 (indices 10 and 11) are fine tuned at a lower lr (1e-5 vs the decoder's 1e-4). This lets the model pick up construction domain texture without forgetting what CLIP already knows about matching text to images.

---

## Data

| Split | Crack | Drywall | Total |
|---|---|---|---|
| Train | 5,164 | 936 | 6,100 |
| Validation | 201 | 250 | 451 |
| Test | 4 | -- | 4 |

**Crack masks** are from COCO polygon annotations converted to binary PNGs via pycocotools. Clean ground truth.

**Drywall masks** are SAM pseudo labels from bounding boxes -- the dataset has no pixel annotations. SAM picks the most visually obvious region inside each box, which for a well finished joint (designed to blend in) is often the wrong thing entirely: a texture gradient, a shadow, a neighbouring panel. The drywall model is being trained on inconsistent supervision, and that's the main reason it underperforms. Not the architecture.

**Augmentation:** horizontal/vertical flip, +/-15 degree rotation, random resized crop (0.5-1.0 scale), color jitter. WeightedRandomSampler handles the 5.5:1 size imbalance between datasets.

---

## Results

| Prompt | mIoU | Dice | Threshold |
|---|---|---|---|
| segment crack | 0.4734 | 0.6184 | 0.70 |
| segment taping area | 0.3221 | 0.4658 | 0.70 |
| **Average** | **0.3978** | **0.5421** | -- |

The 15 point gap between the two classes held up across every experiment: CLIP unfreezing, clDice loss, morphological mask cleaning, different sampling ratios. Crack performance stayed roughly flat. Drywall got worse whenever anything touched its training data, because the dataset is small enough that losing even 165 samples shifts what the model sees.

| | |
|---|---|
| CLIPSeg | 150.7M params |
| SAM vit_b | 93.7M params |
| Training | ~12 min (20 epochs, 1x H100) |
| Inference | ~10 ms/image |

---

## Running it

```bash
python train_new.py
```

Seed is **42**, set for `random`, `numpy`, `torch`, and `torch.cuda` before anything else runs. `cudnn.deterministic = True`.

Loss: `0.4 * BCE(pos_weight=10) + 0.4 * Dice + 0.2 * Boundary`

Two optimizer param groups: decoder at lr=1e-4, CLIP top-2 at lr=1e-5. CosineAnnealingLR over 20 epochs, gradient clipping at 1.0.

---

## Setup

```bash
pip install torch torchvision transformers pycocotools opencv-python segment-anything
```

Put `sam_vit_b_01ec64.pth` in `/home/prjgnn/` or update `SAM_CKPT` in `train_new.py`.

Datasets go in:
- `/home/prjgnn/cracks-1/` (train / valid / test, each with `_annotations.coco.json`)
- `/home/prjgnn/Drywall-Join-Detect-1/` (train / valid)

---

## Files

| File | What it does |
|---|---|
| `train_new.py` | Everything: mask generation, training, threshold tuning, inference, visuals |
| `sam2train.py` | GroundedSAM2 zero shot run (tested as a comparison, scored 0.20 avg mIoU) |
| `predictions/` | Output masks |
| `training_curves.png` | Loss and mIoU over 20 epochs |
| `visuals_crack_predictions.png` | 4 crack examples: original, GT, prediction |
| `visuals_drywall_predictions.png` | 4 drywall examples: original, GT, prediction |

---

## Datasets

- Drywall: https://universe.roboflow.com/objectdetect-pu6rn/drywall-join-detect
- Cracks: https://universe.roboflow.com/fyp-ny1jt/cracks-3ii36
