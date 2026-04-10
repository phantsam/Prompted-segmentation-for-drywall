"""
GroundedSAM 2 Pipeline for Drywall QA
======================================
Stage 1: Zero-shot inference (run first, ~1 hour)
Stage 2: SAM 2 fine-tuning on crack GT masks (run if zero-shot > 0.40)

Setup:
  pip install groundingdino-py
  pip install git+https://github.com/facebookresearch/sam2.git
  wget https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_large.pt
  wget https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth
  wget https://raw.githubusercontent.com/IDEA-Research/GroundingDINO/main/groundingdino/config/GroundingDINO_SwinT_OGC.py

Run:
  python grounded_sam2.py --mode zeroshot      # Stage 1: fast evaluation
  python grounded_sam2.py --mode finetune      # Stage 2: SAM2 fine-tuning
  python grounded_sam2.py --mode inference     # Stage 2: inference after fine-tune
"""

import argparse, random, os, json, time, shutil
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import cv2
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm

from pycocotools.coco import COCO
from pycocotools import mask as coco_mask_utils

# ── Paths ──────────────────────────────────────────────────────────────────
CRACK_ROOT    = Path("/home/prjgnn/cracks-1")
DRYWALL_ROOT  = Path("/home/prjgnn/Drywall-Join-Detect-1")
CRACK_MASKS   = Path("/home/prjgnn/crack_masks")        # pre-existing polygon masks
DRYWALL_MASKS = Path("/home/prjgnn/drywall_sam_masks")  # pre-existing SAM masks
OUTPUT_DIR    = Path("/home/prjgnn/predictions_gsam2")
CKPT_SAM2 = "/home/prjgnn/sam2_hiera_large.pt"
CFG_SAM2  = "sam2_hiera_l"  # ← correct config name (l not large)
CKPT_DINO     = "/home/prjgnn/groundingdino_swint_ogc.pth"
CFG_DINO      = "/home/prjgnn/GroundingDINO_SwinT_OGC.py"
CKPT_FT       = "/home/prjgnn/sam2_finetuned.pt"

SEED = 42
random.seed(SEED); np.random.seed(SEED)
torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE} | Seed: {SEED}")

# ── Text prompts per class ─────────────────────────────────────────────────
# GroundingDINO works best with short, concrete noun phrases
CRACK_CAPTION   = "crack . wall crack . surface crack"
DRYWALL_CAPTION = "drywall joint . tape joint . seam"

# ── Metrics ───────────────────────────────────────────────────────────────
def compute_metrics(pred, gt, threshold=0.5):
    pb = (pred > threshold).astype(bool)
    gb = (gt   > 0.5).astype(bool)
    inter = (pb & gb).sum()
    union = (pb | gb).sum()
    iou  = (inter + 1e-6) / (union + 1e-6)
    dice = (2*inter + 1e-6) / (pb.sum() + gb.sum() + 1e-6)
    return float(iou), float(dice)


def load_gt_masks_for_split(ann_path, mask_dir):
    """Returns list of (image_path, mask_array, image_id)"""
    with open(ann_path) as f:
        ann = json.load(f)
    results = []
    for img_meta in ann["images"]:
        mask_path = mask_dir / f"{img_meta['id']:06d}_mask.png"
        if not mask_path.exists():
            continue
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            continue
        results.append((img_meta, mask))
    return results, ann


# ══════════════════════════════════════════════════════════════════════════
# STAGE 1: ZERO-SHOT GROUNDED SAM 2
# ══════════════════════════════════════════════════════════════════════════
def run_zeroshot():
    print("\n" + "="*60)
    print("STAGE 1: ZERO-SHOT GroundedSAM 2")
    print("="*60)

    # ── Load GroundingDINO ──
    from groundingdino.util.inference import load_model, load_image, predict
    print("Loading GroundingDINO...")
    dino = load_model(CFG_DINO, CKPT_DINO)
    dino.eval()

    # ── Load SAM 2 ──
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    print("Loading SAM 2...")
    sam2_model = build_sam2(CFG_SAM2, CKPT_SAM2, device=DEVICE)
    sam2_predictor = SAM2ImagePredictor(sam2_model)

    OUTPUT_DIR.mkdir(exist_ok=True)

    def predict_masks(img_path, caption, sam2_predictor, dino,
                      box_thresh=0.3, text_thresh=0.25):
        """
        Run GroundingDINO to get boxes, then SAM2 to get masks.
        Returns combined binary mask (H, W) uint8 {0, 255}
        """
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            return None
        H, W = img_bgr.shape[:2]
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        # GroundingDINO: image needs to be loaded via their util
        image_source, image_transformed = load_image(str(img_path))

        boxes, scores, phrases = predict(
            model=dino,
            image=image_transformed,
            caption=caption,
            box_threshold=box_thresh,
            text_threshold=text_thresh,
            device=DEVICE
        )

        if len(boxes) == 0:
            return np.zeros((H, W), dtype=np.uint8)

        # Convert from normalized [cx, cy, w, h] to [x1, y1, x2, y2] in pixels
        boxes_xyxy = boxes.clone()
        boxes_xyxy[:, 0] = (boxes[:, 0] - boxes[:, 2]/2) * W
        boxes_xyxy[:, 1] = (boxes[:, 1] - boxes[:, 3]/2) * H
        boxes_xyxy[:, 2] = (boxes[:, 0] + boxes[:, 2]/2) * W
        boxes_xyxy[:, 3] = (boxes[:, 1] + boxes[:, 3]/2) * H
        boxes_xyxy = boxes_xyxy.cpu().numpy()

        # SAM 2: predict mask for each box
        sam2_predictor.set_image(img_rgb)
        combined = np.zeros((H, W), dtype=bool)

        for box in boxes_xyxy:
            masks, mask_scores, _ = sam2_predictor.predict(
                box=box,
                multimask_output=True
            )
            best = masks[np.argmax(mask_scores)]
            combined |= best.astype(bool)

        return (combined.astype(np.uint8) * 255)

    # ── Evaluate on CRACK val ──
    print("\nEvaluating on CRACK validation set...")
    crack_data, _ = load_gt_masks_for_split(
        CRACK_ROOT / "valid" / "_annotations.coco.json",
        CRACK_MASKS / "valid"
    )
    crack_ious, crack_dices = [], []
    for img_meta, gt_mask in tqdm(crack_data[:201], desc="Crack val"):
        img_path = CRACK_ROOT / "valid" / img_meta["file_name"]
        pred = predict_masks(img_path, CRACK_CAPTION, sam2_predictor, dino)
        if pred is None:
            continue
        # Resize pred to match GT size
        pred_r = cv2.resize(pred, (gt_mask.shape[1], gt_mask.shape[0]),
                            interpolation=cv2.INTER_NEAREST)
        iou, dice = compute_metrics(pred_r.astype(float)/255, gt_mask.astype(float)/255)
        crack_ious.append(iou); crack_dices.append(dice)

        slug = "segment_crack"
        cv2.imwrite(str(OUTPUT_DIR / f"{img_meta['id']}__{slug}.png"), pred_r)

    # ── Evaluate on DRYWALL val ──
    print("\nEvaluating on DRYWALL validation set...")
    drywall_data, _ = load_gt_masks_for_split(
        DRYWALL_ROOT / "valid" / "_annotations.coco.json",
        DRYWALL_MASKS / "valid"
    )
    dry_ious, dry_dices = [], []
    for img_meta, gt_mask in tqdm(drywall_data, desc="Drywall val"):
        img_path = DRYWALL_ROOT / "valid" / img_meta["file_name"]
        pred = predict_masks(img_path, DRYWALL_CAPTION, sam2_predictor, dino)
        if pred is None:
            continue
        pred_r = cv2.resize(pred, (gt_mask.shape[1], gt_mask.shape[0]),
                            interpolation=cv2.INTER_NEAREST)
        iou, dice = compute_metrics(pred_r.astype(float)/255, gt_mask.astype(float)/255)
        dry_ious.append(iou); dry_dices.append(dice)

        slug = "segment_taping_area"
        cv2.imwrite(str(OUTPUT_DIR / f"{img_meta['id']}__{slug}.png"), pred_r)

    crack_iou  = np.mean(crack_ious);  crack_dice  = np.mean(crack_dices)
    dry_iou    = np.mean(dry_ious);    dry_dice    = np.mean(dry_dices)

    print("\n" + "="*60)
    print("ZERO-SHOT RESULTS SUMMARY")
    print("="*60)
    print(f"{'Prompt':<30} {'mIoU':>8} {'Dice':>8}")
    print("-"*60)
    print(f"{'segment crack':<30} {crack_iou:>8.4f} {crack_dice:>8.4f}")
    print(f"{'segment taping area':<30} {dry_iou:>8.4f} {dry_dice:>8.4f}")
    print("-"*60)
    print(f"{'Average':<30} {(crack_iou+dry_iou)/2:>8.4f}")
    print("="*60)
    print(f"\nBaseline (CLIPSeg) avg: 0.3978")
    print(f"This run avg:           {(crack_iou+dry_iou)/2:.4f}")
    delta = (crack_iou+dry_iou)/2 - 0.3978
    print(f"Delta:                  {delta:+.4f}")

    if (crack_iou+dry_iou)/2 > 0.3978:
        print("\n✅ Zero-shot beats baseline! Proceed to fine-tuning.")
    else:
        print("\n⚠️  Zero-shot below baseline. Consider using baseline for submission.")

    return crack_iou, dry_iou


# ══════════════════════════════════════════════════════════════════════════
# STAGE 2: SAM 2 FINE-TUNING ON CRACK GT MASKS
# ══════════════════════════════════════════════════════════════════════════
class CrackFinetuneDataset(Dataset):
    """
    Dataset for SAM 2 fine-tuning.
    Uses crack polygon GT masks as supervision.
    Uses bounding box of GT mask as box prompt (derived from annotation bbox).
    """
    def __init__(self, ann_path, img_dir, mask_dir, is_train=True):
        with open(ann_path) as f:
            ann = json.load(f)

        # Build image_id -> annotations map
        img_to_anns = defaultdict(list)
        for a in ann["annotations"]:
            img_to_anns[a["image_id"]].append(a)

        self.samples = []
        for img_meta in ann["images"]:
            mask_path = mask_dir / f"{img_meta['id']:06d}_mask.png"
            if not mask_path.exists():
                continue
            anns = img_to_anns[img_meta["id"]]
            if not anns:
                continue
            # Use first annotation's bbox as prompt
            # (multiple anns → union mask already in mask_path)
            bboxes = [a["bbox"] for a in anns]
            self.samples.append({
                "img_path":  img_dir / img_meta["file_name"],
                "mask_path": mask_path,
                "bboxes":    bboxes,
                "img_id":    img_meta["id"],
                "H":         img_meta["height"],
                "W":         img_meta["width"],
            })

        print(f"  SAM2 finetune dataset: {len(self.samples)} samples from {img_dir}")
        self.is_train = is_train

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        img_bgr = cv2.imread(str(s["img_path"]))
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        mask    = cv2.imread(str(s["mask_path"]), cv2.IMREAD_GRAYSCALE)
        H, W    = s["H"], s["W"]

        # Pick a random bbox from the annotations as prompt
        bbox = random.choice(s["bboxes"])
        x, y, bw, bh = bbox
        box_xyxy = np.array([
            max(0, x), max(0, y),
            min(W, x+bw), min(H, y+bh)
        ], dtype=float)

        gt_mask = (mask > 127).astype(np.float32)  # (H, W) in {0,1}

        return {
            "image":    img_rgb,          # (H, W, 3) uint8
            "gt_mask":  gt_mask,          # (H, W) float
            "box":      box_xyxy,         # (4,) float
            "img_id":   s["img_id"],
        }


def run_finetune():
    print("\n" + "="*60)
    print("STAGE 2: SAM 2 FINE-TUNING")
    print("="*60)

    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    print("Loading SAM 2...")
    sam2_model = build_sam2(CFG_SAM2, CKPT_SAM2, device=DEVICE)

    # Unfreeze only mask decoder + memory attention — keep image encoder frozen
    for name, param in sam2_model.named_parameters():
        param.requires_grad = (
            "mask_decoder"     in name or
            "memory_attention" in name
        )

    trainable = sum(p.numel() for p in sam2_model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in sam2_model.parameters())
    print(f"Trainable: {trainable:,} / {total:,} ({100*trainable/total:.1f}%)")

    predictor = SAM2ImagePredictor(sam2_model)

    # Build datasets — crack only (polygon GT masks, highest quality)
    crack_train_ds = CrackFinetuneDataset(
        CRACK_ROOT / "train" / "_annotations.coco.json",
        CRACK_ROOT / "train",
        CRACK_MASKS / "train",
        is_train=True
    )
    crack_val_ds = CrackFinetuneDataset(
        CRACK_ROOT / "valid" / "_annotations.coco.json",
        CRACK_ROOT / "valid",
        CRACK_MASKS / "valid",
        is_train=False
    )

    EPOCHS     = 10   # SAM2 converges fast
    LR         = 1e-5
    BATCH_SIZE = 4    # SAM2 processes one image at a time; we accumulate

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, sam2_model.parameters()),
        lr=LR, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_iou = 0.0
    history  = {"train_loss": [], "val_iou": []}

    print(f"\nFine-tuning SAM2 for {EPOCHS} epochs on crack dataset...")
    print(f"LR: {LR} | Batch: {BATCH_SIZE} (gradient accumulation)\n")

    for epoch in range(1, EPOCHS + 1):
        sam2_model.train()
        total_loss = 0.0
        t0 = time.time()

        # SAM2 predictor processes one image at a time
        # We do gradient accumulation for effective batch size
        optimizer.zero_grad()
        accum_steps = 0

        for i, sample in enumerate(tqdm(crack_train_ds, desc=f"Epoch {epoch:02d}", leave=False)):
            img_rgb = sample["image"]
            gt_mask = torch.from_numpy(sample["gt_mask"]).unsqueeze(0).unsqueeze(0).to(DEVICE)  # (1,1,H,W)
            box     = sample["box"]

            with torch.autocast("cuda", dtype=torch.bfloat16):
                predictor.set_image(img_rgb)
                masks, scores, _ = predictor.predict(
                    box=box,
                    multimask_output=False
                )
                # masks: (1, H, W) bool → we need logits
                # SAM2 predictor returns binary masks; use _features for training
                # Use low-res logits from the model directly
                pred_logits = predictor._prev_pred_logits  # (1, 1, 256, 256)
                if pred_logits is None:
                    continue

                # Resize GT to match logit resolution
                h_l, w_l = pred_logits.shape[-2], pred_logits.shape[-1]
                gt_resized = F.interpolate(
                    gt_mask.float(), size=(h_l, w_l),
                    mode="bilinear", align_corners=False
                )

                loss = F.binary_cross_entropy_with_logits(pred_logits, gt_resized)
                loss = loss / BATCH_SIZE  # normalize for accumulation

            loss.backward()
            accum_steps += 1
            total_loss  += loss.item() * BATCH_SIZE

            if accum_steps == BATCH_SIZE:
                torch.nn.utils.clip_grad_norm_(sam2_model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()
                accum_steps = 0

        # Final step if remainder
        if accum_steps > 0:
            torch.nn.utils.clip_grad_norm_(sam2_model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad()

        scheduler.step()
        avg_loss = total_loss / len(crack_train_ds)

        # Validation
        sam2_model.eval()
        val_ious = []
        with torch.no_grad():
            for sample in tqdm(crack_val_ds, desc="Val", leave=False):
                img_rgb = sample["image"]
                gt_mask = sample["gt_mask"]
                box     = sample["box"]
                predictor.set_image(img_rgb)
                masks, _, _ = predictor.predict(box=box, multimask_output=False)
                pred = masks[0].astype(float)
                iou, _ = compute_metrics(pred, gt_mask)
                val_ious.append(iou)

        val_iou = np.mean(val_ious)
        history["train_loss"].append(avg_loss)
        history["val_iou"].append(val_iou)

        print(f"Epoch {epoch:02d}/{EPOCHS} [{time.time()-t0:.0f}s] | "
              f"Loss: {avg_loss:.4f} | Crack val mIoU: {val_iou:.4f}")

        if val_iou > best_iou:
            best_iou = val_iou
            torch.save(sam2_model.state_dict(), CKPT_FT)
            print(f"  ✅ Best model saved (mIoU={val_iou:.4f})")

    print(f"\nFine-tuning complete. Best crack val mIoU: {best_iou:.4f}")
    print(f"Baseline CLIPSeg crack mIoU: 0.4734")
    delta = best_iou - 0.4734
    print(f"Delta vs baseline: {delta:+.4f}")

    # Plot
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(history["train_loss"], color="red"); ax[0].set_title("Train Loss")
    ax[1].plot(history["val_iou"],    color="orange"); ax[1].set_title("Crack Val mIoU")
    ax[1].axhline(0.4734, color="gray", linestyle="--", label="CLIPSeg baseline")
    ax[1].legend()
    plt.tight_layout()
    plt.savefig("/home/prjgnn/sam2_finetune_curves.png", dpi=120)
    print("Training curves saved.")

    return best_iou


# ══════════════════════════════════════════════════════════════════════════
# STAGE 2B: INFERENCE AFTER FINE-TUNING
# ══════════════════════════════════════════════════════════════════════════
def run_inference_finetuned():
    print("\n" + "="*60)
    print("STAGE 2B: INFERENCE WITH FINE-TUNED SAM 2 + GROUNDING DINO")
    print("="*60)

    from groundingdino.util.inference import load_model, load_image, predict
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    print("Loading GroundingDINO...")
    dino = load_model(CFG_DINO, CKPT_DINO)
    dino.eval()

    print("Loading fine-tuned SAM 2...")
    sam2_model = build_sam2(CFG_SAM2, CKPT_SAM2, device=DEVICE)
    sam2_model.load_state_dict(torch.load(CKPT_FT, map_location=DEVICE))
    sam2_model.eval()
    predictor = SAM2ImagePredictor(sam2_model)

    OUTPUT_DIR.mkdir(exist_ok=True)

    def predict_with_finetuned(img_path, caption, box_thresh=0.25):
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            return None
        H, W    = img_bgr.shape[:2]
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        image_source, image_t = load_image(str(img_path))

        boxes, scores, _ = predict(
            model=dino, image=image_t, caption=caption,
            box_threshold=box_thresh, text_threshold=0.25, device=DEVICE
        )

        if len(boxes) == 0:
            return np.zeros((H, W), dtype=np.uint8)

        boxes_xyxy = boxes.clone()
        boxes_xyxy[:, 0] = (boxes[:, 0] - boxes[:, 2]/2) * W
        boxes_xyxy[:, 1] = (boxes[:, 1] - boxes[:, 3]/2) * H
        boxes_xyxy[:, 2] = (boxes[:, 0] + boxes[:, 2]/2) * W
        boxes_xyxy[:, 3] = (boxes[:, 1] + boxes[:, 3]/2) * H
        boxes_xyxy = boxes_xyxy.cpu().numpy()

        predictor.set_image(img_rgb)
        combined = np.zeros((H, W), dtype=bool)
        for box in boxes_xyxy:
            masks, _, _ = predictor.predict(box=box, multimask_output=False)
            combined |= masks[0]

        return (combined.astype(np.uint8) * 255)

    # Evaluate cracks
    print("\nEvaluating cracks...")
    crack_data, _ = load_gt_masks_for_split(
        CRACK_ROOT / "valid" / "_annotations.coco.json",
        CRACK_MASKS / "valid"
    )
    crack_ious, crack_dices = [], []
    for img_meta, gt_mask in tqdm(crack_data, desc="Crack val"):
        img_path = CRACK_ROOT / "valid" / img_meta["file_name"]
        pred = predict_with_finetuned(img_path, CRACK_CAPTION)
        if pred is None: continue
        pred_r = cv2.resize(pred, (gt_mask.shape[1], gt_mask.shape[0]),
                            interpolation=cv2.INTER_NEAREST)
        iou, dice = compute_metrics(pred_r/255.0, gt_mask/255.0)
        crack_ious.append(iou); crack_dices.append(dice)
        cv2.imwrite(str(OUTPUT_DIR / f"{img_meta['id']}__segment_crack.png"), pred_r)

    # Evaluate drywall (zero-shot only — no fine-tuning for drywall)
    print("\nEvaluating drywall (zero-shot)...")
    drywall_data, _ = load_gt_masks_for_split(
        DRYWALL_ROOT / "valid" / "_annotations.coco.json",
        DRYWALL_MASKS / "valid"
    )
    dry_ious, dry_dices = [], []
    for img_meta, gt_mask in tqdm(drywall_data, desc="Drywall val"):
        img_path = DRYWALL_ROOT / "valid" / img_meta["file_name"]
        pred = predict_with_finetuned(img_path, DRYWALL_CAPTION, box_thresh=0.20)
        if pred is None: continue
        pred_r = cv2.resize(pred, (gt_mask.shape[1], gt_mask.shape[0]),
                            interpolation=cv2.INTER_NEAREST)
        iou, dice = compute_metrics(pred_r/255.0, gt_mask/255.0)
        dry_ious.append(iou); dry_dices.append(dice)
        cv2.imwrite(str(OUTPUT_DIR / f"{img_meta['id']}__segment_taping_area.png"), pred_r)

    crack_iou = np.mean(crack_ious); crack_dice = np.mean(crack_dices)
    dry_iou   = np.mean(dry_ious);   dry_dice   = np.mean(dry_dices)

    print("\n" + "="*60)
    print("FINAL RESULTS — Fine-tuned GroundedSAM2")
    print("="*60)
    print(f"{'Prompt':<30} {'mIoU':>8} {'Dice':>8}")
    print("-"*60)
    print(f"{'segment crack':<30} {crack_iou:>8.4f} {crack_dice:>8.4f}")
    print(f"{'segment taping area':<30} {dry_iou:>8.4f} {dry_dice:>8.4f}")
    print("-"*60)
    print(f"{'Average':<30} {(crack_iou+dry_iou)/2:>8.4f}")
    print("="*60)
    print(f"\nCLIPSeg baseline avg:  0.3978")
    print(f"This run avg:          {(crack_iou+dry_iou)/2:.4f}")
    print(f"Delta:                 {(crack_iou+dry_iou)/2 - 0.3978:+.4f}")

    shutil.make_archive("/home/prjgnn/predictions_gsam2", "zip",
                        str(OUTPUT_DIR))
    print("\npredictions_gsam2.zip saved.")


# ══════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["zeroshot", "finetune", "inference"],
                        default="zeroshot",
                        help="zeroshot: fast eval | finetune: train SAM2 | inference: eval fine-tuned")
    args = parser.parse_args()

    if args.mode == "zeroshot":
        run_zeroshot()

    elif args.mode == "finetune":
        best = run_finetune()
        print(f"\nDone. Best crack mIoU: {best:.4f}")
        print("Now run: python grounded_sam2.py --mode inference")

    elif args.mode == "inference":
        run_inference_finetuned()