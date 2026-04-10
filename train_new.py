"""
Prompted Segmentation for Drywall QA
CLIPSeg + SAM Hybrid Pipeline
Run: python train.py

Improvements over baseline:
  1. Partial CLIP unfreezing (last 2 vision encoder layers, lr=1e-5)
  2. SAM mask quality filter (ratio 0.05-0.80)
  3. Morphological mask cleaning (medianBlur + MORPH_CLOSE on kept masks)
  4. 3:1 crack:drywall sampler ratio
  5. clDice loss (pure PyTorch soft skeletonization, GPU, no scikit-image)
"""

import random, os, json, time, shutil
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, ConcatDataset, WeightedRandomSampler
from torchvision import transforms

import cv2
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm

from transformers import CLIPSegProcessor, CLIPSegForImageSegmentation
from segment_anything import sam_model_registry, SamPredictor
from pycocotools.coco import COCO
from pycocotools import mask as coco_mask_utils

# ── Paths ──────────────────────────────────────────────────────────────────
CRACK_ROOT    = Path("/home/prjgnn/cracks-1")
DRYWALL_ROOT  = Path("/home/prjgnn/Drywall-Join-Detect-1")
DRYWALL_MASKS = Path("/home/prjgnn/drywall_sam_masks")
CRACK_MASKS   = Path("/home/prjgnn/crack_masks")
CKPT_PATH     = "/home/prjgnn/clipseg_best.pth"
OUTPUT_DIR    = Path("/home/prjgnn/predictions")
SAM_CKPT      = "/home/prjgnn/sam_vit_b_01ec64.pth"

# ── Reproducibility ────────────────────────────────────────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE} | Seed: {SEED}")

# ── Validate paths ─────────────────────────────────────────────────────────
print("\n=== PATH VALIDATION ===")
all_ok = True
for split in ["train", "valid", "test"]:
    ann = CRACK_ROOT / split / "_annotations.coco.json"
    ok = ann.exists()
    if not ok: all_ok = False
    print(f"{'✅' if ok else '❌'} Crack  {split}: {ann}")
for split in ["train", "valid"]:
    ann = DRYWALL_ROOT / split / "_annotations.coco.json"
    ok = ann.exists()
    if not ok: all_ok = False
    print(f"{'✅' if ok else '❌'} Drywall {split}: {ann}")
if not all_ok:
    raise RuntimeError("❌ Some paths missing — fix paths above before running.")
print("✅ All paths valid.\n")

# ══════════════════════════════════════════════════════════════════════════════
# STAGE 0A: SAM masks for Drywall (bbox → refined mask)
# ══════════════════════════════════════════════════════════════════════════════
print("Loading SAM...")
sam = sam_model_registry["vit_b"](checkpoint=SAM_CKPT)
sam.to(DEVICE)
sam.eval()
predictor = SamPredictor(sam)
print("SAM loaded.\n")


def generate_sam_masks_for_split(split_dir, ann_path, out_mask_dir):
    out_mask_dir.mkdir(parents=True, exist_ok=True)
    with open(ann_path) as f:
        ann = json.load(f)

    img_to_anns = defaultdict(list)
    for a in ann["annotations"]:
        img_to_anns[a["image_id"]].append(a)

    skipped = 0
    for img_meta in tqdm(ann["images"], desc=f"SAM masks [{split_dir.name}]"):
        img_id   = img_meta["id"]
        H, W     = img_meta["height"], img_meta["width"]
        img_path = split_dir / img_meta["file_name"]
        out_path = out_mask_dir / f"{img_id:06d}_mask.png"

        if out_path.exists():
            continue
        if not img_path.exists():
            skipped += 1
            continue

        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            skipped += 1
            continue
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        anns_for_img = img_to_anns[img_id]
        if not anns_for_img:
            cv2.imwrite(str(out_path), np.zeros((H, W), dtype=np.uint8))
            continue

        predictor.set_image(img_rgb)
        mask_combined = np.zeros((H, W), dtype=bool)

        for a in anns_for_img:
            x, y, bw, bh = a["bbox"]
            box = np.array([
                max(0, x), max(0, y),
                min(W, x + bw), min(H, y + bh)
            ], dtype=float)
            if box[2] - box[0] < 2 or box[3] - box[1] < 2:
                continue
            masks_sam, scores, _ = predictor.predict(box=box, multimask_output=True)
            mask_combined |= masks_sam[np.argmax(scores)]

        cv2.imwrite(str(out_path), (mask_combined.astype(np.uint8)) * 255)

    print(f"  Done. Skipped {skipped}.")


def filter_low_quality_sam_masks(ann_path, mask_dir, out_ratio_range=(0.05, 0.80)):
    """
    Zeroes out SAM masks where mask_area/bbox_area is outside [lo, hi].
    Ratio < 0.05 = degenerate. Ratio > 0.80 = SAM filled entire bbox.
    """
    with open(ann_path) as f:
        ann = json.load(f)
    img_to_anns = defaultdict(list)
    for a in ann["annotations"]:
        img_to_anns[a["image_id"]].append(a)
    lo, hi = out_ratio_range
    removed, kept = 0, 0
    for img_meta in ann["images"]:
        img_id    = img_meta["id"]
        mask_path = mask_dir / f"{img_id:06d}_mask.png"
        if not mask_path.exists():
            continue
        anns_for_img = img_to_anns[img_id]
        if not anns_for_img:
            continue
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            continue
        mask_area = (mask > 127).sum()
        bbox_area = sum(a["bbox"][2] * a["bbox"][3] for a in anns_for_img)
        if bbox_area < 1:
            continue
        ratio = mask_area / bbox_area
        if ratio < lo or ratio > hi:
            cv2.imwrite(str(mask_path), np.zeros_like(mask))
            removed += 1
        else:
            kept += 1
    print(f"  SAM filter [{mask_dir.parent.name}/{mask_dir.name}]: kept={kept}, removed={removed}")


def morphological_clean_masks(mask_dir):
    """
    Apply median blur + morphological closing to SAM masks that passed the
    quality filter (non-zero masks only).
    - medianBlur(5):   removes salt-and-pepper noise from SAM output
    - MORPH_CLOSE(5x5): fills small holes, connects broken boundary regions
    Operates in-place on existing mask files. Zero masks (filtered) are skipped.
    """
    kernel  = np.ones((5, 5), np.uint8)
    cleaned = 0
    for mask_path in sorted(mask_dir.glob("*.png")):
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None or mask.max() == 0:
            continue  # skip empty / filtered masks
        mask = cv2.medianBlur(mask, 5)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        cv2.imwrite(str(mask_path), mask)
        cleaned += 1
    print(f"  Morphological clean [{mask_dir.name}]: {cleaned} masks processed.")


for split in ["train", "valid"]:
    generate_sam_masks_for_split(
        DRYWALL_ROOT / split,
        DRYWALL_ROOT / split / "_annotations.coco.json",
        DRYWALL_MASKS / split
    )

# Step 1: filter bad masks
for split in ["train", "valid"]:
    filter_low_quality_sam_masks(
        DRYWALL_ROOT / split / "_annotations.coco.json",
        DRYWALL_MASKS / split,
        out_ratio_range=(0.05, 0.80)
    )

# Step 2: clean the masks that survived the filter
for split in ["train", "valid"]:
    morphological_clean_masks(DRYWALL_MASKS / split)

for split in ["train", "valid"]:
    print(f"Drywall {split} SAM masks: {len(list((DRYWALL_MASKS/split).glob('*.png')))}")

# ══════════════════════════════════════════════════════════════════════════════
# STAGE 0B: Crack polygon → binary PNG masks
# ══════════════════════════════════════════════════════════════════════════════
def generate_crack_masks_for_split(split, crack_root, out_mask_dir):
    ann_path = crack_root / split / "_annotations.coco.json"
    out_mask_dir.mkdir(parents=True, exist_ok=True)
    coco = COCO(str(ann_path))
    img_ids = coco.getImgIds()
    for img_id in tqdm(img_ids, desc=f"Crack masks [{split}]"):
        out_path = out_mask_dir / f"{img_id:06d}_mask.png"
        if out_path.exists():
            continue
        img_meta = coco.loadImgs(img_id)[0]
        H, W = img_meta["height"], img_meta["width"]
        anns = coco.loadAnns(coco.getAnnIds(imgIds=img_id))
        combined = np.zeros((H, W), dtype=np.uint8)
        for a in anns:
            if not a["segmentation"]:
                continue
            if isinstance(a["segmentation"], list):
                rle = coco_mask_utils.frPyObjects(a["segmentation"], H, W)
                m   = coco_mask_utils.decode(coco_mask_utils.merge(rle))
            else:
                m = coco_mask_utils.decode(a["segmentation"])
            combined = np.maximum(combined, m.astype(np.uint8))
        cv2.imwrite(str(out_path), (combined * 255).astype(np.uint8))
    print(f"  Crack {split}: {len(img_ids)} masks written.")

for split in ["train", "valid", "test"]:
    generate_crack_masks_for_split(split, CRACK_ROOT, CRACK_MASKS / split)
for split in ["train", "valid", "test"]:
    print(f"Crack {split} masks: {len(list((CRACK_MASKS/split).glob('*.png')))}")

# ══════════════════════════════════════════════════════════════════════════════
# DATASET & DATALOADERS
# ══════════════════════════════════════════════════════════════════════════════
CLIPSEG_SIZE = 352

CRACK_PROMPTS = [
    "segment crack", "segment wall crack", "crack in wall", "surface crack",
    "wall fracture", "surface defect", "damaged wall", "find crack",
]
DRYWALL_PROMPTS = [
    "segment taping area", "segment joint tape", "segment drywall seam",
    "drywall joint", "tape joint", "wall joint", "seam between drywall panels",
]

class SegmentationDataset(Dataset):
    def __init__(self, ann_path, img_dir, mask_dir, prompts, is_train=True, size=CLIPSEG_SIZE):
        super().__init__()
        self.img_dir  = Path(img_dir)
        self.mask_dir = Path(mask_dir)
        self.prompts  = prompts
        self.is_train = is_train
        self.size     = size
        with open(ann_path) as f:
            ann = json.load(f)
        self.img_metas = [
            m for m in ann["images"]
            if (self.mask_dir / f"{m['id']:06d}_mask.png").exists()
        ]
        print(f"  Dataset: {len(self.img_metas)} samples from {img_dir}")
        self.color_jitter = transforms.ColorJitter(
            brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05)

    def __len__(self): return len(self.img_metas)

    def _augment(self, img, mask):
        if random.random() > 0.5:
            img, mask = np.fliplr(img).copy(), np.fliplr(mask).copy()
        if random.random() > 0.5:
            img, mask = np.flipud(img).copy(), np.flipud(mask).copy()
        if random.random() > 0.5:
            angle = random.uniform(-15, 15)
            h, w  = img.shape[:2]
            M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
            img  = cv2.warpAffine(img,  M, (w, h), flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_REFLECT)
            mask = cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_NEAREST,
                                  borderMode=cv2.BORDER_REFLECT)
        if random.random() > 0.4:
            h, w   = img.shape[:2]
            scale  = random.uniform(0.5, 1.0)
            nh, nw = int(h * scale), int(w * scale)
            top    = random.randint(0, h - nh)
            left   = random.randint(0, w - nw)
            img    = img[top:top+nh, left:left+nw]
            mask   = mask[top:top+nh, left:left+nw]
        return img, mask

    def __getitem__(self, idx):
        meta    = self.img_metas[idx]
        img_np  = np.array(Image.open(self.img_dir / meta["file_name"]).convert("RGB"))
        mask_np = cv2.imread(
            str(self.mask_dir / f"{meta['id']:06d}_mask.png"), cv2.IMREAD_GRAYSCALE)
        if mask_np is None:
            mask_np = np.zeros(img_np.shape[:2], dtype=np.uint8)
        if self.is_train:
            img_np, mask_np = self._augment(img_np, mask_np)
            img_np = np.array(self.color_jitter(Image.fromarray(img_np)))
        img_np  = cv2.resize(img_np,  (self.size, self.size), interpolation=cv2.INTER_LINEAR)
        mask_np = cv2.resize(mask_np, (self.size, self.size), interpolation=cv2.INTER_NEAREST)
        img_t  = torch.from_numpy(img_np).permute(2, 0, 1).float() / 255.0
        mean   = torch.tensor([0.48145466, 0.4578275,  0.40821073]).view(3, 1, 1)
        std    = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(3, 1, 1)
        img_t  = (img_t - mean) / std
        mask_t = torch.from_numpy((mask_np > 127).astype(np.float32)).unsqueeze(0)
        return {
            "image":     img_t,
            "mask":      mask_t,
            "prompt":    random.choice(self.prompts),
            "image_id":  meta["id"],
            "file_name": meta["file_name"]
        }

print("\nBuilding datasets...")
crack_train_ds   = SegmentationDataset(
    CRACK_ROOT/"train"/"_annotations.coco.json",
    CRACK_ROOT/"train",   CRACK_MASKS/"train",   CRACK_PROMPTS,   is_train=True)
crack_val_ds     = SegmentationDataset(
    CRACK_ROOT/"valid"/"_annotations.coco.json",
    CRACK_ROOT/"valid",   CRACK_MASKS/"valid",   CRACK_PROMPTS,   is_train=False)
crack_test_ds    = SegmentationDataset(
    CRACK_ROOT/"test"/"_annotations.coco.json",
    CRACK_ROOT/"test",    CRACK_MASKS/"test",    CRACK_PROMPTS,   is_train=False)
drywall_train_ds = SegmentationDataset(
    DRYWALL_ROOT/"train"/"_annotations.coco.json",
    DRYWALL_ROOT/"train", DRYWALL_MASKS/"train", DRYWALL_PROMPTS, is_train=True)
drywall_val_ds   = SegmentationDataset(
    DRYWALL_ROOT/"valid"/"_annotations.coco.json",
    DRYWALL_ROOT/"valid", DRYWALL_MASKS/"valid", DRYWALL_PROMPTS, is_train=False)

combined_train_ds = ConcatDataset([crack_train_ds, drywall_train_ds])

BATCH_SIZE = 16

n_crack = len(crack_train_ds)
n_dry   = len(drywall_train_ds)

DRYWALL_WEIGHT = 1.0 / 3.0
sample_weights = torch.tensor(
    [1.0 / n_crack] * n_crack +
    [DRYWALL_WEIGHT / n_dry] * n_dry
)
sampler = WeightedRandomSampler(
    sample_weights, num_samples=len(combined_train_ds), replacement=True)

crack_val_loader      = DataLoader(crack_val_ds,      batch_size=BATCH_SIZE,
                                   shuffle=False, num_workers=4)
drywall_val_loader    = DataLoader(drywall_val_ds,    batch_size=BATCH_SIZE,
                                   shuffle=False, num_workers=4)
combined_train_loader = DataLoader(combined_train_ds, batch_size=BATCH_SIZE,
                                   sampler=sampler, num_workers=4, pin_memory=True)

print(f"Crack train: {n_crack}, val: {len(crack_val_ds)}, test: {len(crack_test_ds)}")
print(f"Drywall train: {n_dry}, val: {len(drywall_val_ds)}")
print(f"Combined train: {len(combined_train_ds)} | Batch: {BATCH_SIZE}\n")

# ══════════════════════════════════════════════════════════════════════════════
# MODEL, LOSS, OPTIMIZER
# ══════════════════════════════════════════════════════════════════════════════
print("Loading CLIPSeg...")
processor = CLIPSegProcessor.from_pretrained("CIDAS/clipseg-rd64-refined")
model     = CLIPSegForImageSegmentation.from_pretrained("CIDAS/clipseg-rd64-refined")
model.to(DEVICE)

# ── Partial CLIP unfreezing ────────────────────────────────────────────────
vision_layers = sorted(set(
    int(n.split("vision_model.encoder.layers.")[1].split(".")[0])
    for n, _ in model.named_parameters()
    if "vision_model.encoder.layers." in n
))
top2 = set(vision_layers[-2:])
print(f"Vision encoder: {len(vision_layers)} layers, unfreezing last 2: {top2}")

for name, param in model.named_parameters():
    if "clip" in name.lower():
        if "vision_model.encoder.layers." in name:
            layer_idx = int(name.split("vision_model.encoder.layers.")[1].split(".")[0])
            param.requires_grad = layer_idx in top2
        else:
            param.requires_grad = False
    else:
        param.requires_grad = True

clip_params    = [p for n, p in model.named_parameters()
                  if "clip" in n.lower() and p.requires_grad]
decoder_params = [p for n, p in model.named_parameters()
                  if "clip" not in n.lower() and p.requires_grad]

trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total     = sum(p.numel() for p in model.parameters())
print(f"Trainable: {trainable:,} / {total:,} ({100*trainable/total:.1f}%)")
print(f"  Decoder params: {sum(p.numel() for p in decoder_params):,} @ lr=1e-4")
print(f"  CLIP top-2 params: {sum(p.numel() for p in clip_params):,} @ lr=1e-5")


# ── clDice: pure PyTorch soft skeletonization ──────────────────────────────
# No scikit-image, no CPU roundtrip. Runs entirely on GPU in the forward pass.
# Soft skeleton = iterative morphological thinning approximated via min-pooling.
# clDice rewards topological correctness of thin structures (cracks, seams)
# by computing Dice on the skeletonized prediction vs skeletonized GT.
# Weight: 0.15 (replaces 0.2 boundary weight; BCE+Dice stay at 0.4+0.4).
def soft_skeletonize(x, iters=10):
    """
    Approximate morphological skeleton via iterative erosion.
    x: [B, 1, H, W] float tensor in [0, 1]
    Returns skeleton of same shape.
    """
    for _ in range(iters):
        min_pool = -F.max_pool2d(-x, kernel_size=3, stride=1, padding=1)
        contour  = F.relu(F.max_pool2d(min_pool, kernel_size=3, stride=1, padding=1) - min_pool)
        x = F.relu(x - contour)
    return x


def cl_dice_loss(logits, targets, iters=10, smooth=1e-6):
    """
    Centerline Dice loss.
    Penalizes broken topology in thin structures independently of blob overlap.
    logits:  [B, 1, H, W]
    targets: [B, 1, H, W] binary float
    """
    pred  = torch.sigmoid(logits)
    s_pred = soft_skeletonize(pred,    iters=iters)
    s_tgt  = soft_skeletonize(targets, iters=iters)
    # Precision on skeleton: how much of pred skeleton lands on GT mask
    tprec = (s_pred * targets).sum() / (s_pred.sum() + smooth)
    # Sensitivity on skeleton: how much of GT skeleton is covered by pred
    tsens = (s_tgt * pred).sum()    / (s_tgt.sum()  + smooth)
    cl_dice = 1 - 2 * tprec * tsens / (tprec + tsens + smooth)
    return cl_dice


class DiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth
    def forward(self, logits, targets):
        probs = torch.sigmoid(logits).view(-1)
        tgts  = targets.view(-1)
        inter = (probs * tgts).sum()
        return 1 - (2*inter + self.smooth) / (probs.sum() + tgts.sum() + self.smooth)


class BoundaryLoss(nn.Module):
    def __init__(self):
        super().__init__()
        sx = torch.tensor([[-1,0,1],[-2,0,2],[-1,0,1]], dtype=torch.float32)
        sy = torch.tensor([[-1,-2,-1],[0,0,0],[1,2,1]], dtype=torch.float32)
        self.register_buffer('sobel_x', sx.view(1,1,3,3))
        self.register_buffer('sobel_y', sy.view(1,1,3,3))
    def _edges(self, x):
        gx = F.conv2d(x, self.sobel_x.to(x.device), padding=1)
        gy = F.conv2d(x, self.sobel_y.to(x.device), padding=1)
        return torch.sqrt(gx**2 + gy**2 + 1e-6)
    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)
        return F.mse_loss(self._edges(probs), self._edges(targets))


class CombinedLoss(nn.Module):
    """
    Loss = 0.4*BCE + 0.4*Dice + 0.15*Boundary + 0.15*clDice
    clDice replaces half the boundary weight. BCE and Dice unchanged.
    clDice targets topology of thin structures (cracks + drywall seams).
    """
    def __init__(self):
        super().__init__()
        pw = torch.tensor([10.0]).to(DEVICE)
        self.bce      = nn.BCEWithLogitsLoss(pos_weight=pw)
        self.dice     = DiceLoss()
        self.boundary = BoundaryLoss()

    def forward(self, logits, targets):
        loss_bce      = self.bce(logits, targets)
        loss_dice     = self.dice(logits, targets)
        loss_boundary = self.boundary(logits, targets)
        loss_cldice   = cl_dice_loss(logits, targets)
        return (0.4  * loss_bce +
                0.4  * loss_dice +
                0.15 * loss_boundary +
                0.15 * loss_cldice)


criterion = CombinedLoss()
EPOCHS    = 20
optimizer = torch.optim.AdamW([
    {"params": decoder_params, "lr": 1e-4, "weight_decay": 1e-4},
    {"params": clip_params,    "lr": 1e-5, "weight_decay": 1e-4},
])
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
print("Loss: BCE(0.4) + Dice(0.4) + Boundary(0.15) + clDice(0.15)")
print("Optimizer: AdamW dual LR — decoder=1e-4, CLIP top-2=1e-5\n")

# ══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════════════════
def compute_metrics(pred, gt, threshold=0.5):
    pb = (pred > threshold).astype(bool)
    gb = (gt   > 0.5).astype(bool)
    inter = (pb & gb).sum()
    union = (pb | gb).sum()
    iou  = (inter + 1e-6) / (union + 1e-6)
    dice = (2*inter + 1e-6) / (pb.sum() + gb.sum() + 1e-6)
    return float(iou), float(dice)


def clipseg_forward(batch, model):
    prompts  = list(batch["prompt"])
    images   = batch["image"].to(DEVICE)
    text_in  = processor.tokenizer(
        prompts, return_tensors="pt", padding=True, truncation=True).to(DEVICE)
    outputs  = model(
        pixel_values=images,
        input_ids=text_in["input_ids"],
        attention_mask=text_in["attention_mask"])
    logits = outputs.logits
    if logits.shape[-1] != CLIPSEG_SIZE:
        logits = F.interpolate(
            logits.unsqueeze(1),
            size=(CLIPSEG_SIZE, CLIPSEG_SIZE),
            mode="bilinear", align_corners=False)
    else:
        logits = logits.unsqueeze(1)
    return logits


def run_epoch(loader, model, criterion, optimizer=None, is_train=True):
    model.train() if is_train else model.eval()
    total_loss = 0.0
    all_iou, all_dice = [], []
    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for batch in tqdm(loader, leave=False):
            logits = clipseg_forward(batch, model)
            masks  = batch["mask"].to(DEVICE)
            loss   = criterion(logits, masks)
            total_loss += loss.item()
            if is_train:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            probs = torch.sigmoid(logits).detach().cpu().numpy()
            gt    = masks.detach().cpu().numpy()
            for b in range(probs.shape[0]):
                iou, dice = compute_metrics(probs[b, 0], gt[b, 0])
                all_iou.append(iou)
                all_dice.append(dice)
    return {
        "loss": total_loss / len(loader),
        "mIoU": np.mean(all_iou),
        "Dice": np.mean(all_dice)
    }

# ══════════════════════════════════════════════════════════════════════════════
# TRAINING
# ══════════════════════════════════════════════════════════════════════════════
best_val_iou = 0.0
history = {"train_loss": [], "val_crack_iou": [], "val_drywall_iou": []}

print(f"Starting training for {EPOCHS} epochs...")
print(f"Batch: {BATCH_SIZE} | Loss: BCE+Dice+Boundary+clDice\n")

for epoch in range(1, EPOCHS + 1):
    t0 = time.time()
    train_m   = run_epoch(combined_train_loader, model, criterion, optimizer, is_train=True)
    scheduler.step()
    crack_m   = run_epoch(crack_val_loader,   model, criterion, is_train=False)
    drywall_m = run_epoch(drywall_val_loader, model, criterion, is_train=False)
    avg_iou   = (crack_m["mIoU"] + drywall_m["mIoU"]) / 2

    history["train_loss"].append(train_m["loss"])
    history["val_crack_iou"].append(crack_m["mIoU"])
    history["val_drywall_iou"].append(drywall_m["mIoU"])

    print(f"Epoch {epoch:02d}/{EPOCHS} [{time.time()-t0:.0f}s] | "
          f"Loss: {train_m['loss']:.4f} | "
          f"Crack mIoU: {crack_m['mIoU']:.4f} Dice: {crack_m['Dice']:.4f} | "
          f"Drywall mIoU: {drywall_m['mIoU']:.4f} Dice: {drywall_m['Dice']:.4f}")

    if avg_iou > best_val_iou:
        best_val_iou = avg_iou
        torch.save(model.state_dict(), CKPT_PATH)
        print(f"  ✅ Best model saved (avg mIoU={avg_iou:.4f})")

print(f"\nTraining complete. Best avg val mIoU: {best_val_iou:.4f}")

# ── Training curves ────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].plot(history["train_loss"], color="red", label="Train Loss")
axes[0].set_title("Training Loss"); axes[0].set_xlabel("Epoch"); axes[0].legend()
axes[1].plot(history["val_crack_iou"],   color="orange", label="Crack val mIoU")
axes[1].plot(history["val_drywall_iou"], color="blue",   label="Drywall val mIoU")
axes[1].set_title("Validation mIoU"); axes[1].set_xlabel("Epoch"); axes[1].legend()
plt.tight_layout()
plt.savefig("/home/prjgnn/training_curves.png", dpi=120)
print("Training curves saved.")

# ══════════════════════════════════════════════════════════════════════════════
# THRESHOLD TUNING
# ══════════════════════════════════════════════════════════════════════════════
model.load_state_dict(torch.load(CKPT_PATH, map_location=DEVICE, weights_only=True))
model.eval()


def tune_threshold(loader, model):
    thresholds = [0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7]
    all_probs, all_gts = [], []
    with torch.no_grad():
        for batch in tqdm(loader, desc="Collecting preds", leave=False):
            logits = clipseg_forward(batch, model)
            probs  = torch.sigmoid(logits).detach().cpu().numpy()
            gts    = batch["mask"].numpy()
            for b in range(probs.shape[0]):
                all_probs.append(probs[b, 0])
                all_gts.append(gts[b, 0])
    results = {}
    for t in thresholds:
        ious, dices = [], []
        for p, g in zip(all_probs, all_gts):
            iou, dice = compute_metrics(p, g, threshold=t)
            ious.append(iou); dices.append(dice)
        results[t] = {"mIoU": np.mean(ious), "Dice": np.mean(dices)}
        print(f"  thresh={t:.2f}  mIoU={results[t]['mIoU']:.4f}  Dice={results[t]['Dice']:.4f}")
    best_t = max(results, key=lambda t: results[t]["mIoU"])
    print(f"  → Best: {best_t}  (mIoU={results[best_t]['mIoU']:.4f})")
    return best_t


print("Tuning threshold for CRACKS:")
CRACK_THRESH = tune_threshold(crack_val_loader, model)
print("Tuning threshold for DRYWALL:")
DRYWALL_THRESH = tune_threshold(drywall_val_loader, model)
print(f"\n✅ crack_thresh={CRACK_THRESH}, drywall_thresh={DRYWALL_THRESH}")

# ══════════════════════════════════════════════════════════════════════════════
# SAM REFINEMENT HELPER
# ══════════════════════════════════════════════════════════════════════════════
def refine_mask_with_sam(img_rgb, coarse_mask, predictor, min_area=100):
    binary = (coarse_mask > 0.5).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if num_labels <= 1:
        return (binary * 255).astype(np.uint8)
    predictor.set_image(img_rgb)
    refined = np.zeros_like(binary, dtype=bool)
    for lid in range(1, num_labels):
        if stats[lid, cv2.CC_STAT_AREA] < min_area:
            continue
        x, y   = stats[lid, cv2.CC_STAT_LEFT], stats[lid, cv2.CC_STAT_TOP]
        bw, bh = stats[lid, cv2.CC_STAT_WIDTH], stats[lid, cv2.CC_STAT_HEIGHT]
        H_img, W_img = img_rgb.shape[:2]
        box = np.array([
            max(0,x-5), max(0,y-5),
            min(W_img,x+bw+5), min(H_img,y+bh+5)
        ], dtype=float)
        if box[2]-box[0] < 2 or box[3]-box[1] < 2:
            continue
        masks_sam, scores, _ = predictor.predict(box=box, multimask_output=True)
        refined |= masks_sam[np.argmax(scores)]
    return (refined.astype(np.uint8) * 255)

# ══════════════════════════════════════════════════════════════════════════════
# INFERENCE
# ══════════════════════════════════════════════════════════════════════════════
IMG_MEAN = np.array([0.48145466, 0.4578275,  0.40821073])
IMG_STD  = np.array([0.26862954, 0.26130258, 0.27577711])


def denormalize(img_t):
    img = img_t.cpu().permute(1, 2, 0).numpy()
    return np.clip((img * IMG_STD + IMG_MEAN) * 255, 0, 255).astype(np.uint8)


OUTPUT_DIR.mkdir(exist_ok=True)


def run_inference(dataset, model, predictor, threshold):
    model.eval()
    canonical_prompt = dataset.prompts[0]
    slug   = canonical_prompt.replace(" ", "_")
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    all_iou, all_dice = [], []
    for batch in tqdm(loader, desc=f"Inference [{slug}]"):
        img_id  = batch["image_id"].item()
        img_t   = batch["image"]
        mask_gt = batch["mask"][0, 0].numpy()
        batch["prompt"] = [canonical_prompt]
        with torch.no_grad():
            logits = clipseg_forward(batch, model)
        prob    = torch.sigmoid(logits[0, 0]).cpu().numpy()
        orig    = denormalize(img_t[0])
        refined = refine_mask_with_sam(orig, prob, predictor)
        iou, dice = compute_metrics(prob, mask_gt, threshold=threshold)
        all_iou.append(iou); all_dice.append(dice)
        cv2.imwrite(str(OUTPUT_DIR / f"{img_id}__{slug}.png"), refined)
    print(f"  {slug}: mIoU={np.mean(all_iou):.4f}  Dice={np.mean(all_dice):.4f}")
    return np.mean(all_iou), np.mean(all_dice)


print("\nRunning inference...")
crack_iou,  crack_dice = run_inference(crack_val_ds,   model, predictor, CRACK_THRESH)
dry_iou,    dry_dice   = run_inference(drywall_val_ds, model, predictor, DRYWALL_THRESH)

# ══════════════════════════════════════════════════════════════════════════════
# VISUALS
# ══════════════════════════════════════════════════════════════════════════════
def visualize(dataset, model, predictor, threshold, title, n=4):
    model.eval()
    canonical_prompt = dataset.prompts[0]
    indices = random.sample(range(len(dataset)), min(n, len(dataset)))
    fig, axes = plt.subplots(n, 3, figsize=(12, 4*n))
    fig.suptitle(title, fontsize=14, fontweight="bold")
    for row, idx in enumerate(indices):
        sample  = dataset[idx]
        img_t   = sample["image"].unsqueeze(0)
        mask_gt = sample["mask"][0].numpy()
        img_id  = sample["image_id"]
        batch   = {
            "image":    img_t,
            "mask":     sample["mask"].unsqueeze(0),
            "prompt":   [canonical_prompt],
            "image_id": torch.tensor([img_id])
        }
        with torch.no_grad():
            logits = clipseg_forward(batch, model)
        prob    = torch.sigmoid(logits[0, 0]).cpu().numpy()
        orig    = denormalize(img_t[0])
        refined = refine_mask_with_sam(orig, prob, predictor)
        iou, dice = compute_metrics(prob, mask_gt, threshold=threshold)
        axes[row,0].imshow(orig);                 axes[row,0].set_title(f"Original (id={img_id})")
        axes[row,1].imshow(mask_gt, cmap="gray"); axes[row,1].set_title("Ground Truth")
        axes[row,2].imshow(refined, cmap="gray"); axes[row,2].set_title(
            f"Pred IoU={iou:.3f} Dice={dice:.3f}")
        for ax in axes[row]: ax.axis("off")
    plt.tight_layout()
    fname = f"/home/prjgnn/visuals_{title.replace(' ','_').lower()}.png"
    plt.savefig(fname, dpi=120, bbox_inches="tight")
    print(f"Saved: {fname}")


visualize(crack_val_ds,   model, predictor, CRACK_THRESH,   "Crack Predictions",   n=4)
visualize(drywall_val_ds, model, predictor, DRYWALL_THRESH, "Drywall Predictions", n=4)

# ══════════════════════════════════════════════════════════════════════════════
# RUNTIME & FINAL RESULTS
# ══════════════════════════════════════════════════════════════════════════════
sample = crack_val_ds[0]
batch  = {
    "image":    sample["image"].unsqueeze(0),
    "mask":     sample["mask"].unsqueeze(0),
    "prompt":   [CRACK_PROMPTS[0]],
    "image_id": torch.tensor([sample["image_id"]])
}
times = []
for _ in range(20):
    t0 = time.time()
    with torch.no_grad():
        clipseg_forward(batch, model)
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    times.append(time.time() - t0)

print(f"\nCLIPSeg params : {sum(p.numel() for p in model.parameters())/1e6:.1f}M")
print(f"SAM vit_b params: {sum(p.numel() for p in sam.parameters())/1e6:.1f}M")
print(f"Avg inference  : {np.mean(times)*1000:.1f} ms/image")

print("\n" + "="*60)
print("RESULTS SUMMARY")
print("="*60)
print(f"{'Prompt':<30} {'mIoU':>8} {'Dice':>8} {'Threshold':>10}")
print("-"*60)
print(f"{'segment crack':<30} {crack_iou:>8.4f} {crack_dice:>8.4f} {CRACK_THRESH:>10.2f}")
print(f"{'segment taping area':<30} {dry_iou:>8.4f} {dry_dice:>8.4f} {DRYWALL_THRESH:>10.2f}")
print("-"*60)
print(f"{'Average':<30} {(crack_iou+dry_iou)/2:>8.4f} {(crack_dice+dry_dice)/2:>8.4f}")
print("="*60)
print(f"\nModel : CLIPSeg (CIDAS/clipseg-rd64-refined) + SAM vit_b")
print(f"Seed  : {SEED} | Epochs: {EPOCHS} | Best val mIoU: {best_val_iou:.4f}")
print(f"\nChanges vs baseline:")
print(f"  1. Partial CLIP unfreezing (vision layers {top2}, lr=1e-5)")
print(f"  2. SAM mask quality filter (ratio 0.05-0.80)")
print(f"  3. Morphological mask cleaning (medianBlur5 + MORPH_CLOSE 5x5)")
print(f"  4. 3:1 crack:drywall sampler ratio")
print(f"  5. clDice loss (pure PyTorch, weight=0.15)")

# Zip predictions
shutil.make_archive("/home/prjgnn/predictions", "zip", "/home/prjgnn/predictions")
print("\npredictions.zip saved to /home/prjgnn/")
print("All outputs saved to /home/prjgnn/")