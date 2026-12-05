#!/usr/bin/env python3
"""Evaluate a RefUNet checkpoint on the fixed reference-selection task."""

import argparse
import io
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from refmask2former import load_parquet_records
from refmask2former.dataset import (IMAGENET_MEAN, IMAGENET_STD, _normalize_chw, exclusion_mask, reference_region,
                                    render_instance_mask, sample_reference_box,
                                    scale_matched_reference)
from refmask2former.ref_unet import RefUNet
from refmask2former.ref_attn_unet import RefCrossAttnUNet
from refmask2former.ref_swin_unet import RefSwinUNet
from refmask2former.ref_dino_unet import BACKBONES as DINO_BACKBONES
from refmask2former.ref_dino_unet import RefDinoUNet

HOLDOUT = "12,16,27,7,11,25,23,1,18,2,0,3,14,24"
T_PRODUCT = 0.35        # --product: the threshold scripts/product.py applies; the maps are saved before it
# Default reference boxes on the real sheets: the hand-reviewed set (moved where the
# automatic box was unrealistic, the rest kept as drawn). `--boxes auto` = automatic only.
HAND_BOXES = Path(__file__).resolve().parent.parent / "eval_boxes" / "hand_v1.json"


def hand_boxes():
    return json.loads(HAND_BOXES.read_text())


def _dihedral(t, hflip, k):
    """Apply hflip then k quarter-turns to the last two dims."""
    if hflip:
        t = t.flip(-1)
    if k:
        t = torch.rot90(t, k, dims=(-2, -1))
    return t


def _dihedral_inv(t, hflip, k):
    if k:
        t = torch.rot90(t, -k, dims=(-2, -1))
    if hflip:
        t = t.flip(-1)
    return t


def tta_transforms(n):
    """1: identity; 2: +hflip; 4: hflip x {0, 180}; 8: the full dihedral group.
    Training applies the same group online (dataset.py), so every member is a
    view the model was trained on."""
    if n <= 1:
        return [(False, 0)]
    if n == 2:
        return [(False, 0), (True, 0)]
    if n == 4:
        return [(False, 0), (True, 0), (False, 2), (True, 2)]
    return [(hf, k) for hf in (False, True) for k in range(4)]


def load_refunet(checkpoint_path, device):
    """checkpoint_path: a .pth path, or an already-loaded checkpoint dict {"model": state_dict, "args": {...}} (the deploy
    worker builds it straight from the Hub safetensors, without a .pth round trip)."""
    checkpoint = checkpoint_path if isinstance(checkpoint_path, dict) else torch.load(checkpoint_path, map_location=device)
    args = checkpoint.get("args", {})
    if args.get("model", "unet") == "crossattn":
        model = RefCrossAttnUNet(width=int(args.get("width", 128)), pretrained=False,
                                 num_heads=int(args.get("attn_heads", 4))).to(device)
    elif str(args.get("model", "unet")) in DINO_BACKBONES:
        model = RefDinoUNet(width=int(args.get("width", 128)),
                              pretrained=False,
                              backbone=str(args.get("model")))
    elif str(args.get("model", "unet")).startswith("swin"):
        model = RefSwinUNet(width=int(args.get("width", 128)), pretrained=False,
                            backbone=str(args["model"]),
                            corr_grid=int(args.get("corr_grid", 0) or 0),
                            decoder=str(args.get("swin_decoder", "baseline")),
                            roi_ref=bool(args.get("roi_ref", False)),
                            roi_mode=str(args.get("roi_ref_mode", "replace")),
                            roi_min_cells=float(args.get("roi_min_cells", 0.0) or 0.0),
                            refine=int(args.get("refine_head", 0) or 0)).to(device)
    else:
        # `anchor` must be rebuilt from the saved args: it widens the stem to 4
        # channels, so an anchored checkpoint cannot load into a default model.
        # Training's per-epoch diagnostic passes the live model and never hit this.
        model = RefUNet(width=int(args.get("width", 128)), pretrained=False,
                        corr_grid=int(args.get("corr_grid", 0) or 0),
                        anchor=bool(args.get("anchor", False)),
                        anchor_ref_plane=float(args.get("anchor_ref_plane", 1.0)),
                        self_support=float(args.get("self_support", 0.0) or 0.0),
                        self_support_thresh=float(args.get("self_support_thresh", 0.7)),
                        dynamic_filter=bool(args.get("dynamic_filter", False))).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, checkpoint


DEGRADE = ("jpeg50", "jpeg25", "lowres2000", "lowres1400", "scan", "gray")


def degrade_bytes(data, kind, seed=0):
    """--degrade (stress test, 2026-11-14): the sheet as a worse client file, at its NATIVE size so labels, boxes and fixes
    stay valid. jpegQ: JPEG at quality Q. lowresN: long side down to N px (area) and back up (linear), a low-dpi export.
    scan: blur sigma 1, grey paper (x0.92 + 8), gamma 1.2, Gaussian noise sigma 6. gray: a black-and-white copy."""
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    if kind.startswith("jpeg"):
        return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(kind[4:])])[1].tobytes()
    if kind.startswith("lowres"):
        s = int(kind[6:]) / max(h, w)
        if s < 1:
            img = cv2.resize(cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA), (w, h),
                             interpolation=cv2.INTER_LINEAR)
    elif kind == "scan":
        f = cv2.GaussianBlur(img, (0, 0), 1.0).astype(np.float32) * 0.92 + 8
        f = 255 * (f / 255) ** 1.2 + np.random.default_rng(seed).normal(0, 6, img.shape)
        img = np.clip(f, 0, 255).astype(np.uint8)
    elif kind == "gray":
        img = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    else:
        raise ValueError(kind)
    return cv2.imencode(".png", img)[1].tobytes()


def _prepare_sheet(job):
    """CPU half of one sheet: decode, masks, reference boxes and crops, box planes, targets.
    Runs in a worker process when `evaluate_model(workers > 0)`; every step is the same code
    the in-process path ran, with the same per-question RNG seeds, so the result is identical."""
    (image_idx, rec, image_max_size, ref_size, scale_matched_ref, ov, fixes, want_box) = job
    data = rec["image"] if "image" in rec else Path(rec["image_path"]).read_bytes()
    image0 = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
    anns = rec["annotations"]
    if isinstance(anns, str):
        anns = json.loads(anns)
    h0, w0 = image0.shape[:2]
    masks0 = [render_instance_mask(a["segmentation"], h0, w0).astype(bool) for a in anns]
    categories = [a.get("category_name", "pattern") for a in anns]
    # --label-fixes "reassign": an instance moved to another category (a family the labeller
    # lumped that is really two patterns); boxes are unchanged, only the targets move
    for fx in fixes:
        if "reassign" in fx:
            categories[fx["reassign"]] = fx["category"]
    # synthetic pools: reference boxes stay off posts / railings / furniture (ref_exclude)
    excl = exclusion_mask(rec.get("ref_exclude"), h0, w0)
    # --label-fixes: extra TARGET pixels per category (missed labels); the masks
    # above, which the reference boxes are sampled from, are left as they are
    # v3 (2026-11-09): "subtract" removes TARGET pixels; "ignore" marks pixels where either answer is acceptable --
    # they count for neither prediction nor target, and a question whose box is mostly inside one is dropped
    fix_masks, sub_masks, ign_masks = {}, {}, {}
    for fx in fixes:
        key = next((k for k in ("polygon", "subtract", "ignore") if k in fx), None)
        if key is None:
            continue
        m = np.zeros((h0, w0), np.uint8)
        cv2.fillPoly(m, [np.round(np.array(fx[key], np.float64)).astype(np.int32)], 1)
        bucket = {"polygon": fix_masks, "subtract": sub_masks, "ignore": ign_masks}[key]
        bucket[fx["category"]] = bucket.get(fx["category"], np.zeros((h0, w0), bool)) | m.astype(bool)
    scale = image_max_size / max(h0, w0)
    nh, nw = max(1, round(h0 * scale)), max(1, round(w0 * scale))
    image = cv2.resize(image0, (nw, nh), interpolation=cv2.INTER_LINEAR)
    # the sheet's questions: reference box per labelled instance
    questions = []
    for ref_idx, (ref_mask, category) in enumerate(zip(masks0, categories)):
        rng = random.Random(image_idx * 1_000_003 + ref_idx * 65_537 + 12_345)
        region = reference_region(ref_mask, excl)
        if region is None:      # piece wholly behind a railing / furniture: not a question
            continue
        x, y, w, h = sample_reference_box(region, 128, 512, rng=rng)
        # --boxes: a hand-placed box (native pixels) replaces the automatic one;
        # null drops the question. The rng draw above still happens, so every
        # other question keeps its automatic box exactly.
        if str(ref_idx) in ov:
            if ov[str(ref_idx)] is None:
                continue
            x, y, w, h = (int(round(v)) for v in ov[str(ref_idx)])
            x, y = max(0, min(x, w0 - 1)), max(0, min(y, h0 - 1))
            w, h = max(1, min(w, w0 - x)), max(1, min(h, h0 - y))
        ign_q = ign_masks.get(category, ign_masks.get("*"))
        if ign_q is not None and ign_q[y:y + h, x:x + w].mean() > 0.5:
            continue            # the reference sits on an either-way area: an ill-posed question
        crop = image0[y:y + h, x:x + w]
        if not crop.size:
            continue
        if scale_matched_ref:
            crop = scale_matched_reference(crop, scale, ref_size)
        else:
            crop = cv2.resize(crop, (ref_size, ref_size), interpolation=cv2.INTER_LINEAR)
        plane = None
        if want_box:
            # The anchor plane must be built the same way here as in the
            # dataset, or an anchored model is evaluated without the input it
            # was trained on: the native box resized with the image (nearest), so it
            # stays pixel-aligned. Nearest resizing maps each axis on its own, so the
            # plane is exactly rows x cols of the resized 1-D indicators (checked
            # against the 2-D resize on 3,000 random boxes) -- sent as two vectors.
            rows = np.zeros((h0, 1), np.uint8)
            rows[y:y + h] = 1
            cols = np.zeros((1, w0), np.uint8)
            cols[0, x:x + w] = 1
            plane = (cv2.resize(rows, (1, nh), interpolation=cv2.INTER_NEAREST)[:, 0],
                     cv2.resize(cols, (nw, 1), interpolation=cv2.INTER_NEAREST)[0])
        questions.append((ref_idx, category, (x, y, w, h), crop, plane))
    targets = {}
    for category in dict.fromkeys(q[1] for q in questions):
        target = np.logical_or.reduce([m for m, c in zip(masks0, categories) if c == category])
        if category in fix_masks:
            target = target | fix_masks[category]
        if category in sub_masks:
            target = target & ~sub_masks[category]
        ign = ign_masks.get(category)                      # "*": every family on the sheet
        if "*" in ign_masks:
            ign = ign_masks["*"] if ign is None else ign | ign_masks["*"]
        if ign is not None:
            target = target & ~ign
        targets[category] = (np.packbits(target), int(target.sum()), None if ign is None else np.packbits(ign))
    return dict(image_idx=image_idx, h0=h0, w0=w0, nh=nh, nw=nw, image=image,
                questions=questions, targets=targets)


def _score_question(job):
    """IoU of one prediction at native resolution (and the optional probability map)."""
    pred_small, prob_u8, (h0, w0), (target_bits, target_pixels, ignore_bits), save_path = job
    if save_path:
        # Inference-resolution probability, quantised to uint8, for offline
        # ensembling / threshold sweeps (scripts/ensemble_selection.py).
        np.savez_compressed(save_path, prob=prob_u8)
    prediction = cv2.resize(pred_small, (w0, h0), interpolation=cv2.INTER_NEAREST).astype(bool)
    if ignore_bits is not None:
        prediction &= ~np.unpackbits(ignore_bits, count=h0 * w0).reshape(h0, w0).astype(bool)
    target = np.unpackbits(target_bits, count=h0 * w0).reshape(h0, w0).astype(bool)
    return int((prediction & target).sum()), int(prediction.sum()), target_pixels


def _normalize_on(image_uint8, device):
    """`_normalize_chw` computed on `device`. Bit-identical on CUDA (checked over all 256 values
    per channel): the 255 is a device tensor, so the division is a true division, not the
    reciprocal multiply PyTorch uses for a Python-scalar divisor."""
    if device.type != "cuda":
        return _normalize_chw(image_uint8).to(device)
    t = torch.from_numpy(image_uint8).to(device).float()
    mean = torch.as_tensor(IMAGENET_MEAN, device=device)
    std = torch.as_tensor(IMAGENET_STD, device=device)
    return ((t / torch.full((1,), 255.0, device=device) - mean) / std).permute(2, 0, 1).contiguous()


def _worker_init():
    cv2.setNumThreads(1)    # the pool is the parallelism; per-call threads only oversubscribe


class _Inline:
    """`workers=0`: the same jobs, run in-process as they are submitted."""
    class _Done:
        def __init__(self, value):
            self.value = value

        def get(self):
            return self.value

    def apply_async(self, fn, args):
        return self._Done(fn(*args))


def evaluate_model(model, records, indices, image_max_size=1280, ref_size=224,
                   mask_thresh=0.5, device=None, scale_matched_ref=False, tta=1,
                   save_probs=None, box_overrides=None, label_fixes=None, q_batch=8,
                   workers=0):
    """`tta` averages sigmoid maps over dihedral views of image AND reference
    (the reference crop is a piece of the same image, so it turns with it).
    `q_batch` > 0: models with `forward_cached` (swin) run the image backbone once per
    sheet and view and the questions `q_batch` at a time; 0 = one full forward each.
    `workers` > 0: sheet preparation (decode, masks, boxes) and native-resolution scoring
    run in that many processes while the GPU works, `2 * workers` sheets ahead; 0 = all
    in-process. Results are identical either way. A record may carry `image_path` instead
    of `image` bytes (read in the worker)."""
    device = device or next(model.parameters()).device
    transforms = tta_transforms(tta)
    use_box = getattr(model, "anchor", False) or getattr(model, "roi_ref", False)
    # Swin models: the image backbone runs ONCE per sheet and TTA view (it does not depend
    # on the reference); questions go through the reference encoder + decoder `q_batch` at
    # a time. Others: one forward each.
    cached = q_batch > 0 and hasattr(model, "forward_cached")

    def job(image_idx):
        rec = records[image_idx]
        rec = {k: rec[k] for k in ("image", "image_path", "annotations", "ref_exclude")
               if isinstance(rec, dict) and k in rec} if isinstance(rec, dict) else rec
        return (image_idx, rec, image_max_size, ref_size, scale_matched_ref,
                (box_overrides or {}).get(str(image_idx), {}),
                (label_fixes or {}).get(str(image_idx), []), use_box)

    pool = None
    if workers > 0:
        import multiprocessing as mp
        pool = mp.get_context("spawn").Pool(workers, initializer=_worker_init)
    runner = pool or _Inline()
    pending = []            # per question, in order: (row without counts, async result)
    try:
        ahead = 2 * workers if workers > 0 else 0
        prepared = [runner.apply_async(_prepare_sheet, (job(i),)) for i in indices[:ahead + 1]]
        nxt = len(prepared)
        with torch.inference_mode():
            for _ in indices:
                sheet = prepared.pop(0).get()
                if nxt < len(indices):
                    prepared.append(runner.apply_async(_prepare_sheet, (job(indices[nxt]),)))
                    nxt += 1
                image_idx, h0, w0, nh, nw = (sheet[k] for k in ("image_idx", "h0", "w0", "nh", "nw"))
                questions = sheet["questions"]
                image_tensor = _normalize_on(sheet["image"], device).unsqueeze(0)
                feats = {}
                for c0 in range(0, len(questions), q_batch if cached else 1):
                    chunk = questions[c0:c0 + (q_batch if cached else 1)]
                    refs = torch.stack([_normalize_chw(q[3]) for q in chunk]).to(device)
                    boxes = (torch.stack([torch.from_numpy(q[4][0]).to(device).float()[:, None]
                                          * torch.from_numpy(q[4][1]).to(device).float()[None, :]
                                          for q in chunk])[:, None]
                             if use_box else None)
                    with torch.autocast("cuda", dtype=torch.bfloat16,
                                        enabled=device.type == "cuda"):
                        acc = None
                        for hf, k in transforms:
                            img_t = _dihedral(image_tensor, hf, k)
                            ref_t = _dihedral(refs, hf, k)
                            box_t = _dihedral(boxes, hf, k) if boxes is not None else None
                            if cached:
                                if (hf, k) not in feats:
                                    feats[(hf, k)] = model.features(img_t)
                                logit = model.forward_cached(feats[(hf, k)], img_t.shape[-2:], ref_t, box_t, image=img_t)
                            else:
                                logit = model(img_t, ref_t, ref_box=box_t)
                            prob = _dihedral_inv(logit.sigmoid().float(), hf, k)[:, 0]
                            acc = prob if acc is None else acc + prob
                        probs = acc / len(transforms)
                    preds = (probs > mask_thresh).to(torch.uint8).cpu().numpy()
                    prob_u8 = ((probs.float() * 255).round().to(torch.uint8).cpu().numpy()
                               if save_probs else [None] * len(chunk))
                    for (ref_idx, category, box, _, _), pred_small, pu8 in zip(chunk, preds, prob_u8):
                        save_path = (str(Path(save_probs) / f"{image_idx:03d}_{ref_idx:03d}.npz")
                                     if save_probs else None)
                        pending.append(({"image_index": image_idx, "reference_instance": ref_idx,
                                         "category": category, "reference_box_native": list(box)},
                                        runner.apply_async(_score_question, (
                                            (pred_small, pu8, (h0, w0), sheet["targets"][category],
                                             save_path),))))
        rows = []
        for row, res in pending:
            intersection, prediction_pixels, target_pixels = res.get()
            union = prediction_pixels + target_pixels - intersection
            rows.append(dict(row, iou=intersection / max(union, 1),
                             prediction_pixels=prediction_pixels, target_pixels=target_pixels))
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    return rows


def _product_sheet(job):
    """--product, one sheet: the questions and targets exactly as the evaluator builds them (label fixes and ignore regions
    included), each question's three saved maps through scripts/product.py, IoU of the rasterised polygons."""
    import product
    image_idx, rec, maps_dir, ref_size, scale_matched_ref, ov, fixes = job
    sh = _prepare_sheet((image_idx, rec, product.REF_SCALE, ref_size, scale_matched_ref, ov, fixes, False))
    h0, w0 = sh["h0"], sh["w0"]
    data = rec["image"] if "image" in rec else Path(rec["image_path"]).read_bytes()
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img.shape[:2] != (h0, w0):
        img = cv2.resize(img, (w0, h0))
    rows = []
    for ref_idx, category, box, _, _ in sh["questions"]:
        maps = {z: np.load(Path(maps_dir) / str(z) / f"{image_idx:03d}_{ref_idx:03d}.npz")["prob"] for z in product.SCALES}
        polys = product.product_polygons(maps, img, box)
        pred = product.rasterize(polys, (h0, w0))
        bits, n, ign = sh["targets"][category]
        target = np.unpackbits(bits, count=h0 * w0).reshape(h0, w0).astype(bool)
        if ign is not None:
            pred &= ~np.unpackbits(ign, count=h0 * w0).reshape(h0, w0).astype(bool)
        inter = int((pred & target).sum())
        union = int(pred.sum()) + n - inter
        rows.append({"image_index": image_idx, "reference_instance": ref_idx, "category": category,
                     "reference_box_native": list(box), "iou": inter / max(union, 1), "prediction_pixels": int(pred.sum()),
                     "target_pixels": n, "vertices": product.nverts(polys)})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--indices", default="",
                        help="comma list or 'all'; default HF14 for the real sheets, every sheet for --local-pool")
    parser.add_argument("--image-max-size", type=int, default=1280)
    parser.add_argument("--ref-size", type=int, default=224)
    parser.add_argument("--mask-thresh", type=float, default=0.5)
    parser.add_argument("--metrics-out", required=True)
    parser.add_argument("--tta", type=int, default=1, choices=(1, 2, 4, 8),
                        help="dihedral test-time augmentation views to average")
    parser.add_argument("--boxes", default="hand",
                        help="'hand' (default on the real sheets) = eval_boxes/hand_v1.json; 'auto' = "
                             "automatic boxes only (the protocol before 2026-10-03); or a JSON "
                             "{image_index: {question_index: [x, y, w, h] | null}} in native pixels "
                             "replacing those questions' automatic boxes, or dropping them (null). "
                             "--local-pool uses automatic boxes unless --boxes names a file for that pool.")
    parser.add_argument("--q-batch", type=int, default=8,
                        help="questions per batch on one cached image backbone (swin models); 0 = the "
                             "old one-forward-per-question path. Lower it if 4096 runs out of GPU memory")
    parser.add_argument("--label-fixes", default="",
                        help="JSON {image_index: [{category, polygon: [[x, y], ...]}]} in native pixels: "
                             "add missed pixels to the TARGET of every question of that category "
                             "(eval_labels/hf14_fixes_v2.json). Boxes and questions are unchanged.")
    parser.add_argument("--local-pool", default="",
                        help="score a local synthetic pool (images/ + annotations/) instead of the "
                             "real-world test set; --indices then indexes its sorted sheets "
                             "('all' = every sheet)")
    parser.add_argument("--workers", type=int, default=16,
                        help="CPU processes preparing sheets and scoring at native resolution while the GPU "
                             "runs (2026-10-14: the single-thread CPU work left the GPU ~70%% idle); 0 = the "
                             "old in-process path. Results are identical")
    parser.add_argument("--save-probs", default="",
                        help="directory: write each question's probability map "
                             "(uint8, inference resolution) as <image>_<question>.npz")
    parser.add_argument("--product", action="store_true",
                        help="score the PRODUCT output (scripts/product.py, 2026-11-11): the model at 5120 / 4096 / 3072, maps "
                             "blended, post-processed and turned into polygons; IoU of those polygons. --image-max-size and "
                             "--mask-thresh are ignored; maps go under --save-probs (default <metrics-out>.maps)/<scale>/")
    parser.add_argument("--degrade", default="", choices=("",) + DEGRADE,
                        help="stress test: score every sheet as a degraded copy at native size (degrade_bytes)")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_refunet(args.checkpoint, device)
    if not args.indices:
        args.indices = "all" if args.local_pool else HOLDOUT
    if args.local_pool:
        # Only the requested sheets are read; images are read by whoever prepares the sheet.
        pool = Path(args.local_pool)
        ann_files = sorted((pool / "annotations").glob("*.json"))
        indices = (list(range(len(ann_files))) if args.indices == "all" else
                   [int(value) for value in args.indices.split(",") if value.strip()])
        records = {}
        for i in indices:
            ann = json.loads(ann_files[i].read_text())
            records[i] = {"image_path": str(pool / "images" / ann["image"]["file_name"]),
                          "annotations": ann["annotations"], "ref_exclude": ann.get("ref_exclude")}
    else:
        records = load_parquet_records("abshetty/floz-synth-v5", cache_dir="./data",
                                       config="real-world-test", split="test")
        indices = (list(range(len(records))) if args.indices == "all" else
                   [int(value) for value in args.indices.split(",") if value.strip()])
    if args.degrade:
        if not isinstance(records, dict):   # the HF real-world-test Dataset does not take item assignment
            records = {i: records[i] for i in indices}
        for i in indices:
            r = records[i]
            data = r["image"] if "image" in r else Path(r["image_path"]).read_bytes()
            records[i] = dict({k: r[k] for k in ("annotations", "ref_exclude") if k in r},
                              image=degrade_bytes(data, args.degrade, seed=i))
    ckpt_args = checkpoint.get("args", {}) or {}
    if args.save_probs:
        Path(args.save_probs).mkdir(parents=True, exist_ok=True)
    # --local-pool: automatic boxes unless --boxes names a file made for that pool (its _meta.pool must
    # match, e.g. eval_boxes/gemini30_v1.json for data/eval_pools/gemini30_s20261006)
    if args.local_pool:
        boxes_path = "" if args.boxes in ("hand", "auto") else args.boxes
    else:
        boxes_path = ("" if args.boxes == "auto" else
                      "eval_boxes/hand_v1.json" if args.boxes == "hand" else args.boxes)
    box_overrides = (json.loads((HAND_BOXES if boxes_path == "eval_boxes/hand_v1.json" and args.boxes == "hand"
                                 else Path(boxes_path)).read_text()) if boxes_path else None)
    if args.local_pool and box_overrides is not None:
        want = box_overrides.get("_meta", {}).get("pool")
        if want and Path(want).resolve() != Path(args.local_pool).resolve():
            raise SystemExit(f"--boxes {boxes_path} is for pool {want}, not {args.local_pool}")
    label_fixes = json.loads(Path(args.label_fixes).read_text()) if args.label_fixes else None
    if args.product:
        import product
        maps_dir = Path(args.save_probs or str(args.metrics_out) + ".maps")
        for z in product.SCALES:
            (maps_dir / str(z)).mkdir(parents=True, exist_ok=True)
            evaluate_model(model, records, indices, z, args.ref_size, T_PRODUCT, device,
                           scale_matched_ref=bool(ckpt_args.get("scale_matched_ref")), tta=args.tta,
                           save_probs=str(maps_dir / str(z)), box_overrides=box_overrides, q_batch=args.q_batch,
                           label_fixes=label_fixes, workers=args.workers)
        jobs = [(i, {k: records[i][k] for k in ("image", "image_path", "annotations", "ref_exclude") if k in records[i]},
                 str(maps_dir), args.ref_size, bool(ckpt_args.get("scale_matched_ref")),
                 (box_overrides or {}).get(str(i), {}), (label_fixes or {}).get(str(i), [])) for i in indices]
        if args.workers > 0:
            import multiprocessing as mp
            with mp.get_context("spawn").Pool(args.workers, initializer=_worker_init) as pool:
                rows = [r for rs in pool.map(_product_sheet, jobs) for r in rs]
        else:
            rows = [r for j in jobs for r in _product_sheet(j)]
        args.image_max_size, args.mask_thresh = "product " + "+".join(map(str, product.SCALES)), T_PRODUCT
    else:
        rows = evaluate_model(model, records, indices, args.image_max_size,
                              args.ref_size, args.mask_thresh, device,
                              scale_matched_ref=bool(ckpt_args.get("scale_matched_ref")),
                              tta=args.tta, save_probs=args.save_probs or None,
                              box_overrides=box_overrides, q_batch=args.q_batch,
                              label_fixes=label_fixes, workers=args.workers)
    mean_iou = float(np.mean([row["iou"] for row in rows]))
    metrics = {"metric": "reference-conditioned union IoU",
               "checkpoint": args.checkpoint,
               "checkpoint_epoch": checkpoint.get("actual_epoch",
                                                    checkpoint.get("epoch")),
               "image_max_size": args.image_max_size,
               "mask_thresh": args.mask_thresh, "tta": args.tta,
               "boxes": boxes_path or "automatic",
               "label_fixes": args.label_fixes or "none",
               "n_images": len(indices), "n_reference_selections": len(rows),
               "mean_iou": mean_iou, "selections": rows}
    path = Path(args.metrics_out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(
        metrics, indent=2,
        default=lambda value: (int(value) if isinstance(value, np.integer)
                               else float(value))) + "\n")
    print(json.dumps({k: metrics[k] for k in
                      ("checkpoint_epoch", "n_reference_selections", "mean_iou")},
                     indent=2))


if __name__ == "__main__":
    main()
