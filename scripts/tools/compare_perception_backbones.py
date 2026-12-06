#!/usr/bin/env python3
"""
[Tool / Ablation] Perception Backbone Comparison: DINOv2 (Frozen) vs ResNet-18 (Frozen & Fine-tuned)
====================================================================================================
동일한 `real_wall_twin_aligned` (112개 에피소드) 데이터셋과 `real_ref_frames/` 실물 4장면(8프레임)을
대상으로 DINOv2(dinov2_vits14_reg)와 ResNet-18(layer4)의 큐브 인식 성능 및 Sim-to-Real 일반화력을
동일 조건(15x20 공간 격자, 동일 증강·손실함수)으로 정량/시각 비교합니다.

[실행 방법]
  ~/isaacsim/python.sh scripts/tools/compare_perception_backbones.py
"""

import glob
import json
import os
import sys
import time
import cv2
import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACE_DIR = os.path.dirname(os.path.dirname(SCRIPT_DIR))
PROJECT_ROOT = os.path.join(WORKSPACE_DIR, "Robot_Arm_Project")
MODELS_ROOT = os.path.join(PROJECT_ROOT, "models")

ISAACSIM_ROOT = os.environ.get("ISAACSIM_ROOT", os.path.expanduser("~/isaacsim"))
for p in (
    PROJECT_ROOT,
    MODELS_ROOT,
    os.path.join(ISAACSIM_ROOT, "extsDeprecated/omni.isaac.ml_archive/pip_prebundle"),
    os.path.join(ISAACSIM_ROOT, "exts/isaacsim.pip.nv/pip_prebundle"),
):
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as transforms
from torchvision.models import ResNet18_Weights, resnet18

from so101_dual_dinov2_act.config import CAMERA_NAMES
from so101_dual_dinov2_act.dataset import (
    HorizontalMotionBlur,
    RedProtectedBorderErasing,
    WebcamDegradation,
    _detect_red_mask,
)
from so101_dual_dinov2_act.models.backbone import build_backbone
from so101_dual_dinov2_act.train_heatmap import compute_cube_state_from_heatmap, make_grid


class DINOv2FeatureExtractor(nn.Module):
    """Frozen dinov2_vits14_reg on (210, 280) -> (B, 384, 15, 20)."""

    def __init__(self):
        super().__init__()
        self.backbone = build_backbone(backbone_name="dinov2_vits14_reg", hidden_dim=512, train_backbone=False)
        self.num_channels = self.backbone.num_channels
        self.train_backbone = False
        self.backbone.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            feats, _ = self.backbone(x)
        return feats[0]


class ResNet18FeatureExtractor(nn.Module):
    """ImageNet ResNet-18 layer4 on (480, 640) -> (B, 512, 15, 20)."""

    def __init__(self, train_backbone: bool = False):
        super().__init__()
        self.train_backbone = bool(train_backbone)
        net = resnet18(weights=ResNet18_Weights.DEFAULT)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.layer1 = net.layer1
        self.layer2 = net.layer2
        self.layer3 = net.layer3
        self.layer4 = net.layer4
        self.num_channels = 512

        for p in self.parameters():
            p.requires_grad = self.train_backbone
        if not self.train_backbone:
            self._set_backbone_eval()

    def _set_backbone_eval(self):
        self.stem.eval()
        self.layer1.eval()
        self.layer2.eval()
        self.layer3.eval()
        self.layer4.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        if not self.train_backbone:
            self._set_backbone_eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.train_backbone:
            with torch.no_grad():
                h = self.stem(x)
                h = self.layer4(self.layer3(self.layer2(self.layer1(h))))
            return h
        h = self.stem(x)
        h = self.layer4(self.layer3(self.layer2(self.layer1(h))))
        return h


class BackboneHeatmapDataset(Dataset):
    """DINOv2(210x280, stride 14)와 ResNet-18(480x640, stride 32)을 15x20 동일 격자로 학습하는 데이터셋."""

    def __init__(self, episode_paths: list, image_size: tuple, patch_stride: int, steps_per_episode: int = 15, is_train: bool = True):
        self.episode_paths = episode_paths
        self.image_size = tuple(image_size)
        self.patch_stride = int(patch_stride)
        self.steps_per_episode = int(steps_per_episode)
        self.is_train = bool(is_train)

        self.episode_lengths = []
        for ep_path in self.episode_paths:
            with h5py.File(ep_path, "r") as root:
                self.episode_lengths.append(int(len(root["observations/qpos"])))

        if self.is_train:
            self.pre_norm_tf = transforms.Compose([
                transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.04),
                WebcamDegradation(p=0.55),
                HorizontalMotionBlur(kernels=(5, 7, 9), p=0.30),
                transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0))], p=0.20),
                transforms.Resize(self.image_size, interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
                RedProtectedBorderErasing(p=0.35, area_range=(0.02, 0.10)),
            ])
        else:
            self.pre_norm_tf = transforms.Compose([
                transforms.Resize(self.image_size, interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
            ])
        self.normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    def __len__(self):
        return len(self.episode_paths) * self.steps_per_episode

    def __getitem__(self, idx: int):
        ep_idx = idx % len(self.episode_paths)
        ep_len = self.episode_lengths[ep_idx]
        if self.is_train:
            ts = int(np.random.randint(0, ep_len))
        else:
            step_slot = idx // len(self.episode_paths)
            ts = int(((step_slot + 0.5) / self.steps_per_episode) * (ep_len - 1))
            ts = max(0, min(ep_len - 1, ts))

        cam_imgs = []
        cam_hms = []
        with h5py.File(self.episode_paths[ep_idx], "r") as root:
            for cam_name in CAMERA_NAMES:
                arr = root[f"observations/images/{cam_name}"][ts]
                img_t = torch.from_numpy(arr).permute(2, 0, 1).float().div(255.0)
                img_pre = self.pre_norm_tf(img_t).clamp(0.0, 1.0)

                # 두 해상도 모두 셀 내 빨간 픽셀 비율 >= 3/196 (~1.53%)로 동일 임계 적용
                red_mask = _detect_red_mask(img_pre).float()
                red_ratio = F.avg_pool2d(
                    red_mask[None, None],
                    kernel_size=self.patch_stride,
                    stride=self.patch_stride,
                )[0, 0]
                gt_hm = (red_ratio >= (3.0 / 196.0)).float()
                cam_hms.append(gt_hm)
                cam_imgs.append(self.normalize(img_pre))

        imgs = torch.stack(cam_imgs, dim=0)       # (2, 3, H, W)
        gt_hm = torch.stack(cam_hms, dim=0)       # (2, 15, 20)
        gt_vis = gt_hm.flatten(1).max(dim=1).values.float()  # (2,)
        return imgs, gt_hm, gt_vis


def extract_red_centroid_px(bgr: np.ndarray):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    m1 = cv2.inRange(hsv, np.array([0, 90, 50]), np.array([12, 255, 255]))
    m2 = cv2.inRange(hsv, np.array([165, 90, 50]), np.array([180, 255, 255]))
    mask = cv2.bitwise_or(m1, m2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    if np.count_nonzero(mask) < 15:
        return None
    ys, xs = np.nonzero(mask)
    return float(np.mean(xs)), float(np.mean(ys))


def build_model(model_key: str, device: torch.device):
    if model_key in ("dinov2_frozen_stage3", "dinov2_frozen_15ep"):
        extractor = DINOv2FeatureExtractor().to(device)
        img_size = (210, 280)
        stride = 14
    elif model_key == "resnet18_frozen_15ep":
        extractor = ResNet18FeatureExtractor(train_backbone=False).to(device)
        img_size = (480, 640)
        stride = 32
    elif model_key == "resnet18_finetune_15ep":
        extractor = ResNet18FeatureExtractor(train_backbone=True).to(device)
        img_size = (480, 640)
        stride = 32
    else:
        raise ValueError(f"Unknown model_key: {model_key}")

    head = nn.Conv2d(extractor.num_channels, 1, kernel_size=1).to(device)
    return extractor, head, img_size, stride


def train_detector(model_key: str, train_paths: list, val_paths: list, out_ckpt_dir: str, device: torch.device, num_epochs: int = 15, beta: float = 20.0):
    extractor, head, img_size, stride = build_model(model_key, device)
    is_finetune = (model_key == "resnet18_finetune_15ep")
    batch_size = 16 if is_finetune else 32

    train_ds = BackboneHeatmapDataset(train_paths, img_size, stride, steps_per_episode=15, is_train=True)
    val_ds = BackboneHeatmapDataset(val_paths, img_size, stride, steps_per_episode=15, is_train=False)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    if is_finetune:
        optimizer = torch.optim.AdamW([
            {"params": extractor.parameters(), "lr": 1e-4},
            {"params": head.parameters(), "lr": 1e-3},
        ], weight_decay=1e-4)
    else:
        optimizer = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-5)

    best_val_loss = float("inf")
    best_metrics = {}
    ckpt_path = os.path.join(out_ckpt_dir, f"{model_key}_best.pth")
    gy = gx = None

    print(f"\n[TRAIN {model_key}] img_size={img_size}, stride={stride}, batch={batch_size}, epochs={num_epochs}, train_bb={is_finetune}", flush=True)
    t0 = time.time()

    for epoch in range(1, num_epochs + 1):
        extractor.train()
        head.train()
        tr_loss = tr_acc = 0.0
        n_tr = 0
        for imgs, gt_hm, gt_vis in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            gt_hm = gt_hm.to(device, non_blocking=True)
            gt_vis = gt_vis.to(device, non_blocking=True)
            b, nc, c, h, w = imgs.shape

            feat_map = extractor(imgs.view(b * nc, c, h, w))
            hm_logit = head(feat_map).squeeze(1).view(b, nc, gt_hm.shape[2], gt_hm.shape[3])
            vis_logit = hm_logit.flatten(2).max(dim=2).values

            loss = 0.5 * F.binary_cross_entropy_with_logits(hm_logit, gt_hm) + 1.2 * F.binary_cross_entropy_with_logits(vis_logit, gt_vis)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            with torch.no_grad():
                acc = ((torch.sigmoid(vis_logit) >= 0.5).float() == gt_vis).float().mean().item()
            tr_loss += float(loss.item()) * b
            tr_acc += acc * b
            n_tr += b
        scheduler.step()

        extractor.eval()
        head.eval()
        va_loss = va_acc = 0.0
        n_va = 0
        val_errs_px = []
        with torch.no_grad():
            for imgs, gt_hm, gt_vis in val_loader:
                imgs = imgs.to(device, non_blocking=True)
                gt_hm = gt_hm.to(device, non_blocking=True)
                gt_vis = gt_vis.to(device, non_blocking=True)
                b, nc, c, h, w = imgs.shape
                hp, wp = gt_hm.shape[2], gt_hm.shape[3]
                if gx is None:
                    gy, gx = make_grid(hp, wp, device=device, dtype=imgs.dtype)

                feat_map = extractor(imgs.view(b * nc, c, h, w))
                hm_flat = head(feat_map).squeeze(1)  # (b*nc, hp, wp)
                hm_logit = hm_flat.view(b, nc, hp, wp)
                vis_logit = hm_logit.flatten(2).max(dim=2).values
                loss = 0.5 * F.binary_cross_entropy_with_logits(hm_logit, gt_hm) + 1.2 * F.binary_cross_entropy_with_logits(vis_logit, gt_vis)
                acc = ((torch.sigmoid(vis_logit) >= 0.5).float() == gt_vis).float().mean().item()
                va_loss += float(loss.item()) * b
                va_acc += acc * b
                n_va += b

                # Sim Val 큐브 중심 오차 계산 (gt_vis == 1, 640x480 스케일)
                pred_st = compute_cube_state_from_heatmap(hm_flat, gx, gy, beta=beta)  # (b*nc, 4)
                gt_flat = gt_hm.view(b * nc, hp, wp)
                gt_vis_flat = gt_vis.view(b * nc)
                pos_mask = gt_vis_flat > 0.5
                if pos_mask.any():
                    gt_pos = gt_flat[pos_mask]
                    w_gt = gt_pos / gt_pos.sum(dim=(1, 2), keepdim=True).clamp(min=1e-6)
                    gt_u = (w_gt * gx).sum(dim=(1, 2))
                    gt_v = (w_gt * gy).sum(dim=(1, 2))
                    pu = pred_st[pos_mask, 1]
                    pv = pred_st[pos_mask, 2]
                    dx = (pu - gt_u) * 0.5 * 640.0
                    dy = (pv - gt_v) * 0.5 * 480.0
                    val_errs_px.extend(torch.hypot(dx, dy).cpu().tolist())

        tr_loss /= max(1, n_tr)
        tr_acc = tr_acc / max(1, n_tr) * 100.0
        va_loss /= max(1, n_va)
        va_acc = va_acc / max(1, n_va) * 100.0
        sim_err = float(np.mean(val_errs_px)) if val_errs_px else 0.0

        mark = ""
        if va_loss < best_val_loss:
            best_val_loss = va_loss
            best_metrics = {
                "val_loss": va_loss,
                "val_vis_acc": va_acc,
                "sim_cube_err_px": sim_err,
                "best_epoch": epoch,
                "train_sec": time.time() - t0,
            }
            payload = {
                "model_key": model_key,
                "image_size": img_size,
                "beta": beta,
                "head_state_dict": head.state_dict(),
                "metrics": best_metrics,
            }
            if is_finetune:
                payload["extractor_state_dict"] = extractor.state_dict()
            torch.save(payload, ckpt_path)
            mark = " *BEST*"

        print(
            f"  Ep {epoch:02d}/{num_epochs} | TrLoss={tr_loss:.4f} VisAcc={tr_acc:5.1f}% | "
            f"VaLoss={va_loss:.4f} VisAcc={va_acc:5.1f}% SimErr={sim_err:4.1f}px | {time.time()-t0:.0f}s{mark}",
            flush=True,
        )

    del extractor, head, optimizer
    torch.cuda.empty_cache()
    return ckpt_path, best_metrics


def load_for_eval(model_key: str, ckpt_path: str, device: torch.device):
    extractor, head, img_size, _ = build_model(model_key, device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    if "head_state_dict" in ckpt:
        head.load_state_dict(ckpt["head_state_dict"])
        if "extractor_state_dict" in ckpt:
            extractor.load_state_dict(ckpt["extractor_state_dict"])
        sim_metrics = ckpt.get("metrics", {})
    else:
        head.load_state_dict(ckpt["model_state_dict"])
        sim_metrics = {
            "val_loss": float(ckpt.get("val_loss", 0.0)),
            "val_vis_acc": float(ckpt.get("val_vis_acc", 0.0)),
            "sim_cube_err_px": None,
            "best_epoch": int(ckpt.get("epoch", 0)),
        }
    extractor.eval()
    head.eval()
    return extractor, head, img_size, sim_metrics


def benchmark_latency(extractor, head, img_size: tuple, device: torch.device) -> float:
    dummy = torch.randn(2, 3, img_size[0], img_size[1], device=device)
    with torch.no_grad():
        for _ in range(30):
            _ = head(extractor(dummy))
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(50):
            _ = head(extractor(dummy))
        if device.type == "cuda":
            torch.cuda.synchronize()
    return (time.time() - t0) / 50.0 * 1000.0


def eval_on_real(model_specs: list, ref_dir: str, device: torch.device, beta: float = 20.0):
    with open(os.path.join(ref_dir, "manifest.json"), "r", encoding="utf-8") as f:
        records = json.load(f)

    all_results = {}
    for spec in model_specs:
        key = spec["key"]
        extractor, head, img_size, sim_metrics = load_for_eval(key, spec["ckpt"], device)
        tf = transforms.Compose([
            transforms.Resize(img_size, interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        lat_ms = benchmark_latency(extractor, head, img_size, device)

        per_frame = {}
        gy = gx = None
        with torch.no_grad():
            for rec in records:
                sname = rec["name"]
                for eye, cam_k in [("left", "cam_left"), ("right", "cam_right")]:
                    bgr = cv2.imread(os.path.join(ref_dir, rec[cam_k]))
                    h, w = bgr.shape[:2]
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    t = tf(torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0)).unsqueeze(0).to(device)
                    hm = head(extractor(t)).squeeze(1)  # (1, 15, 20)
                    if gx is None:
                        gy, gx = make_grid(hm.shape[1], hm.shape[2], device=device, dtype=hm.dtype)
                    st = compute_cube_state_from_heatmap(hm, gx, gy, beta=beta)[0].cpu().numpy()
                    p_vis, u, v, area = [float(x) for x in st]
                    px_x = (u + 1.0) * 0.5 * w
                    px_y = (v + 1.0) * 0.5 * h
                    gt = extract_red_centroid_px(bgr)
                    err_px = float(np.hypot(px_x - gt[0], px_y - gt[1])) if gt is not None else None
                    prob_map = torch.sigmoid(hm[0]).cpu().numpy()

                    per_frame[(sname, eye)] = {
                        "p_vis": p_vis,
                        "u": u,
                        "v": v,
                        "area": area,
                        "px": (px_x, px_y),
                        "gt": gt,
                        "err_px": err_px,
                        "prob_map": prob_map,
                    }

        empty_p = [per_frame[("01_obs_empty", e)]["p_vis"] for e in ("left", "right")]
        cube_errs = [
            per_frame[(sn, e)]["err_px"]
            for sn in ("02_obs_cube_front", "03_obs_cube_side", "04_pregrasp_closeup")
            for e in ("left", "right")
            if per_frame[(sn, e)]["err_px"] is not None
        ]
        cube_pvis = [
            per_frame[(sn, e)]["p_vis"]
            for sn in ("02_obs_cube_front", "03_obs_cube_side", "04_pregrasp_closeup")
            for e in ("left", "right")
        ]
        closeup_errs = [per_frame[("04_pregrasp_closeup", e)]["err_px"] for e in ("left", "right")]

        all_results[key] = {
            "label": spec["label"],
            "sim_metrics": sim_metrics,
            "latency_ms": lat_ms,
            "empty_p_left": empty_p[0],
            "empty_p_right": empty_p[1],
            "empty_max_p": max(empty_p),
            "empty_fp": any(p >= 0.45 for p in empty_p),
            "real_cube_min_pvis": min(cube_pvis),
            "real_cube_mean_err_px": float(np.mean(cube_errs)),
            "real_closeup_mean_err_px": float(np.mean(closeup_errs)),
            "per_frame": per_frame,
        }
        del extractor, head
        torch.cuda.empty_cache()

    return records, all_results


def render_visuals(records: list, all_results: dict, model_specs: list, ref_dir: str, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    cell_w, cell_h = 320, 240
    hdr_h = 36

    for eye, cam_k in [("left", "cam_left"), ("right", "cam_right")]:
        rows = []
        # Header banner
        col_titles = ["Real + HSV GT"] + [s["short"] for s in model_specs]
        header = np.full((hdr_h, cell_w * len(col_titles), 3), 25, dtype=np.uint8)
        for ci, ct in enumerate(col_titles):
            cv2.putText(header, ct, (ci * cell_w + 10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 2)
        rows.append(header)

        for rec in records:
            sname = rec["name"]
            orig_bgr = cv2.imread(os.path.join(ref_dir, rec[cam_k]))
            orig_small = cv2.resize(orig_bgr, (cell_w, cell_h))
            gt = extract_red_centroid_px(orig_bgr)

            gt_tile = orig_small.copy()
            if gt is not None:
                gx_s, gy_s = int(round(gt[0] * cell_w / 640.0)), int(round(gt[1] * cell_h / 480.0))
                cv2.circle(gt_tile, (gx_s, gy_s), 7, (0, 255, 0), 2)
            cv2.rectangle(gt_tile, (0, 0), (cell_w, 24), (0, 0, 0), -1)
            cv2.putText(gt_tile, f"{sname} [{eye}]", (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 220, 220), 1)
            row_tiles = [gt_tile]

            for spec in model_specs:
                res = all_results[spec["key"]]["per_frame"][(sname, eye)]
                prob_up = cv2.resize(res["prob_map"], (cell_w, cell_h), interpolation=cv2.INTER_LINEAR)
                heat_u8 = np.clip(prob_up * 255.0, 0, 255).astype(np.uint8)
                heat_col = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
                tile = cv2.addWeighted(orig_small, 0.58, heat_col, 0.42, 0.0)

                if gt is not None:
                    gx_s, gy_s = int(round(gt[0] * cell_w / 640.0)), int(round(gt[1] * cell_h / 480.0))
                    cv2.circle(tile, (gx_s, gy_s), 6, (0, 255, 0), 2)
                px_s = int(round(res["px"][0] * cell_w / 640.0))
                py_s = int(round(res["px"][1] * cell_h / 480.0))
                cv2.drawMarker(tile, (px_s, py_s), (0, 255, 255), markerType=cv2.MARKER_CROSS, markerSize=12, thickness=2)

                is_empty = (sname == "01_obs_empty")
                if is_empty:
                    tag = "FP!" if res["p_vis"] >= 0.45 else "OK"
                    txt_col = (80, 80, 255) if res["p_vis"] >= 0.45 else (100, 255, 100)
                    label = f"p={res['p_vis']:.3f} [{tag}]"
                else:
                    err_v = res["err_px"] if res["err_px"] is not None else 0.0
                    txt_col = (100, 255, 100) if err_v <= 20.0 else (0, 220, 255)
                    label = f"p={res['p_vis']:.3f} err={err_v:.1f}px"

                cv2.rectangle(tile, (0, 0), (cell_w, 24), (0, 0, 0), -1)
                cv2.putText(tile, label, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.50, txt_col, 1)
                row_tiles.append(tile)

            rows.append(np.hstack(row_tiles))

        canvas = np.vstack(rows)
        out_img = os.path.join(out_dir, f"heatmap_compare_{eye}.png")
        cv2.imwrite(out_img, canvas)

    # Summary 3-panel bar chart
    labels = [s["short"] for s in model_specs]
    val_accs = [all_results[s["key"]]["sim_metrics"].get("val_vis_acc", 0.0) for s in model_specs]
    empty_max = [all_results[s["key"]]["empty_max_p"] for s in model_specs]
    cube_errs = [all_results[s["key"]]["real_cube_mean_err_px"] for s in model_specs]
    colors = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728"]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    fig.suptitle("Cube Perception Backbone Ablation: DINOv2 (Frozen) vs ResNet-18 (Frozen & Fine-tuned)", fontsize=13, fontweight="bold")

    b1 = axes[0].bar(labels, val_accs, color=colors, edgecolor="black")
    axes[0].set_title("Sim Val VisAcc (%) [Higher = Better]")
    axes[0].set_ylim(0, 108)
    axes[0].tick_params(axis="x", rotation=15)
    axes[0].grid(axis="y", alpha=0.3)
    for bar, v in zip(b1, val_accs):
        axes[0].text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", fontsize=9)

    b2 = axes[1].bar(labels, empty_max, color=colors, edgecolor="black")
    axes[1].axhline(0.45, color="red", linestyle="--", linewidth=1.2, label="Threshold (0.45)")
    axes[1].set_title("Real Empty Desk Max p_vis [Lower = Better]")
    axes[1].set_ylim(0, 1.08)
    axes[1].tick_params(axis="x", rotation=15)
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.3)
    for bar, v in zip(b2, empty_max):
        axes[1].text(bar.get_x() + bar.get_width() / 2, v + 0.025, f"{v:.3f}", ha="center", fontsize=9)

    b3 = axes[2].bar(labels, cube_errs, color=colors, edgecolor="black")
    axes[2].set_title("Real Cube Mean Error (px) [Lower = Better]")
    axes[2].set_ylim(0, max(cube_errs) * 1.22 + 10)
    axes[2].tick_params(axis="x", rotation=15)
    axes[2].grid(axis="y", alpha=0.3)
    for bar, v in zip(b3, cube_errs):
        axes[2].text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.1f}px", ha="center", fontsize=9)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "backbone_summary_chart.png"), dpi=140)
    plt.close(fig)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = os.path.join(PROJECT_ROOT, "data", "so101_active_search", "real_wall_twin_aligned")
    ref_dir = os.path.join(PROJECT_ROOT, "data", "so101_active_search", "real_ref_frames")
    ablation_ckpt_dir = os.path.join(PROJECT_ROOT, "ckpt", "so101_active_search", "backbone_ablation")
    out_dir = os.path.join(ref_dir, "backbone_compare")
    os.makedirs(ablation_ckpt_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)

    ep_paths = sorted(glob.glob(os.path.join(data_dir, "episode_*.hdf5")))
    rng = np.random.RandomState(42)
    idx = np.arange(len(ep_paths))
    rng.shuffle(idx)
    n_val = max(1, int(round(len(ep_paths) * 0.1)))
    val_paths = [ep_paths[i] for i in idx[:n_val]]
    train_paths = [ep_paths[i] for i in idx[n_val:]]
    print(f"[DATASET] {data_dir} | total={len(ep_paths)} (train={len(train_paths)}, val={len(val_paths)})", flush=True)

    stage3_ckpt = os.path.join(PROJECT_ROOT, "ckpt", "so101_active_search", "real_wall_twin_aligned", "heatmap_head_best.pth")

    ckpt_dino15, _ = train_detector("dinov2_frozen_15ep", train_paths, val_paths, ablation_ckpt_dir, device, num_epochs=15)
    ckpt_res_fr, _ = train_detector("resnet18_frozen_15ep", train_paths, val_paths, ablation_ckpt_dir, device, num_epochs=15)
    ckpt_res_ft, _ = train_detector("resnet18_finetune_15ep", train_paths, val_paths, ablation_ckpt_dir, device, num_epochs=15)

    model_specs = [
        {"key": "dinov2_frozen_stage3", "label": "DINOv2 Frozen (Stage3)", "short": "DINOv2 (Stage3)", "ckpt": stage3_ckpt},
        {"key": "dinov2_frozen_15ep", "label": "DINOv2 Frozen (15ep)", "short": "DINOv2 Frozen", "ckpt": ckpt_dino15},
        {"key": "resnet18_frozen_15ep", "label": "ResNet-18 Frozen (15ep)", "short": "ResNet18 Frozen", "ckpt": ckpt_res_fr},
        {"key": "resnet18_finetune_15ep", "label": "ResNet-18 Fine-tuned (15ep)", "short": "ResNet18 FT", "ckpt": ckpt_res_ft},
    ]

    records, all_results = eval_on_real(model_specs, ref_dir, device)
    render_visuals(records, all_results, model_specs, ref_dir, out_dir)

    # Save JSON (prob_map 제외)
    serializable = {}
    for k, v in all_results.items():
        frames_clean = {}
        for (sn, eye), fv in v["per_frame"].items():
            frames_clean[f"{sn}_{eye}"] = {fk: fval for fk, fval in fv.items() if fk != "prob_map"}
        serializable[k] = {
            "label": v["label"],
            "sim_metrics": v["sim_metrics"],
            "latency_ms": round(v["latency_ms"], 2),
            "empty_p_left": round(v["empty_p_left"], 4),
            "empty_p_right": round(v["empty_p_right"], 4),
            "empty_max_p": round(v["empty_max_p"], 4),
            "empty_fp": v["empty_fp"],
            "real_cube_min_pvis": round(v["real_cube_min_pvis"], 4),
            "real_cube_mean_err_px": round(v["real_cube_mean_err_px"], 2),
            "real_closeup_mean_err_px": round(v["real_closeup_mean_err_px"], 2),
            "per_frame": frames_clean,
        }

    with open(os.path.join(out_dir, "comparison_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 96)
    print(f"{'Model':30s} | {'SimAcc':>7s} | {'EmptyMaxP':>9s} | {'CubeMeanErr':>11s} | {'CloseupErr':>10s} | {'Latency':>8s}")
    print("-" * 96)
    for spec in model_specs:
        r = all_results[spec["key"]]
        sa = r["sim_metrics"].get("val_vis_acc", 0.0)
        print(
            f"{r['label']:30s} | {sa:6.1f}% | {r['empty_max_p']:9.3f} | "
            f"{r['real_cube_mean_err_px']:9.1f}px | {r['real_closeup_mean_err_px']:8.1f}px | {r['latency_ms']:6.2f}ms"
        )
    print("=" * 96)
    print(f"[SAVED] {out_dir}")


if __name__ == "__main__":
    main()
