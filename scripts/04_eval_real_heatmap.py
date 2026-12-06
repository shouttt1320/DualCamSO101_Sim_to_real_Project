#!/usr/bin/env python3
"""
[Step 04-b] DINOv2 (384-D) + cube_heatmap_head 의 실물 기준 4장면 Zero-Shot 검증
===================================================================================
Stage 3 단독 히트맵 체크포인트(heatmap_head_best.pth) 또는 full ACT 체크포인트를
로드하여 실물 좌/우 카메라 프레임에서 (p_vis, u, v, area) 및 픽셀 오차를 계측합니다.

[실행 방법]
  ~/isaacsim/python.sh scripts/04_eval_real_heatmap.py
"""

import argparse
import json
import os
import sys
import cv2
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACE_DIR = os.path.dirname(SCRIPT_DIR)
PROJECT_ROOT = os.path.join(WORKSPACE_DIR, "Robot_Arm_Project")
MODELS_ROOT = os.path.join(PROJECT_ROOT, "models")
ACT_DIR = os.path.join(MODELS_ROOT, "so101_dual_dinov2_act")

ISAACSIM_ROOT = os.environ.get("ISAACSIM_ROOT", os.path.expanduser("~/isaacsim"))
for p in (
    PROJECT_ROOT,
    MODELS_ROOT,
    ACT_DIR,
    os.path.join(ISAACSIM_ROOT, "extsDeprecated/omni.isaac.ml_archive/pip_prebundle"),
    os.path.join(ISAACSIM_ROOT, "exts/isaacsim.pip.nv/pip_prebundle"),
):
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)

import torch
import torch.nn.functional as F
import torchvision.transforms as transforms

from so101_dual_dinov2_act.config import CAMERA_NAMES, IMAGE_SIZE
from so101_dual_dinov2_act.models.backbone import build_backbone


def extract_red_centroid_norm(bgr: np.ndarray):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    m1 = cv2.inRange(hsv, np.array([0, 90, 50]), np.array([12, 255, 255]))
    m2 = cv2.inRange(hsv, np.array([165, 90, 50]), np.array([180, 255, 255]))
    mask = cv2.bitwise_or(m1, m2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    if np.count_nonzero(mask) < 15:
        return None
    ys, xs = np.nonzero(mask)
    h, w = bgr.shape[:2]
    cx = float(np.mean(xs))
    cy = float(np.mean(ys))
    u = (cx / w) * 2.0 - 1.0
    v = (cy / h) * 2.0 - 1.0
    return cx, cy, u, v


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ckpt",
        type=str,
        default=os.path.join(PROJECT_ROOT, "ckpt", "so101_active_search", "real_wall_twin_aligned", "heatmap_head_best.pth"),
    )
    parser.add_argument(
        "--ref-dir",
        type=str,
        default=os.path.join(PROJECT_ROOT, "data", "so101_active_search", "real_ref_frames"),
    )
    parser.add_argument("--beta", type=float, default=20.0)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    sd = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    backbone_name = ckpt.get("backbone_name", "dinov2_vits14_reg") if isinstance(ckpt, dict) else "dinov2_vits14_reg"

    backbone = build_backbone(backbone_name=backbone_name, hidden_dim=512, train_backbone=False).to(device)
    backbone.eval()

    head = torch.nn.Conv2d(backbone.num_channels, 1, kernel_size=1).to(device)
    if "cube_heatmap_head.weight" in sd:
        head.load_state_dict({
            "weight": sd["cube_heatmap_head.weight"],
            "bias": sd["cube_heatmap_head.bias"],
        })
    elif "weight" in sd:
        head.load_state_dict(sd)
    else:
        raise KeyError("체크포인트에 cube_heatmap_head 가중치가 없습니다.")
    head.eval()

    tf = transforms.Compose([
        transforms.Resize(IMAGE_SIZE, interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    with open(os.path.join(args.ref_dir, "manifest.json"), "r", encoding="utf-8") as f:
        records = json.load(f)

    gx = gy = None
    print(f"\n[EVAL HEATMAP ON REAL] ckpt={args.ckpt} | backbone={backbone_name}")
    print("-" * 92)
    with torch.no_grad():
        for rec in records:
            for eye, key in [("left", "cam_left"), ("right", "cam_right")]:
                bgr = cv2.imread(os.path.join(args.ref_dir, rec[key]))
                h, w = bgr.shape[:2]
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                t = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0).to(device)
                t = tf(t).unsqueeze(0)

                feats, _ = backbone(t)
                hm = head(feats[0]).squeeze(1)  # (1, hp, wp)
                _, hp, wp = hm.shape
                if gx is None:
                    xs = torch.linspace(-1.0 + 1.0 / wp, 1.0 - 1.0 / wp, wp, device=device)
                    ys = torch.linspace(-1.0 + 1.0 / hp, 1.0 - 1.0 / hp, hp, device=device)
                    gy, gx = torch.meshgrid(ys, xs, indexing="ij")

                vis_logit = float(hm.flatten(1).max(dim=1).values.item())
                p_vis = float(torch.sigmoid(torch.tensor(vis_logit)).item())
                attn = F.softmax(args.beta * hm.flatten(1), dim=1).view(1, hp, wp)
                u = float((attn * gx).sum().item())
                v = float((attn * gy).sum().item())
                area = float(torch.sigmoid(hm).mean().item())

                px_x = (u + 1.0) * 0.5 * w
                px_y = (v + 1.0) * 0.5 * h
                gt = extract_red_centroid_norm(bgr)
                if gt is not None:
                    err_px = float(np.hypot(px_x - gt[0], px_y - gt[1]))
                    err_str = f"err={err_px:5.1f}px (GT=({gt[0]:5.1f},{gt[1]:5.1f}))"
                else:
                    err_str = "GT=None (empty)"

                print(
                    f"  {rec['name']:20s} | {eye:5s} | "
                    f"p_vis={p_vis:.3f} (logit={vis_logit:+6.2f}) | "
                    f"uv=({u:+.2f},{v:+.2f}) px=({px_x:5.1f},{px_y:5.1f}) | "
                    f"area={area:.4f} | {err_str}"
                )


if __name__ == "__main__":
    main()
