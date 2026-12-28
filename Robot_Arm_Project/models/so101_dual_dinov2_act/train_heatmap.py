#!/usr/bin/env python3
"""
[Stage 3] 동결 DINOv2 (384-D) 직결 히트맵 헤드 단독 학습 및 8차원 큐브 상태 캐시 추출기
=====================================================================================
1) --mode train:
   동결 `dinov2_vits14_reg` 위에 `cube_heatmap_head (Conv2d 384->1)`만 단독 학습합니다.
   `WebcamDegradation` + `pos_weight=1.0` 균형 패치 BCE + 카메라별 `vis_logit` BCE를 사용합니다.
2) --mode extract:
   학습된 히트맵 헤드로 데이터셋 전체 에피소드 전 프레임의 8차원 큐브 상태
   [p_vis_L, u_L, v_L, area_L, p_vis_R, u_R, v_R, area_R]를 추출해 `cube_states_cache.pkl`에 저장합니다.
"""

import argparse
import glob
import os
import pickle
import sys
import time
import cv2
import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision.transforms as transforms

CURR_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_ROOT = os.path.dirname(CURR_DIR)
for p in [CURR_DIR, MODELS_ROOT]:
    if p not in sys.path:
        sys.path.insert(0, p)

from so101_dual_dinov2_act.config import BACKBONE, CAMERA_NAMES, IMAGE_SIZE
from so101_dual_dinov2_act.dataset import DualEyesEpisodicDataset, get_dataset_norm_stats
from so101_dual_dinov2_act.models.backbone import build_backbone, get_backbone_input_spec


def load_episode_paths(data_dir: str, episode_list: str = None) -> list:
    """episode_list 텍스트 파일이 주어지면 해당 목록만, 아니면 data_dir 전체 episode_*.hdf5 반환."""
    if episode_list:
        with open(episode_list, "r", encoding="utf-8") as f:
            names = [ln.strip() for ln in f if ln.strip()]
        ep_paths = []
        for n in sorted(names):
            p = n if os.path.isabs(n) else os.path.join(data_dir, os.path.basename(n))
            if not os.path.exists(p):
                raise FileNotFoundError(f"지정된 에피소드 파일이 없습니다: {p}")
            ep_paths.append(p)
        return ep_paths
    return sorted(glob.glob(os.path.join(data_dir, "episode_*.hdf5")))


def compute_cube_state_from_heatmap(
    hm_logit: torch.Tensor,
    gx: torch.Tensor,
    gy: torch.Tensor,
    beta: float = 20.0,
) -> torch.Tensor:
    """(B, H_p, W_p) 히트맵 로짓 -> (B, 4) [p_vis, u, v, area]."""
    bs, hp, wp = hm_logit.shape
    vis_logit = hm_logit.flatten(1).max(dim=1).values
    p_vis = torch.sigmoid(vis_logit)
    attn = F.softmax(beta * hm_logit.flatten(1), dim=1).view(bs, hp, wp)
    u = (attn * gx).sum(dim=(1, 2))
    v = (attn * gy).sum(dim=(1, 2))
    area = torch.sigmoid(hm_logit).mean(dim=(1, 2))
    return torch.stack([p_vis, u, v, area], dim=-1)


def make_grid(hp: int, wp: int, device: torch.device, dtype: torch.dtype):
    xs = torch.linspace(-1.0 + 1.0 / wp, 1.0 - 1.0 / wp, wp, device=device, dtype=dtype)
    ys = torch.linspace(-1.0 + 1.0 / hp, 1.0 - 1.0 / hp, hp, device=device, dtype=dtype)
    return torch.meshgrid(ys, xs, indexing="ij")  # gy, gx


def train_heatmap(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ep_paths = load_episode_paths(args.data_dir, args.episode_list)
    if not ep_paths:
        raise FileNotFoundError(f"HDF5 에피소드가 없습니다: {args.data_dir}")

    default_size, patch_size = get_backbone_input_spec(args.backbone)
    img_size = tuple(args.image_size) if args.image_size is not None else default_size

    os.makedirs(args.ckpt_dir, exist_ok=True)
    norm_stats = get_dataset_norm_stats(ep_paths)

    rng = np.random.RandomState(42)
    idx = np.arange(len(ep_paths))
    rng.shuffle(idx)
    n_val = max(1, int(round(len(ep_paths) * 0.1)))
    val_paths = [ep_paths[i] for i in idx[:n_val]]
    train_paths = [ep_paths[i] for i in idx[n_val:]] if len(ep_paths) > 1 else ep_paths

    train_ds = DualEyesEpisodicDataset(
        episode_paths=train_paths,
        camera_names=CAMERA_NAMES,
        norm_stats=norm_stats,
        chunk_size=10,
        image_size=img_size,
        steps_per_episode=args.steps_per_episode,
        is_train=True,
        weighted_sampling=False,
        patch_dropout_prob=0.0,
        patch_size=patch_size,
    )
    val_ds = DualEyesEpisodicDataset(
        episode_paths=val_paths,
        camera_names=CAMERA_NAMES,
        norm_stats=norm_stats,
        chunk_size=10,
        image_size=img_size,
        steps_per_episode=15,
        is_train=False,
        weighted_sampling=False,
        patch_dropout_prob=0.0,
        patch_size=patch_size,
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    backbone = build_backbone(backbone_name=args.backbone, hidden_dim=512, train_backbone=False).to(device)
    backbone.eval()
    for p in backbone.parameters():
        p.requires_grad = False

    head = nn.Conv2d(backbone.num_channels, 1, kernel_size=1).to(device)
    if args.init_ckpt and os.path.exists(args.init_ckpt):
        init_sd = torch.load(args.init_ckpt, map_location=device, weights_only=False)
        init_sd = init_sd["model_state_dict"] if isinstance(init_sd, dict) and "model_state_dict" in init_sd else init_sd
        if "cube_heatmap_head.weight" in init_sd:
            head.load_state_dict({"weight": init_sd["cube_heatmap_head.weight"], "bias": init_sd["cube_heatmap_head.bias"]})
            print(f"  • Initialized heatmap head from {args.init_ckpt}")
        elif "weight" in init_sd:
            head.load_state_dict(init_sd)
            print(f"  • Initialized heatmap head from {args.init_ckpt}")
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.num_epochs, eta_min=1e-5)

    best_val_loss = float("inf")
    best_path = os.path.join(args.ckpt_dir, "heatmap_head_best.pth")

    print(f"\n[STAGE 3 HEATMAP TRAIN] episodes={len(ep_paths)} (train={len(train_paths)}, val={len(val_paths)})")
    print(f"  • backbone={args.backbone} (frozen), head_params={sum(p.numel() for p in head.parameters())}")
    print(f"  • epochs={args.num_epochs}, batch_size={args.batch_size}, lr={args.lr}")

    t0 = time.time()
    for epoch in range(1, args.num_epochs + 1):
        head.train()
        tr_loss = 0.0
        tr_acc = 0.0
        n_tr = 0
        for batch in train_loader:
            imgs = batch[0].to(device, non_blocking=True)       # (B, 2, 3, H, W)
            gt_hm = batch[6].to(device, non_blocking=True)      # (B, 2, Hp, Wp)
            gt_vis = batch[7].to(device, non_blocking=True)     # (B, 2)

            b, nc, c, h, w = imgs.shape
            imgs_flat = imgs.view(b * nc, c, h, w)
            with torch.no_grad():
                feats, _ = backbone(imgs_flat)
                feat_map = feats[0]
            hm_logit = head(feat_map).squeeze(1).view(b, nc, gt_hm.shape[2], gt_hm.shape[3])
            vis_logit = hm_logit.flatten(2).max(dim=2).values  # (B, 2)

            hm_bce = F.binary_cross_entropy_with_logits(hm_logit, gt_hm)
            vis_bce = F.binary_cross_entropy_with_logits(vis_logit, gt_vis)
            loss = 0.5 * hm_bce + args.vis_loss_weight * vis_bce

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            with torch.no_grad():
                acc = ((torch.sigmoid(vis_logit) >= 0.5).float() == gt_vis).float().mean().item()
            tr_loss += float(loss.item()) * b
            tr_acc += acc * b
            n_tr += b

        scheduler.step()

        head.eval()
        va_loss = 0.0
        va_acc = 0.0
        n_va = 0
        with torch.no_grad():
            for batch in val_loader:
                imgs = batch[0].to(device, non_blocking=True)
                gt_hm = batch[6].to(device, non_blocking=True)
                gt_vis = batch[7].to(device, non_blocking=True)
                b, nc, c, h, w = imgs.shape
                feats, _ = backbone(imgs.view(b * nc, c, h, w))
                hm_logit = head(feats[0]).squeeze(1).view(b, nc, gt_hm.shape[2], gt_hm.shape[3])
                vis_logit = hm_logit.flatten(2).max(dim=2).values
                loss = 0.5 * F.binary_cross_entropy_with_logits(hm_logit, gt_hm) + args.vis_loss_weight * F.binary_cross_entropy_with_logits(vis_logit, gt_vis)
                acc = ((torch.sigmoid(vis_logit) >= 0.5).float() == gt_vis).float().mean().item()
                va_loss += float(loss.item()) * b
                va_acc += acc * b
                n_va += b

        tr_loss /= max(1, n_tr)
        tr_acc = tr_acc / max(1, n_tr) * 100.0
        va_loss /= max(1, n_va)
        va_acc = va_acc / max(1, n_va) * 100.0

        mark = ""
        if va_loss < best_val_loss:
            best_val_loss = va_loss
            torch.save({
                "backbone_name": args.backbone,
                "image_size": img_size,
                "beta": args.beta,
                "model_state_dict": head.state_dict(),
                "val_loss": va_loss,
                "val_vis_acc": va_acc,
                "epoch": epoch,
            }, best_path)
            mark = " *BEST*"

        print(
            f"  Epoch {epoch:02d}/{args.num_epochs} | "
            f"Train Loss={tr_loss:.4f} VisAcc={tr_acc:5.1f}% | "
            f"Val Loss={va_loss:.4f} VisAcc={va_acc:5.1f}% | {time.time()-t0:.0f}s{mark}"
        )

    print(f"[DONE] Saved best heatmap head -> {best_path}")


def _decode_cam_array(ds, idx: int) -> np.ndarray:
    """HDF5 비압축(T, H, W, 3) 또는 JPEG 압축 바이트 배열 디코딩."""
    if ds.ndim == 4:
        return ds[idx]
    raw = np.frombuffer(bytes(ds[idx]), dtype=np.uint8)
    bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def extract_states(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = args.heatmap_ckpt or os.path.join(args.ckpt_dir, "heatmap_head_best.pth")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    sd = (ckpt.get("model_state_dict") or ckpt.get("head_state_dict") or ckpt) if isinstance(ckpt, dict) else ckpt
    backbone_name = ckpt.get("backbone_name", args.backbone) if isinstance(ckpt, dict) else args.backbone
    beta = float(ckpt.get("beta", args.beta)) if isinstance(ckpt, dict) else args.beta
    default_size, _ = get_backbone_input_spec(backbone_name)
    img_size = tuple(args.image_size) if args.image_size is not None else tuple(
        ckpt.get("image_size", default_size) if isinstance(ckpt, dict) else default_size
    )

    backbone = build_backbone(backbone_name=backbone_name, hidden_dim=512, train_backbone=False).to(device)
    backbone.eval()
    head = nn.Conv2d(backbone.num_channels, 1, kernel_size=1).to(device)
    if "cube_heatmap_head.weight" in sd:
        head.load_state_dict({"weight": sd["cube_heatmap_head.weight"], "bias": sd["cube_heatmap_head.bias"]})
    else:
        head.load_state_dict(sd)
    head.eval()

    tf = transforms.Compose([
        transforms.Resize(img_size, interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    ep_paths = load_episode_paths(args.data_dir, args.episode_list)
    if not ep_paths:
        raise FileNotFoundError(f"HDF5 에피소드가 없습니다: {args.data_dir}")

    cache = {}
    gy = gx = None
    t0 = time.time()
    print(f"\n[STAGE 3 EXTRACT] backbone={backbone_name}, img_size={img_size} | Extracting 8-D cube states for {len(ep_paths)} episodes...")

    with torch.no_grad():
        for ep_i, ep_path in enumerate(ep_paths, 1):
            ep_name = os.path.basename(ep_path)
            with h5py.File(ep_path, "r") as root:
                qpos = root["observations/qpos"][:].astype(np.float32)
                action = root["action"][:].astype(np.float32)
                t_len = min(len(qpos), len(action))
                qpos = qpos[:t_len]
                action = action[:t_len]

                cam_states = []
                for cam_name in CAMERA_NAMES:
                    ds = root[f"observations/images/{cam_name}"]
                    feats_list = []
                    for s in range(0, t_len, args.extract_batch):
                        e = min(t_len, s + args.extract_batch)
                        imgs = []
                        for k in range(s, e):
                            rgb = _decode_cam_array(ds, k)
                            t = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0)
                            imgs.append(tf(t))
                        batch_t = torch.stack(imgs, dim=0).to(device)
                        feats, _ = backbone(batch_t)
                        hm = head(feats[0]).squeeze(1)
                        if gx is None:
                            gy, gx = make_grid(hm.shape[1], hm.shape[2], device=device, dtype=hm.dtype)
                        c_st = compute_cube_state_from_heatmap(hm, gx, gy, beta=beta)
                        feats_list.append(c_st.cpu().numpy())
                    cam_states.append(np.concatenate(feats_list, axis=0))  # (T, 4)

                cube_state = np.concatenate(cam_states, axis=1).astype(np.float32)  # (T, 8)
                cache[ep_name] = {
                    "qpos": qpos,
                    "action": action,
                    "cube_state": cube_state,
                }
            if ep_i % 20 == 0 or ep_i == len(ep_paths):
                print(f"  [{ep_i:3d}/{len(ep_paths)}] {ep_name} (T={t_len}) | elapsed={time.time()-t0:.1f}s")

    out_path = args.cache_out or os.path.join(args.data_dir, "cube_states_cache.pkl")
    with open(out_path, "wb") as f:
        pickle.dump(cache, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[DONE] Saved cube_states_cache -> {out_path} ({len(cache)} episodes)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, required=True, choices=["train", "extract"])
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--ckpt_dir", type=str, required=True)
    parser.add_argument("--backbone", type=str, default=BACKBONE)
    parser.add_argument("--episode_list", type=str, default=None)
    parser.add_argument("--image_size", nargs=2, type=int, default=None)
    parser.add_argument("--num_epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--steps_per_episode", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--beta", type=float, default=20.0)
    parser.add_argument("--init_ckpt", type=str, default=None)
    parser.add_argument("--vis_loss_weight", type=float, default=1.0)
    parser.add_argument("--heatmap_ckpt", type=str, default=None)
    parser.add_argument("--cache_out", type=str, default=None)
    parser.add_argument("--extract_batch", type=int, default=64)
    args = parser.parse_args()

    if args.mode == "train":
        train_heatmap(args)
    else:
        extract_states(args)


if __name__ == "__main__":
    main()
