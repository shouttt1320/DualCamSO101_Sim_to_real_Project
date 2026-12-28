#!/usr/bin/env python3
"""
[Tool / Probe] Label-Free 32-D Spatial Softmax Bottleneck Diagnostic (DINOv2 vs ResNet-18)
=========================================================================================
큐브 정답 마스크/라벨 및 빨간색 보호 증강을 전혀 사용하지 않고(100% 무라벨),
Multi-Horizon 미래 관절 변화량(action[t+h] - qpos[t], h=10/25/50/80) 예측 MLP만으로
동결 백본 위 `SpatialSoftmaxBottleneck` (카메라당 K=4 x [conf, u, v, spread] -> 양안 32-D)을
학습시킨 뒤, 실물 카메라 4장면(real_ref_frames/)에서:
  A) 채널별 히트맵 시각화 & 정적 자세 이동(front -> side) 추적 / 빈 책상 conf 비교
  B) 동결 32-D(단안 16-D) Ridge 선형 프로브 vs 미학습 랜덤 초기화 대조군 비교
  C) 요약 차트 및 probe_metrics.json 저장
을 수행합니다.

[실행 예시]
  ~/isaacsim/python.sh scripts/tools/probe_spatial_softmax.py
"""

import argparse
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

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

from so101_dual_dinov2_act.config import CAMERA_NAMES
from so101_dual_dinov2_act.models.backbone import build_backbone, get_backbone_input_spec
from so101_dual_dinov2_act.train_heatmap import load_episode_paths, make_grid


HORIZONS: Tuple[int, ...] = (10, 25, 50, 80)  # 0.2s, 0.5s, 1.0s, 1.6s @ 50Hz
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
REAL_SCENES = ("01_obs_empty", "02_obs_cube_front", "03_obs_cube_side", "04_pregrasp_closeup")


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def extract_red_centroid_px(bgr: np.ndarray) -> Optional[Tuple[float, float]]:
    """HSV 기준 빨간 큐브 중심 좌표 추출 (사후 평가/선형 프로브 전용, 학습 미사용)."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    m1 = cv2.inRange(hsv, np.array([0, 90, 50]), np.array([12, 255, 255]))
    m2 = cv2.inRange(hsv, np.array([165, 90, 50]), np.array([180, 255, 255]))
    mask = cv2.bitwise_or(m1, m2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    if int(np.count_nonzero(mask)) < 15:
        return None
    ys, xs = np.nonzero(mask)
    return float(np.mean(xs)), float(np.mean(ys))


def gpu_augment_label_free(imgs: torch.Tensor, is_train: bool = True, affine_shift: float = 0.0) -> torch.Tensor:
    """빨간색 보호 로직이 전혀 없는 순수 무라벨 GPU 증강 + ImageNet 정규화.

    Args:
        imgs: (B, 2, 3, H, W) float [0, 1] on device.
        affine_shift: >0 이면 학습 시 미세 랜덤 스케일/평행이동 적용 (예: 0.05 -> ±5%).
    """
    b, nc, c, h, w = imgs.shape
    device = imgs.device
    x = imgs.view(b * nc, c, h, w)
    n = x.shape[0]

    if is_train:
        # 0) Mild Random Affine Scale/Shift (고정 배경 접힘선 좌표 지름길 완화, 무라벨)
        if affine_shift > 0.0:
            aff_sel = torch.nonzero(torch.rand(n, device=device) < 0.65, as_tuple=False).flatten()
            if aff_sel.numel() > 0:
                m = int(aff_sel.numel())
                scales = torch.empty(m, device=device, dtype=x.dtype).uniform_(1.0 - affine_shift, 1.0 + affine_shift)
                tx = torch.empty(m, device=device, dtype=x.dtype).uniform_(-2.0 * affine_shift, 2.0 * affine_shift)
                ty = torch.empty(m, device=device, dtype=x.dtype).uniform_(-2.0 * affine_shift, 2.0 * affine_shift)
                theta = torch.zeros((m, 2, 3), device=device, dtype=x.dtype)
                theta[:, 0, 0] = 1.0 / scales
                theta[:, 1, 1] = 1.0 / scales
                theta[:, 0, 2] = tx
                theta[:, 1, 2] = ty
                grid = F.affine_grid(theta, size=(m, c, h, w), align_corners=False)
                x[aff_sel] = F.grid_sample(x[aff_sel], grid, mode="bilinear", padding_mode="border", align_corners=False).clamp(0.0, 1.0)

        # 1) ColorJitter (brightness, contrast, saturation in [0.75, 1.25])
        bright = torch.empty((n, 1, 1, 1), device=device, dtype=x.dtype).uniform_(0.75, 1.25)
        x = (x * bright).clamp(0.0, 1.0)
        contrast = torch.empty((n, 1, 1, 1), device=device, dtype=x.dtype).uniform_(0.75, 1.25)
        luma = x.mean(dim=(1, 2, 3), keepdim=True)
        x = ((x - luma) * contrast + luma).clamp(0.0, 1.0)
        sat = torch.empty((n, 1, 1, 1), device=device, dtype=x.dtype).uniform_(0.75, 1.25)
        gray = (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])
        x = ((x - gray) * sat + gray).clamp(0.0, 1.0)

        # 2) WebcamDegradation (p=0.50: gamma/gain/lift, WB, vignetting, noise)
        wd_mask = torch.rand((n, 1, 1, 1), device=device) < 0.50
        tone_mask = wd_mask & (torch.rand((n, 1, 1, 1), device=device) < 0.75)
        gamma = torch.empty((n, 1, 1, 1), device=device, dtype=x.dtype).uniform_(0.92, 1.12)
        gain = torch.empty((n, 1, 1, 1), device=device, dtype=x.dtype).uniform_(0.88, 1.02)
        lift = torch.empty((n, 1, 1, 1), device=device, dtype=x.dtype).uniform_(0.01, 0.05)
        wb = torch.stack(
            [
                torch.empty(n, device=device, dtype=x.dtype).uniform_(0.93, 1.02),
                torch.empty(n, device=device, dtype=x.dtype).uniform_(0.97, 1.02),
                torch.empty(n, device=device, dtype=x.dtype).uniform_(0.98, 1.07),
            ],
            dim=1,
        ).view(n, 3, 1, 1)
        x_tone = ((x.clamp(1e-4, 1.0).pow(gamma) * gain + lift).clamp(0.0, 1.0) * wb).clamp(0.0, 1.0)
        x = torch.where(tone_mask, x_tone, x)

        vig_mask = wd_mask & (torch.rand((n, 1, 1, 1), device=device) < 0.65)
        yy = torch.linspace(-1.0, 1.0, h, device=device, dtype=x.dtype).view(1, 1, h, 1)
        xx = torch.linspace(-1.0, 1.0, w, device=device, dtype=x.dtype).view(1, 1, 1, w)
        r2 = (xx * xx + yy * yy) * 0.5
        vig_s = torch.empty((n, 1, 1, 1), device=device, dtype=x.dtype).uniform_(0.06, 0.18)
        x = torch.where(vig_mask, (x * (1.0 - vig_s * r2).clamp(0.7, 1.0)).clamp(0.0, 1.0), x)

        noise_mask = wd_mask & (torch.rand((n, 1, 1, 1), device=device) < 0.80)
        std = torch.empty((n, 1, 1, 1), device=device, dtype=x.dtype).uniform_(0.008, 0.024)
        x = torch.where(noise_mask, (x + torch.randn_like(x) * std).clamp(0.0, 1.0), x)

        # 3) HorizontalMotionBlur (p=0.30, k in {5, 7, 9})
        mb_mask = torch.rand(n, device=device) < 0.30
        if mb_mask.any():
            k_choices = torch.randint(0, 3, (n,), device=device)
            for ki, k in enumerate((5, 7, 9)):
                sel = torch.nonzero(mb_mask & (k_choices == ki), as_tuple=False).flatten()
                if sel.numel() > 0:
                    pad_l = k // 2
                    pad_r = k - 1 - pad_l
                    w_mb = torch.full((3, 1, 1, k), 1.0 / k, dtype=x.dtype, device=device)
                    x[sel] = F.conv2d(F.pad(x[sel], (pad_l, pad_r, 0, 0), mode="replicate"), w_mb, groups=3).clamp(0.0, 1.0)

        # 4) GaussianBlur (p=0.20, k=3)
        gb_sel = torch.nonzero(torch.rand(n, device=device) < 0.20, as_tuple=False).flatten()
        if gb_sel.numel() > 0:
            sigma = float(np.random.uniform(0.1, 1.0))
            coords = torch.tensor([-1.0, 0.0, 1.0], device=device, dtype=x.dtype)
            k1d = torch.exp(-(coords ** 2) / (2.0 * sigma * sigma))
            k1d = k1d / k1d.sum()
            k2d = (k1d[:, None] * k1d[None, :]).view(1, 1, 3, 3).repeat(3, 1, 1, 1)
            x[gb_sel] = F.conv2d(F.pad(x[gb_sel], (1, 1, 1, 1), mode="reflect"), k2d, groups=3).clamp(0.0, 1.0)

        # 5) Generic Label-Free RandomErasing (p=0.45, 1~2 사각형, 빨간 큐브 보호 없음)
        er_sel = torch.nonzero(torch.rand(n, device=device) < 0.45, as_tuple=False).flatten()
        if er_sel.numel() > 0:
            for i in er_sel.tolist():
                n_rects = 2 if np.random.rand() < 0.35 else 1
                for _ in range(n_rects):
                    area = float(np.random.uniform(0.02, 0.12)) * (h * w)
                    aspect = float(np.random.uniform(0.5, 2.2))
                    eh = int(np.clip(round(math.sqrt(area * aspect)), 10, int(h * 0.45)))
                    ew = int(np.clip(round(math.sqrt(area / aspect)), 10, int(w * 0.45)))
                    y0 = int(np.random.randint(0, max(1, h - eh + 1)))
                    x0 = int(np.random.randint(0, max(1, w - ew + 1)))
                    fill_rgb = torch.empty((3, 1, 1), device=device, dtype=x.dtype).uniform_(0.03, 0.55)
                    x[i, :, y0 : y0 + eh, x0 : x0 + ew] = fill_rgb

    mean = torch.tensor(IMAGENET_MEAN, device=device, dtype=x.dtype).view(1, 3, 1, 1)
    std_n = torch.tensor(IMAGENET_STD, device=device, dtype=x.dtype).view(1, 3, 1, 1)
    return ((x - mean) / std_n).view(b, nc, c, h, w)


def compute_probe_stats(episode_paths: List[str]) -> dict:
    """train 에피소드만으로 qpos 평균/표준편차와 horizon별 관절 변위 표준편차 계산."""
    all_qpos = []
    delta_buckets = [[] for _ in HORIZONS]
    for path in episode_paths:
        with h5py.File(path, "r") as f:
            q = f["observations/qpos"][()].astype(np.float32)
            a = f["action"][()].astype(np.float32)
        t_len = min(len(q), len(a))
        all_qpos.append(q[:t_len])
        for hi, h in enumerate(HORIZONS):
            if t_len > h:
                delta_buckets[hi].append(a[h:t_len] - q[: t_len - h])

    q_cat = np.concatenate(all_qpos, axis=0)
    delta_std = []
    for hi in range(len(HORIZONS)):
        d_cat = np.concatenate(delta_buckets[hi], axis=0)
        delta_std.append(np.clip(d_cat.std(axis=0), 1e-2, None).astype(np.float32))

    return {
        "qpos_mean": q_cat.mean(axis=0).astype(np.float32),
        "qpos_std": np.clip(q_cat.std(axis=0), 1e-2, None).astype(np.float32),
        "delta_std": np.stack(delta_std, axis=0),  # (H, 6)
    }


def _read_h5_image(root: h5py.File, cam_name: str, step: int) -> np.ndarray:
    for key in (
        f"observations/images/{cam_name}",
        f"observations/images/{cam_name.replace('cam_', '')}",
        f"observations/images/cam_{cam_name}",
    ):
        if key in root:
            return root[key][step]
    raise KeyError(f"Missing camera '{cam_name}' in HDF5")


class ActionDeltaProbeDataset(Dataset):
    """무라벨 Multi-Horizon 행동 변위 학습 데이터셋 (큐브 라벨 미사용)."""

    def __init__(
        self,
        episode_paths: List[str],
        image_size: Tuple[int, int],
        norm_stats: dict,
        steps_per_episode: int = 30,
        is_train: bool = True,
    ):
        self.episode_paths = episode_paths
        self.image_size = tuple(image_size)
        self.norm_stats = norm_stats
        self.steps_per_episode = int(steps_per_episode)
        self.is_train = bool(is_train)

        self.qpos_list = []
        self.actions_list = []
        self.sampling_probs = []
        self._h5_handles = {}
        self._h5_pid = None

        for path in self.episode_paths:
            with h5py.File(path, "r") as f:
                q_arr = f["observations/qpos"][()].astype(np.float32)
                a_arr = f["action"][()].astype(np.float32)
            raw_len = min(len(q_arr), len(a_arr))
            grip_deg = np.degrees(a_arr[:raw_len, 5])
            idx1 = np.where(grip_deg > 50.0)[0]
            is_no_cube = len(idx1) == 0
            if is_no_cube:
                ep_len = raw_len
                t_search_end = raw_len
            else:
                t_search_end = int(idx1[0])
                idx2 = np.where(grip_deg[t_search_end:] < 20.0)[0]
                t_grasp_done = int(t_search_end + idx2[0]) if len(idx2) > 0 else int(raw_len * 0.4)
                idx3 = np.where(grip_deg[t_grasp_done:] > 50.0)[0]
                t_place_start = int(t_grasp_done + idx3[0]) if len(idx3) > 0 else int(raw_len * 0.8)
                ep_len = min(raw_len, t_place_start + 75)

            max_start = max(1, ep_len - 20)
            self.qpos_list.append(q_arr[:ep_len])
            self.actions_list.append(a_arr[:ep_len])

            if self.is_train:
                weights = np.ones(max_start, dtype=np.float32)
                weights[: min(45, max_start)] *= 2.0
                if (not is_no_cube) and t_search_end > 0:
                    s_lo = max(0, t_search_end - 15)
                    s_hi = min(max_start, t_search_end + 15)
                    if s_lo < s_hi:
                        weights[s_lo:s_hi] *= 2.0
                probs = weights / weights.sum()
            else:
                probs = np.ones(max_start, dtype=np.float32) / max_start
            self.sampling_probs.append(probs)

    def __len__(self) -> int:
        return len(self.episode_paths) * self.steps_per_episode

    def _get_h5(self, ep_idx: int) -> h5py.File:
        pid = os.getpid()
        if self._h5_pid != pid:
            for f in self._h5_handles.values():
                try:
                    f.close()
                except Exception:
                    pass
            self._h5_handles = {}
            self._h5_pid = pid
        if ep_idx not in self._h5_handles:
            self._h5_handles[ep_idx] = h5py.File(self.episode_paths[ep_idx], "r")
        return self._h5_handles[ep_idx]

    def __getstate__(self):
        st = self.__dict__.copy()
        st["_h5_handles"] = {}
        st["_h5_pid"] = None
        return st

    def __del__(self):
        for f in getattr(self, "_h5_handles", {}).values():
            try:
                f.close()
            except Exception:
                pass

    def __getitem__(self, index: int):
        ep_idx = index % len(self.episode_paths)
        probs = self.sampling_probs[ep_idx]
        max_start = len(probs)
        if self.is_train:
            t = int(np.random.choice(max_start, p=probs))
        else:
            t = int((index // len(self.episode_paths) * 19) % max_start)

        root = self._get_h5(ep_idx)
        target_h, target_w = self.image_size
        cam_tensors = []
        for cam_name in CAMERA_NAMES:
            img = _read_h5_image(root, cam_name, t)  # RGB uint8 (H, W, 3)
            if self.is_train and np.random.rand() < 0.325:
                q = int(np.random.randint(65, 93))
                bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), q])
                if ok:
                    dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
                    if dec is not None:
                        img = cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)
            if img.shape[0] != target_h or img.shape[1] != target_w:
                img = cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_AREA)
            cam_tensors.append(torch.from_numpy(img).permute(2, 0, 1).float().div(255.0))
        imgs = torch.stack(cam_tensors, dim=0)  # (2, 3, H, W)

        q_all = self.qpos_list[ep_idx]
        a_all = self.actions_list[ep_idx]
        t_len = len(q_all)
        q_t = q_all[t]
        q_norm = (q_t - self.norm_stats["qpos_mean"]) / self.norm_stats["qpos_std"]

        deltas = np.zeros((len(HORIZONS), 6), dtype=np.float32)
        valid = np.zeros((len(HORIZONS), 1), dtype=np.float32)
        for hi, h in enumerate(HORIZONS):
            t_fut = t + h
            if t_fut < t_len:
                deltas[hi] = (a_all[t_fut] - q_t) / self.norm_stats["delta_std"][hi]
                valid[hi, 0] = 1.0

        return (
            imgs,
            torch.from_numpy(q_norm.astype(np.float32)),
            torch.from_numpy(deltas.reshape(-1)),
            torch.from_numpy(valid),
        )


class SpatialSoftmaxBottleneck(nn.Module):
    """동결 백본 특징 맵 (B, 2, C, Hp, Wp) -> (B, 2*K*4) [conf, u, v, spread] x K x 2.

    num_sink > 0 인 경우 각 패치 위치에서 전경 K개 채널과 버리는 배경 Sink R개 채널이
    채널 축 Softmax로 경쟁하여, 빈 책상·배경 노이즈가 Sink로 흡수되도록 유도합니다.
    """

    def __init__(self, in_channels: int, num_keypoints: int = 4, num_sink: int = 0, init_beta: float = 3.0):
        super().__init__()
        self.in_channels = int(in_channels)
        self.num_keypoints = int(num_keypoints)
        self.num_sink = int(max(0, num_sink))
        self.norm = nn.GroupNorm(1, self.in_channels)
        self.conv = nn.Conv2d(self.in_channels, self.num_keypoints + self.num_sink, kernel_size=1)
        init_raw = math.log(math.exp(float(init_beta)) - 1.0)
        self.beta_raw = nn.Parameter(torch.full((self.num_keypoints,), init_raw, dtype=torch.float32))
        self.register_buffer("_gx", None, persistent=False)
        self.register_buffer("_gy", None, persistent=False)

    def _get_grid(self, hp: int, wp: int, device: torch.device, dtype: torch.dtype):
        if self._gx is None or self._gx.shape != (hp, wp) or self._gx.device != device or self._gx.dtype != dtype:
            gy, gx = make_grid(hp, wp, device=device, dtype=dtype)
            self._gy = gy
            self._gx = gx
        return self._gy, self._gx

    def forward(self, feat_maps: torch.Tensor, apply_reg: bool = False):
        """
        Args:
            feat_maps: (B, 2, C, Hp, Wp)
        Returns:
            out_vec: (B, 2 * K * 4)  (Sink 채널은 정책 출력에서 완전히 제외)
            info: dict with attn, sink_own, conf/u/v/spread, beta, div_loss, per_cam_feat
        """
        b, nc, c, hp, wp = feat_maps.shape
        x = feat_maps.view(b * nc, c, hp, wp)
        logits = self.conv(self.norm(x)).float()  # (b*nc, K+R, Hp, Wp)
        beta = F.softplus(self.beta_raw.float()).clamp(1.0, 10.0)  # (K,)
        gy, gx = self._get_grid(hp, wp, logits.device, logits.dtype)

        if self.num_sink > 0:
            log_own = F.log_softmax(logits, dim=1)
            fg_log_own = log_own[:, : self.num_keypoints]
            fg_own = fg_log_own.exp()
            sink_own = log_own[:, self.num_keypoints :].exp().view(b, nc, self.num_sink, hp, wp)
            conf = fg_own.flatten(2).max(dim=-1).values
            attn = F.softmax(beta.view(1, -1, 1) * fg_log_own.flatten(2), dim=-1).view(b * nc, self.num_keypoints, hp, wp)
        else:
            sink_own = None
            flat = logits.flatten(2)  # (b*nc, K, Hp*Wp)
            conf = torch.sigmoid(flat.max(dim=-1).values)
            attn = F.softmax(beta.view(1, -1, 1) * flat, dim=-1).view(b * nc, self.num_keypoints, hp, wp)

        u = (attn * gx).sum(dim=(2, 3))
        v = (attn * gy).sum(dim=(2, 3))
        dist_sq = (gx - u.unsqueeze(-1).unsqueeze(-1)) ** 2 + (gy - v.unsqueeze(-1).unsqueeze(-1)) ** 2
        spread = torch.sqrt((attn * dist_sq).sum(dim=(2, 3)).clamp(min=1e-6))

        # 비지도 Diversity Loss (동일 카메라 내 K개 전경 키포인트 붕괴 방지)
        pts = torch.stack([u, v], dim=-1)  # (b*nc, K, 2)
        if self.num_keypoints > 1:
            diff = pts.unsqueeze(2) - pts.unsqueeze(1)
            d2 = (diff ** 2).sum(dim=-1)
            tri_mask = torch.triu(
                torch.ones((self.num_keypoints, self.num_keypoints), device=logits.device, dtype=torch.bool),
                diagonal=1,
            )
            div_loss = torch.exp(-d2[:, tri_mask] / (2.0 * (0.20 ** 2))).mean()
        else:
            div_loss = torch.tensor(0.0, device=logits.device)

        # (B, 2, K, 4) -> [conf, u, v, spread]
        per_cam = torch.stack([conf, u, v, spread], dim=-1).view(b, nc, self.num_keypoints, 4)

        if apply_reg and self.training:
            # Sim-to-Real 병목 정규화: (u, v) 노이즈 + 5% 이상치 + 10% 단안 드롭아웃
            uv = per_cam[..., 1:3]
            noise = torch.randn_like(uv) * 0.03
            outlier = torch.rand((b, nc, self.num_keypoints, 1), device=uv.device) < 0.05
            noise = torch.where(outlier, torch.randn_like(uv) * 0.15, noise)
            per_cam_reg = per_cam.clone()
            per_cam_reg[..., 1:3] = (uv + noise).clamp(-1.0, 1.0)
            drop_eye = torch.rand(b, device=uv.device) < 0.10
            if drop_eye.any():
                eye_idx = (torch.rand(b, device=uv.device) < 0.5).long()
                sel = torch.nonzero(drop_eye, as_tuple=False).flatten()
                per_cam_reg[sel, eye_idx[sel]] = 0.0
            out_vec = per_cam_reg.reshape(b, nc * self.num_keypoints * 4)
        else:
            out_vec = per_cam.reshape(b, nc * self.num_keypoints * 4)

        info = {
            "attn": attn.view(b, nc, self.num_keypoints, hp, wp),
            "sink_own": sink_own,
            "conf": conf.view(b, nc, self.num_keypoints),
            "u": u.view(b, nc, self.num_keypoints),
            "v": v.view(b, nc, self.num_keypoints),
            "spread": spread.view(b, nc, self.num_keypoints),
            "beta": beta,
            "div_loss": div_loss,
            "per_cam_feat": per_cam.reshape(b, nc, self.num_keypoints * 4),
        }
        return out_vec, info


class ActionDeltaMLPProbe(nn.Module):
    """32-D Spatial Softmax + 6-D qpos -> Multi-Horizon 24-D delta 예측 경량 MLP."""

    def __init__(self, vis_dim: int = 32, state_dim: int = 6, out_dim: int = 24, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(vis_dim + state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, vis_32: torch.Tensor, qpos_norm: torch.Tensor) -> torch.Tensor:
        if self.training:
            q_in = qpos_norm + torch.randn_like(qpos_norm) * 0.03
            drop_q = torch.rand((q_in.shape[0], 1), device=q_in.device) < 0.20
            q_in = torch.where(drop_q, torch.zeros_like(q_in), q_in)
        else:
            q_in = qpos_norm
        return self.net(torch.cat([vis_32, q_in], dim=-1))


def _weighted_delta_l1(
    pred: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
    gripper_w: float = 2.0,
) -> torch.Tensor:
    b = pred.shape[0]
    p = pred.view(b, len(HORIZONS), 6)
    t = target.view(b, len(HORIZONS), 6)
    j_w = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, gripper_w], device=pred.device, dtype=pred.dtype).view(1, 1, 6)
    loss_elem = F.l1_loss(p, t, reduction="none") * j_w * valid
    denom = (valid * j_w).sum().clamp(min=1.0)
    return loss_elem.sum() / denom


def _extract_backbone_maps(backbone: nn.Module, imgs: torch.Tensor, use_amp: bool) -> torch.Tensor:
    b, nc, c, h, w = imgs.shape
    flat_imgs = imgs.view(b * nc, c, h, w)
    with torch.no_grad():
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(use_amp and imgs.is_cuda)):
            feats, _ = backbone(flat_imgs)
            fmap = feats[0]
    return fmap.float().view(b, nc, fmap.shape[1], fmap.shape[2], fmap.shape[3])


def train_probe(
    backbone_key: str,
    backbone_name: str,
    train_paths: List[str],
    val_paths: List[str],
    norm_stats: dict,
    out_dir: str,
    device: torch.device,
    num_epochs: int = 25,
    batch_size: int = 32,
    num_keypoints: int = 4,
    num_sink: int = 0,
    affine_shift: float = 0.0,
    div_weight: float = 0.02,
    use_amp: bool = True,
):
    img_size, _ = get_backbone_input_spec(backbone_name)
    print(
        f"\n[{backbone_key.upper()} SSM PROBE] backbone={backbone_name}, img_size={img_size}, "
        f"K={num_keypoints}, sink={num_sink}, affine={affine_shift:.3f}, epochs={num_epochs}",
        flush=True,
    )

    train_ds = ActionDeltaProbeDataset(train_paths, img_size, norm_stats, steps_per_episode=30, is_train=True)
    val_ds = ActionDeltaProbeDataset(val_paths, img_size, norm_stats, steps_per_episode=15, is_train=False)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True, persistent_workers=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True, persistent_workers=True)

    backbone = build_backbone(backbone_name=backbone_name, hidden_dim=512, train_backbone=False).to(device)
    backbone.eval()
    for p in backbone.parameters():
        p.requires_grad = False

    bottleneck = SpatialSoftmaxBottleneck(
        backbone.num_channels, num_keypoints=num_keypoints, num_sink=num_sink, init_beta=3.0
    ).to(device)
    mlp = ActionDeltaMLPProbe(vis_dim=2 * num_keypoints * 4, state_dim=6, out_dim=len(HORIZONS) * 6).to(device)

    n_bn_params = sum(p.numel() for p in bottleneck.parameters())
    n_mlp_params = sum(p.numel() for p in mlp.parameters())
    print(f"  params: bottleneck={n_bn_params:,}, mlp={n_mlp_params:,} (backbone frozen)", flush=True)

    optimizer = torch.optim.AdamW(
        [
            {"params": bottleneck.parameters(), "lr": 2e-3},
            {"params": mlp.parameters(), "lr": 1e-3},
        ],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-4)

    ckpt_path = os.path.join(out_dir, f"{backbone_key}_ssm_probe.pth")
    best_val = float("inf")
    best_info = {}
    t0 = time.time()

    for epoch in range(1, num_epochs + 1):
        bottleneck.train()
        mlp.train()
        tr_l1 = tr_div = 0.0
        n_tr = 0
        for imgs, q_norm, gt_delta, valid in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            q_norm = q_norm.to(device, non_blocking=True)
            gt_delta = gt_delta.to(device, non_blocking=True)
            valid = valid.to(device, non_blocking=True)

            imgs_aug = gpu_augment_label_free(imgs, is_train=True, affine_shift=affine_shift)
            fmaps = _extract_backbone_maps(backbone, imgs_aug, use_amp=use_amp)

            vis_32, info = bottleneck(fmaps, apply_reg=True)
            pred = mlp(vis_32, q_norm)
            l1 = _weighted_delta_l1(pred, gt_delta, valid, gripper_w=2.0)
            div = info["div_loss"]
            loss = l1 + div_weight * div

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(bottleneck.parameters()) + list(mlp.parameters()), 1.0)
            optimizer.step()

            bs = imgs.shape[0]
            tr_l1 += float(l1.item()) * bs
            tr_div += float(div.item()) * bs
            n_tr += bs
        scheduler.step()

        bottleneck.eval()
        mlp.eval()
        va_l1 = va_div = 0.0
        n_va = 0
        with torch.no_grad():
            for imgs, q_norm, gt_delta, valid in val_loader:
                imgs = imgs.to(device, non_blocking=True)
                q_norm = q_norm.to(device, non_blocking=True)
                gt_delta = gt_delta.to(device, non_blocking=True)
                valid = valid.to(device, non_blocking=True)

                imgs_eval = gpu_augment_label_free(imgs, is_train=False)
                fmaps = _extract_backbone_maps(backbone, imgs_eval, use_amp=use_amp)
                vis_32, info = bottleneck(fmaps, apply_reg=False)
                pred = mlp(vis_32, q_norm)
                l1 = _weighted_delta_l1(pred, gt_delta, valid, gripper_w=2.0)

                bs = imgs.shape[0]
                va_l1 += float(l1.item()) * bs
                va_div += float(info["div_loss"].item()) * bs
                n_va += bs

        tr_l1 /= max(1, n_tr)
        tr_div /= max(1, n_tr)
        va_l1 /= max(1, n_va)
        va_div /= max(1, n_va)
        betas = [round(float(x), 2) for x in F.softplus(bottleneck.beta_raw).clamp(1.0, 10.0).detach().cpu().tolist()]
        mark = ""
        if va_l1 < best_val:
            best_val = va_l1
            best_info = {
                "best_epoch": epoch,
                "best_val_l1": va_l1,
                "val_div": va_div,
                "betas": betas,
                "train_sec": time.time() - t0,
            }
            torch.save(
                {
                    "backbone_key": backbone_key,
                    "backbone_name": backbone_name,
                    "image_size": img_size,
                    "num_keypoints": num_keypoints,
                    "num_sink": num_sink,
                    "affine_shift": affine_shift,
                    "bottleneck_state_dict": bottleneck.state_dict(),
                    "mlp_state_dict": mlp.state_dict(),
                    "norm_stats": norm_stats,
                    "metrics": best_info,
                },
                ckpt_path,
            )
            mark = " *BEST*"
        if epoch == 1 or epoch % 5 == 0 or mark or epoch == num_epochs:
            print(
                f"  Ep {epoch:02d}/{num_epochs} | TrL1={tr_l1:.4f} Div={tr_div:.3f} | "
                f"VaL1={va_l1:.4f} Div={va_div:.3f} | beta={betas} | {time.time()-t0:.0f}s{mark}",
                flush=True,
            )

    best_ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    bottleneck.load_state_dict(best_ckpt["bottleneck_state_dict"])
    bottleneck.eval()
    return backbone, bottleneck, img_size, best_info


def _fit_ridge(X: np.ndarray, y: np.ndarray, alpha: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    """Closed-form Ridge Regression (순수 NumPy, bias 미정규화)."""
    xm = X.mean(axis=0, keepdims=True)
    ym = y.mean(axis=0, keepdims=True)
    xc = X - xm
    yc = y - ym
    d = X.shape[1]
    w = np.linalg.solve(xc.T @ xc + alpha * np.eye(d), xc.T @ yc)
    b = (ym - xm @ w).reshape(-1)
    return w, b


def _extract_sim_val_eye_features(
    backbone: nn.Module,
    bottleneck: SpatialSoftmaxBottleneck,
    ep_paths: List[str],
    img_size: Tuple[int, int],
    device: torch.device,
    frames_per_ep: int = 100,
    use_amp: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """증강 없는 시뮬 검증 프레임에서 단안 16-D 특징과 사후 GT (u,v,vis) 추출."""
    tf = transforms.Compose([transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)])
    feats_list, uv_list, vis_list = [], [], []
    th, tw = img_size
    batch_imgs = []
    batch_uv = []
    batch_vis = []

    def _flush():
        if not batch_imgs:
            return
        t = torch.stack(batch_imgs, dim=0).to(device)  # (N, 3, H, W)
        t_norm = tf(t).unsqueeze(1)  # (N, 1, 3, H, W)
        with torch.no_grad():
            fmaps = _extract_backbone_maps(backbone, t_norm, use_amp=use_amp)
            _, info = bottleneck(fmaps, apply_reg=False)
        feats_list.append(info["per_cam_feat"][:, 0].cpu().numpy())
        uv_list.extend(batch_uv)
        vis_list.extend(batch_vis)
        batch_imgs.clear()
        batch_uv.clear()
        batch_vis.clear()

    for path in ep_paths:
        with h5py.File(path, "r") as f:
            t_len = f["observations/qpos"].shape[0]
            indices = np.linspace(0, t_len - 1, min(frames_per_ep, t_len), dtype=int)
            for step in indices:
                for cam_name in CAMERA_NAMES:
                    rgb = _read_h5_image(f, cam_name, int(step))
                    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                    gt = extract_red_centroid_px(bgr)
                    if gt is not None:
                        h_orig, w_orig = bgr.shape[:2]
                        batch_uv.append([gt[0] / w_orig * 2.0 - 1.0, gt[1] / h_orig * 2.0 - 1.0])
                        batch_vis.append(1.0)
                    else:
                        batch_uv.append([0.0, 0.0])
                        batch_vis.append(0.0)
                    if rgb.shape[0] != th or rgb.shape[1] != tw:
                        rgb_r = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_AREA)
                    else:
                        rgb_r = rgb
                    batch_imgs.append(torch.from_numpy(rgb_r).permute(2, 0, 1).float().div(255.0))
                    if len(batch_imgs) >= 64:
                        _flush()
    _flush()

    return (
        np.concatenate(feats_list, axis=0).astype(np.float32),
        np.array(uv_list, dtype=np.float32),
        np.array(vis_list, dtype=np.float32),
    )


def _extract_real_eye_data(
    backbone: nn.Module,
    bottleneck: SpatialSoftmaxBottleneck,
    records: List[dict],
    ref_dir: str,
    img_size: Tuple[int, int],
    device: torch.device,
    use_amp: bool = True,
) -> Dict[Tuple[str, str], dict]:
    """실물 기준 프레임(01..04, 양안)에서 특징, 어텐션 맵, 키포인트, GT 큐브 중심 추출."""
    tf = transforms.Compose(
        [
            transforms.Resize(img_size, interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    out = {}
    with torch.no_grad():
        for rec in records:
            sname = rec["name"]
            if sname not in REAL_SCENES:
                continue
            for eye, cam_k in (("left", "cam_left"), ("right", "cam_right")):
                bgr = cv2.imread(os.path.join(ref_dir, rec[cam_k]))
                h, w = bgr.shape[:2]
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                img_t = tf(torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0)).view(1, 1, 3, img_size[0], img_size[1]).to(device)
                fmaps = _extract_backbone_maps(backbone, img_t, use_amp=use_amp)
                _, info = bottleneck(fmaps, apply_reg=False)
                out[(sname, eye)] = {
                    "bgr": bgr,
                    "h": h,
                    "w": w,
                    "gt_px": extract_red_centroid_px(bgr),
                    "attn": info["attn"][0, 0].cpu().numpy(),          # (K, Hp, Wp)
                    "sink_own": info["sink_own"][0, 0].cpu().numpy() if info["sink_own"] is not None else None,
                    "conf": info["conf"][0, 0].cpu().numpy(),          # (K,)
                    "u": info["u"][0, 0].cpu().numpy(),                # (K,)
                    "v": info["v"][0, 0].cpu().numpy(),                # (K,)
                    "spread": info["spread"][0, 0].cpu().numpy(),      # (K,)
                    "feat": info["per_cam_feat"][0, 0].cpu().numpy(),
                }
    return out


def _evaluate_ridge_probe(
    backbone: nn.Module,
    bottleneck: SpatialSoftmaxBottleneck,
    fit_paths: List[str],
    eval_paths: List[str],
    real_data: Dict[Tuple[str, str], dict],
    img_size: Tuple[int, int],
    device: torch.device,
    use_amp: bool = True,
) -> dict:
    """동결 병목 16-D(단안) 출력에 Closed-Form Ridge 선형 프로브 적합 및 Zero-Shot 평가."""
    x_fit, uv_fit, vis_fit = _extract_sim_val_eye_features(backbone, bottleneck, fit_paths, img_size, device, frames_per_ep=100, use_amp=use_amp)
    x_ev, uv_ev, vis_ev = _extract_sim_val_eye_features(backbone, bottleneck, eval_paths, img_size, device, frames_per_ep=100, use_amp=use_amp)

    vis_mask_fit = vis_fit > 0.5
    w_uv, b_uv = _fit_ridge(x_fit[vis_mask_fit], uv_fit[vis_mask_fit], alpha=1.0)
    w_vis, b_vis = _fit_ridge(x_fit, vis_fit[:, None], alpha=1.0)

    # Held-out Sim 평가
    vis_mask_ev = vis_ev > 0.5
    pred_uv_ev = x_ev[vis_mask_ev] @ w_uv + b_uv
    dx_ev = (pred_uv_ev[:, 0] - uv_ev[vis_mask_ev, 0]) * 0.5 * 640.0
    dy_ev = (pred_uv_ev[:, 1] - uv_ev[vis_mask_ev, 1]) * 0.5 * 480.0
    sim_err_px = float(np.mean(np.hypot(dx_ev, dy_ev))) if dx_ev.size else 0.0
    pred_vis_ev = (x_ev @ w_vis + b_vis).reshape(-1)
    sim_vis_acc = float(np.mean((pred_vis_ev >= 0.5).astype(np.float32) == vis_ev)) * 100.0

    # Real 4장면 Zero-Shot 평가
    real_errs, closeup_errs, empty_scores, cube_scores, vis_correct = [], [], [], [], []
    for (sname, eye), d in real_data.items():
        feat = d["feat"][None, :]
        p_uv = (feat @ w_uv + b_uv)[0]
        p_vis = float((feat @ w_vis + b_vis).reshape(-1)[0])
        is_cube = d["gt_px"] is not None
        vis_correct.append(float((p_vis >= 0.5) == is_cube))
        if is_cube:
            cube_scores.append(p_vis)
            px_x = (float(p_uv[0]) + 1.0) * 0.5 * d["w"]
            px_y = (float(p_uv[1]) + 1.0) * 0.5 * d["h"]
            err = float(np.hypot(px_x - d["gt_px"][0], px_y - d["gt_px"][1]))
            real_errs.append(err)
            if sname == "04_pregrasp_closeup":
                closeup_errs.append(err)
        else:
            empty_scores.append(p_vis)

    return {
        "fit_frames": int(len(x_fit)),
        "eval_frames": int(len(x_ev)),
        "sim_heldout_err_px": round(sim_err_px, 2),
        "sim_heldout_vis_acc": round(sim_vis_acc, 2),
        "real_cube_mean_err_px": round(float(np.mean(real_errs)), 2) if real_errs else None,
        "real_closeup_err_px": round(float(np.mean(closeup_errs)), 2) if closeup_errs else None,
        "real_empty_vis_score": round(float(np.mean(empty_scores)), 3) if empty_scores else None,
        "real_cube_vis_score": round(float(np.mean(cube_scores)), 3) if cube_scores else None,
        "real_vis_gap": round(float(np.mean(cube_scores) - np.mean(empty_scores)), 3) if (cube_scores and empty_scores) else None,
        "real_vis_acc_05": round(float(np.mean(vis_correct)) * 100.0, 1) if vis_correct else None,
    }


def _analyze_channels_on_real(real_data: Dict[Tuple[str, str], dict], num_keypoints: int, num_sink: int = 0) -> dict:
    """실물 4장면 채널별 큐브 오차, 빈 책상 conf 변화, 동일 자세(front->side) 이동량 분석."""
    gt_shifts = []
    for eye in ("left", "right"):
        g_f = real_data[("02_obs_cube_front", eye)]["gt_px"]
        g_s = real_data[("03_obs_cube_side", eye)]["gt_px"]
        if g_f is not None and g_s is not None:
            gt_shifts.append(float(np.hypot(g_s[0] - g_f[0], g_s[1] - g_f[1])))
    gt_shift_mean = float(np.mean(gt_shifts)) if gt_shifts else 0.0

    channels = {}
    best_ch = None
    best_err = float("inf")
    for k in range(num_keypoints):
        errs, closeup_errs, empty_confs, cube_confs, fs_shifts, ef_shifts = [], [], [], [], [], []
        per_frame = {}
        for sname in REAL_SCENES:
            for eye in ("left", "right"):
                d = real_data[(sname, eye)]
                px_x = (float(d["u"][k]) + 1.0) * 0.5 * d["w"]
                px_y = (float(d["v"][k]) + 1.0) * 0.5 * d["h"]
                conf_k = float(d["conf"][k])
                spread_k = float(d["spread"][k])
                err = float(np.hypot(px_x - d["gt_px"][0], px_y - d["gt_px"][1])) if d["gt_px"] is not None else None
                per_frame[f"{sname}_{eye}"] = {
                    "conf": round(conf_k, 3),
                    "spread": round(spread_k, 3),
                    "px": [round(px_x, 1), round(px_y, 1)],
                    "err_px": round(err, 1) if err is not None else None,
                }
                if err is not None:
                    errs.append(err)
                    cube_confs.append(conf_k)
                    if sname == "04_pregrasp_closeup":
                        closeup_errs.append(err)
                else:
                    empty_confs.append(conf_k)

        for eye in ("left", "right"):
            d_e = real_data[("01_obs_empty", eye)]
            d_f = real_data[("02_obs_cube_front", eye)]
            d_s = real_data[("03_obs_cube_side", eye)]
            pe = ((float(d_e["u"][k]) + 1.0) * 0.5 * d_e["w"], (float(d_e["v"][k]) + 1.0) * 0.5 * d_e["h"])
            pf = ((float(d_f["u"][k]) + 1.0) * 0.5 * d_f["w"], (float(d_f["v"][k]) + 0.5 * d_f["h"])
            )
            ps = ((float(d_s["u"][k]) + 1.0) * 0.5 * d_s["w"], (float(d_s["v"][k]) + 0.5 * d_s["h"]))
            fs_shifts.append(float(np.hypot(ps[0] - pf[0], ps[1] - pf[1])))
            ef_shifts.append(float(np.hypot(pf[0] - pe[0], pf[1] - pe[1])))

        mean_err = float(np.mean(errs))
        if mean_err < best_err:
            best_err = mean_err
            best_ch = k

        channels[f"ch{k}"] = {
            "mean_err_px": round(mean_err, 2),
            "closeup_err_px": round(float(np.mean(closeup_errs)), 2),
            "empty_conf_mean": round(float(np.mean(empty_confs)), 3),
            "cube_conf_mean": round(float(np.mean(cube_confs)), 3),
            "delta_conf": round(float(np.mean(cube_confs) - np.mean(empty_confs)), 3),
            "front_to_side_shift_px": round(float(np.mean(fs_shifts)), 1),
            "empty_to_front_shift_px": round(float(np.mean(ef_shifts)), 1),
            "per_frame": per_frame,
        }

    result = {"gt_front_to_side_shift_px": round(gt_shift_mean, 1), "best_channel": best_ch, "channels": channels}
    if num_sink > 0:
        sink_stats = {}
        empty_tot, cube_tot = [], []
        for sname in REAL_SCENES:
            for eye in ("left", "right"):
                s_own = real_data[(sname, eye)]["sink_own"]
                tot = float(s_own.sum(axis=0).mean())
                (empty_tot if real_data[(sname, eye)]["gt_px"] is None else cube_tot).append(tot)
        for r in range(num_sink):
            e_cov, c_cov, e_max, c_max = [], [], [], []
            for sname in REAL_SCENES:
                for eye in ("left", "right"):
                    smap = real_data[(sname, eye)]["sink_own"][r]
                    is_empty = real_data[(sname, eye)]["gt_px"] is None
                    (e_cov if is_empty else c_cov).append(float(smap.mean()))
                    (e_max if is_empty else c_max).append(float(smap.max()))
            sink_stats[f"sink{r}"] = {
                "empty_mean_cov": round(float(np.mean(e_cov)), 3),
                "cube_mean_cov": round(float(np.mean(c_cov)), 3),
                "empty_max_mean": round(float(np.mean(e_max)), 3),
                "cube_max_mean": round(float(np.mean(c_max)), 3),
            }
        result["sink_analysis"] = {
            "total_empty_mean_cov": round(float(np.mean(empty_tot)), 3),
            "total_cube_mean_cov": round(float(np.mean(cube_tot)), 3),
            "sinks": sink_stats,
        }
    return result


def _save_real_overlay_grid(
    real_data: Dict[Tuple[str, str], dict],
    eye: str,
    backbone_key: str,
    num_keypoints: int,
    out_path: str,
    num_sink: int = 0,
) -> None:
    """4장면 x (K 전경 + R Sink) 어텐션/소유율 히트맵 오버레이 그리드 저장."""
    cell_w, cell_h = 320, 240
    rows = []
    for sname in REAL_SCENES:
        d = real_data[(sname, eye)]
        bgr_base = cv2.resize(d["bgr"], (cell_w, cell_h), interpolation=cv2.INTER_AREA)
        cols = []
        for k in range(num_keypoints):
            amap = d["attn"][k]
            amax = float(amap.max())
            anorm = (amap / amax) if amax > 1e-8 else amap
            heat = cv2.resize(anorm.astype(np.float32), (cell_w, cell_h), interpolation=cv2.INTER_LINEAR)
            heat_color = cv2.applyColorMap(np.clip(heat * 255.0, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
            tile = cv2.addWeighted(bgr_base, 0.52, heat_color, 0.48, 0.0)

            kx = int(round((float(d["u"][k]) + 1.0) * 0.5 * cell_w))
            ky = int(round((float(d["v"][k]) + 1.0) * 0.5 * cell_h))
            cv2.drawMarker(tile, (kx, ky), (255, 255, 0), markerType=cv2.MARKER_CROSS, markerSize=16, thickness=2)

            err_str = "empty"
            if d["gt_px"] is not None:
                gx = int(round(d["gt_px"][0] / d["w"] * cell_w))
                gy = int(round(d["gt_px"][1] / d["h"] * cell_h))
                cv2.circle(tile, (gx, gy), 9, (0, 255, 0), 2)
                px_x = (float(d["u"][k]) + 1.0) * 0.5 * d["w"]
                px_y = (float(d["v"][k]) + 1.0) * 0.5 * d["h"]
                err = float(np.hypot(px_x - d["gt_px"][0], px_y - d["gt_px"][1]))
                err_str = f"err={err:.0f}px"

            cv2.rectangle(tile, (0, 0), (cell_w, 26), (0, 0, 0), -1)
            short_s = sname.split("_", 1)[1] if "_" in sname else sname
            prefix = f"Fg{k}" if num_sink > 0 else f"Ch{k}"
            label = f"{prefix} p={d['conf'][k]:.2f} s={d['spread'][k]:.2f} {err_str}"
            cv2.putText(tile, label, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
            if k == 0:
                cv2.rectangle(tile, (0, cell_h - 20), (160, cell_h), (0, 0, 0), -1)
                cv2.putText(tile, f"{backbone_key} {eye}: {short_s}", (5, cell_h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1, cv2.LINE_AA)
            cols.append(tile)

        for r in range(num_sink):
            smap = d["sink_own"][r]  # [0, 1] raw patch ownership
            heat = cv2.resize(smap.astype(np.float32), (cell_w, cell_h), interpolation=cv2.INTER_LINEAR)
            heat_color = cv2.applyColorMap(np.clip(heat * 255.0, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
            tile = cv2.addWeighted(bgr_base, 0.52, heat_color, 0.48, 0.0)
            if d["gt_px"] is not None:
                gx = int(round(d["gt_px"][0] / d["w"] * cell_w))
                gy = int(round(d["gt_px"][1] / d["h"] * cell_h))
                cv2.circle(tile, (gx, gy), 9, (0, 255, 0), 2)
            cv2.rectangle(tile, (0, 0), (cell_w, 26), (0, 0, 0), -1)
            label = f"Sink{r} avg={float(smap.mean()):.2f} max={float(smap.max()):.2f}"
            cv2.putText(tile, label, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 220, 255), 1, cv2.LINE_AA)
            cols.append(tile)

        rows.append(np.hstack(cols))
    cv2.imwrite(out_path, np.vstack(rows))


def _save_summary_chart(metrics: dict, out_path: str) -> None:
    keys = [k for k in ("dinov2", "resnet18") if k in metrics]
    labels = ["DINOv2-SSM\n(Frozen)", "ResNet18-SSM\n(Frozen)"][: len(keys)]
    best_errs = [metrics[k]["channel_analysis"]["channels"][f"ch{metrics[k]['channel_analysis']['best_channel']}"]["mean_err_px"] for k in keys]
    best_shifts = [metrics[k]["channel_analysis"]["channels"][f"ch{metrics[k]['channel_analysis']['best_channel']}"]["front_to_side_shift_px"] for k in keys]
    ridge_trained = [metrics[k]["ridge_probe_trained"]["real_cube_mean_err_px"] for k in keys]
    ridge_random = [metrics[k]["ridge_probe_random_control"]["real_cube_mean_err_px"] for k in keys]
    vis_gap_tr = [metrics[k]["ridge_probe_trained"]["real_vis_gap"] for k in keys]
    vis_gap_rnd = [metrics[k]["ridge_probe_random_control"]["real_vis_gap"] for k in keys]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    x = np.arange(len(keys))
    w = 0.34

    axes[0].bar(x, best_errs, width=0.45, color=["#2563eb", "#ea580c"])
    axes[0].set_title("Best-Ch Real Cube Err (px, lower=better)")
    axes[0].set_xticks(x, labels)
    axes[0].axhline(24.3, color="#2563eb", linestyle="--", linewidth=1, label="Sup DINOv2 (24.3px)")
    axes[0].axhline(15.7, color="#ea580c", linestyle="--", linewidth=1, label="Sup R18 (15.7px)")
    for i, v in enumerate(best_errs):
        axes[0].text(i, v + 3, f"{v:.1f}", ha="center", fontsize=9)
    axes[0].legend(fontsize=8)

    axes[1].bar(x - w / 2, ridge_trained, width=w, label="Trained SSM", color="#16a34a")
    axes[1].bar(x + w / 2, ridge_random, width=w, label="Random Ctrl", color="#9ca3af")
    axes[1].set_title("Ridge Probe Real Err (px, lower=better)")
    axes[1].set_xticks(x, labels)
    for i, (vt, vr) in enumerate(zip(ridge_trained, ridge_random)):
        axes[1].text(i - w / 2, vt + 3, f"{vt:.1f}", ha="center", fontsize=8)
        axes[1].text(i + w / 2, vr + 3, f"{vr:.1f}", ha="center", fontsize=8)
    axes[1].legend(fontsize=8)

    gt_shift = metrics[keys[0]]["channel_analysis"]["gt_front_to_side_shift_px"]
    axes[2].bar(x - w / 2, best_shifts, width=w, label="Best-Ch Shift (px)", color="#7c3aed")
    axes[2].axhline(gt_shift, color="#111827", linestyle="--", linewidth=1, label=f"GT Shift ({gt_shift:.0f}px)")
    ax2 = axes[2].twinx()
    ax2.plot(x, vis_gap_tr, "o-", color="#059669", label="VisGap Trained")
    ax2.plot(x, vis_gap_rnd, "s--", color="#6b7280", label="VisGap Random")
    ax2.set_ylabel("Cube - Empty vis_score gap")
    axes[2].set_title("Static-Pose Shift & Vis Gap")
    axes[2].set_xticks(x, labels)
    axes[2].set_ylim(0, max(max(best_shifts, default=0.0), gt_shift) * 1.28 + 10)
    for i, vs in enumerate(best_shifts):
        axes[2].text(i - w / 2, vs + 4, f"{vs:.0f}", ha="center", fontsize=8)
    axes[2].legend(loc="upper left", fontsize=7)
    ax2.legend(loc="upper right", fontsize=7)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Label-free 32-D Spatial Softmax probe for DINOv2 vs ResNet-18")
    parser.add_argument("--data_dir", type=str, default=os.path.join(PROJECT_ROOT, "data", "so101_active_search", "real_wall_twin_aligned"))
    parser.add_argument("--episode_list", type=str, default=os.path.join(PROJECT_ROOT, "ckpt", "so101_active_search", "exp_compare", "episodes_112.txt"))
    parser.add_argument("--ref_dir", type=str, default=os.path.join(PROJECT_ROOT, "data", "so101_active_search", "real_ref_frames"))
    parser.add_argument("--out_dir", type=str, default=os.path.join(PROJECT_ROOT, "data", "so101_active_search", "real_ref_frames", "ssm_probe"))
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_keypoints", type=int, default=4)
    parser.add_argument("--num_sink", type=int, default=0, help="채널 경쟁형 Background Sink 채널 수 (0이면 비활성)")
    parser.add_argument("--affine_shift", type=float, default=0.0, help="학습 시 미세 랜덤 스케일/평행이동 비율 (예: 0.05 = ±5%)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no_amp", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (not args.no_amp) and device.type == "cuda"

    ep_paths = load_episode_paths(args.data_dir, args.episode_list)
    rng = np.random.RandomState(42)
    idx = np.arange(len(ep_paths))
    rng.shuffle(idx)
    n_val = max(1, int(round(len(ep_paths) * 0.1)))
    val_paths = [ep_paths[i] for i in idx[:n_val]]
    train_paths = [ep_paths[i] for i in idx[n_val:]]
    fit_paths = val_paths[:7]
    eval_paths = val_paths[7:]
    print(f"[DATA] total={len(ep_paths)} (train={len(train_paths)}, val={len(val_paths)} -> ridge fit={len(fit_paths)}, eval={len(eval_paths)})", flush=True)

    norm_stats = compute_probe_stats(train_paths)
    with open(os.path.join(args.ref_dir, "manifest.json"), "r", encoding="utf-8") as f:
        real_records = json.load(f)

    all_metrics = {}
    specs = [("dinov2", "dinov2_vits14_reg"), ("resnet18", "resnet18")]
    for bb_key, bb_name in specs:
        set_seed(args.seed)
        backbone, bottleneck, img_size, train_info = train_probe(
            backbone_key=bb_key,
            backbone_name=bb_name,
            train_paths=train_paths,
            val_paths=val_paths,
            norm_stats=norm_stats,
            out_dir=args.out_dir,
            device=device,
            num_epochs=args.epochs,
            batch_size=args.batch_size,
            num_keypoints=args.num_keypoints,
            num_sink=args.num_sink,
            affine_shift=args.affine_shift,
            use_amp=use_amp,
        )

        # 학습된 병목 실물 평가 & 오버레이 저장
        real_data = _extract_real_eye_data(backbone, bottleneck, real_records, args.ref_dir, img_size, device, use_amp=use_amp)
        ch_analysis = _analyze_channels_on_real(real_data, args.num_keypoints, num_sink=args.num_sink)
        ridge_tr = _evaluate_ridge_probe(backbone, bottleneck, fit_paths, eval_paths, real_data, img_size, device, use_amp=use_amp)

        # 미학습 랜덤 초기화 대조군
        set_seed(args.seed + 999)
        rnd_bottleneck = SpatialSoftmaxBottleneck(
            backbone.num_channels, num_keypoints=args.num_keypoints, num_sink=args.num_sink, init_beta=3.0
        ).to(device)
        rnd_bottleneck.eval()
        real_data_rnd = _extract_real_eye_data(backbone, rnd_bottleneck, real_records, args.ref_dir, img_size, device, use_amp=use_amp)
        ridge_rnd = _evaluate_ridge_probe(backbone, rnd_bottleneck, fit_paths, eval_paths, real_data_rnd, img_size, device, use_amp=use_amp)

        for eye in ("left", "right"):
            out_png = os.path.join(args.out_dir, f"{bb_key}_real_{eye}.png")
            _save_real_overlay_grid(real_data, eye, bb_key, args.num_keypoints, out_png, num_sink=args.num_sink)

        all_metrics[bb_key] = {
            "backbone_name": bb_name,
            "image_size": list(img_size),
            "num_keypoints": args.num_keypoints,
            "num_sink": args.num_sink,
            "affine_shift": args.affine_shift,
            "train_info": train_info,
            "channel_analysis": ch_analysis,
            "ridge_probe_trained": ridge_tr,
            "ridge_probe_random_control": ridge_rnd,
        }

        bc = ch_analysis["best_channel"]
        print(f"\n[{bb_key.upper()} SUMMARY] (K={args.num_keypoints}, sink={args.num_sink}, affine={args.affine_shift:.3f})", flush=True)
        print(f"  GT front->side shift: {ch_analysis['gt_front_to_side_shift_px']:.1f}px", flush=True)
        for k in range(args.num_keypoints):
            c = ch_analysis["channels"][f"ch{k}"]
            tag = " <- BEST" if k == bc else ""
            prefix = f"Fg{k}" if args.num_sink > 0 else f"Ch{k}"
            print(
                f"  {prefix}: err={c['mean_err_px']:5.1f}px (close={c['closeup_err_px']:5.1f}px) | "
                f"conf empty={c['empty_conf_mean']:.3f} cube={c['cube_conf_mean']:.3f} (d={c['delta_conf']:+.3f}) | "
                f"shift f->s={c['front_to_side_shift_px']:5.1f}px e->f={c['empty_to_front_shift_px']:5.1f}px{tag}",
                flush=True,
            )
        if "sink_analysis" in ch_analysis:
            sa = ch_analysis["sink_analysis"]
            print(
                f"  [SINK TOTAL] coverage empty={sa['total_empty_mean_cov']*100:5.1f}% cube={sa['total_cube_mean_cov']*100:5.1f}%",
                flush=True,
            )
            for r in range(args.num_sink):
                sr = sa["sinks"][f"sink{r}"]
                print(
                    f"    Sink{r}: avg empty={sr['empty_mean_cov']:.3f} cube={sr['cube_mean_cov']:.3f} | "
                    f"max empty={sr['empty_max_mean']:.3f} cube={sr['cube_max_mean']:.3f}",
                    flush=True,
                )
        print(f"  Ridge(Trained): sim={ridge_tr['sim_heldout_err_px']:.1f}px (vis={ridge_tr['sim_heldout_vis_acc']:.1f}%) | real={ridge_tr['real_cube_mean_err_px']:.1f}px (close={ridge_tr['real_closeup_err_px']:.1f}px) | visGap={ridge_tr['real_vis_gap']:+.3f}", flush=True)
        print(f"  Ridge(Random ): sim={ridge_rnd['sim_heldout_err_px']:.1f}px (vis={ridge_rnd['sim_heldout_vis_acc']:.1f}%) | real={ridge_rnd['real_cube_mean_err_px']:.1f}px (close={ridge_rnd['real_closeup_err_px']:.1f}px) | visGap={ridge_rnd['real_vis_gap']:+.3f}", flush=True)

        del backbone, bottleneck, rnd_bottleneck
        torch.cuda.empty_cache()

    metrics_path = os.path.join(args.out_dir, "probe_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2, ensure_ascii=False)
    _save_summary_chart(all_metrics, os.path.join(args.out_dir, "ssm_probe_summary.png"))
    print(f"\n[DONE] Metrics -> {metrics_path}", flush=True)


if __name__ == "__main__":
    main()
