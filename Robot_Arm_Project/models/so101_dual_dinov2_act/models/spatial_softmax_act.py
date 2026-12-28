"""
[Label-Free Perception Bottleneck] Spatial Softmax + Background Sink + State-ACT
================================================================================
큐브 정답 마스크/라벨이나 빨간색 보호 증강을 전혀 사용하지 않고(100% 무라벨),
동결 비전 백본 특징 맵 (B, 2, C, Hp, Wp)에서:
  - 전경 K개 키포인트 채널과 버리는 배경 Sink R개 채널이 채널 축 Softmax로 경쟁
  - Sink 채널은 정책 출력에서 완전히 제외되어 배경/책상 노이즈를 흡수
  - 각 전경 채널의 [conf, u, v, spread] -> 양안 2*K*4 차원 병목 벡터만 반환
  - 반환된 병목 벡터 + 정규화 qpos(6-D) -> StateACTPolicy (H=4, chunk=100)
"""

import math
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from so101_dual_dinov2_act.train_heatmap import make_grid


HORIZONS: Tuple[int, ...] = (10, 25, 50, 80)  # 0.2s, 0.5s, 1.0s, 1.6s @ 50Hz
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def gpu_augment_label_free(
    imgs: torch.Tensor,
    is_train: bool = True,
    affine_shift: float = 0.05,
) -> torch.Tensor:
    """빨간색 보호 로직이 전혀 없는 순수 무라벨 GPU 증강 + ImageNet 정규화.

    Args:
        imgs: (B, 2, 3, H, W) float [0, 1] on device.
        is_train: True이면 랜덤 증강 적용, False이면 ImageNet 정규화만 수행.
        affine_shift: >0 이면 학습 시 미세 랜덤 스케일/평행이동 적용 (예: 0.05 -> ±5%).
    """
    b, nc, c, h, w = imgs.shape
    device = imgs.device
    x = imgs.view(b * nc, c, h, w)
    n = x.shape[0]

    if is_train:
        # 0) Mild Random Affine Scale/Shift (고정 배경 좌표 지름길 완화, 무라벨)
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
                x[aff_sel] = F.grid_sample(
                    x[aff_sel], grid, mode="bilinear", padding_mode="border", align_corners=False
                ).clamp(0.0, 1.0)

        # 1) ColorJitter (brightness, contrast, saturation in [0.75, 1.25])
        bright = torch.empty((n, 1, 1, 1), device=device, dtype=x.dtype).uniform_(0.75, 1.25)
        x = (x * bright).clamp(0.0, 1.0)
        contrast = torch.empty((n, 1, 1, 1), device=device, dtype=x.dtype).uniform_(0.75, 1.25)
        luma = x.mean(dim=(1, 2, 3), keepdim=True)
        x = ((x - luma) * contrast + luma).clamp(0.0, 1.0)
        sat = torch.empty((n, 1, 1, 1), device=device, dtype=x.dtype).uniform_(0.75, 1.25)
        gray = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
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


def _apply_shared_affine(x: torch.Tensor, affine_shift: float) -> torch.Tensor:
    """(N, C, H, W) 텐서에 동일한 랜덤 스케일/평행이동 아핀 변환을 적용."""
    if affine_shift <= 0.0:
        return x
    n, c, h, w = x.shape
    device = x.device
    out = x.clone()
    aff_sel = torch.nonzero(torch.rand(n, device=device) < 0.65, as_tuple=False).flatten()
    if aff_sel.numel() > 0:
        m = int(aff_sel.numel())
        scales = torch.empty(m, device=device, dtype=out.dtype).uniform_(1.0 - affine_shift, 1.0 + affine_shift)
        tx = torch.empty(m, device=device, dtype=out.dtype).uniform_(-2.0 * affine_shift, 2.0 * affine_shift)
        ty = torch.empty(m, device=device, dtype=out.dtype).uniform_(-2.0 * affine_shift, 2.0 * affine_shift)
        theta = torch.zeros((m, 2, 3), device=device, dtype=out.dtype)
        theta[:, 0, 0] = 1.0 / scales
        theta[:, 1, 1] = 1.0 / scales
        theta[:, 0, 2] = tx
        theta[:, 1, 2] = ty
        grid = F.affine_grid(theta, size=(m, c, h, w), align_corners=False)
        out[aff_sel] = F.grid_sample(
            out[aff_sel], grid, mode="bilinear", padding_mode="border", align_corners=False
        ).clamp(0.0, 1.0)
    return out


def _apply_color_jitter(x: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    n = x.shape[0]
    device = x.device
    bright = torch.empty((n, 1, 1, 1), device=device, dtype=x.dtype).uniform_(lo, hi)
    x = (x * bright).clamp(0.0, 1.0)
    contrast = torch.empty((n, 1, 1, 1), device=device, dtype=x.dtype).uniform_(lo, hi)
    luma = x.mean(dim=(1, 2, 3), keepdim=True)
    x = ((x - luma) * contrast + luma).clamp(0.0, 1.0)
    sat = torch.empty((n, 1, 1, 1), device=device, dtype=x.dtype).uniform_(lo, hi)
    gray = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
    return ((x - gray) * sat + gray).clamp(0.0, 1.0)


def _apply_webcam_degradation(
    x: torch.Tensor,
    p: float,
    gamma_rng: Tuple[float, float],
    gain_rng: Tuple[float, float],
    lift_rng: Tuple[float, float],
    wb_rng: Tuple[float, float],
    vig_rng: Tuple[float, float],
    noise_rng: Tuple[float, float],
    tone_p: float = 0.75,
    vig_p: float = 0.65,
    noise_p: float = 0.80,
) -> torch.Tensor:
    n, _, h, w = x.shape
    device = x.device
    wd_mask = torch.rand((n, 1, 1, 1), device=device) < p
    tone_mask = wd_mask & (torch.rand((n, 1, 1, 1), device=device) < tone_p)
    gamma = torch.empty((n, 1, 1, 1), device=device, dtype=x.dtype).uniform_(gamma_rng[0], gamma_rng[1])
    gain = torch.empty((n, 1, 1, 1), device=device, dtype=x.dtype).uniform_(gain_rng[0], gain_rng[1])
    lift = torch.empty((n, 1, 1, 1), device=device, dtype=x.dtype).uniform_(lift_rng[0], lift_rng[1])
    wb = torch.empty((n, 3, 1, 1), device=device, dtype=x.dtype).uniform_(wb_rng[0], wb_rng[1])
    x_tone = ((x.clamp(1e-4, 1.0).pow(gamma) * gain + lift).clamp(0.0, 1.0) * wb).clamp(0.0, 1.0)
    x = torch.where(tone_mask, x_tone, x)

    vig_mask = wd_mask & (torch.rand((n, 1, 1, 1), device=device) < vig_p)
    yy = torch.linspace(-1.0, 1.0, h, device=device, dtype=x.dtype).view(1, 1, h, 1)
    xx = torch.linspace(-1.0, 1.0, w, device=device, dtype=x.dtype).view(1, 1, 1, w)
    r2 = (xx * xx + yy * yy) * 0.5
    vig_s = torch.empty((n, 1, 1, 1), device=device, dtype=x.dtype).uniform_(vig_rng[0], vig_rng[1])
    x = torch.where(vig_mask, (x * (1.0 - vig_s * r2).clamp(0.6, 1.0)).clamp(0.0, 1.0), x)

    noise_mask = wd_mask & (torch.rand((n, 1, 1, 1), device=device) < noise_p)
    std = torch.empty((n, 1, 1, 1), device=device, dtype=x.dtype).uniform_(noise_rng[0], noise_rng[1])
    return torch.where(noise_mask, (x + torch.randn_like(x) * std).clamp(0.0, 1.0), x)


def _apply_blurs(x: torch.Tensor, mb_p: float, gb_p: float) -> torch.Tensor:
    n = x.shape[0]
    device = x.device
    mb_mask = torch.rand(n, device=device) < mb_p
    if mb_mask.any():
        k_choices = torch.randint(0, 3, (n,), device=device)
        for ki, k in enumerate((5, 7, 9)):
            sel = torch.nonzero(mb_mask & (k_choices == ki), as_tuple=False).flatten()
            if sel.numel() > 0:
                pad_l = k // 2
                pad_r = k - 1 - pad_l
                w_mb = torch.full((3, 1, 1, k), 1.0 / k, dtype=x.dtype, device=device)
                x[sel] = F.conv2d(F.pad(x[sel], (pad_l, pad_r, 0, 0), mode="replicate"), w_mb, groups=3).clamp(0.0, 1.0)
    gb_sel = torch.nonzero(torch.rand(n, device=device) < gb_p, as_tuple=False).flatten()
    if gb_sel.numel() > 0:
        sigma = float(np.random.uniform(0.1, 1.0))
        coords = torch.tensor([-1.0, 0.0, 1.0], device=device, dtype=x.dtype)
        k1d = torch.exp(-(coords ** 2) / (2.0 * sigma * sigma))
        k1d = k1d / k1d.sum()
        k2d = (k1d[:, None] * k1d[None, :]).view(1, 1, 3, 3).repeat(3, 1, 1, 1)
        x[gb_sel] = F.conv2d(F.pad(x[gb_sel], (1, 1, 1, 1), mode="reflect"), k2d, groups=3).clamp(0.0, 1.0)
    return x


def _apply_random_erasing(
    x: torch.Tensor,
    p: float,
    area_rng: Tuple[float, float],
    fill_rng: Tuple[float, float],
    two_rect_p: float = 0.35,
) -> torch.Tensor:
    n, _, h, w = x.shape
    device = x.device
    er_sel = torch.nonzero(torch.rand(n, device=device) < p, as_tuple=False).flatten()
    if er_sel.numel() > 0:
        for i in er_sel.tolist():
            n_rects = 2 if np.random.rand() < two_rect_p else 1
            for _ in range(n_rects):
                area = float(np.random.uniform(area_rng[0], area_rng[1])) * (h * w)
                aspect = float(np.random.uniform(0.5, 2.2))
                eh = int(np.clip(round(math.sqrt(area * aspect)), 10, int(h * 0.45)))
                ew = int(np.clip(round(math.sqrt(area / aspect)), 10, int(w * 0.45)))
                y0 = int(np.random.randint(0, max(1, h - eh + 1)))
                x0 = int(np.random.randint(0, max(1, w - ew + 1)))
                fill_rgb = torch.empty((3, 1, 1), device=device, dtype=x.dtype).uniform_(fill_rng[0], fill_rng[1])
                x[i, :, y0 : y0 + eh, x0 : x0 + ew] = fill_rgb
    return x


def gpu_augment_soda_pair(
    imgs: torch.Tensor,
    affine_shift: float = 0.05,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """SODA식 일관성 손실용 2뷰 무라벨 증강 (동일 기하 affine 공유, 외형/배경만 분리 교란).

    View A: 기준 뷰 (약한 외형 증강, Erasing 없음)
    View B: 강교란 뷰 (강한 색조/WB + 저주파 랜덤 배경/조명 오버레이 + 노이즈/블러 + 소형 방해 패치)
    """
    b, nc, c, h, w = imgs.shape
    device = imgs.device
    x_geo = _apply_shared_affine(imgs.view(b * nc, c, h, w), affine_shift=affine_shift)
    n = x_geo.shape[0]

    # View A (anchor — mild appearance aug, no erasing so cube stays unoccluded)
    x_a = _apply_color_jitter(x_geo.clone(), 0.82, 1.18)
    x_a = _apply_webcam_degradation(
        x_a,
        p=0.35,
        gamma_rng=(0.94, 1.08),
        gain_rng=(0.90, 1.02),
        lift_rng=(0.01, 0.04),
        wb_rng=(0.94, 1.06),
        vig_rng=(0.05, 0.15),
        noise_rng=(0.006, 0.018),
    )
    x_a = _apply_blurs(x_a, mb_p=0.20, gb_p=0.15)

    # View B (strong label-free appearance & background disruption on SAME geometry)
    x_b = _apply_color_jitter(x_geo.clone(), 0.60, 1.45)
    x_b = _apply_webcam_degradation(
        x_b,
        p=0.85,
        gamma_rng=(0.80, 1.25),
        gain_rng=(0.80, 1.15),
        lift_rng=(0.0, 0.08),
        wb_rng=(0.80, 1.22),
        vig_rng=(0.08, 0.24),
        noise_rng=(0.012, 0.035),
        tone_p=1.0,
        vig_p=0.75,
        noise_p=0.90,
    )
    # Translucent low-frequency random texture/lighting overlay (p=0.75)
    ov_mask = torch.rand((n, 1, 1, 1), device=device) < 0.75
    low_rgb = torch.rand((n, 3, 6, 8), device=device, dtype=x_b.dtype)
    overlay = F.interpolate(low_rgb, size=(h, w), mode="bilinear", align_corners=False)
    alpha = torch.empty((n, 1, 1, 1), device=device, dtype=x_b.dtype).uniform_(0.10, 0.26)
    x_b = torch.where(ov_mask, ((1.0 - alpha) * x_b + alpha * overlay).clamp(0.0, 1.0), x_b)
    x_b = _apply_blurs(x_b, mb_p=0.35, gb_p=0.25)
    x_b = _apply_random_erasing(x_b, p=0.50, area_rng=(0.01, 0.06), fill_rng=(0.03, 0.85), two_rect_p=0.40)

    mean = torch.tensor(IMAGENET_MEAN, device=device, dtype=x_geo.dtype).view(1, 3, 1, 1)
    std_n = torch.tensor(IMAGENET_STD, device=device, dtype=x_geo.dtype).view(1, 3, 1, 1)
    imgs_a = ((x_a - mean) / std_n).view(b, nc, c, h, w)
    imgs_b = ((x_b - mean) / std_n).view(b, nc, c, h, w)
    return imgs_a, imgs_b


def compute_soda_consistency_loss(per_cam_b: torch.Tensor, per_cam_a_ref: torch.Tensor) -> torch.Tensor:
    """View B 키포인트가 stop_grad(View A) 좌표·신뢰도와 일치하도록 유도하는 SODA 일관성 손실 (전 K개 채널 적용)."""
    if per_cam_b.ndim == 3:
        per_cam_b = per_cam_b.view(per_cam_b.shape[0], per_cam_b.shape[1], -1, 4)
    if per_cam_a_ref.ndim == 3:
        per_cam_a_ref = per_cam_a_ref.view(per_cam_a_ref.shape[0], per_cam_a_ref.shape[1], -1, 4)
    tgt_a = per_cam_a_ref.detach()
    l_conf = F.l1_loss(per_cam_b[..., 0], tgt_a[..., 0])
    w_on = torch.maximum(tgt_a[..., 0:1], per_cam_b[..., 0:1].detach()).clamp(min=0.05)
    l_geo = (F.l1_loss(per_cam_b[..., 1:4], tgt_a[..., 1:4], reduction="none") * w_on).sum() / (
        w_on.sum() * 3.0
    ).clamp(min=1.0)
    return l_conf + l_geo


def extract_frozen_backbone_maps(
    backbone: nn.Module,
    imgs: torch.Tensor,
    use_amp: bool = True,
) -> torch.Tensor:
    """동결 백본 특징 맵 추출 후 항상 FP32 (B, 2, C, Hp, Wp)로 캐스팅 (BF16 GroupNorm 불일치 방지)."""
    b, nc, c, h, w = imgs.shape
    flat_imgs = imgs.view(b * nc, c, h, w)
    with torch.no_grad():
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(use_amp and imgs.is_cuda)):
            feats, _ = backbone(flat_imgs)
            fmap = feats[0]
    return fmap.float().view(b, nc, fmap.shape[1], fmap.shape[2], fmap.shape[3])


class SpatialSoftmaxBottleneck(nn.Module):
    """동결 백본 특징 맵 (B, 2, C, Hp, Wp) -> (B, 2*K*4) [conf, u, v, spread] x K x 2.

    num_sink > 0 인 경우 각 패치 위치에서 전경 K개 채널과 버리는 배경 Sink R개 채널이
    채널 축 Softmax로 경쟁하여, 빈 책상·배경 노이즈가 Sink로 흡수되도록 유도합니다.
    """

    def __init__(
        self,
        in_channels: int,
        num_keypoints: int = 2,
        num_sink: int = 2,
        init_beta: float = 3.0,
        use_qpos_film: bool = False,
        state_dim: int = 6,
        film_hidden: int = 64,
        conf_weighted_div: bool = False,
        conf_gate_min: float = 0.0,
        conf_gate_max: float = 0.0,
    ):
        super().__init__()
        self.in_channels = int(in_channels)
        self.num_keypoints = int(num_keypoints)
        self.num_sink = int(max(0, num_sink))
        self.use_qpos_film = bool(use_qpos_film)
        self.state_dim = int(state_dim)
        self.film_hidden = int(film_hidden)
        self.conf_weighted_div = bool(conf_weighted_div)
        self.conf_gate_min = float(max(0.0, conf_gate_min))
        self.conf_gate_max = float(max(0.0, conf_gate_max))
        self.norm = nn.GroupNorm(1, self.in_channels)
        if self.use_qpos_film:
            self.qpos_film = nn.Sequential(
                nn.Linear(self.state_dim, self.film_hidden),
                nn.SiLU(),
                nn.Linear(self.film_hidden, self.in_channels * 2),
            )
            nn.init.zeros_(self.qpos_film[-1].weight)
            nn.init.zeros_(self.qpos_film[-1].bias)
        else:
            self.qpos_film = None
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

    def forward(
        self,
        feat_maps: torch.Tensor,
        apply_reg: bool = False,
        qpos_norm: Optional[torch.Tensor] = None,
        qpos_noise_std: float = 0.0,
    ):
        """
        Args:
            feat_maps: (B, 2, C, Hp, Wp)
        Returns:
            out_vec: (B, 2 * K * 4)  (Sink 채널은 정책 출력에서 완전히 제외)
            info: dict with attn, sink_own, conf/u/v/spread, beta, div_loss, sparsity_loss, per_cam_feat
        """
        b, nc, c, hp, wp = feat_maps.shape
        x = self.norm(feat_maps.float().view(b * nc, c, hp, wp))
        if self.use_qpos_film:
            if qpos_norm is None:
                q_in = torch.zeros((b, self.state_dim), device=x.device, dtype=x.dtype)
            else:
                q_in = qpos_norm.float().to(device=x.device, dtype=x.dtype)
                if self.training and qpos_noise_std > 0.0:
                    q_in = q_in + torch.randn_like(q_in) * float(qpos_noise_std)
            gb = self.qpos_film(q_in)
            gamma, beta_f = gb.chunk(2, dim=-1)
            gamma = 0.8 * torch.tanh(gamma)
            gamma = gamma.unsqueeze(1).expand(b, nc, c).reshape(b * nc, c, 1, 1)
            beta_f = beta_f.unsqueeze(1).expand(b, nc, c).reshape(b * nc, c, 1, 1)
            x = x * (1.0 + gamma) + beta_f
        logits = self.conv(x).float()  # (b*nc, K+R, Hp, Wp)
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
            repulse = torch.exp(-d2[:, tri_mask] / (2.0 * (0.20 ** 2)))
            if self.conf_weighted_div:
                pair_conf = (conf.unsqueeze(2) * conf.unsqueeze(1))[:, tri_mask]
                div_loss = (pair_conf * repulse).mean()
            else:
                div_loss = repulse.mean()
        else:
            div_loss = torch.tensor(0.0, device=logits.device)
        sparsity_loss = conf.mean()

        if self.conf_gate_min > 0.0 or self.conf_gate_max > 0.0:
            lo = self.conf_gate_min
            hi = max(self.conf_gate_max, lo + 1e-4)
            gate = ((conf - lo) / (hi - lo)).clamp(0.0, 1.0)
            conf_out = conf * gate
            u_out = u * gate
            v_out = v * gate
            spread_out = spread * gate
        else:
            gate = torch.ones_like(conf)
            conf_out, u_out, v_out, spread_out = conf, u, v, spread

        per_cam = torch.stack([conf_out, u_out, v_out, spread_out], dim=-1).view(b, nc, self.num_keypoints, 4)

        if apply_reg and self.training:
            # Sim-to-Real 병목 정규화: (u, v) 노이즈 + 5% 이상치 + 10% 단안 드롭아웃
            uv = per_cam[..., 1:3]
            noise = torch.randn_like(uv) * 0.03
            outlier = torch.rand((b, nc, self.num_keypoints, 1), device=uv.device) < 0.05
            noise = torch.where(outlier, torch.randn_like(uv) * 0.15, noise)
            gate_4d = gate.view(b, nc, self.num_keypoints, 1)
            per_cam_reg = per_cam.clone()
            per_cam_reg[..., 1:3] = (uv + noise * gate_4d).clamp(-1.0, 1.0)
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
            "conf": conf_out.view(b, nc, self.num_keypoints),
            "raw_conf": conf.view(b, nc, self.num_keypoints),
            "gate": gate.view(b, nc, self.num_keypoints),
            "u": u.view(b, nc, self.num_keypoints),
            "v": v.view(b, nc, self.num_keypoints),
            "spread": spread.view(b, nc, self.num_keypoints),
            "beta": beta,
            "div_loss": div_loss,
            "sparsity_loss": sparsity_loss,
            "per_cam_feat": per_cam.reshape(b, nc, self.num_keypoints * 4),
        }
        return out_vec, info


class ActionDeltaMLPHead(nn.Module):
    """2*K*4-D Spatial Softmax + 6-D qpos -> Multi-Horizon 24-D action delta 예측 보조 헤드 (Stage A 전용)."""

    def __init__(
        self,
        vis_dim: int,
        state_dim: int = 6,
        out_dim: int = 24,
        hidden_dim: int = 256,
        qpos_noise_std: float = 0.03,
        drop_q_prob: float = 0.20,
    ):
        super().__init__()
        self.qpos_noise_std = float(qpos_noise_std)
        self.drop_q_prob = float(drop_q_prob)
        self.net = nn.Sequential(
            nn.Linear(vis_dim + state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, vis_feat: torch.Tensor, qpos_norm: torch.Tensor) -> torch.Tensor:
        if self.training:
            q_in = qpos_norm
            if self.qpos_noise_std > 0.0:
                q_in = q_in + torch.randn_like(q_in) * self.qpos_noise_std
            if self.drop_q_prob > 0.0:
                drop_q = torch.rand((q_in.shape[0], 1), device=q_in.device) < self.drop_q_prob
                q_in = torch.where(drop_q, torch.zeros_like(q_in), q_in)
        else:
            q_in = qpos_norm
        return self.net(torch.cat([vis_feat, q_in], dim=-1))
