#!/usr/bin/env python3
"""
[Label-Free SSM-ACT Trainer] Spatial Softmax + Background Sink + State-ACT
===========================================================================
100% 무라벨(큐브 정답 마스크/HSV 중심/gt_hm/gt_vis/빨간색 보호 증강 ZERO)로
3단계 파이프라인을 수행합니다:
  - Stage A (`bottleneck`): 동결 비전 백본 위 SpatialSoftmaxBottleneck(K, R Sink) +
    Multi-Horizon 미래 관절 변위(action[t+h] - qpos[t], h=10/25/50/80) MLP 학습
  - Stage Extract (`extract`): 전 에피소드 clean + mild GPU-aug 병목 특징 캐시 생성
  - Stage B (`policy`): H=4 x (6 + 2*K*4)-D 상태 히스토리 -> 100-step StateACTPolicy 학습
    및 단일 통합 체크포인트(`ssm_act_best.pth`) 저장

학습 완료 후 사후 진단 전용으로 `real_ref_frames/`(4장면) 및 `ood_sim_frames/`(존재 시)에
전경/Sink 오버레이 PNG 및 `ssm_diag_metrics.json`을 저장합니다. (HSV 중심은 사후 평가 전용)
"""

import argparse
import csv
import json
import os
import pickle
import sys
import time
from typing import Dict, List, Optional, Tuple

import cv2
import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as transforms

CURR_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_ROOT = os.path.dirname(CURR_DIR)
PROJECT_ROOT = os.path.dirname(MODELS_ROOT)
for p in (CURR_DIR, MODELS_ROOT, PROJECT_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

from so101_dual_dinov2_act.config import CAMERA_NAMES, STATE_DIM
from so101_dual_dinov2_act.models.backbone import build_backbone, get_backbone_input_spec
from so101_dual_dinov2_act.models.spatial_softmax_act import (
    ActionDeltaMLPHead,
    HORIZONS,
    IMAGENET_MEAN,
    IMAGENET_STD,
    SpatialSoftmaxBottleneck,
    compute_soda_consistency_loss,
    extract_frozen_backbone_maps,
    gpu_augment_label_free,
    gpu_augment_soda_pair,
)
from so101_dual_dinov2_act.models.state_act import StateACTPolicy
from so101_dual_dinov2_act.train_heatmap import load_episode_paths


REAL_SCENES = ("01_obs_empty", "02_obs_cube_front", "03_obs_cube_side", "04_pregrasp_closeup")


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _read_h5_image(root: h5py.File, cam_name: str, step: int) -> np.ndarray:
    for key in (
        f"observations/images/{cam_name}",
        f"observations/images/{cam_name.replace('cam_', '')}",
        f"observations/images/cam_{cam_name}",
    ):
        if key in root:
            arr = root[key][step]
            if isinstance(arr, (bytes, bytearray, np.bytes_)) or (isinstance(arr, np.ndarray) and arr.ndim == 1):
                buf = np.frombuffer(bytes(arr), dtype=np.uint8)
                bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
                if bgr is not None:
                    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            return arr
    raise KeyError(f"Missing camera '{cam_name}' in HDF5")


def _extract_red_centroid_px_posthoc(bgr: np.ndarray) -> Optional[Tuple[float, float]]:
    """HSV 기준 빨간 큐브 중심 추출 (사후 진단/시각화 전용 — 학습 및 증강에서 절대 미사용)."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    m1 = cv2.inRange(hsv, np.array([0, 90, 50]), np.array([12, 255, 255]))
    m2 = cv2.inRange(hsv, np.array([165, 90, 50]), np.array([180, 255, 255]))
    mask = cv2.bitwise_or(m1, m2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    if int(np.count_nonzero(mask)) < 15:
        return None
    ys, xs = np.nonzero(mask)
    return float(np.mean(xs)), float(np.mean(ys))


def _weighted_delta_l1(pred: torch.Tensor, target: torch.Tensor, valid: torch.Tensor, gripper_w: float = 2.0) -> torch.Tensor:
    b = pred.shape[0]
    p = pred.view(b, len(HORIZONS), 6)
    t = target.view(b, len(HORIZONS), 6)
    j_w = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, gripper_w], device=pred.device, dtype=pred.dtype).view(1, 1, 6)
    loss_elem = F.l1_loss(p, t, reduction="none") * j_w * valid
    denom = (valid * j_w).sum().clamp(min=1.0)
    return loss_elem.sum() / denom


def _split_episodes(ep_paths: List[str], seed: int = 42) -> Tuple[List[str], List[str], np.ndarray, np.ndarray]:
    rng = np.random.RandomState(seed)
    idx = np.arange(len(ep_paths))
    rng.shuffle(idx)
    n_val = max(1, int(round(len(ep_paths) * 0.1)))
    val_idx = idx[:n_val]
    train_idx = idx[n_val:] if len(ep_paths) > 1 else idx
    return [ep_paths[i] for i in train_idx], [ep_paths[i] for i in val_idx], train_idx, val_idx


def compute_probe_stats(episode_paths: List[str]) -> dict:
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
    delta_std = [np.clip(np.concatenate(b, axis=0).std(axis=0), 1e-2, None).astype(np.float32) for b in delta_buckets]
    return {
        "qpos_mean": q_cat.mean(axis=0).astype(np.float32),
        "qpos_std": np.clip(q_cat.std(axis=0), 1e-2, None).astype(np.float32),
        "delta_std": np.stack(delta_std, axis=0),
    }


def compute_policy_stats(episodes: List[dict]) -> dict:
    qpos_all = np.concatenate([e["qpos"] for e in episodes], axis=0)
    act_all = np.concatenate([e["action"] for e in episodes], axis=0)
    return {
        "qpos_mean": qpos_all.mean(axis=0).astype(np.float32),
        "qpos_std": np.clip(qpos_all.std(axis=0), 1e-2, None).astype(np.float32),
        "action_mean": act_all.mean(axis=0).astype(np.float32),
        "action_std": np.clip(act_all.std(axis=0), 1e-2, None).astype(np.float32),
    }


class LabelFreeActionDeltaDataset(Dataset):
    """무라벨 Multi-Horizon 행동 변위 학습 데이터셋 (큐브 라벨/마스크 미사용)."""

    def __init__(
        self,
        episode_paths: List[str],
        image_size: Tuple[int, int],
        norm_stats: dict,
        steps_per_episode: int = 40,
        is_train: bool = True,
    ):
        self.episode_paths = episode_paths
        self.image_size = tuple(image_size)
        self.norm_stats = norm_stats
        self.steps_per_episode = int(steps_per_episode)
        self.is_train = bool(is_train)
        self._resize = transforms.Resize(
            self.image_size, interpolation=transforms.InterpolationMode.BICUBIC, antialias=True
        )

        self.qpos_list = []
        self.actions_list = []
        self.sampling_probs = []
        self._h5_handles: Dict[int, h5py.File] = {}
        self._h5_pid = None

        for path in self.episode_paths:
            with h5py.File(path, "r") as f:
                q_arr = f["observations/qpos"][()].astype(np.float32)
                a_arr = f["action"][()].astype(np.float32)
                attrs = dict(f.attrs)
            raw_len = min(len(q_arr), len(a_arr))
            grip_deg = np.degrees(a_arr[:raw_len, 5])

            has_meta_nc = bool(attrs.get("no_cube", False))
            t_meta_search = int(attrs.get("t_search_end", -1))
            t_meta_grasp = int(attrs.get("t_final_grasp_done", -1))
            t_meta_place = int(attrs.get("t_place_start", -1))
            t_retry_start = int(attrs.get("t_retry_start", -1))

            if has_meta_nc:
                is_no_cube = True
                ep_len = raw_len
                t_search_end = raw_len
                t_grasp_done = raw_len
                t_retry_start = -1
            elif (t_meta_place >= 0) and (t_meta_grasp >= 0) and (t_meta_grasp < t_meta_place <= raw_len):
                is_no_cube = False
                t_search_end = max(0, min(t_meta_search, t_meta_grasp)) if t_meta_search >= 0 else 0
                t_grasp_done = t_meta_grasp
                t_place_start = t_meta_place
                ep_len = min(raw_len, t_place_start + 75)
            else:
                idx_open = np.where(grip_deg > 50.0)[0]
                is_no_cube = len(idx_open) == 0
                if is_no_cube:
                    ep_len = raw_len
                    t_search_end = raw_len
                    t_grasp_done = raw_len
                    t_retry_start = -1
                else:
                    t_search_end = int(idx_open[0])
                    splits = np.where(np.diff(idx_open) > 1)[0]
                    last_open_start = int(idx_open[splits[-1] + 1]) if len(splits) > 0 else int(idx_open[0])
                    t_place_start = last_open_start if last_open_start > t_search_end else int(raw_len * 0.8)
                    idx_closed = np.where(grip_deg[t_search_end:t_place_start] < 20.0)[0]
                    if len(idx_closed) > 0:
                        c_splits = np.where(np.diff(idx_closed) > 1)[0]
                        last_closed_start = int(idx_closed[c_splits[-1] + 1]) if len(c_splits) > 0 else int(idx_closed[0])
                        t_grasp_done = t_search_end + last_closed_start
                    else:
                        t_grasp_done = int(raw_len * 0.4)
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
                if (not is_no_cube) and t_retry_start >= 0 and t_retry_start < t_grasp_done:
                    r_lo = max(0, t_retry_start)
                    r_hi = min(max_start, t_grasp_done)
                    if r_lo < r_hi:
                        weights[r_lo:r_hi] *= 2.0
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
            img = _read_h5_image(root, cam_name, t)  # RGB uint8
            if self.is_train and np.random.rand() < 0.325:
                q = int(np.random.randint(65, 93))
                bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), q])
                if ok:
                    dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
                    if dec is not None:
                        img = cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)
            img_t = torch.from_numpy(img).permute(2, 0, 1).float().div(255.0)
            if img_t.shape[1] != target_h or img_t.shape[2] != target_w:
                img_t = self._resize(img_t).clamp(0.0, 1.0)
            cam_tensors.append(img_t)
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


class SSMACTEpisodicDataset(Dataset):
    """clean/aug 이중 캐시 기반 무라벨 SpatialSoftmax + State-ACT 에피소드 데이터셋."""

    def __init__(
        self,
        episodes: List[dict],
        norm_stats: dict,
        num_keypoints: int = 2,
        history_len: int = 4,
        chunk_size: int = 100,
        steps_per_episode: int = 80,
        is_train: bool = True,
        conf_gate_min: float = 0.0,
        conf_gate_max: float = 0.0,
    ):
        self.episodes = episodes
        self.norm_stats = norm_stats
        self.num_keypoints = int(num_keypoints)
        self.history_len = int(history_len)
        self.chunk_size = int(chunk_size)
        self.steps_per_episode = int(steps_per_episode)
        self.is_train = bool(is_train)
        self.conf_gate_min = float(max(0.0, conf_gate_min))
        self.conf_gate_max = float(max(0.0, conf_gate_max))

    def __len__(self) -> int:
        return len(self.episodes) * self.steps_per_episode

    def __getitem__(self, idx: int):
        ep = self.episodes[idx % len(self.episodes)]
        qpos_all = ep["qpos"]          # (T, 6)
        action_all = ep["action"]      # (T, 6)
        t_len = len(qpos_all)

        start_ts = int(np.random.randint(0, t_len)) if self.is_train else int((idx // len(self.episodes) * 7) % t_len)
        hist_indices = [max(0, start_ts - (self.history_len - 1 - k)) for k in range(self.history_len)]
        q_hist = qpos_all[hist_indices].copy()

        use_aug = self.is_train and ("vis_aug" in ep) and (np.random.rand() < 0.50)
        vis_src = ep["vis_aug"] if use_aug else ep["vis_clean"]
        v_hist = vis_src[hist_indices].copy().reshape(self.history_len, 2, self.num_keypoints, 4)

        if self.is_train:
            # 1) qpos 노이즈 (그리퍼 제외)
            q_noise = np.random.normal(0.0, 0.02, size=q_hist.shape).astype(np.float32)
            q_noise[:, -1] = 0.0
            q_hist = q_hist + q_noise

            # 2) 키포인트별 상태 공간 도메인 랜덤화 ([conf, u, v, spread])
            use_gate = (self.conf_gate_min > 0.0) or (self.conf_gate_max > 0.0)
            active_mask = (v_hist[..., 0] > 0.0) if use_gate else None

            conf_scale = np.random.uniform(0.80, 1.20, size=(1, 2, self.num_keypoints)).astype(np.float32)
            conf_noise = np.random.normal(0.0, 0.03, size=v_hist[..., 0].shape).astype(np.float32)
            v_hist[..., 0] = np.clip(v_hist[..., 0] * conf_scale + conf_noise, 0.0, 1.0)

            uv_noise = np.random.normal(0.0, 0.05, size=v_hist[..., 1:3].shape).astype(np.float32)
            if np.random.rand() < 0.05:
                uv_noise = np.random.normal(0.0, 0.25, size=v_hist[..., 1:3].shape).astype(np.float32)
            v_hist[..., 1:3] = np.clip(v_hist[..., 1:3] + uv_noise, -1.0, 1.0)

            sp_scale = np.random.uniform(0.75, 1.25, size=(1, 2, self.num_keypoints)).astype(np.float32)
            v_hist[..., 3] = np.clip(v_hist[..., 3] * sp_scale, 0.0, 1.5)

            if use_gate:
                keep_mask = active_mask & (v_hist[..., 0] >= self.conf_gate_min)
                v_hist = np.where(keep_mask[..., None], v_hist, 0.0).astype(np.float32)

            # 3) 한쪽 눈 가림 (10%)
            if np.random.rand() < 0.10:
                eye_drop = 0 if np.random.rand() < 0.5 else 1
                v_hist[:, eye_drop, :, :] = 0.0

            # 4) 단일 키포인트 드롭아웃 (10%)
            if np.random.rand() < 0.10:
                kp_drop = int(np.random.randint(0, self.num_keypoints))
                eye_sel = int(np.random.randint(0, 2))
                v_hist[:, eye_sel, kp_drop, :] = 0.0

        v_flat = v_hist.reshape(self.history_len, 2 * self.num_keypoints * 4).astype(np.float32)
        q_norm = (q_hist - self.norm_stats["qpos_mean"]) / self.norm_stats["qpos_std"]
        state_hist = np.concatenate([q_norm, v_flat], axis=-1).astype(np.float32)

        act_slice = action_all[start_ts : start_ts + self.chunk_size]
        actual_len = act_slice.shape[0]
        padded_act = np.zeros((self.chunk_size, 6), dtype=np.float32)
        padded_act[:actual_len] = act_slice
        is_pad = np.zeros(self.chunk_size, dtype=bool)
        if actual_len < self.chunk_size:
            padded_act[actual_len:] = act_slice[-1]
            is_pad[actual_len:] = True

        act_norm = (padded_act - self.norm_stats["action_mean"]) / self.norm_stats["action_std"]
        return {
            "state_hist": torch.from_numpy(state_hist),
            "action": torch.from_numpy(act_norm),
            "is_pad": torch.from_numpy(is_pad),
        }


def run_stage_a(args, ep_paths: List[str], train_paths: List[str], val_paths: List[str], device: torch.device):
    img_size, _ = get_backbone_input_spec(args.backbone)
    print(
        f"\n[STAGE A - LABEL-FREE SSM BOTTLENECK] backbone={args.backbone} img_size={img_size} "
        f"K={args.num_keypoints} R_sink={args.num_sink} affine={args.affine_shift:.3f} "
        f"FiLM={args.use_qpos_film}(h={args.film_hidden}) confDiv={args.conf_weighted_div} "
        f"div_w={args.div_weight} sp_w={args.sparsity_weight} soda_w={args.soda_weight} "
        f"post_gate=[{args.conf_gate_min:.2f},{args.conf_gate_max:.2f}] "
        f"q_noise={args.qpos_noise_std} drop_q={args.drop_q_prob} | "
        f"episodes={len(ep_paths)} (train={len(train_paths)}, val={len(val_paths)}) "
        f"epochs={args.stage_a_epochs} steps={args.stage_a_steps}",
        flush=True,
    )

    probe_stats = compute_probe_stats(train_paths)
    train_ds = LabelFreeActionDeltaDataset(
        train_paths, img_size, probe_stats, steps_per_episode=args.stage_a_steps, is_train=True
    )
    val_ds = LabelFreeActionDeltaDataset(
        val_paths, img_size, probe_stats, steps_per_episode=max(10, args.stage_a_steps // 2), is_train=False
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True, persistent_workers=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True, persistent_workers=True)

    backbone = build_backbone(backbone_name=args.backbone, hidden_dim=512, train_backbone=False).to(device)
    backbone.eval()
    for p in backbone.parameters():
        p.requires_grad = False

    vis_dim = 2 * args.num_keypoints * 4
    bottleneck = SpatialSoftmaxBottleneck(
        backbone.num_channels,
        num_keypoints=args.num_keypoints,
        num_sink=args.num_sink,
        init_beta=3.0,
        use_qpos_film=args.use_qpos_film,
        state_dim=STATE_DIM,
        film_hidden=args.film_hidden,
        conf_weighted_div=args.conf_weighted_div,
        # Stage A에서는 미분 게이트가 sparsity_loss를 압도해 Background Sink가 붕괴하므로 ungated로 학습하고,
        # 저장된 conf_gate_min/max를 Extract/Stage B/Eval/Deploy 단계부터 적용한다.
        conf_gate_min=0.0,
        conf_gate_max=0.0,
    ).to(device)
    mlp = ActionDeltaMLPHead(
        vis_dim=vis_dim,
        state_dim=STATE_DIM,
        out_dim=len(HORIZONS) * 6,
        qpos_noise_std=args.qpos_noise_std,
        drop_q_prob=args.drop_q_prob,
    ).to(device)

    print(
        f"  params: bottleneck={sum(p.numel() for p in bottleneck.parameters()):,}, "
        f"mlp={sum(p.numel() for p in mlp.parameters()):,} (backbone frozen)",
        flush=True,
    )

    optimizer = torch.optim.AdamW(
        [
            {"params": bottleneck.parameters(), "lr": 1e-3},
            {"params": mlp.parameters(), "lr": 1e-3},
        ],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.stage_a_epochs, eta_min=1e-5)

    best_path = os.path.join(args.ckpt_dir, "ssm_bottleneck_best.pth")
    log_path = os.path.join(args.ckpt_dir, "stage_a_log.csv")
    best_val = float("inf")
    rows = []
    t0 = time.time()

    for epoch in range(1, args.stage_a_epochs + 1):
        bottleneck.train()
        mlp.train()
        tr_l1 = tr_div = tr_sp = tr_soda = 0.0
        n_tr = 0
        for imgs, q_norm, gt_delta, valid in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            q_norm = q_norm.to(device, non_blocking=True)
            gt_delta = gt_delta.to(device, non_blocking=True)
            valid = valid.to(device, non_blocking=True)

            if args.soda_weight > 0.0:
                imgs_a, imgs_b = gpu_augment_soda_pair(imgs, affine_shift=args.affine_shift)
                fmaps_a = extract_frozen_backbone_maps(backbone, imgs_a, use_amp=True)
                fmaps_b = extract_frozen_backbone_maps(backbone, imgs_b, use_amp=True)
                q_film = q_norm + torch.randn_like(q_norm) * args.qpos_noise_std if args.qpos_noise_std > 0.0 else q_norm
                vis_vec, info = bottleneck(fmaps_a, apply_reg=True, qpos_norm=q_film, qpos_noise_std=0.0)
                _, info_b = bottleneck(fmaps_b, apply_reg=False, qpos_norm=q_film, qpos_noise_std=0.0)
                soda = compute_soda_consistency_loss(info_b["per_cam_feat"], info["per_cam_feat"])
            else:
                imgs_aug = gpu_augment_label_free(imgs, is_train=True, affine_shift=args.affine_shift)
                fmaps = extract_frozen_backbone_maps(backbone, imgs_aug, use_amp=True)
                vis_vec, info = bottleneck(
                    fmaps, apply_reg=True, qpos_norm=q_norm, qpos_noise_std=args.qpos_noise_std
                )
                soda = torch.tensor(0.0, device=device)

            pred = mlp(vis_vec, q_norm)
            l1 = _weighted_delta_l1(pred, gt_delta, valid, gripper_w=2.0)
            div = info["div_loss"]
            sp = info["sparsity_loss"]
            loss = l1 + args.div_weight * div + args.sparsity_weight * sp + args.soda_weight * soda

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(bottleneck.parameters()) + list(mlp.parameters()), 1.0)
            optimizer.step()

            bs = imgs.shape[0]
            tr_l1 += float(l1.item()) * bs
            tr_div += float(div.item()) * bs
            tr_sp += float(sp.item()) * bs
            tr_soda += float(soda.item()) * bs
            n_tr += bs
        scheduler.step()

        bottleneck.eval()
        mlp.eval()
        va_l1 = va_div = va_sp = 0.0
        n_va = 0
        with torch.no_grad():
            for imgs, q_norm, gt_delta, valid in val_loader:
                imgs = imgs.to(device, non_blocking=True)
                q_norm = q_norm.to(device, non_blocking=True)
                gt_delta = gt_delta.to(device, non_blocking=True)
                valid = valid.to(device, non_blocking=True)

                imgs_eval = gpu_augment_label_free(imgs, is_train=False)
                fmaps = extract_frozen_backbone_maps(backbone, imgs_eval, use_amp=True)
                vis_vec, info = bottleneck(fmaps, apply_reg=False, qpos_norm=q_norm, qpos_noise_std=0.0)
                pred = mlp(vis_vec, q_norm)
                l1 = _weighted_delta_l1(pred, gt_delta, valid, gripper_w=2.0)

                bs = imgs.shape[0]
                va_l1 += float(l1.item()) * bs
                va_div += float(info["div_loss"].item()) * bs
                va_sp += float(info["sparsity_loss"].item()) * bs
                n_va += bs

        tr_l1 /= max(1, n_tr)
        tr_div /= max(1, n_tr)
        tr_sp /= max(1, n_tr)
        tr_soda /= max(1, n_tr)
        va_l1 /= max(1, n_va)
        va_div /= max(1, n_va)
        va_sp /= max(1, n_va)
        betas = [round(float(x), 2) for x in F.softplus(bottleneck.beta_raw).clamp(1.0, 10.0).detach().cpu().tolist()]
        elapsed = time.time() - t0
        mark = ""
        if va_l1 < best_val:
            best_val = va_l1
            torch.save(
                {
                    "backbone_name": args.backbone,
                    "image_size": img_size,
                    "in_channels": backbone.num_channels,
                    "num_keypoints": args.num_keypoints,
                    "num_sink": args.num_sink,
                    "affine_shift": args.affine_shift,
                    "use_qpos_film": args.use_qpos_film,
                    "film_hidden": args.film_hidden,
                    "conf_weighted_div": args.conf_weighted_div,
                    "sparsity_weight": args.sparsity_weight,
                    "soda_weight": args.soda_weight,
                    "conf_gate_min": float(args.conf_gate_min),
                    "conf_gate_max": float(args.conf_gate_max),
                    "qpos_noise_std": args.qpos_noise_std,
                    "drop_q_prob": args.drop_q_prob,
                    "film_qpos_mean": probe_stats["qpos_mean"],
                    "film_qpos_std": probe_stats["qpos_std"],
                    "bottleneck_state_dict": bottleneck.state_dict(),
                    "mlp_state_dict": mlp.state_dict(),
                    "probe_stats": probe_stats,
                    "best_epoch": epoch,
                    "best_val_l1": va_l1,
                    "val_div": va_div,
                    "val_sp": va_sp,
                    "betas": betas,
                    "train_sec": elapsed,
                },
                best_path,
            )
            mark = " *BEST*"
        rows.append({
            "epoch": epoch,
            "train_l1": round(tr_l1, 5),
            "train_div": round(tr_div, 5),
            "train_sp": round(tr_sp, 5),
            "train_soda": round(tr_soda, 5),
            "val_l1": round(va_l1, 5),
            "val_div": round(va_div, 5),
            "val_sp": round(va_sp, 5),
            "elapsed_s": round(elapsed, 1),
        })
        if epoch == 1 or epoch % 5 == 0 or mark or epoch == args.stage_a_epochs:
            print(
                f"  Ep {epoch:02d}/{args.stage_a_epochs} | TrL1={tr_l1:.4f} Div={tr_div:.3f} Sp={tr_sp:.3f} Soda={tr_soda:.3f} | "
                f"VaL1={va_l1:.4f} VaSp={va_sp:.3f} | beta={betas} | {elapsed:.0f}s{mark}",
                flush=True,
            )

    with open(log_path, "w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["epoch", "train_l1", "train_div", "train_sp", "train_soda", "val_l1", "val_div", "val_sp", "elapsed_s"],
        )
        w.writeheader()
        w.writerows(rows)
    print(f"[DONE STAGE A] Best Val L1={best_val:.4f} -> {best_path}", flush=True)


def run_extract(args, ep_paths: List[str], device: torch.device):
    bn_path = os.path.join(args.ckpt_dir, "ssm_bottleneck_best.pth")
    bn_ckpt = torch.load(bn_path, map_location=device, weights_only=False)
    bb_name = bn_ckpt["backbone_name"]
    img_size = tuple(bn_ckpt["image_size"])
    num_kp = int(bn_ckpt["num_keypoints"])
    num_sink = int(bn_ckpt["num_sink"])
    use_qpos_film = bool(bn_ckpt.get("use_qpos_film", False))
    film_hidden = int(bn_ckpt.get("film_hidden", 64))
    conf_gate_min = float(bn_ckpt.get("conf_gate_min", 0.0))
    conf_gate_max = float(bn_ckpt.get("conf_gate_max", 0.0))
    film_qpos_mean = np.array(bn_ckpt.get("film_qpos_mean", bn_ckpt["probe_stats"]["qpos_mean"]), dtype=np.float32)
    film_qpos_std = np.array(bn_ckpt.get("film_qpos_std", bn_ckpt["probe_stats"]["qpos_std"]), dtype=np.float32)

    backbone = build_backbone(backbone_name=bb_name, hidden_dim=512, train_backbone=False).to(device)
    backbone.eval()
    bottleneck = SpatialSoftmaxBottleneck(
        backbone.num_channels,
        num_keypoints=num_kp,
        num_sink=num_sink,
        use_qpos_film=use_qpos_film,
        state_dim=STATE_DIM,
        film_hidden=film_hidden,
        conf_gate_min=conf_gate_min,
        conf_gate_max=conf_gate_max,
    ).to(device)
    bottleneck.load_state_dict(bn_ckpt["bottleneck_state_dict"])
    bottleneck.eval()

    resize_tf = transforms.Resize(img_size, interpolation=transforms.InterpolationMode.BICUBIC, antialias=True)
    cache = {}
    t0 = time.time()
    print(
        f"\n[STAGE EXTRACT] backbone={bb_name} img_size={img_size} K={num_kp} R_sink={num_sink} FiLM={use_qpos_film} "
        f"gate=[{conf_gate_min:.2f},{conf_gate_max:.2f}] | extracting clean+aug features for {len(ep_paths)} episodes...",
        flush=True,
    )

    with torch.no_grad():
        for ep_i, ep_path in enumerate(ep_paths, 1):
            ep_name = os.path.basename(ep_path)
            with h5py.File(ep_path, "r") as root:
                qpos = root["observations/qpos"][:].astype(np.float32)
                action = root["action"][:].astype(np.float32)
                t_len = min(len(qpos), len(action))
                qpos = qpos[:t_len]
                action = action[:t_len]

                clean_chunks, aug_chunks = [], []
                for s in range(0, t_len, args.extract_batch):
                    e = min(t_len, s + args.extract_batch)
                    pair_list = []
                    for k in range(s, e):
                        cams = []
                        for cam_name in CAMERA_NAMES:
                            rgb = _read_h5_image(root, cam_name, k)
                            t = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0)
                            if t.shape[1] != img_size[0] or t.shape[2] != img_size[1]:
                                t = resize_tf(t).clamp(0.0, 1.0)
                            cams.append(t)
                        pair_list.append(torch.stack(cams, dim=0))
                    imgs_raw = torch.stack(pair_list, dim=0).to(device)  # (B, 2, 3, H, W)
                    q_batch = ((qpos[s:e] - film_qpos_mean) / film_qpos_std).astype(np.float32)
                    q_batch_t = torch.from_numpy(q_batch).to(device)

                    # Clean pass
                    imgs_clean = gpu_augment_label_free(imgs_raw, is_train=False)
                    fmaps_clean = extract_frozen_backbone_maps(backbone, imgs_clean, use_amp=True)
                    vec_clean, _ = bottleneck(fmaps_clean, apply_reg=False, qpos_norm=q_batch_t)
                    clean_chunks.append(vec_clean.cpu().numpy())

                    # Mild label-free aug pass
                    imgs_aug = gpu_augment_label_free(imgs_raw, is_train=True, affine_shift=0.03)
                    fmaps_aug = extract_frozen_backbone_maps(backbone, imgs_aug, use_amp=True)
                    q_batch_aug = q_batch_t + torch.randn_like(q_batch_t) * 0.03
                    vec_aug, _ = bottleneck(fmaps_aug, apply_reg=False, qpos_norm=q_batch_aug)
                    aug_chunks.append(vec_aug.cpu().numpy())

                cache[ep_name] = {
                    "qpos": qpos,
                    "action": action,
                    "vis_clean": np.concatenate(clean_chunks, axis=0).astype(np.float32),
                    "vis_aug": np.concatenate(aug_chunks, axis=0).astype(np.float32),
                }
            if ep_i % 20 == 0 or ep_i == len(ep_paths):
                print(f"  [{ep_i:3d}/{len(ep_paths)}] {ep_name} (T={t_len}) | elapsed={time.time()-t0:.1f}s", flush=True)

    out_path = os.path.join(args.ckpt_dir, "ssm_states_cache.pkl")
    with open(out_path, "wb") as f:
        pickle.dump(cache, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[DONE EXTRACT] Saved cache -> {out_path} ({len(cache)} episodes, {time.time()-t0:.1f}s)", flush=True)


def run_stage_b(args, device: torch.device):
    bn_path = os.path.join(args.ckpt_dir, "ssm_bottleneck_best.pth")
    cache_path = os.path.join(args.ckpt_dir, "ssm_states_cache.pkl")
    bn_ckpt = torch.load(bn_path, map_location="cpu", weights_only=False)
    with open(cache_path, "rb") as f:
        cache = pickle.load(f)

    ep_names = sorted(cache.keys())
    episodes = [cache[k] for k in ep_names]
    num_kp = int(bn_ckpt["num_keypoints"])
    num_sink = int(bn_ckpt["num_sink"])
    use_qpos_film = bool(bn_ckpt.get("use_qpos_film", False))
    film_hidden = int(bn_ckpt.get("film_hidden", 64))
    conf_gate_min = float(bn_ckpt.get("conf_gate_min", 0.0))
    conf_gate_max = float(bn_ckpt.get("conf_gate_max", 0.0))
    film_qpos_mean = np.array(bn_ckpt.get("film_qpos_mean", bn_ckpt["probe_stats"]["qpos_mean"]), dtype=np.float32)
    film_qpos_std = np.array(bn_ckpt.get("film_qpos_std", bn_ckpt["probe_stats"]["qpos_std"]), dtype=np.float32)
    bb_name = bn_ckpt["backbone_name"]
    img_size = tuple(bn_ckpt["image_size"])
    state_dim = STATE_DIM + 2 * num_kp * 4

    norm_stats = compute_policy_stats(episodes)
    norm_stats.update({
        "history_len": args.history_len,
        "chunk_size": args.chunk_size,
        "backbone_name": bb_name,
        "image_size": img_size,
        "num_keypoints": num_kp,
        "num_sink": num_sink,
        "use_qpos_film": use_qpos_film,
        "film_hidden": film_hidden,
        "conf_gate_min": conf_gate_min,
        "conf_gate_max": conf_gate_max,
        "film_qpos_mean": film_qpos_mean,
        "film_qpos_std": film_qpos_std,
        "state_dim": state_dim,
    })
    with open(os.path.join(args.ckpt_dir, "dataset_stats.pkl"), "wb") as f:
        pickle.dump(norm_stats, f)

    rng = np.random.RandomState(args.seed)
    idx = np.arange(len(episodes))
    rng.shuffle(idx)
    n_val = max(1, int(round(len(episodes) * 0.1)))
    val_eps = [episodes[i] for i in idx[:n_val]]
    train_eps = [episodes[i] for i in idx[n_val:]] if len(episodes) > 1 else episodes

    train_ds = SSMACTEpisodicDataset(
        train_eps, norm_stats, num_keypoints=num_kp, history_len=args.history_len,
        chunk_size=args.chunk_size, steps_per_episode=args.stage_b_steps, is_train=True,
        conf_gate_min=conf_gate_min, conf_gate_max=conf_gate_max,
    )
    val_ds = SSMACTEpisodicDataset(
        val_eps, norm_stats, num_keypoints=num_kp, history_len=args.history_len,
        chunk_size=args.chunk_size, steps_per_episode=40, is_train=False,
        conf_gate_min=conf_gate_min, conf_gate_max=conf_gate_max,
    )
    train_loader = DataLoader(train_ds, batch_size=args.policy_batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.policy_batch_size, shuffle=False, num_workers=2, pin_memory=True)

    policy = StateACTPolicy(
        state_dim=state_dim, action_dim=STATE_DIM, history_len=args.history_len, chunk_size=args.chunk_size
    ).to(device)
    bn_params_cnt = sum(v.numel() for v in bn_ckpt["bottleneck_state_dict"].values())
    policy_params_cnt = sum(p.numel() for p in policy.parameters())
    trainable_params = bn_params_cnt + policy_params_cnt

    # 동결 백본 파라미터 수 추정 (기록용)
    bb_tmp = build_backbone(backbone_name=bb_name, hidden_dim=512, train_backbone=False)
    frozen_bb_params = sum(p.numel() for p in bb_tmp.parameters())
    del bb_tmp
    total_params = frozen_bb_params + trainable_params

    optimizer = torch.optim.AdamW(policy.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.stage_b_epochs, eta_min=1e-5)
    j_weights = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 2.0], device=device)

    best_path = os.path.join(args.ckpt_dir, "ssm_act_best.pth")
    log_path = os.path.join(args.ckpt_dir, "train_log.csv")
    best_val = float("inf")
    rows = []
    t0 = time.time()

    print(
        f"\n[STAGE B - SSM STATE-ACT] episodes={len(episodes)} (train={len(train_eps)}, val={len(val_eps)}) "
        f"state_dim={state_dim} (6 qpos + {2*num_kp*4} SSM, R_sink={num_sink}) H={args.history_len} "
        f"trainable={trainable_params:,} (total={total_params:,}) epochs={args.stage_b_epochs}",
        flush=True,
    )

    for epoch in range(1, args.stage_b_epochs + 1):
        policy.train()
        tr_l1 = 0.0
        n_tr = 0
        for b in train_loader:
            st = b["state_hist"].to(device, non_blocking=True)
            act = b["action"].to(device, non_blocking=True)
            pad = b["is_pad"].to(device, non_blocking=True)

            a_hat, (mu, logvar) = policy(st, act, pad)
            valid = (~pad).unsqueeze(-1).float()
            raw_l1 = F.l1_loss(act, a_hat, reduction="none")
            l1 = (raw_l1 * j_weights * valid).mean()
            kld = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1).mean()
            loss = l1 + 0.1 * kld

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimizer.step()

            tr_l1 += float((raw_l1 * valid).mean().item()) * st.shape[0]
            n_tr += st.shape[0]
        scheduler.step()

        if epoch % 10 == 0 or epoch == 1 or epoch == args.stage_b_epochs:
            policy.eval()
            va_l1 = 0.0
            n_va = 0
            with torch.no_grad():
                for b in val_loader:
                    st = b["state_hist"].to(device, non_blocking=True)
                    act = b["action"].to(device, non_blocking=True)
                    pad = b["is_pad"].to(device, non_blocking=True)
                    a_hat, _ = policy(st, None, None)
                    valid = (~pad).unsqueeze(-1).float()
                    va_l1 += float((F.l1_loss(act, a_hat, reduction="none") * valid).mean().item()) * st.shape[0]
                    n_va += st.shape[0]
            tr_avg = tr_l1 / max(1, n_tr)
            va_avg = va_l1 / max(1, n_va)
            elapsed = time.time() - t0
            mark = ""
            if va_avg < best_val:
                best_val = va_avg
                torch.save(
                    {
                        "bottleneck_state_dict": bn_ckpt["bottleneck_state_dict"],
                        "policy_state_dict": policy.state_dict(),
                        "backbone_name": bb_name,
                        "image_size": img_size,
                        "in_channels": int(bn_ckpt["in_channels"]),
                        "num_keypoints": num_kp,
                        "num_sink": num_sink,
                        "use_qpos_film": use_qpos_film,
                        "film_hidden": film_hidden,
                        "conf_weighted_div": bool(bn_ckpt.get("conf_weighted_div", False)),
                        "sparsity_weight": float(bn_ckpt.get("sparsity_weight", 0.0)),
                        "soda_weight": float(bn_ckpt.get("soda_weight", 0.0)),
                        "conf_gate_min": conf_gate_min,
                        "conf_gate_max": conf_gate_max,
                        "qpos_noise_std": float(bn_ckpt.get("qpos_noise_std", 0.03)),
                        "drop_q_prob": float(bn_ckpt.get("drop_q_prob", 0.20)),
                        "film_qpos_mean": film_qpos_mean,
                        "film_qpos_std": film_qpos_std,
                        "state_dim": state_dim,
                        "history_len": args.history_len,
                        "chunk_size": args.chunk_size,
                        "val_l1": va_avg,
                        "stage_a_val_l1": float(bn_ckpt["best_val_l1"]),
                        "epoch": epoch,
                        "total_params": total_params,
                        "trainable_params": trainable_params,
                    },
                    best_path,
                )
                mark = " *BEST*"
            rows.append({
                "epoch": epoch,
                "train_l1": round(tr_avg, 5),
                "val_l1": round(va_avg, 5),
                "elapsed_s": round(elapsed, 1),
            })
            print(f"  Epoch {epoch:03d}/{args.stage_b_epochs} | Train L1={tr_avg:.4f} | Val L1={va_avg:.4f} | {elapsed:.0f}s{mark}", flush=True)

    with open(log_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["epoch", "train_l1", "val_l1", "elapsed_s"])
        w.writeheader()
        w.writerows(rows)
    print(f"[DONE STAGE B] Best Val L1={best_val:.4f} -> {best_path}", flush=True)


def _infer_and_save_overlays(
    backbone: nn.Module,
    bottleneck: SpatialSoftmaxBottleneck,
    records: List[dict],
    base_dir: str,
    scene_order: List[str],
    img_size: Tuple[int, int],
    tag: str,
    out_prefix: str,
    device: torch.device,
    film_qpos_mean: Optional[np.ndarray] = None,
    film_qpos_std: Optional[np.ndarray] = None,
) -> dict:
    tf = transforms.Compose([
        transforms.Resize(img_size, interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    obs_pose_default = np.array([0.0, np.radians(-60.0), np.radians(40.0), np.radians(85.0), 0.0, 0.0], dtype=np.float32)
    num_kp = bottleneck.num_keypoints
    num_sink = bottleneck.num_sink
    data = {}
    with torch.no_grad():
        for rec in records:
            sname = rec["name"]
            if sname not in scene_order:
                continue
            q_rad = np.array(rec["qpos_rad"], dtype=np.float32) if "qpos_rad" in rec else obs_pose_default
            q_t = None
            if film_qpos_mean is not None and film_qpos_std is not None:
                q_norm_np = ((q_rad - film_qpos_mean) / film_qpos_std).astype(np.float32)
                q_t = torch.from_numpy(q_norm_np).unsqueeze(0).to(device)
            for eye, cam_k in (("left", "cam_left"), ("right", "cam_right")):
                img_path = os.path.join(base_dir, rec[cam_k])
                if not os.path.exists(img_path):
                    continue
                bgr = cv2.imread(img_path)
                h, w = bgr.shape[:2]
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                t = tf(torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0)).view(1, 1, 3, img_size[0], img_size[1]).to(device)
                fmaps = extract_frozen_backbone_maps(backbone, t, use_amp=True)
                _, info = bottleneck(fmaps, apply_reg=False, qpos_norm=q_t)
                data[(sname, eye)] = {
                    "bgr": bgr,
                    "h": h,
                    "w": w,
                    "gt_px": _extract_red_centroid_px_posthoc(bgr),
                    "attn": info["attn"][0, 0].cpu().numpy(),
                    "sink_own": info["sink_own"][0, 0].cpu().numpy() if info["sink_own"] is not None else None,
                    "conf": info["conf"][0, 0].cpu().numpy(),
                    "raw_conf": info["raw_conf"][0, 0].cpu().numpy() if "raw_conf" in info else info["conf"][0, 0].cpu().numpy(),
                    "u": info["u"][0, 0].cpu().numpy(),
                    "v": info["v"][0, 0].cpu().numpy(),
                    "spread": info["spread"][0, 0].cpu().numpy(),
                }

    cell_w, cell_h = 320, 240
    for eye in ("left", "right"):
        rows = []
        for sname in scene_order:
            if (sname, eye) not in data:
                continue
            d = data[(sname, eye)]
            bgr_base = cv2.resize(d["bgr"], (cell_w, cell_h), interpolation=cv2.INTER_AREA)
            cols = []
            for k in range(num_kp):
                amap = d["attn"][k]
                amax = float(amap.max())
                anorm = (amap / amax) if amax > 1e-8 else amap
                heat = cv2.resize(anorm.astype(np.float32), (cell_w, cell_h), interpolation=cv2.INTER_LINEAR)
                heat_color = cv2.applyColorMap(np.clip(heat * 255.0, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
                tile = cv2.addWeighted(bgr_base, 0.52, heat_color, 0.48, 0.0)
                kx = int(round((float(d["u"][k]) + 1.0) * 0.5 * cell_w))
                ky = int(round((float(d["v"][k]) + 1.0) * 0.5 * cell_h))
                is_off = float(d["conf"][k]) <= 0.0
                if not is_off:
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
                if is_off:
                    raw_c = float(d["raw_conf"][k])
                    label_txt = f"Fg{k} OFF (raw={raw_c:.2f})"
                    label_col = (180, 180, 180)
                else:
                    label_txt = f"Fg{k} p={d['conf'][k]:.2f} s={d['spread'][k]:.2f} {err_str}"
                    label_col = (255, 255, 255)
                cv2.putText(
                    tile,
                    label_txt,
                    (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, label_col, 1, cv2.LINE_AA,
                )
                if k == 0:
                    cv2.rectangle(tile, (0, cell_h - 20), (210, cell_h), (0, 0, 0), -1)
                    cv2.putText(tile, f"{tag} {eye}: {sname}", (5, cell_h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 255, 255), 1, cv2.LINE_AA)
                cols.append(tile)
            for r in range(num_sink):
                smap = d["sink_own"][r]
                heat = cv2.resize(smap.astype(np.float32), (cell_w, cell_h), interpolation=cv2.INTER_LINEAR)
                heat_color = cv2.applyColorMap(np.clip(heat * 255.0, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
                tile = cv2.addWeighted(bgr_base, 0.52, heat_color, 0.48, 0.0)
                if d["gt_px"] is not None:
                    gx = int(round(d["gt_px"][0] / d["w"] * cell_w))
                    gy = int(round(d["gt_px"][1] / d["h"] * cell_h))
                    cv2.circle(tile, (gx, gy), 9, (0, 255, 0), 2)
                cv2.rectangle(tile, (0, 0), (cell_w, 26), (0, 0, 0), -1)
                cv2.putText(
                    tile,
                    f"Sink{r} avg={float(smap.mean()):.2f} max={float(smap.max()):.2f}",
                    (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 220, 255), 1, cv2.LINE_AA,
                )
                cols.append(tile)
            rows.append(np.hstack(cols))
        if rows:
            cv2.imwrite(f"{out_prefix}_{eye}.png", np.vstack(rows))

    # 요약 수치 집계
    ch_summary = {}
    for k in range(num_kp):
        errs, e_conf, c_conf = [], [], []
        for (sname, eye), d in data.items():
            if d["gt_px"] is not None:
                px_x = (float(d["u"][k]) + 1.0) * 0.5 * d["w"]
                px_y = (float(d["v"][k]) + 1.0) * 0.5 * d["h"]
                errs.append(float(np.hypot(px_x - d["gt_px"][0], px_y - d["gt_px"][1])))
                c_conf.append(float(d["conf"][k]))
            else:
                e_conf.append(float(d["conf"][k]))
        ch_summary[f"fg{k}"] = {
            "mean_err_px": round(float(np.mean(errs)), 2) if errs else None,
            "empty_conf": round(float(np.mean(e_conf)), 3) if e_conf else None,
            "cube_conf": round(float(np.mean(c_conf)), 3) if c_conf else None,
            "delta_conf": round(float(np.mean(c_conf) - np.mean(e_conf)), 3) if (c_conf and e_conf) else None,
        }
    sink_empty, sink_cube = [], []
    for (sname, eye), d in data.items():
        if d["sink_own"] is not None:
            tot = float(d["sink_own"].sum(axis=0).mean())
            (sink_empty if d["gt_px"] is None else sink_cube).append(tot)
    return {
        "channels": ch_summary,
        "sink_empty_mean_pct": round(float(np.mean(sink_empty)) * 100.0, 2) if sink_empty else None,
        "sink_cube_mean_pct": round(float(np.mean(sink_cube)) * 100.0, 2) if sink_cube else None,
    }


def run_post_training_diagnostics(args, device: torch.device):
    bn_path = os.path.join(args.ckpt_dir, "ssm_bottleneck_best.pth")
    bn_ckpt = torch.load(bn_path, map_location=device, weights_only=False)
    bb_name = bn_ckpt["backbone_name"]
    img_size = tuple(bn_ckpt["image_size"])
    use_qpos_film = bool(bn_ckpt.get("use_qpos_film", False))
    film_hidden = int(bn_ckpt.get("film_hidden", 64))
    conf_gate_min = float(bn_ckpt.get("conf_gate_min", 0.0))
    conf_gate_max = float(bn_ckpt.get("conf_gate_max", 0.0))
    film_qpos_mean = np.array(bn_ckpt.get("film_qpos_mean", bn_ckpt["probe_stats"]["qpos_mean"]), dtype=np.float32)
    film_qpos_std = np.array(bn_ckpt.get("film_qpos_std", bn_ckpt["probe_stats"]["qpos_std"]), dtype=np.float32)

    backbone = build_backbone(backbone_name=bb_name, hidden_dim=512, train_backbone=False).to(device)
    backbone.eval()
    bottleneck = SpatialSoftmaxBottleneck(
        backbone.num_channels,
        num_keypoints=int(bn_ckpt["num_keypoints"]),
        num_sink=int(bn_ckpt["num_sink"]),
        use_qpos_film=use_qpos_film,
        state_dim=STATE_DIM,
        film_hidden=film_hidden,
        conf_gate_min=conf_gate_min,
        conf_gate_max=conf_gate_max,
    ).to(device)
    bottleneck.load_state_dict(bn_ckpt["bottleneck_state_dict"])
    bottleneck.eval()

    ref_root = os.path.join(PROJECT_ROOT, "data", "so101_active_search", "real_ref_frames")
    metrics = {
        "backbone": bb_name,
        "image_size": list(img_size),
        "num_keypoints": int(bn_ckpt["num_keypoints"]),
        "num_sink": int(bn_ckpt["num_sink"]),
        "use_qpos_film": use_qpos_film,
        "film_hidden": film_hidden,
        "conf_weighted_div": bool(bn_ckpt.get("conf_weighted_div", False)),
        "sparsity_weight": float(bn_ckpt.get("sparsity_weight", 0.0)),
        "soda_weight": float(bn_ckpt.get("soda_weight", 0.0)),
        "conf_gate_min": conf_gate_min,
        "conf_gate_max": conf_gate_max,
        "qpos_noise_std": float(bn_ckpt.get("qpos_noise_std", 0.03)),
        "drop_q_prob": float(bn_ckpt.get("drop_q_prob", 0.20)),
    }

    real_manifest = os.path.join(ref_root, "manifest.json")
    if os.path.exists(real_manifest):
        with open(real_manifest, "r", encoding="utf-8") as f:
            m = json.load(f)
        recs = m if isinstance(m, list) else m.get("frames", m.get("scenes", []))
        metrics["real_ref_frames"] = _infer_and_save_overlays(
            backbone, bottleneck, recs, ref_root, list(REAL_SCENES), img_size,
            tag=f"{bb_name}", out_prefix=os.path.join(args.ckpt_dir, "real_overlays"), device=device,
            film_qpos_mean=film_qpos_mean, film_qpos_std=film_qpos_std,
        )

    ood_dir = os.path.join(ref_root, "ood_sim_frames")
    ood_manifest = os.path.join(ood_dir, "manifest.json")
    if os.path.exists(ood_manifest):
        with open(ood_manifest, "r", encoding="utf-8") as f:
            m = json.load(f)
        recs = m.get("scenes", [])
        metrics["ood_sim_frames"] = _infer_and_save_overlays(
            backbone, bottleneck, recs, ood_dir, [r["name"] for r in recs], img_size,
            tag=f"{bb_name}-OOD", out_prefix=os.path.join(args.ckpt_dir, "ood_overlays"), device=device,
            film_qpos_mean=film_qpos_mean, film_qpos_std=film_qpos_std,
        )

    out_json = os.path.join(args.ckpt_dir, "ssm_diag_metrics.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"[DONE DIAGNOSTICS] Saved overlays & metrics -> {out_json}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=str, choices=["all", "bottleneck", "extract", "policy", "diag"], default="all")
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--episode_list", type=str, default=None)
    parser.add_argument("--ckpt_dir", type=str, required=True)
    parser.add_argument("--backbone", type=str, default="dinov2_vits14_reg")
    parser.add_argument("--num_keypoints", type=int, default=2)
    parser.add_argument("--num_sink", type=int, default=2)
    parser.add_argument("--affine_shift", type=float, default=0.05)
    parser.add_argument("--div_weight", type=float, default=0.02)
    parser.add_argument("--use_qpos_film", action="store_true", default=False)
    parser.add_argument("--film_hidden", type=int, default=64)
    parser.add_argument("--conf_weighted_div", action="store_true", default=False)
    parser.add_argument("--sparsity_weight", type=float, default=0.0)
    parser.add_argument("--soda_weight", type=float, default=0.0)
    parser.add_argument("--conf_gate_min", type=float, default=0.0)
    parser.add_argument("--conf_gate_max", type=float, default=0.0)
    parser.add_argument("--qpos_noise_std", type=float, default=0.03)
    parser.add_argument("--drop_q_prob", type=float, default=0.20)
    parser.add_argument("--stage_a_epochs", type=int, default=35)
    parser.add_argument("--stage_a_steps", type=int, default=40)
    parser.add_argument("--stage_b_epochs", type=int, default=300)
    parser.add_argument("--stage_b_steps", type=int, default=80)
    parser.add_argument("--history_len", type=int, default=4)
    parser.add_argument("--chunk_size", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--policy_batch_size", type=int, default=64)
    parser.add_argument("--extract_batch", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    os.makedirs(args.ckpt_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ep_paths = load_episode_paths(args.data_dir, args.episode_list)
    if not ep_paths:
        raise FileNotFoundError(f"HDF5 에피소드가 없습니다: {args.data_dir}")
    train_paths, val_paths, _, _ = _split_episodes(ep_paths, seed=args.seed)

    if args.stage in ("all", "bottleneck"):
        run_stage_a(args, ep_paths, train_paths, val_paths, device)
    if args.stage in ("all", "extract"):
        run_extract(args, ep_paths, device)
    if args.stage in ("all", "policy"):
        run_stage_b(args, device)
    if args.stage in ("all", "diag"):
        run_post_training_diagnostics(args, device)


if __name__ == "__main__":
    main()
