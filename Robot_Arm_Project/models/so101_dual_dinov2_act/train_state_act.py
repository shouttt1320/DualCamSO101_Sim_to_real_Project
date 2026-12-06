#!/usr/bin/env python3
"""
[Stage 4] 14차원 State-ACT 정책 초고속 학습 스크립트
=============================================================================
Stage 3에서 추출한 `cube_states_cache.pkl`을 RAM에 올려놓고
4 x 14-D 히스토리 -> 100-step 관절 궤적을 3~5분 내에 학습합니다.
"""

import argparse
import os
import pickle
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

CURR_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_ROOT = os.path.dirname(CURR_DIR)
for p in [CURR_DIR, MODELS_ROOT]:
    if p not in sys.path:
        sys.path.insert(0, p)

from so101_dual_dinov2_act.models.state_act import StateACTPolicy


def mask_cube_state(cs: np.ndarray, vis_thresh: float = 0.45) -> np.ndarray:
    """(T, 8) 또는 (8,) 큐브 상태에서 p_vis < vis_thresh 인 눈의 4차원을 0으로 마스킹."""
    out = cs.copy()
    if out.ndim == 1:
        if out[0] < vis_thresh:
            out[0:4] = 0.0
        if out[4] < vis_thresh:
            out[4:8] = 0.0
        return out
    m_l = out[:, 0] < vis_thresh
    m_r = out[:, 4] < vis_thresh
    out[m_l, 0:4] = 0.0
    out[m_r, 4:8] = 0.0
    return out


class StateACTEpisodicDataset(Dataset):
    def __init__(
        self,
        episodes: list,
        norm_stats: dict,
        history_len: int = 4,
        chunk_size: int = 100,
        vis_thresh: float = 0.45,
        steps_per_episode: int = 80,
        is_train: bool = True,
    ):
        self.episodes = episodes
        self.norm_stats = norm_stats
        self.history_len = history_len
        self.chunk_size = chunk_size
        self.vis_thresh = vis_thresh
        self.steps_per_episode = steps_per_episode
        self.is_train = is_train

    def __len__(self):
        return len(self.episodes) * self.steps_per_episode

    def __getitem__(self, idx):
        ep = self.episodes[idx % len(self.episodes)]
        qpos_all = ep["qpos"]          # (T, 6)
        action_all = ep["action"]      # (T, 6)
        cs_all = ep["cube_state"]      # (T, 8)
        t_len = len(qpos_all)

        start_ts = int(np.random.randint(0, t_len)) if self.is_train else int((idx // len(self.episodes) * 7) % t_len)

        hist_indices = [max(0, start_ts - (self.history_len - 1 - k)) for k in range(self.history_len)]
        q_hist = qpos_all[hist_indices].copy()       # (H, 6)
        c_hist = mask_cube_state(cs_all[hist_indices], self.vis_thresh)  # (H, 8)

        if self.is_train:
            # 1) qpos 노이즈 (그리퍼 제외)
            q_noise = np.random.normal(0.0, 0.02, size=q_hist.shape).astype(np.float32)
            q_noise[:, -1] = 0.0
            q_hist = q_hist + q_noise

            # 2) 큐브 상태 도메인 랜덤화
            for eye_off in (0, 4):
                vis_mask = c_hist[:, eye_off] >= self.vis_thresh
                if vis_mask.any():
                    # (u, v) +-0.05 노이즈 + 5% 이상치 +-0.25
                    uv_noise = np.random.normal(0.0, 0.05, size=(self.history_len, 2)).astype(np.float32)
                    if np.random.rand() < 0.05:
                        uv_noise = np.random.normal(0.0, 0.25, size=(self.history_len, 2)).astype(np.float32)
                    c_hist[vis_mask, eye_off + 1 : eye_off + 3] = np.clip(
                        c_hist[vis_mask, eye_off + 1 : eye_off + 3] + uv_noise[vis_mask], -1.0, 1.0
                    )
                    # area 스케일 0.7~1.3x
                    scale = float(np.random.uniform(0.7, 1.3))
                    c_hist[vis_mask, eye_off + 3] = np.clip(c_hist[vis_mask, eye_off + 3] * scale, 0.0, 1.0)

            # 3) 한쪽 눈 가림(10%)
            if np.random.rand() < 0.10:
                drop_off = 0 if np.random.rand() < 0.5 else 4
                c_hist[:, drop_off : drop_off + 4] = 0.0

        q_norm = (q_hist - self.norm_stats["qpos_mean"]) / self.norm_stats["qpos_std"]
        state_hist = np.concatenate([q_norm, c_hist], axis=-1).astype(np.float32)  # (H, 14)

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


def compute_stats(episodes: list) -> dict:
    qpos_all = np.concatenate([e["qpos"] for e in episodes], axis=0)
    act_all = np.concatenate([e["action"] for e in episodes], axis=0)
    return {
        "qpos_mean": qpos_all.mean(axis=0).astype(np.float32),
        "qpos_std": np.clip(qpos_all.std(axis=0), 1e-2, None).astype(np.float32),
        "action_mean": act_all.mean(axis=0).astype(np.float32),
        "action_std": np.clip(act_all.std(axis=0), 1e-2, None).astype(np.float32),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_path", type=str, required=True)
    parser.add_argument("--ckpt_dir", type=str, required=True)
    parser.add_argument("--num_epochs", type=int, default=350)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--kl_weight", type=float, default=0.1)
    parser.add_argument("--history_len", type=int, default=4)
    parser.add_argument("--chunk_size", type=int, default=100)
    parser.add_argument("--vis_thresh", type=float, default=0.45)
    parser.add_argument("--gripper_weight", type=float, default=2.0)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(args.cache_path, "rb") as f:
        cache = pickle.load(f)

    ep_names = sorted(cache.keys())
    episodes = [cache[k] for k in ep_names]
    os.makedirs(args.ckpt_dir, exist_ok=True)

    norm_stats = compute_stats(episodes)
    norm_stats["history_len"] = args.history_len
    norm_stats["chunk_size"] = args.chunk_size
    norm_stats["vis_thresh"] = args.vis_thresh
    with open(os.path.join(args.ckpt_dir, "dataset_stats.pkl"), "wb") as f:
        pickle.dump(norm_stats, f)

    rng = np.random.RandomState(42)
    idx = np.arange(len(episodes))
    rng.shuffle(idx)
    n_val = max(1, int(round(len(episodes) * 0.1)))
    val_eps = [episodes[i] for i in idx[:n_val]]
    train_eps = [episodes[i] for i in idx[n_val:]] if len(episodes) > 1 else episodes

    train_ds = StateACTEpisodicDataset(
        train_eps, norm_stats, history_len=args.history_len, chunk_size=args.chunk_size,
        vis_thresh=args.vis_thresh, steps_per_episode=80, is_train=True,
    )
    val_ds = StateACTEpisodicDataset(
        val_eps, norm_stats, history_len=args.history_len, chunk_size=args.chunk_size,
        vis_thresh=args.vis_thresh, steps_per_episode=40, is_train=False,
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    model = StateACTPolicy(
        state_dim=14, action_dim=6, history_len=args.history_len, chunk_size=args.chunk_size
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.num_epochs, eta_min=1e-5)
    j_weights = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, args.gripper_weight], device=device)

    best_val = float("inf")
    best_path = os.path.join(args.ckpt_dir, "state_act_best.pth")
    print(f"\n[STAGE 4 STATE-ACT] episodes={len(episodes)} (train={len(train_eps)}, val={len(val_eps)}), params={sum(p.numel() for p in model.parameters()):,}")

    t0 = time.time()
    for epoch in range(1, args.num_epochs + 1):
        model.train()
        tr_l1 = 0.0
        n_tr = 0
        for b in train_loader:
            st = b["state_hist"].to(device, non_blocking=True)
            act = b["action"].to(device, non_blocking=True)
            pad = b["is_pad"].to(device, non_blocking=True)

            a_hat, (mu, logvar) = model(st, act, pad)
            valid = (~pad).unsqueeze(-1).float()
            raw_l1 = F.l1_loss(act, a_hat, reduction="none")
            l1 = (raw_l1 * j_weights * valid).mean()
            kld = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1).mean()
            loss = l1 + args.kl_weight * kld

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            tr_l1 += float((raw_l1 * valid).mean().item()) * st.shape[0]
            n_tr += st.shape[0]
        scheduler.step()

        if epoch % 10 == 0 or epoch == 1 or epoch == args.num_epochs:
            model.eval()
            va_l1 = 0.0
            n_va = 0
            with torch.no_grad():
                for b in val_loader:
                    st = b["state_hist"].to(device, non_blocking=True)
                    act = b["action"].to(device, non_blocking=True)
                    pad = b["is_pad"].to(device, non_blocking=True)
                    a_hat, _ = model(st, None, None)
                    valid = (~pad).unsqueeze(-1).float()
                    va_l1 += float((F.l1_loss(act, a_hat, reduction="none") * valid).mean().item()) * st.shape[0]
                    n_va += st.shape[0]
            tr_avg = tr_l1 / max(1, n_tr)
            va_avg = va_l1 / max(1, n_va)
            mark = ""
            if va_avg < best_val:
                best_val = va_avg
                torch.save({
                    "model_state_dict": model.state_dict(),
                    "history_len": args.history_len,
                    "chunk_size": args.chunk_size,
                    "vis_thresh": args.vis_thresh,
                    "val_l1": va_avg,
                    "epoch": epoch,
                }, best_path)
                mark = " *BEST*"
            print(f"  Epoch {epoch:03d}/{args.num_epochs} | Train L1={tr_avg:.4f} | Val L1={va_avg:.4f} | {time.time()-t0:.0f}s{mark}")

    print(f"[DONE] Saved State-ACT -> {best_path}")


if __name__ == "__main__":
    main()
