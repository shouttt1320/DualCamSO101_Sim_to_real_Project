#!/usr/bin/env python3
"""
[Step 04-a] 14차원 State-ACT + 384-D 히트맵 헤드 시뮬레이션 폐루프 벤치마크
================================================================================
Stage 3 히트맵 헤드(heatmap_head_best.pth) + Stage 4 경량 State-ACT(state_act_best.pth)
조합을 Isaac Sim `real_wall_twin_aligned` 18포인트 그리드에서 폐루프 평가합니다.

[실행 방법]
  bash scripts/04_eval_sim.sh --headless
  bash scripts/04_eval_sim.sh --gui
"""

import argparse
import csv
import os
import pickle
import sys
import time
from collections import deque
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACE_DIR = os.path.dirname(SCRIPT_DIR)
CORE_DIR = os.path.join(SCRIPT_DIR, "core")
PROJECT_ROOT = os.path.join(WORKSPACE_DIR, "Robot_Arm_Project")

ISAACSIM_ROOT = os.environ.get("ISAACSIM_ROOT", os.path.expanduser("~/isaacsim"))
ML_DIR = os.path.join(ISAACSIM_ROOT, "extsDeprecated/omni.isaac.ml_archive/pip_prebundle")
NV_PRE = os.path.join(ISAACSIM_ROOT, "exts/isaacsim.pip.nv/pip_prebundle")

for p in [CORE_DIR, SCRIPT_DIR, WORKSPACE_DIR, PROJECT_ROOT, os.path.join(PROJECT_ROOT, "models"), ML_DIR, NV_PRE]:
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)

import torch
import torch.nn as nn
import torchvision.transforms as transforms

from env_configs import ENV_REGISTRY


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--headless", action="store_true", default=True)
    parser.add_argument("--gui", dest="headless", action="store_false")
    parser.add_argument("--env", type=str, default="real_wall_twin_aligned")
    parser.add_argument("--ckpt_dir", type=str, default=os.path.join(PROJECT_ROOT, "ckpt", "so101_active_search", "real_wall_twin_aligned"))
    parser.add_argument("--max_timesteps", type=int, default=1100)
    parser.add_argument("--inference_interval", type=int, default=2)
    parser.add_argument("--r_list", nargs="+", type=float, default=[0.24, 0.28, 0.32])
    parser.add_argument("--theta_list", nargs="+", type=float, default=[-45.0, -30.0, -15.0, 0.0, 15.0, 30.0])
    args, _ = parser.parse_known_args()

    from isaacsim import SimulationApp
    sim_app = SimulationApp({"headless": args.headless})

    import omni.usd
    import omni.timeline
    import omni.kit.app
    omni.usd.get_context().open_stage(ENV_REGISTRY[args.env]["usd_path"])
    timeline = omni.timeline.get_timeline_interface()

    from env_manager import EnvironmentManager
    from so101_dual_dinov2_act.config import BACKBONE, IMAGE_SIZE, TEMPORAL_AGG_M
    from so101_dual_dinov2_act.models.backbone import build_backbone
    from so101_dual_dinov2_act.models.state_act import StateACTPolicy
    from so101_dual_dinov2_act.train_heatmap import compute_cube_state_from_heatmap, make_grid
    from so101_dual_dinov2_act.train_state_act import mask_cube_state

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Stage 3 히트맵 헤드 로드
    hm_ckpt = torch.load(os.path.join(args.ckpt_dir, "heatmap_head_best.pth"), map_location=device, weights_only=False)
    bb_name = hm_ckpt.get("backbone_name", BACKBONE)
    beta = float(hm_ckpt.get("beta", 20.0))
    backbone = build_backbone(backbone_name=bb_name, hidden_dim=512, train_backbone=False).to(device)
    backbone.eval()
    head = nn.Conv2d(backbone.num_channels, 1, kernel_size=1).to(device)
    head.load_state_dict(hm_ckpt["model_state_dict"])
    head.eval()

    # 2. Stage 4 State-ACT 정책 로드
    with open(os.path.join(args.ckpt_dir, "dataset_stats.pkl"), "rb") as f:
        stats = pickle.load(f)
    qpos_mean = stats["qpos_mean"]
    qpos_std = stats["qpos_std"]
    action_mean = stats["action_mean"]
    action_std = stats["action_std"]
    history_len = int(stats.get("history_len", 4))
    chunk_size = int(stats.get("chunk_size", 100))
    vis_thresh = float(stats.get("vis_thresh", 0.45))

    act_ckpt = torch.load(os.path.join(args.ckpt_dir, "state_act_best.pth"), map_location=device, weights_only=False)
    policy = StateACTPolicy(state_dim=14, action_dim=6, history_len=history_len, chunk_size=chunk_size).to(device)
    policy.load_state_dict(act_ckpt["model_state_dict"])
    policy.eval()

    tf = transforms.Compose([
        transforms.Resize(IMAGE_SIZE, interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    def move_smooth(env, target_rad, duration_sec=1.0):
        steps = max(1, int(duration_sec * 50))
        q_curr = env.robot_articulation.get_joint_positions()
        q0 = np.array(q_curr[:5], dtype=np.float32) if q_curr is not None and len(q_curr) >= 5 else np.zeros(5, dtype=np.float32)
        t_rad = np.array(target_rad[:5], dtype=np.float32)
        for i in range(1, steps + 1):
            alpha = 0.5 * (1.0 - np.cos(np.pi * (i / steps)))
            q_full = np.zeros(6, dtype=np.float32)
            q_full[:5] = q0 + alpha * (t_rad - q0)
            env.apply_full_joints(q_full)
            sim_app.update()

    timeline.play()
    for _ in range(25):
        sim_app.update()

    env = EnvironmentManager(env_name=args.env)
    env.ensure_initialized()

    OBS_POSE = np.array([0.0, np.radians(-60.0), np.radians(40.0), np.radians(85.0), 0.0], dtype=np.float32)
    test_points = [(float(r), float(th)) for r in args.r_list for th in args.theta_list]
    gy = gx = None

    success_cnt = 0
    grasp_cnt = 0
    results = []

    print(f"\n[STAGE 4 BENCHMARK] {len(test_points)} points | env={args.env} | ckpt_dir={args.ckpt_dir}", flush=True)
    for idx, (r_val, th_deg) in enumerate(test_points, 1):
        tx = float(r_val * np.cos(np.radians(th_deg)))
        ty = float(r_val * np.sin(np.radians(th_deg)))

        move_smooth(env, OBS_POSE, duration_sec=1.0)
        env.reset_cube_pose(tx, ty, z_val=0.015, yaw_deg=0.0)
        for _ in range(15):
            sim_app.update()

        hist_buf = deque(maxlen=history_len)
        all_time_actions = np.zeros((args.max_timesteps, args.max_timesteps + chunk_size, 6), dtype=np.float32)
        action_pop = np.zeros(args.max_timesteps, dtype=bool)
        curr_chunk = None
        max_z = 0.0

        with torch.no_grad():
            for t in range(args.max_timesteps):
                if t % args.inference_interval == 0 or curr_chunk is None:
                    q_curr = np.array(env.robot_articulation.get_joint_positions()[:6], dtype=np.float32)
                    img_l, img_r = env.get_rgb_frames()
                    tensors = []
                    for img in (img_l, img_r):
                        ti = torch.from_numpy(img).permute(2, 0, 1).float().div(255.0)
                        tensors.append(tf(ti))
                    batch_img = torch.stack(tensors, dim=0).to(device)
                    feats, _ = backbone(batch_img)
                    hm = head(feats[0]).squeeze(1)
                    if gx is None:
                        gy, gx = make_grid(hm.shape[1], hm.shape[2], device=device, dtype=hm.dtype)
                    cs = compute_cube_state_from_heatmap(hm, gx, gy, beta=beta).cpu().numpy().reshape(8)
                    cs_masked = mask_cube_state(cs, vis_thresh=vis_thresh)
                    q_norm = (q_curr - qpos_mean) / qpos_std
                    st_14 = np.concatenate([q_norm, cs_masked], axis=0).astype(np.float32)
                    while len(hist_buf) < history_len:
                        hist_buf.append(st_14)
                    hist_buf.append(st_14)

                    st_in = torch.from_numpy(np.stack(list(hist_buf), axis=0)).unsqueeze(0).to(device)
                    a_hat, _ = policy(st_in)
                    curr_chunk = a_hat[0].cpu().numpy() * action_std + action_mean
                    all_time_actions[t, t : t + chunk_size] = curr_chunk
                    action_pop[t] = True

                h_start = max(0, t - chunk_size + 1)
                acts, ws = [], []
                for i in range(h_start, t + 1):
                    if action_pop[i]:
                        acts.append(all_time_actions[i, t])
                        ws.append(np.exp(-TEMPORAL_AGG_M * (t - i)))
                w_arr = np.array(ws, dtype=np.float32)
                w_arr /= w_arr.sum()
                cmd = np.sum(np.array(acts, dtype=np.float32) * w_arr[:, None], axis=0)

                env.apply_full_joints(cmd)
                sim_app.update()

                c_mat = omni.usd.get_world_transform_matrix(env.cube_prim)
                cz = float(c_mat.ExtractTranslation()[2])
                if cz > max_z:
                    max_z = cz

        in_box, _, _, dx, dy = env.check_cube_in_box()
        grasped = max_z > 0.040
        if grasped:
            grasp_cnt += 1
        if in_box:
            success_cnt += 1
        results.append({"r": r_val, "theta": th_deg, "grasped": grasped, "in_box": in_box, "max_z": max_z})
        print(f"  [{idx:02d}/{len(test_points)}] R={r_val:.2f}m Th={th_deg:+5.1f}° | Grasp={'Y' if grasped else 'N'} (z={max_z:.3f}) | InBox={'WIN' if in_box else 'FAIL'}", flush=True)

    print(f"\n[SUMMARY] Success={success_cnt}/{len(test_points)} ({success_cnt/len(test_points)*100:.1f}%) | Grasp={grasp_cnt}/{len(test_points)}", flush=True)
    csv_path = os.path.join(args.ckpt_dir, "state_act_benchmark.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["r", "theta", "grasped", "in_box", "max_z"])
        w.writeheader()
        w.writerows(results)
    timeline.stop()
    sim_app.close()


if __name__ == "__main__":
    main()
