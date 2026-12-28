#!/usr/bin/env python3
"""
[Step 04-a] 14차원 State-ACT 및 End-to-End ACT 시뮬레이션 폐루프 벤치마크
=========================================================================
State-ACT (heatmap_head_best.pth + state_act_best.pth) 및
End-to-End DETR-VAE ACT (policy_best.pth, Vanilla / Aux) 조합을
Isaac Sim `real_wall_twin_aligned` 18포인트 그리드에서 동일 조건으로 폐루프 평가합니다.

[실행 방법]
  bash scripts/04_eval_sim.sh --headless
  bash scripts/04_eval_sim.sh --headless --ckpt_dir Robot_Arm_Project/ckpt/so101_active_search/exp_compare/dinov2_e2e_act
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
    parser.add_argument("--model_type", type=str, choices=["auto", "state_act", "ssm_act", "e2e_act"], default="auto")
    parser.add_argument("--ckpt_name", type=str, default=None)
    parser.add_argument("--out_csv", type=str, default=None)
    parser.add_argument("--max_timesteps", type=int, default=1100)
    parser.add_argument("--inference_interval", type=int, default=2)
    parser.add_argument("--r_list", nargs="+", type=float, default=[0.24, 0.28, 0.32])
    parser.add_argument("--theta_list", nargs="+", type=float, default=[-45.0, -30.0, -15.0, 0.0, 15.0, 30.0])
    args, _ = parser.parse_known_args()

    model_type = args.model_type
    if model_type == "auto":
        if os.path.exists(os.path.join(args.ckpt_dir, "ssm_act_best.pth")):
            model_type = "ssm_act"
        elif os.path.exists(os.path.join(args.ckpt_dir, "state_act_best.pth")):
            model_type = "state_act"
        else:
            model_type = "e2e_act"

    from isaacsim import SimulationApp
    sim_app = SimulationApp({"headless": args.headless})

    import omni.usd
    import omni.timeline
    import omni.kit.app
    omni.usd.get_context().open_stage(ENV_REGISTRY[args.env]["usd_path"])
    timeline = omni.timeline.get_timeline_interface()

    from env_manager import EnvironmentManager
    from so101_dual_dinov2_act.config import (
        BACKBONE,
        CAMERA_NAMES,
        CHUNK_SIZE,
        DEC_LAYERS,
        DIM_FEEDFORWARD,
        ENC_LAYERS,
        HIDDEN_DIM,
        LATENT_DIM,
        NHEADS,
        STATE_DIM,
        TEMPORAL_AGG_M,
    )
    from so101_dual_dinov2_act.models import build_act_model, get_backbone_input_spec
    from so101_dual_dinov2_act.models.backbone import build_backbone
    from so101_dual_dinov2_act.models.spatial_softmax_act import (
        SpatialSoftmaxBottleneck,
        extract_frozen_backbone_maps,
    )
    from so101_dual_dinov2_act.models.state_act import StateACTPolicy
    from so101_dual_dinov2_act.train_heatmap import compute_cube_state_from_heatmap, make_grid
    from so101_dual_dinov2_act.train_state_act import mask_cube_state

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(os.path.join(args.ckpt_dir, "dataset_stats.pkl"), "rb") as f:
        stats = pickle.load(f)
    qpos_mean = stats["qpos_mean"]
    qpos_std = stats["qpos_std"]
    action_mean = stats["action_mean"]
    action_std = stats["action_std"]

    backbone = None
    head = None
    bottleneck = None
    state_dim_in = 14
    beta = 20.0
    history_len = int(stats.get("history_len", 4))
    vis_thresh = float(stats.get("vis_thresh", 0.45))

    if model_type == "ssm_act":
        ssm_name = args.ckpt_name or "ssm_act_best.pth"
        ssm_path = os.path.join(args.ckpt_dir, ssm_name)
        ssm_ckpt = torch.load(ssm_path, map_location=device, weights_only=False)
        bb_name = ssm_ckpt["backbone_name"]
        img_size = tuple(ssm_ckpt["image_size"])
        num_kp = int(ssm_ckpt["num_keypoints"])
        num_sink = int(ssm_ckpt["num_sink"])
        use_qpos_film = bool(ssm_ckpt.get("use_qpos_film", False))
        film_hidden = int(ssm_ckpt.get("film_hidden", 64))
        conf_gate_min = float(ssm_ckpt.get("conf_gate_min", 0.0))
        conf_gate_max = float(ssm_ckpt.get("conf_gate_max", 0.0))
        film_qpos_mean = np.array(ssm_ckpt.get("film_qpos_mean", qpos_mean), dtype=np.float32)
        film_qpos_std = np.array(ssm_ckpt.get("film_qpos_std", qpos_std), dtype=np.float32)
        state_dim_in = int(ssm_ckpt["state_dim"])
        chunk_size = int(ssm_ckpt.get("chunk_size", stats.get("chunk_size", CHUNK_SIZE)))
        history_len = int(ssm_ckpt.get("history_len", history_len))

        backbone = build_backbone(backbone_name=bb_name, hidden_dim=HIDDEN_DIM, train_backbone=False).to(device)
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
        bottleneck.load_state_dict(ssm_ckpt["bottleneck_state_dict"])
        bottleneck.eval()

        policy = StateACTPolicy(
            state_dim=state_dim_in, action_dim=STATE_DIM, history_len=history_len, chunk_size=chunk_size
        ).to(device)
        policy.load_state_dict(ssm_ckpt["policy_state_dict"])
        policy.eval()
        mode_desc = f"SSM-ACT ({bb_name}, K={num_kp}, Sink={num_sink}, FiLM={use_qpos_film}, gate=[{conf_gate_min:.2f},{conf_gate_max:.2f}], {state_dim_in}-D, {img_size})"
    elif model_type == "state_act":
        hm_path = os.path.join(args.ckpt_dir, "heatmap_head_best.pth")
        sa_name = args.ckpt_name or "state_act_best.pth"
        sa_path = os.path.join(args.ckpt_dir, sa_name)
        hm_ckpt = torch.load(hm_path, map_location=device, weights_only=False)
        hm_sd = (hm_ckpt.get("model_state_dict") or hm_ckpt.get("head_state_dict") or hm_ckpt) if isinstance(hm_ckpt, dict) else hm_ckpt
        bb_name = hm_ckpt.get("backbone_name", BACKBONE) if isinstance(hm_ckpt, dict) else BACKBONE
        img_size = tuple(hm_ckpt.get("image_size", get_backbone_input_spec(bb_name)[0])) if isinstance(hm_ckpt, dict) else get_backbone_input_spec(bb_name)[0]
        beta = float(hm_ckpt.get("beta", 20.0)) if isinstance(hm_ckpt, dict) else 20.0

        backbone = build_backbone(backbone_name=bb_name, hidden_dim=HIDDEN_DIM, train_backbone=False).to(device)
        backbone.eval()
        head = nn.Conv2d(backbone.num_channels, 1, kernel_size=1).to(device)
        if "cube_heatmap_head.weight" in hm_sd:
            head.load_state_dict({"weight": hm_sd["cube_heatmap_head.weight"], "bias": hm_sd["cube_heatmap_head.bias"]})
        else:
            head.load_state_dict(hm_sd)
        head.eval()

        sa_ckpt = torch.load(sa_path, map_location=device, weights_only=False)
        chunk_size = int(sa_ckpt.get("chunk_size", stats.get("chunk_size", CHUNK_SIZE)))
        history_len = int(sa_ckpt.get("history_len", history_len))
        vis_thresh = float(sa_ckpt.get("vis_thresh", vis_thresh))

        policy = StateACTPolicy(state_dim=14, action_dim=STATE_DIM, history_len=history_len, chunk_size=chunk_size).to(device)
        policy.load_state_dict(sa_ckpt["model_state_dict"])
        policy.eval()
        mode_desc = f"State-ACT ({bb_name}, {img_size})"
    else:
        e2e_name = args.ckpt_name or "policy_best.pth"
        e2e_path = os.path.join(args.ckpt_dir, e2e_name)
        e2e_ckpt = torch.load(e2e_path, map_location=device, weights_only=False)
        e2e_sd = e2e_ckpt["model_state_dict"] if isinstance(e2e_ckpt, dict) and "model_state_dict" in e2e_ckpt else e2e_ckpt
        bb_name = e2e_ckpt.get("backbone_name", stats.get("backbone_name", BACKBONE)) if isinstance(e2e_ckpt, dict) else BACKBONE
        img_size = tuple(e2e_ckpt.get("image_size", stats.get("image_size", get_backbone_input_spec(bb_name)[0]))) if isinstance(e2e_ckpt, dict) else get_backbone_input_spec(bb_name)[0]
        use_cube_aux = bool(
            e2e_ckpt.get("use_cube_aux", "cube_heatmap_head.weight" in e2e_sd)
            if isinstance(e2e_ckpt, dict)
            else ("cube_heatmap_head.weight" in e2e_sd)
        )
        chunk_size = int(e2e_sd["query_embed.weight"].shape[0]) if "query_embed.weight" in e2e_sd else int(stats.get("chunk_size", CHUNK_SIZE))

        policy = build_act_model(
            state_dim=STATE_DIM,
            num_queries=chunk_size,
            camera_names=CAMERA_NAMES,
            backbone_name=bb_name,
            hidden_dim=HIDDEN_DIM,
            dim_feedforward=DIM_FEEDFORWARD,
            enc_layers=ENC_LAYERS,
            dec_layers=DEC_LAYERS,
            nheads=NHEADS,
            latent_dim=LATENT_DIM,
            train_backbone=False,
            use_cube_aux=use_cube_aux,
        ).to(device)
        policy.load_state_dict(e2e_sd, strict=(not use_cube_aux))
        policy.eval()
        mode_desc = f"E2E ACT ({bb_name}, aux={use_cube_aux}, {img_size})"

    tf = transforms.Compose([
        transforms.Resize(img_size, interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    # CUDA 웜업 (초기 콜드 지연 제거)
    with torch.no_grad():
        dummy_imgs = torch.zeros((2, 3, img_size[0], img_size[1]), device=device)
        if model_type == "ssm_act":
            dummy_q = torch.zeros((1, STATE_DIM), device=device) if use_qpos_film else None
            for _ in range(5):
                fmaps = extract_frozen_backbone_maps(backbone, dummy_imgs.unsqueeze(0), use_amp=True)
                _ = bottleneck(fmaps, apply_reg=False, qpos_norm=dummy_q)
                _ = policy(torch.zeros((1, history_len, state_dim_in), device=device))
        elif model_type == "state_act":
            for _ in range(5):
                feats, _ = backbone(dummy_imgs)
                _ = head(feats[0])
                _ = policy(torch.zeros((1, history_len, 14), device=device))
        else:
            for _ in range(5):
                _ = policy(
                    qpos=torch.zeros((1, STATE_DIM), device=device),
                    image=dummy_imgs.unsqueeze(0),
                )
        if device.type == "cuda":
            torch.cuda.synchronize()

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
    all_inf_ms = []

    print(f"\n[SIM BENCHMARK] {len(test_points)} points | mode={mode_desc} | env={args.env} | ckpt_dir={args.ckpt_dir}", flush=True)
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
        ep_inf_ms = []

        with torch.no_grad():
            for t in range(args.max_timesteps):
                if t % args.inference_interval == 0 or curr_chunk is None:
                    q_curr = np.array(env.robot_articulation.get_joint_positions()[:6], dtype=np.float32)
                    img_l, img_r = env.get_rgb_frames()
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    t_inf_0 = time.perf_counter()

                    tensors = []
                    for img in (img_l, img_r):
                        ti = torch.from_numpy(img).permute(2, 0, 1).float().div(255.0)
                        tensors.append(tf(ti))
                    batch_img = torch.stack(tensors, dim=0).to(device)
                    q_norm = (q_curr - qpos_mean) / qpos_std

                    if model_type == "ssm_act":
                        fmaps = extract_frozen_backbone_maps(backbone, batch_img.unsqueeze(0), use_amp=True)
                        q_film_norm = torch.from_numpy(((q_curr - film_qpos_mean) / film_qpos_std).astype(np.float32)).unsqueeze(0).to(device)
                        vis_vec, _ = bottleneck(fmaps, apply_reg=False, qpos_norm=q_film_norm)
                        st_ssm = np.concatenate([q_norm, vis_vec[0].cpu().numpy()], axis=0).astype(np.float32)
                        while len(hist_buf) < history_len:
                            hist_buf.append(st_ssm)
                        hist_buf.append(st_ssm)
                        st_in = torch.from_numpy(np.stack(list(hist_buf), axis=0)).unsqueeze(0).to(device)
                        a_hat, _ = policy(st_in)
                    elif model_type == "state_act":
                        feats, _ = backbone(batch_img)
                        hm = head(feats[0]).squeeze(1)
                        if gx is None:
                            gy, gx = make_grid(hm.shape[1], hm.shape[2], device=device, dtype=hm.dtype)
                        cs = compute_cube_state_from_heatmap(hm, gx, gy, beta=beta).cpu().numpy().reshape(8)
                        cs_masked = mask_cube_state(cs, vis_thresh=vis_thresh)
                        st_14 = np.concatenate([q_norm, cs_masked], axis=0).astype(np.float32)
                        while len(hist_buf) < history_len:
                            hist_buf.append(st_14)
                        hist_buf.append(st_14)

                        st_in = torch.from_numpy(np.stack(list(hist_buf), axis=0)).unsqueeze(0).to(device)
                        a_hat, _ = policy(st_in)
                    else:
                        q_in = torch.from_numpy(q_norm).unsqueeze(0).to(device)
                        a_hat, _, _ = policy(qpos=q_in, image=batch_img.unsqueeze(0))

                    curr_chunk = a_hat[0].cpu().numpy() * action_std + action_mean
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    dt_ms = (time.perf_counter() - t_inf_0) * 1000.0
                    ep_inf_ms.append(dt_ms)
                    all_inf_ms.append(dt_ms)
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
        ep_inf_mean = float(np.mean(ep_inf_ms)) if ep_inf_ms else 0.0
        results.append({
            "r": r_val,
            "theta": th_deg,
            "grasped": grasped,
            "in_box": in_box,
            "max_z": max_z,
            "inf_ms": round(ep_inf_mean, 3),
        })
        print(f"  [{idx:02d}/{len(test_points)}] R={r_val:.2f}m Th={th_deg:+5.1f}° | Grasp={'Y' if grasped else 'N'} (z={max_z:.3f}) | InBox={'WIN' if in_box else 'FAIL'} | Inf={ep_inf_mean:.2f}ms", flush=True)

    mean_inf = float(np.mean(all_inf_ms)) if all_inf_ms else 0.0
    p95_inf = float(np.percentile(all_inf_ms, 95)) if all_inf_ms else 0.0
    print(f"\n[SUMMARY] {mode_desc} | Success={success_cnt}/{len(test_points)} ({success_cnt/len(test_points)*100:.1f}%) | Grasp={grasp_cnt}/{len(test_points)} ({grasp_cnt/len(test_points)*100:.1f}%) | Inf mean={mean_inf:.2f}ms p95={p95_inf:.2f}ms", flush=True)
    if model_type == "ssm_act":
        default_csv = "ssm_act_benchmark.csv"
    elif model_type == "state_act":
        default_csv = "state_act_benchmark.csv"
    else:
        default_csv = "e2e_act_benchmark.csv"
    csv_path = args.out_csv or os.path.join(args.ckpt_dir, default_csv)
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["r", "theta", "grasped", "in_box", "max_z", "inf_ms"])
        w.writeheader()
        w.writerows(results)
    print(f"[CSV] Saved -> {csv_path}", flush=True)
    timeline.stop()
    sim_app.close()


if __name__ == "__main__":
    main()
