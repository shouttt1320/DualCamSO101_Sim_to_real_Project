#!/usr/bin/env python3
"""
[Tool / Stage 1: Real-to-Sim 카메라 기하(focalLength, Translate, RotateXYZ) 자동 정렬]
=============================================================================
실물 기준 4장면(01_obs_empty, 02_obs_cube_front, 03_obs_cube_side, 04_pregrasp_closeup)을
기반으로 좌안/우안 카메라의 focalLength, Translate, RotateXYZ를 탐색하여
그리퍼 윤곽(IoU)과 큐브 중심 픽셀 오차를 동시에 최소화합니다.

[실행 방법]
  ~/isaacsim/python.sh scripts/tools/optimize_real_cameras.py
"""

import argparse
import json
import os
import sys
import cv2
import numpy as np
from scipy.optimize import minimize

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SCRIPTS_DIR = os.path.dirname(SCRIPT_DIR)
CORE_DIR = os.path.join(SCRIPTS_DIR, "core")
WORKSPACE_DIR = os.path.dirname(SCRIPTS_DIR)
PROJECT_ROOT = os.path.join(WORKSPACE_DIR, "Robot_Arm_Project")

ISAACSIM_ROOT = os.environ.get("ISAACSIM_ROOT", os.path.expanduser("~/isaacsim"))
ML_DIR = os.path.join(ISAACSIM_ROOT, "extsDeprecated/omni.isaac.ml_archive/pip_prebundle")
NV_PRE = os.path.join(ISAACSIM_ROOT, "exts/isaacsim.pip.nv/pip_prebundle")

for p in [CORE_DIR, SCRIPT_DIR, SCRIPTS_DIR, WORKSPACE_DIR, PROJECT_ROOT, ML_DIR, NV_PRE]:
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)

from env_configs import ENV_REGISTRY
from align_real_cameras import (
    SCENE_CUBE_POS,
    extract_blue_mask,
    extract_red_mask,
    mask_stats,
    mask_iou,
    get_cam_params,
    set_cam_params,
    evaluate_scenes,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ref-dir", type=str, default=os.path.join(PROJECT_ROOT, "data", "so101_active_search", "real_ref_frames"))
    parser.add_argument("--out-dir", type=str, default=os.path.join(PROJECT_ROOT, "data", "so101_active_search", "real_ref_frames", "align_optimized"))
    parser.add_argument("--init-json", type=str, default=None)
    parser.add_argument("--maxiter", type=int, default=120)
    args, _ = parser.parse_known_args()

    manifest_path = os.path.join(args.ref_dir, "manifest.json")
    with open(manifest_path, "r", encoding="utf-8") as f:
        records = json.load(f)
    rec_map = {r["name"]: r for r in records}

    # 실물 마스크/중심 미리 추출
    real_data = {}
    for name in ("01_obs_empty", "02_obs_cube_front", "03_obs_cube_side"):
        rec = rec_map[name]
        real_l = cv2.imread(os.path.join(args.ref_dir, rec["cam_left"]))
        real_r = cv2.imread(os.path.join(args.ref_dir, rec["cam_right"]))
        real_data[name] = {}
        for eye, bgr in [("left", real_l), ("right", real_r)]:
            bm = extract_blue_mask(bgr)
            rm = extract_red_mask(bgr)
            gc, gr = mask_stats(bm)
            cc, cr = mask_stats(rm)
            real_data[name][eye] = {"blue": bm, "red": rm, "grip_center": gc, "grip_ratio": gr, "cube_center": cc, "cube_ratio": cr}

    from isaacsim import SimulationApp
    sim_app = SimulationApp({"headless": True})

    import omni.usd
    import omni.timeline
    omni.usd.get_context().open_stage(ENV_REGISTRY["real_wall_twin"]["usd_path"])
    timeline = omni.timeline.get_timeline_interface()

    from env_manager import EnvironmentManager
    env = EnvironmentManager(env_name="real_wall_twin")
    timeline.play()
    for _ in range(10):
        sim_app.update()
    env.ensure_initialized()

    # OBSERVATION_POSE 1회 정착
    obs_q = np.array(rec_map["01_obs_empty"]["qpos_rad"], dtype=np.float32)
    env.reset_cube_pose(*SCENE_CUBE_POS["01_obs_empty"], yaw_deg=0.0)
    for _ in range(30):
        env.apply_full_joints(obs_q)
        sim_app.update()

    def render_obs_with_cube(cube_xyz):
        env.reset_cube_pose(*cube_xyz, yaw_deg=0.0)
        for _ in range(5):
            env.apply_full_joints(obs_q)
            sim_app.update()
        rgb_l, rgb_r = env.get_rgb_frames()
        return cv2.cvtColor(rgb_l, cv2.COLOR_RGB2BGR), cv2.cvtColor(rgb_r, cv2.COLOR_RGB2BGR)

    if args.init_json and os.path.exists(args.init_json):
        with open(args.init_json, "r", encoding="utf-8") as f:
            init_cfg = json.load(f)
        if "left" in init_cfg:
            set_cam_params(env.left_cam_prim, **init_cfg["left"])
        if "right" in init_cfg:
            set_cam_params(env.right_cam_prim, **init_cfg["right"])

    base_l = get_cam_params(env.left_cam_prim)
    base_r = get_cam_params(env.right_cam_prim)

    def optimize_eye(eye: str, cam_prim, base_cfg: dict):
        # x = [focal_length, tx, ty, tz, rx, ry, rz]
        x0 = np.array([
            base_cfg["focal_length"],
            base_cfg["translate"][0],
            base_cfg["translate"][1],
            base_cfg["translate"][2],
            base_cfg["rotate_xyz"][0],
            base_cfg["rotate_xyz"][1],
            base_cfg["rotate_xyz"][2],
        ], dtype=np.float64)

        best = {"loss": 1e9, "x": x0.copy(), "details": None}

        def loss_fn(x):
            fl, tx, ty, tz, rx, ry, rz = x
            # 물리적 합리 범위 가드
            if not (10.0 <= fl <= 28.0):
                return 1e6
            if max(abs(tx), abs(ty), abs(tz)) > 0.12:
                return 1e6

            set_cam_params(cam_prim, focal_length=fl, translate=(tx, ty, tz), rotate_xyz=(rx, ry, rz))

            total_loss = 0.0
            details = {}

            # 1) Empty: 그리퍼 IoU + 면적비율 + 중심
            sim_l, sim_r = render_obs_with_cube(SCENE_CUBE_POS["01_obs_empty"])
            sim_bgr = sim_l if eye == "left" else sim_r
            sb = extract_blue_mask(sim_bgr)
            sgc, sgr = mask_stats(sb)
            rd0 = real_data["01_obs_empty"][eye]
            grip_iou = mask_iou(rd0["blue"], sb)
            ratio_err = abs(sgr - rd0["grip_ratio"]) * 100.0  # % 단위
            gc_err = 0.0
            if sgc is not None and rd0["grip_center"] is not None:
                gc_err = np.hypot(sgc[0] - rd0["grip_center"][0], sgc[1] - rd0["grip_center"][1]) / 100.0
            else:
                gc_err = 5.0
            total_loss += (1.0 - grip_iou) * 4.0 + ratio_err * 0.4 + gc_err * 1.5
            details["grip_iou"] = grip_iou
            details["sim_grip_pct"] = sgr * 100.0

            # 2) Front & Side 큐브 위치 오차
            cube_errs = []
            for cname in ("02_obs_cube_front", "03_obs_cube_side"):
                sl, sr = render_obs_with_cube(SCENE_CUBE_POS[cname])
                sbgr = sl if eye == "left" else sr
                srm = extract_red_mask(sbgr)
                scc, scr = mask_stats(srm)
                rdc = real_data[cname][eye]
                if scc is not None and rdc["cube_center"] is not None:
                    err_px = np.hypot(scc[0] - rdc["cube_center"][0], scc[1] - rdc["cube_center"][1])
                    c_ratio_err = abs(scr - rdc["cube_ratio"]) * 100.0
                    cube_errs.append(err_px)
                    total_loss += (err_px / 20.0) + c_ratio_err * 0.2
                else:
                    cube_errs.append(400.0)
                    total_loss += 20.0

            details["cube_errs"] = cube_errs
            if total_loss < best["loss"]:
                best["loss"] = total_loss
                best["x"] = x.copy()
                best["details"] = details
            return float(total_loss)

        print(f"\n>>> Optimizing [{eye}] camera (maxiter={args.maxiter})...")
        # 초기 simplex를 물리 단위에 맞게 설정
        init_simplex = np.tile(x0, (8, 1))
        if args.init_json:
            steps = [1.0, 0.008, 0.008, 0.008, 2.0, 2.0, 2.0]
        else:
            steps = [-3.0, 0.025, 0.025, 0.025, 4.0, 4.0, 4.0]
        for k in range(7):
            init_simplex[k + 1, k] += steps[k]

        minimize(
            loss_fn,
            x0,
            method="Nelder-Mead",
            options={"initial_simplex": init_simplex, "maxiter": args.maxiter, "xatol": 1e-3, "fatol": 1e-3},
        )
        bx = best["x"]
        set_cam_params(cam_prim, focal_length=bx[0], translate=bx[1:4], rotate_xyz=bx[4:7])
        print(f"  [{eye}] Best loss={best['loss']:.3f} | details={best['details']}")
        return {
            "focal_length": float(bx[0]),
            "translate": [float(v) for v in bx[1:4]],
            "rotate_xyz": [float(v) for v in bx[4:7]],
        }

    opt_left = optimize_eye("left", env.left_cam_prim, base_l)
    opt_right = optimize_eye("right", env.right_cam_prim, base_r)

    os.makedirs(args.out_dir, exist_ok=True)
    opt_cfg = {"left": opt_left, "right": opt_right}
    cfg_path = os.path.join(args.out_dir, "aligned_cameras.json")
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(opt_cfg, f, indent=2)
    print(f"\n[SAVED] {cfg_path}")
    print(json.dumps(opt_cfg, indent=2))

    # 전체 4장면 최종 평가 및 오버레이 저장
    metrics = evaluate_scenes(env, sim_app, timeline, records, args.ref_dir, out_dir=args.out_dir, settle_steps=25)
    print("\n[OPTIMIZED ALIGNMENT METRICS]")
    for m in metrics:
        err_s = f"{m['cube_err_px']:5.1f}px" if m["cube_err_px"] is not None else "  N/A "
        print(
            f"  {m['scene']:20s} | {m['eye']:5s} | "
            f"GripIoU={m['grip_iou']:.3f} (Real={m['real_grip_ratio']*100:4.1f}%, Sim={m['sim_grip_ratio']*100:4.1f}%) | "
            f"CubeErr={err_s} (IoU={m['cube_iou']:.3f})"
        )

    with open(os.path.join(args.out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    timeline.stop()
    sim_app.close()


if __name__ == "__main__":
    main()
