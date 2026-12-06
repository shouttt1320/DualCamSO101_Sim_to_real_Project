#!/usr/bin/env python3
"""
[Tool / Stage 1: Real-to-Sim 50% 오버레이 카메라 정렬 및 오차 계측 도구]
=============================================================================
실물 기준 4장면(manifest.json)의 정확한 qpos와 큐브 위치를 Isaac Sim `real_wall_twin`
환경에 그대로 재현하고, 50% 반투명 오버레이 이미지와 정량 오차(그리퍼 IoU/비율,
큐브 중심 픽셀 오차)를 계산/저장합니다.

옵션으로 좌/우 카메라 파라미터(focalLength, Translate, RotateXYZ)를 오버라이드하거나,
`optimize_real_cameras.py`로 자동 탐색한 파라미터를 검증할 수 있습니다.

[실행 방법]
  ~/isaacsim/python.sh scripts/tools/align_real_cameras.py
"""

import argparse
import json
import os
import sys
import cv2
import numpy as np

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


SCENE_CUBE_POS = {
    "01_obs_empty": (-2.0, 0.0, -1.0),
    "02_obs_cube_front": (0.24, 0.0, 0.015),
    "03_obs_cube_side": (0.24, -0.08, 0.015),
    "04_pregrasp_closeup": (0.24, -0.08, 0.015),
}


def extract_red_mask(bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    m1 = cv2.inRange(hsv, np.array([0, 90, 50]), np.array([12, 255, 255]))
    m2 = cv2.inRange(hsv, np.array([165, 90, 50]), np.array([180, 255, 255]))
    mask = cv2.bitwise_or(m1, m2)
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return mask


def extract_blue_mask(bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([95, 70, 40]), np.array([135, 255, 255]))
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return mask


def mask_stats(mask: np.ndarray):
    area = int(np.count_nonzero(mask))
    if area < 15:
        return None, 0.0
    ys, xs = np.nonzero(mask)
    cx = float(np.mean(xs))
    cy = float(np.mean(ys))
    ratio = area / float(mask.shape[0] * mask.shape[1])
    return (cx, cy), ratio


def mask_iou(m1: np.ndarray, m2: np.ndarray) -> float:
    b1 = m1 > 0
    b2 = m2 > 0
    inter = np.count_nonzero(b1 & b2)
    union = np.count_nonzero(b1 | b2)
    return float(inter / union) if union > 0 else 0.0


def get_cam_params(cam_prim):
    from pxr import UsdGeom
    usd_cam = UsdGeom.Camera(cam_prim)
    fl = float(usd_cam.GetFocalLengthAttr().Get())
    h_ap = float(usd_cam.GetHorizontalApertureAttr().Get())
    v_ap = float(usd_cam.GetVerticalApertureAttr().Get())
    trans = None
    rot = None
    for op in UsdGeom.Xformable(cam_prim).GetOrderedXformOps():
        if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
            v = op.Get()
            trans = [float(v[0]), float(v[1]), float(v[2])]
        elif op.GetOpType() == UsdGeom.XformOp.TypeRotateXYZ:
            v = op.Get()
            rot = [float(v[0]), float(v[1]), float(v[2])]
    return {
        "focal_length": fl,
        "horizontal_aperture": h_ap,
        "vertical_aperture": v_ap,
        "translate": trans,
        "rotate_xyz": rot,
    }


def set_cam_params(cam_prim, focal_length=None, translate=None, rotate_xyz=None):
    from pxr import UsdGeom, Gf
    usd_cam = UsdGeom.Camera(cam_prim)
    if focal_length is not None:
        usd_cam.GetFocalLengthAttr().Set(float(focal_length))
    for op in UsdGeom.Xformable(cam_prim).GetOrderedXformOps():
        if translate is not None and op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
            op.Set(Gf.Vec3d(*[float(x) for x in translate]) if "double" in str(op.GetAttr().GetTypeName()).lower() else Gf.Vec3f(*[float(x) for x in translate]))
        elif rotate_xyz is not None and op.GetOpType() == UsdGeom.XformOp.TypeRotateXYZ:
            op.Set(Gf.Vec3f(*[float(x) for x in rotate_xyz]))


def render_scene(env, sim_app, timeline, qpos_rad, cube_xyz, settle_steps=20):
    q_np = np.array(qpos_rad, dtype=np.float32)
    env.reset_cube_pose(*cube_xyz, yaw_deg=0.0)
    for _ in range(settle_steps):
        env.apply_full_joints(q_np)
        sim_app.update()
    rgb_l, rgb_r = env.get_rgb_frames()
    bgr_l = cv2.cvtColor(rgb_l, cv2.COLOR_RGB2BGR)
    bgr_r = cv2.cvtColor(rgb_r, cv2.COLOR_RGB2BGR)
    return bgr_l, bgr_r


def evaluate_scenes(env, sim_app, timeline, records, ref_dir, out_dir=None, settle_steps=20):
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    metrics = []
    for rec in records:
        name = rec["name"]
        cube_xyz = SCENE_CUBE_POS.get(name, (0.24, 0.0, 0.015))
        real_l = cv2.imread(os.path.join(ref_dir, rec["cam_left"]))
        real_r = cv2.imread(os.path.join(ref_dir, rec["cam_right"]))
        sim_l, sim_r = render_scene(env, sim_app, timeline, rec["qpos_rad"], cube_xyz, settle_steps=settle_steps)

        for eye, real_bgr, sim_bgr in [("left", real_l, sim_r if False else sim_l), ("right", real_r, sim_r)]:
            r_blue = extract_blue_mask(real_bgr)
            s_blue = extract_blue_mask(sim_bgr)
            grip_iou = mask_iou(r_blue, s_blue)
            r_gc, r_g_ratio = mask_stats(r_blue)
            s_gc, s_g_ratio = mask_stats(s_blue)

            r_red = extract_red_mask(real_bgr)
            s_red = extract_red_mask(sim_bgr)
            r_cc, r_c_ratio = mask_stats(r_red)
            s_cc, s_c_ratio = mask_stats(s_red)
            cube_iou = mask_iou(r_red, s_red)
            cube_err_px = None
            if r_cc is not None and s_cc is not None:
                cube_err_px = float(np.hypot(r_cc[0] - s_cc[0], r_cc[1] - s_cc[1]))

            metrics.append({
                "scene": name,
                "eye": eye,
                "grip_iou": grip_iou,
                "real_grip_ratio": r_g_ratio,
                "sim_grip_ratio": s_g_ratio,
                "cube_err_px": cube_err_px,
                "cube_iou": cube_iou,
                "real_cube_uv": r_cc,
                "sim_cube_uv": s_cc,
            })

            if out_dir:
                overlay = cv2.addWeighted(real_bgr, 0.5, sim_bgr, 0.5, 0.0)
                if r_cc is not None:
                    cv2.circle(overlay, (int(round(r_cc[0])), int(round(r_cc[1]))), 6, (0, 255, 0), 2)
                if s_cc is not None:
                    cv2.circle(overlay, (int(round(s_cc[0])), int(round(s_cc[1]))), 6, (0, 255, 255), 2)
                panel = np.hstack([real_bgr, overlay, sim_bgr])
                err_str = f"{cube_err_px:.1f}px" if cube_err_px is not None else "N/A"
                cv2.putText(
                    panel,
                    f"{name} [{eye}] | GripIoU={grip_iou:.3f} (R={r_g_ratio*100:.1f}% S={s_g_ratio*100:.1f}%) | CubeErr={err_str}",
                    (15, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2,
                )
                cv2.imwrite(os.path.join(out_dir, f"{name}_{eye}_compare.png"), panel)

    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ref-dir", type=str, default=os.path.join(PROJECT_ROOT, "data", "so101_active_search", "real_ref_frames"))
    parser.add_argument("--out-dir", type=str, default=os.path.join(PROJECT_ROOT, "data", "so101_active_search", "real_ref_frames", "align_baseline"))
    parser.add_argument("--config-json", type=str, default=None, help="Optional camera override JSON")
    args, _ = parser.parse_known_args()

    manifest_path = os.path.join(args.ref_dir, "manifest.json")
    with open(manifest_path, "r", encoding="utf-8") as f:
        records = json.load(f)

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

    print("\n[BASELINE CAMERA PARAMS]")
    print("  left :", get_cam_params(env.left_cam_prim))
    print("  right:", get_cam_params(env.right_cam_prim))

    if args.config_json and os.path.exists(args.config_json):
        with open(args.config_json, "r", encoding="utf-8") as f:
            cam_cfg = json.load(f)
        if "left" in cam_cfg:
            set_cam_params(env.left_cam_prim, **cam_cfg["left"])
        if "right" in cam_cfg:
            set_cam_params(env.right_cam_prim, **cam_cfg["right"])
        print("\n[APPLIED OVERRIDE CAMERA PARAMS]")
        print("  left :", get_cam_params(env.left_cam_prim))
        print("  right:", get_cam_params(env.right_cam_prim))

    metrics = evaluate_scenes(env, sim_app, timeline, records, args.ref_dir, out_dir=args.out_dir, settle_steps=25)
    print("\n[ALIGNMENT METRICS]")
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
