#!/usr/bin/env python3
"""
[Tool / Stage 1: Real-to-Sim 기준 프레임 캡처 도구]
=============================================================================
실물 SO-101 팔로워 로봇의 정확한 관절 각도(qpos)와 양안 원본 카메라 이미지(640x480)를
쌍으로 저장하여, Isaac Sim 카메라 정렬(Overlay) 및 질감/노이즈 보정의 기준 데이터로 사용합니다.

[실행 방법]
  bash scripts/tools/capture_real_ref_frames.sh

[키보드 조작]
  [SPACE] : 현재 장면 저장 (cam_left.png, cam_right.png, qpos_rad/deg -> manifest.json)
  [O]     : OBSERVATION_POSE (0, -60, +40, +85, 0, 0 deg)로 부드럽게 이동 (토크 ON)
  [T]     : 토크 ON/OFF 전환 (장면 4 파지 직전 근접 자세를 손으로 잡을 때 토크 OFF)
  [Q/ESC] : 안전 종료 (토크 해제)
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime
import cv2
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACE_DIR = os.path.dirname(os.path.dirname(SCRIPT_DIR))
PROJECT_ROOT = os.path.join(WORKSPACE_DIR, "Robot_Arm_Project")

for p in [PROJECT_ROOT, os.path.join(PROJECT_ROOT, "models"), "/usr/lib/python3/dist-packages"]:
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)

from hardware.camera_interface import MultiCameraCapture
from hardware.sts3215_driver import STS3215Driver
try:
    from hardware.identify_arms import find_port_by_serial
except ImportError:
    find_port_by_serial = None

OBSERVATION_POSE_RAD = np.array(
    [0.0, np.radians(-60.0), np.radians(40.0), np.radians(85.0), 0.0, 0.0],
    dtype=np.float32,
)

GUIDED_SCENES = [
    ("01_obs_empty", "OBSERVATION_POSE empty desk (no cube)"),
    ("02_obs_cube_front", "OBSERVATION_POSE cube front-center (R~24cm, theta~0)"),
    ("03_obs_cube_side", "OBSERVATION_POSE cube side (theta~+-15 deg)"),
    ("04_pregrasp_closeup", "Pre-grasp closeup above cube ([T] torque off -> hand pose)"),
]


def clamp(val, lo, hi):
    return max(lo, min(hi, val))


def raw_to_rad(raw_val: int, zero_pos: int = 2048, direction: int = 1) -> float:
    sign = -1 if direction < 0 else 1
    return (raw_val - zero_pos) * sign * (2.0 * np.pi / 4096.0)


def rad_to_raw(rad_val: float, zero_pos: int = 2048, direction: int = 1) -> int:
    sign = -1 if direction < 0 else 1
    return int(round(float(zero_pos) + rad_val * sign * (4096.0 / (2.0 * np.pi))))


def read_positions_with_retry(driver, retries: int = 3, delay: float = 0.03):
    """6개 서보의 현재 위치를 읽고, 일부 누락 시 누락된 ID만 재시도합니다."""
    raw_pos = driver.read_positions(range(1, 7))
    for _ in range(max(0, retries - 1)):
        missing = [i for i in range(1, 7) if raw_pos.get(i) is None]
        if not missing:
            break
        time.sleep(delay)
        for sid in missing:
            raw_pos[sid] = driver.read_position(sid)
    return raw_pos


def read_qpos(driver, joints_cfg):
    raw_pos = read_positions_with_retry(driver, retries=2, delay=0.01)
    if any(raw_pos.get(i) is None for i in range(1, 7)):
        return None, raw_pos
    qpos_rad = np.zeros(6, dtype=np.float32)
    for i in range(1, 7):
        cfg = joints_cfg[f"joint_{i}"]
        zero_pos = int(cfg.get("follower_zero", 2048))
        direction = int(cfg.get("direction", 1))
        qpos_rad[i - 1] = raw_to_rad(int(raw_pos[i]), zero_pos=zero_pos, direction=direction)
    return qpos_rad, raw_pos


def move_to_obs_pose(driver, joints_cfg, duration=2.0, fps=30):
    start_pos = read_positions_with_retry(driver, retries=4, delay=0.04)
    missing = [i for i in range(1, 7) if start_pos.get(i) is None]
    if missing:
        raise RuntimeError(
            f"모터 위치 읽기 실패 (응답 없는 ID: {missing}). "
            "팔로워 로봇 12V 전원 어댑터 및 모터 데이지체인 케이블 연결을 확인하세요."
        )

    driver.set_all_torques(range(1, 7), True)
    driver.set_torque_limit(6, 0.45)
    targets = {}
    for i in range(1, 7):
        cfg = joints_cfg[f"joint_{i}"]
        zero_pos = int(cfg.get("follower_zero", 2048))
        direction = int(cfg.get("direction", 1))
        min_lim = int(cfg.get("follower_min", cfg.get("min", 0)))
        max_lim = int(cfg.get("follower_max", cfg.get("max", 4095)))
        raw_t = rad_to_raw(float(OBSERVATION_POSE_RAD[i - 1]), zero_pos=zero_pos, direction=direction)
        targets[i] = int(clamp(raw_t, min_lim, max_lim))

    steps = max(10, int(duration * fps))
    dt = duration / steps
    for step in range(1, steps + 1):
        alpha = 0.5 * (1.0 - np.cos(np.pi * (step / steps)))
        goals = {}
        for i in range(1, 7):
            p0 = start_pos[i]
            goals[i] = int(round(p0 + (targets[i] - p0) * alpha))
        driver.sync_write_positions(goals, speed=0, acc=0)
        time.sleep(dt)


def main():
    parser = argparse.ArgumentParser(description="Real-to-Sim 기준 프레임(qpos + 양안 640x480) 캡처 도구")
    parser.add_argument("--config", type=str, default=os.path.join(PROJECT_ROOT, "configs", "calibration.json"))
    parser.add_argument("--out-dir", type=str, default=os.path.join(PROJECT_ROOT, "data", "so101_active_search", "real_ref_frames"))
    parser.add_argument("--left-cam", type=int, default=2)
    parser.add_argument("--right-cam", type=int, default=0)
    parser.add_argument("--focus", type=int, default=25)
    parser.add_argument("--no-move-obs", action="store_true", help="시작 시 OBSERVATION_POSE 자동 이동 생략")
    args = parser.parse_args()

    if not os.path.exists(args.config):
        raise FileNotFoundError(f"캘리브레이션 파일이 없습니다: {args.config}")
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    raw_port = cfg.get("follower_port", "/dev/ttyACM0")
    serial_id = cfg.get("follower_serial", "")
    port = find_port_by_serial(serial_id, default_port=raw_port) if (find_port_by_serial and serial_id) else raw_port
    joints_cfg = cfg["joints"]

    os.makedirs(args.out_dir, exist_ok=True)
    manifest_path = os.path.join(args.out_dir, "manifest.json")
    records = []
    if os.path.exists(manifest_path):
        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                records = json.load(f)
        except Exception:
            records = []

    driver = STS3215Driver(port, baudrate=1000000, timeout=0.05)
    if not driver.connect():
        raise ConnectionError(f"팔로워 로봇({port}) 연결 실패")

    cap = MultiCameraCapture(
        camera_dict={"cam_left": args.left_cam, "cam_right": args.right_cam},
        width=640, height=480, fps=30,
        disable_autofocus=True,
        focus_dict={"cam_left": args.focus, "cam_right": args.focus},
    )
    cap.start()

    scene_idx = len(records)
    win_name = "SO-101 Real-to-Sim Reference Capture"

    try:
        torque_on = True
        if not args.no_move_obs:
            print(">>> OBSERVATION_POSE로 이동합니다...")
            move_to_obs_pose(driver, joints_cfg)
        else:
            driver.set_all_torques(range(1, 7), False)
            torque_on = False

        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

        print("\n" + "=" * 72)
        print(" [Real-to-Sim 기준 프레임 캡처 준비 완료]")
        print(f"  저장 경로: {args.out_dir}")
        print("  [SPACE]: 현재 장면 저장 | [O]: 관측 자세 이동 | [T]: 토크 ON/OFF | [Q/ESC]: 종료")
        print("=" * 72)

        while True:
            frames = cap.read_all()
            bgr_l = frames.get("cam_left")
            bgr_r = frames.get("cam_right")
            if bgr_l is None or bgr_r is None:
                time.sleep(0.02)
                continue

            qpos_rad, raw_pos = read_qpos(driver, joints_cfg)
            q_deg_str = (
                " ".join([f"{d:+5.1f}" for d in np.degrees(qpos_rad)])
                if qpos_rad is not None else "READ_ERR"
            )

            if scene_idx < len(GUIDED_SCENES):
                next_name, next_desc = GUIDED_SCENES[scene_idx]
            else:
                next_name = f"{scene_idx + 1:02d}_extra"
                next_desc = "Extra reference scene (e.g. empty/blackbox/gripper)"

            vis_l = cv2.resize(bgr_l, (480, 360))
            vis_r = cv2.resize(bgr_r, (480, 360))
            cv2.rectangle(vis_l, (0, 0), (480, 26), (40, 140, 40), -1)
            cv2.putText(vis_l, "LEFT EYE (/dev/video" + str(args.left_cam) + ")", (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
            cv2.rectangle(vis_r, (0, 0), (480, 26), (20, 100, 200), -1)
            cv2.putText(vis_r, "RIGHT EYE (/dev/video" + str(args.right_cam) + ")", (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

            combined = np.hstack([vis_l, vis_r])
            panel = np.zeros((76, combined.shape[1], 3), dtype=np.uint8)
            t_col = (0, 200, 0) if torque_on else (0, 140, 255)
            cv2.putText(panel, f"NEXT: [{next_name}] {next_desc}", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
            cv2.putText(panel, f"qpos(deg): [{q_deg_str}] | Torque: {'ON' if torque_on else 'OFF'}", (12, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.50, t_col, 1)
            cv2.putText(panel, "[SPACE]=Save  [O]=ObsPose  [T]=ToggleTorque  [Q/ESC]=Quit", (12, 69), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 200, 200), 1)

            cv2.imshow(win_name, np.vstack([combined, panel]))
            key = cv2.waitKey(20) & 0xFF

            if key in (ord("q"), 27):
                break
            elif key == ord("o"):
                print(">>> OBSERVATION_POSE로 이동 중...")
                move_to_obs_pose(driver, joints_cfg)
                torque_on = True
            elif key == ord("t"):
                torque_on = not torque_on
                driver.set_all_torques(range(1, 7), torque_on)
                if torque_on:
                    driver.set_torque_limit(6, 0.45)
                print(f">>> 토크 상태 변경: {'ON' if torque_on else 'OFF'}")
            elif key == 32:  # SPACE
                if qpos_rad is None:
                    print("[WARN] 관절 각도 읽기 실패 — 다시 시도해 주세요.")
                    continue
                scene_dir = os.path.join(args.out_dir, next_name)
                os.makedirs(scene_dir, exist_ok=True)
                l_path = os.path.join(scene_dir, "cam_left.png")
                r_path = os.path.join(scene_dir, "cam_right.png")
                cv2.imwrite(l_path, bgr_l)
                cv2.imwrite(r_path, bgr_r)

                rec = {
                    "name": next_name,
                    "description": next_desc,
                    "timestamp": datetime.now().isoformat(timespec="seconds"),
                    "cam_left": os.path.relpath(l_path, args.out_dir),
                    "cam_right": os.path.relpath(r_path, args.out_dir),
                    "qpos_rad": [float(x) for x in qpos_rad],
                    "qpos_deg": [float(x) for x in np.degrees(qpos_rad)],
                    "raw_pos": {str(k): int(v) for k, v in raw_pos.items()},
                    "focus": int(args.focus),
                }
                records.append(rec)
                with open(manifest_path, "w", encoding="utf-8") as f:
                    json.dump(records, f, indent=2, ensure_ascii=False)
                print(f"[SAVED] {next_name} -> {scene_dir} | qpos_deg={[round(x, 1) for x in rec['qpos_deg']]}")
                scene_idx += 1
    finally:
        cv2.destroyAllWindows()
        cap.stop()
        try:
            driver.set_all_torques(range(1, 7), False)
            driver.disconnect()
        except Exception:
            pass
        print(f">>> 종료 완료. 총 {len(records)}개 기준 장면이 {manifest_path}에 저장되었습니다.")


if __name__ == "__main__":
    main()

