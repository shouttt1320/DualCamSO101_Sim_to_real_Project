#!/usr/bin/env python3
"""
[Core Module 0] Environment Presets & Configuration Registry
=============================================================
순수 파이썬 딕셔너리로 환경 프리셋(USD 경로, 주요 Prim 경로 등)과
Stage 1 실물-시뮬 카메라 정렬 파라미터(`REAL_CAMERA_CALIBRATION`)를 정의합니다.
Omniverse 의존성이 없어 SimulationApp 시작 전 ArgumentParser 단계에서도 안전하게 import 가능합니다.
"""

import os

WORKSPACE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ENV_REGISTRY = {
    "default_clean": {
        "usd_path": os.path.join(WORKSPACE_DIR, "dual_cam_so101_redcube.usd"),
        "robot_prim": "/World/so101_dual_cam/Geometry/base_link",
        "cube_prim": "/World/RedCube",
        "box_prim": "/World/TargetBox",
        "left_cam": "/World/so101_dual_cam/Geometry/base_link/shoulder_link/upper_arm_link/lower_arm_link/wrist_link/camera_left_optical_frame/left_camera",
        "right_cam": "/World/so101_dual_cam/Geometry/base_link/shoulder_link/upper_arm_link/lower_arm_link/wrist_link/camera_right_optical_frame/right_camera",
        "randomize": False,
        "description": "기본 단색 테이블 및 표준 조명 환경",
    },
    "domain_rand": {
        "usd_path": os.path.join(WORKSPACE_DIR, "dual_cam_so101_redcube.usd"),
        "robot_prim": "/World/so101_dual_cam/Geometry/base_link",
        "cube_prim": "/World/RedCube",
        "box_prim": "/World/TargetBox",
        "left_cam": "/World/so101_dual_cam/Geometry/base_link/shoulder_link/upper_arm_link/lower_arm_link/wrist_link/camera_left_optical_frame/left_camera",
        "right_cam": "/World/so101_dual_cam/Geometry/base_link/shoulder_link/upper_arm_link/lower_arm_link/wrist_link/camera_right_optical_frame/right_camera",
        "randomize": True,
        "description": "Sim-to-Real 도메인 랜덤화 (바닥·큐브·조명·방해물·카메라 지터)",
    },
    "wood_floor_test": {
        "usd_path": os.path.join(WORKSPACE_DIR, "dual_cam_so101_redcube.usd"),
        "robot_prim": "/World/so101_dual_cam/Geometry/base_link",
        "cube_prim": "/World/RedCube",
        "box_prim": "/World/TargetBox",
        "left_cam": "/World/so101_dual_cam/Geometry/base_link/shoulder_link/upper_arm_link/lower_arm_link/wrist_link/camera_left_optical_frame/left_camera",
        "right_cam": "/World/so101_dual_cam/Geometry/base_link/shoulder_link/upper_arm_link/lower_arm_link/wrist_link/camera_right_optical_frame/right_camera",
        "randomize": False,
        "ckpt_env": "domain_rand",
        "table_texture": os.path.join(WORKSPACE_DIR, "assets", "textures", "floor_texture2.png"),
        "arm_color_rgb": (0.03, 0.14, 0.62),
        "description": "신규 우드 바닥(floor_texture2) + 진한 파란색 로봇팔 OOD 테스트 환경",
    },
    "real_wall_twin": {
        "usd_path": os.path.join(WORKSPACE_DIR, "dual_cam_so101_redcube.usd"),
        "robot_prim": "/World/so101_dual_cam/Geometry/base_link",
        "cube_prim": "/World/RedCube",
        "box_prim": "/World/TargetBox",
        "left_cam": "/World/so101_dual_cam/Geometry/base_link/shoulder_link/upper_arm_link/lower_arm_link/wrist_link/camera_left_optical_frame/left_camera",
        "right_cam": "/World/so101_dual_cam/Geometry/base_link/shoulder_link/upper_arm_link/lower_arm_link/wrist_link/camera_right_optical_frame/right_camera",
        "randomize": True,
        "room_mode": "real_wall_twin",
        "box_pos": (0.130, 0.205, 0.0),
        "table_safe_x": (0.160, 0.415),
        "table_safe_y": (-0.215, 0.215),
        "box_exclusion_dist": 0.145,
        "description": "실물 벽면+접이식 아이보리 테이블(54.5x54.5x22.5cm)+좌측 검은상자(blackbox)+천큐브(realred1~6) Digital Twin",
    },
    "real_wall_twin_aligned": {
        "usd_path": os.path.join(WORKSPACE_DIR, "dual_cam_so101_redcube.usd"),
        "robot_prim": "/World/so101_dual_cam/Geometry/base_link",
        "cube_prim": "/World/RedCube",
        "box_prim": "/World/TargetBox",
        "left_cam": "/World/so101_dual_cam/Geometry/base_link/shoulder_link/upper_arm_link/lower_arm_link/wrist_link/camera_left_optical_frame/left_camera",
        "right_cam": "/World/so101_dual_cam/Geometry/base_link/shoulder_link/upper_arm_link/lower_arm_link/wrist_link/camera_right_optical_frame/right_camera",
        "randomize": True,
        "room_mode": "real_wall_twin",
        "box_pos": (0.130, 0.255, 0.0),
        "table_safe_x": (0.160, 0.425),
        "table_safe_y": (-0.230, 0.230),
        "r_max_collect": 0.400,
        "box_exclusion_dist": 0.145,
        "description": "Stage 1 실물-시뮬 카메라 정렬 파라미터가 적용된 Real Wall Digital Twin (상자 투하 좌측 +5cm)",
    },
    "ood_bg_test": {
        "usd_path": os.path.join(WORKSPACE_DIR, "dual_cam_so101_redcube.usd"),
        "robot_prim": "/World/so101_dual_cam/Geometry/base_link",
        "cube_prim": "/World/RedCube",
        "box_prim": "/World/TargetBox",
        "left_cam": "/World/so101_dual_cam/Geometry/base_link/shoulder_link/upper_arm_link/lower_arm_link/wrist_link/camera_left_optical_frame/left_camera",
        "right_cam": "/World/so101_dual_cam/Geometry/base_link/shoulder_link/upper_arm_link/lower_arm_link/wrist_link/camera_right_optical_frame/right_camera",
        "randomize": False,
        "room_mode": "ood_bg_test",
        "box_pos": (0.130, 0.255, 0.0),
        "table_safe_x": (0.160, 0.415),
        "table_safe_y": (-0.215, 0.215),
        "box_exclusion_dist": 0.145,
        "description": "배경 과적합 검증용 결정적 OOD 배경 환경 (월넛 우드 테이블·블루 플라스터 벽·콘크리트 바닥·웜 사선 조명·틸 박스·비적색 소품, 기하/카메라/큐브 동일)",
    },
    # 추후 신규 환경 추가 시 여기에 프리셋 추가:
    # "wood_table": {
    #     "usd_path": os.path.join(WORKSPACE_DIR, "envs/so101_wood_table.usd"),
    #     ...
    # },
}

# Stage 1 Real-to-Sim 50% 오버레이 정렬로 확정된 실물 양안 카메라 파라미터
# (focalLength [mm], local Translate [m], local RotateXYZ [deg])
REAL_CAMERA_CALIBRATION = {
    "left": {
        "focal_length": 17.01,
        "translate": (-0.024915, 0.014213, 0.054261),
        "rotate_xyz": (166.033, 8.774, -88.934),
    },
    "right": {
        "focal_length": 16.25,
        "translate": (-0.012812, 0.001613, 0.057257),
        "rotate_xyz": (168.912, 8.769, -88.863),
    },
}


