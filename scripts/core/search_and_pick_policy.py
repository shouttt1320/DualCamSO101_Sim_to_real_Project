#!/usr/bin/env python3
"""
[Core Module 2] Active Search & Manipulation Policy for SO-101 Sim-to-Real
==========================================================================
환경에 종속되지 않고, 순수 시각(양안 카메라) 기반으로 다음을 수행하는 지능적 행동 정책 모듈:
1. 홈 관측 자세 확인 (큐브가 시야 내에 있으면 즉시 파지)
2. 미검출 시 광각 조망 자세로 전환하여 지평선 수평 스캔 (Active Horizon Sweep)
3. 큐브 포착 시 정면 응시 회전 및 2단계 정밀 시선 정렬 (Fine Gaze Servoing)
4. 양안 카메라 융합 기반 3D 좌표 인식 (Stereo Fusion)
5. Approach(Pre-Hover / Pre-Grasp) 독립 지터 + Pre-Hover 폐루프 시각 재정렬
6. 비대칭 조 밀림 방지 오프셋 회전(delta_pan) 및 고도 파지 -> Lift 검증
7. 파지 실패(물리 미끄러짐 또는 의도적 1차 빗나감) 시 후퇴 -> 재관측 -> 재파지 복구 -> 상자 안착
"""

import numpy as np

import omni.usd
import omni.timeline
import omni.kit.app
from pxr import UsdGeom, Gf

DT = 0.02
TARGET_GRIP_DEG = 13.0


def detect_red_cube(rgb_img, min_pixels=40):
    """RGB 이미지에서 빨간색 큐브 검출 및 중심 픽셀 좌표 (cu, cv) 반환"""
    r = rgb_img[:, :, 0].astype(int)
    g = rgb_img[:, :, 1].astype(int)
    b = rgb_img[:, :, 2].astype(int)

    # 그늘진 천 큐브 면까지 균일하게 잡기 위해 상대적 빨강 우세 조건 사용
    red_mask = (r > 85) & ((r - g) > 40) & ((r - b) > 40)
    pixel_count = int(np.sum(red_mask))

    if pixel_count >= min_pixels:
        ys, xs = np.where(red_mask)
        center_u = float(np.mean(xs))
        center_v = float(np.mean(ys))
        return True, pixel_count, center_u, center_v
    return False, pixel_count, 0.0, 0.0


def compute_cube_world_from_cam(cam_prim, cu, cv, img_w=640, img_h=480):
    """카메라 광학계 및 자세를 바탕으로 큐브 표면 중심(Z=0.015m)의 3D 월드 좌표 계산"""
    cam_mat = omni.usd.get_world_transform_matrix(cam_prim)
    p_cam = np.array(cam_mat.ExtractTranslation())

    usd_cam = UsdGeom.Camera(cam_prim)
    focal_len = float(usd_cam.GetFocalLengthAttr().Get()) if usd_cam.GetFocalLengthAttr().IsValid() else 14.0
    h_aperture = float(usd_cam.GetHorizontalApertureAttr().Get()) if usd_cam.GetHorizontalApertureAttr().IsValid() else 20.955
    v_aperture = float(usd_cam.GetVerticalApertureAttr().Get()) if usd_cam.GetVerticalApertureAttr().IsValid() else 15.2

    fx = float(img_w) * (focal_len / h_aperture)
    fy = float(img_h) * (focal_len / v_aperture)
    x_loc = (cu - (img_w / 2.0)) / fx
    y_loc = -(cv - (img_h / 2.0)) / fy
    dir_local = Gf.Vec3d(float(x_loc), float(y_loc), -1.0).GetNormalized()
    dir_world = np.array(cam_mat.TransformDir(dir_local))
    dir_world = dir_world / np.linalg.norm(dir_world)
    lam = (0.015 - p_cam[2]) / dir_world[2]
    return p_cam + lam * dir_world


def is_horizontal_pick_pose(
    q_5dof,
    max_j4_deg: float = 0.0,
    min_pitch_deg: float = -65.0,
    max_pitch_deg: float = 38.0,
) -> bool:
    """그리퍼 수평 접근/파지 자세 여부 검증 (J4 하향 꺾임 및 수직 꽂기 해 차단)."""
    j4_deg = float(np.degrees(q_5dof[3]))
    pitch_deg = float(np.degrees(q_5dof[1] + q_5dof[2] + q_5dof[3]))
    return (j4_deg <= max_j4_deg) and (min_pitch_deg <= pitch_deg <= max_pitch_deg)


class ActiveSearchPolicy:
    """능동 시각 탐색, 접근 보정(Re-Servoing), 실패 복구 재시도 및 비대칭 조 정밀 파지 정책"""

    def __init__(self, kinematics_solver):
        self.kinematics_solver = kinematics_solver
        self.timeline = omni.timeline.get_timeline_interface()
        self.pivot_xy = np.array([0.038835, 0.0], dtype=np.float32)

    async def step_joint_command(self, env, q_full_rad, step_callback=None):
        """단일 제어 스텝(50Hz) 명령 인가 및 녹화 콜백 호출"""
        app = omni.kit.app.get_app()
        if step_callback is not None:
            q_curr = env.robot_articulation.get_joint_positions()
            if q_curr is None or len(q_curr) < 6:
                q_curr_6 = np.array(q_full_rad[:6], dtype=np.float32)
            else:
                q_curr_6 = np.array(q_curr[:6], dtype=np.float32)

            img_l, img_r = env.get_rgb_frames()
            step_callback(q_curr_6, np.array(q_full_rad[:6], dtype=np.float32), img_l, img_r)

        env.apply_full_joints(q_full_rad)
        await app.next_update_async()

    async def move_joints_smoothly(self, env, target_5dof, duration_sec=1.5, grip_deg=0.0, step_callback=None):
        """코사인 S-커브 (최소 저크) 기반 궤적 보간기"""
        q_curr = env.robot_articulation.get_joint_positions()
        if q_curr is not None and len(q_curr) >= 5:
            q_start = np.array(q_curr[:5], dtype=np.float32)
        else:
            q_start = np.radians(np.array([d.GetTargetPositionAttr().Get() for d in env.joint_drives[:5]], dtype=np.float32))

        steps = max(int(duration_sec / DT), 1)
        for s in range(1, steps + 1):
            if not self.timeline.is_playing():
                return False
            alpha = 0.5 * (1.0 - np.cos(np.pi * (s / steps)))
            q_interp = q_start + alpha * (target_5dof - q_start)

            q_full = np.zeros(6, dtype=np.float32)
            q_full[:5] = q_interp
            q_full[5] = np.radians(grip_deg)

            await self.step_joint_command(env, q_full, step_callback=step_callback)
        return True

    def _estimate_cube_xy_stereo(self, env, min_pixels=40):
        """양안 카메라로 큐브 3D 좌표(XY) 추정 반환: (found, x_est, y_est, px_l, px_r)"""
        img_l, img_r = env.get_rgb_frames()
        det_l, px_l, cu_l, cv_l = detect_red_cube(img_l, min_pixels=min_pixels)
        det_r, px_r, cu_r, cv_r = detect_red_cube(img_r, min_pixels=min_pixels)
        pts = []
        if det_l:
            pts.append(compute_cube_world_from_cam(env.left_cam_prim, cu_l, cv_l))
        if det_r:
            pts.append(compute_cube_world_from_cam(env.right_cam_prim, cu_r, cv_r))
        if not pts:
            return False, 0.0, 0.0, px_l, px_r
        p_est = np.mean(pts, axis=0)
        return True, float(p_est[0]), float(p_est[1]), px_l, px_r

    def _solve_pick_ik(
        self,
        x_est,
        y_est,
        r_j=0.0,
        lat_j=0.0,
        z_j=0.0,
        d_retract=0.028,
        pg_j_r=0.0,
        pg_j_lat=0.0,
        pg_j_z=0.0,
        hover_j_r=0.0,
        hover_j_lat=0.0,
        hover_j_z=0.0,
    ):
        """접근(Pre-Hover / Pre-Grasp) 및 파지(Grasp / Lift) 관절 목표 IK 계산."""
        pivot_xy = self.pivot_xy
        rel_cube_xy = np.array([x_est, y_est], dtype=np.float32) - pivot_xy
        R_cube = float(np.linalg.norm(rel_cube_xy))
        theta_cube = float(np.arctan2(rel_cube_xy[1], rel_cube_xy[0]))

        # 최종 파지 방향 (비대칭 조 갭 중심화 + 최종 미세 편차)
        d_jaw_offset = 0.018 + lat_j
        pan_world = theta_cube - float(np.arctan2(d_jaw_offset, max(0.05, R_cube)))
        u_dir = np.array([np.cos(pan_world), np.sin(pan_world)])
        z_floor = float(np.clip(0.016 + z_j, 0.014, 0.018))

        pos_grasp = np.array([
            pivot_xy[0] + (R_cube + r_j + 0.015) * u_dir[0],
            pivot_xy[1] + (R_cube + r_j + 0.015) * u_dir[1],
            z_floor,
        ])

        # Pre-Grasp 독립 오프셋 (접근 보정 학습용)
        pan_pg = theta_cube - float(np.arctan2(0.018 + pg_j_lat, max(0.05, R_cube)))
        u_pg = np.array([np.cos(pan_pg), np.sin(pan_pg)])
        z_pg = float(np.clip(z_floor + 0.003 + pg_j_z, 0.016, 0.035))
        pos_pre_grasp = np.array([
            pivot_xy[0] + (R_cube + pg_j_r - d_retract) * u_pg[0],
            pivot_xy[1] + (R_cube + pg_j_r - d_retract) * u_pg[1],
            z_pg,
        ])

        # Pre-Hover 독립 오프셋
        pan_hv = theta_cube - float(np.arctan2(0.018 + hover_j_lat, max(0.05, R_cube)))
        u_hv = np.array([np.cos(pan_hv), np.sin(pan_hv)])
        z_hover = float(np.clip(0.095 + hover_j_z, 0.075, 0.130))
        pos_pre_hover = np.array([
            pivot_xy[0] + (R_cube + hover_j_r - d_retract) * u_hv[0],
            pivot_xy[1] + (R_cube + hover_j_r - d_retract) * u_hv[1],
            z_hover,
        ])

        ws_close_mid = np.array([-pan_world, np.radians(20.0), np.radians(85.0), np.radians(-80.0), np.radians(90.0)])
        ws_close_tight = np.array([-pan_world, np.radians(15.0), np.radians(92.0), np.radians(-84.0), np.radians(90.0)])
        ws_far = np.array([-pan_world, np.radians(55.0), np.radians(10.0), np.radians(-55.0), np.radians(90.0)])
        ws_far_stretched = np.array([-pan_world, np.radians(72.0), np.radians(-35.0), np.radians(-30.0), np.radians(90.0)])
        warm_starts = (
            [ws_close_mid, ws_close_tight, ws_far]
            if R_cube < 0.33
            else [ws_far, ws_far_stretched, ws_close_mid]
        )

        q_grasp = None
        succ_g = False
        for ws in warm_starts:
            cand, ok = self.kinematics_solver.compute_inverse_kinematics(
                "gripper_frame_link", pos_grasp, None, warm_start=ws
            )
            if ok and is_horizontal_pick_pose(cand, max_j4_deg=0.0, min_pitch_deg=-38.0, max_pitch_deg=35.0):
                q_grasp = np.array(cand, copy=True, dtype=np.float32)
                succ_g = True
                break

        if not succ_g:
            return False, None

        q_pg_cand, succ_pg_ik = self.kinematics_solver.compute_inverse_kinematics(
            "gripper_frame_link", pos_pre_grasp, None, warm_start=q_grasp
        )
        use_pg_ik = (
            succ_pg_ik
            and is_horizontal_pick_pose(q_pg_cand, max_j4_deg=0.0, min_pitch_deg=-38.0, max_pitch_deg=35.0)
            and abs(float(np.degrees(q_pg_cand[3] - q_grasp[3]))) < 35.0
        )
        if use_pg_ik:
            q_pre_grasp = np.array(q_pg_cand, copy=True, dtype=np.float32)
        else:
            q_pre_grasp = np.array(q_grasp, copy=True, dtype=np.float32)
            q_pre_grasp[1] -= np.radians(14.0)
            q_pre_grasp[2] = min(float(q_grasp[2]) + np.radians(18.0), np.radians(95.0))
            q_pre_grasp[3] = float(np.clip(float(q_grasp[3]) - np.radians(4.0), np.radians(-105.0), np.radians(-5.0)))

        # Pre-Grasp는 측면 오프셋(pg_j_lat)을 유지하고, 최종 Grasp는 정확히 pan_world 정렬
        q_pre_grasp[0] = float(-pan_pg)
        q_pre_grasp[3] -= np.radians(1.0)
        q_pre_grasp[4] = np.radians(90.0)

        q_grasp[0] = float(-pan_world)
        q_grasp[3] -= np.radians(1.0)
        q_grasp[4] = np.radians(90.0)

        # Pre-Hover는 위치 전용 IK의 수직 꺾임 해를 막기 위해 q_pre_grasp 기반 관절 오프셋(수평 보장)으로 구성
        q_pre_hover = np.array(q_pre_grasp, copy=True, dtype=np.float32)
        q_pre_hover[0] = float(-pan_hv)
        lift_deg = 25.0 + float(np.clip(hover_j_z * 220.0, -5.0, 8.0))
        r_shift_deg = float(np.clip(hover_j_r * 240.0, -6.0, 6.0))
        q_pre_hover[1] = float(q_pre_grasp[1]) - np.radians(lift_deg) + np.radians(r_shift_deg)
        q_pre_hover[2] = float(
            np.clip(float(q_pre_grasp[2]) - np.radians(r_shift_deg * 0.8), np.radians(-65.0), np.radians(95.0))
        )
        q_pre_hover[3] = float(np.clip(float(q_pre_grasp[3]), np.radians(-105.0), np.radians(-5.0)))
        q_pre_hover[4] = np.radians(90.0)

        if not (
            is_horizontal_pick_pose(q_pre_hover, max_j4_deg=0.0, min_pitch_deg=-68.0, max_pitch_deg=35.0)
            and is_horizontal_pick_pose(q_pre_grasp, max_j4_deg=0.0, min_pitch_deg=-38.0, max_pitch_deg=35.0)
            and is_horizontal_pick_pose(q_grasp, max_j4_deg=0.0, min_pitch_deg=-38.0, max_pitch_deg=35.0)
        ):
            print(
                f"  ├─ [IK REJECT] Non-horizontal pose detected "
                f"(HV J4={np.degrees(q_pre_hover[3]):+.1f}° P={np.degrees(q_pre_hover[1]+q_pre_hover[2]+q_pre_hover[3]):+.1f}°, "
                f"PG J4={np.degrees(q_pre_grasp[3]):+.1f}° P={np.degrees(q_pre_grasp[1]+q_pre_grasp[2]+q_pre_grasp[3]):+.1f}°, "
                f"GR J4={np.degrees(q_grasp[3]):+.1f}° P={np.degrees(q_grasp[1]+q_grasp[2]+q_grasp[3]):+.1f}°)"
            )
            return False, None

        q_lift = np.copy(q_grasp)
        q_lift[1] -= np.radians(35.0)
        q_lift[2] -= np.radians(15.0)
        q_lift[3] += np.radians(15.0)

        return True, {
            "q_pre_hover": q_pre_hover,
            "q_pre_grasp": q_pre_grasp,
            "q_grasp": q_grasp,
            "q_lift": q_lift,
            "theta_cube_deg": float(np.degrees(theta_cube)),
        }

    def _solve_box_place_ik(self, env):
        """TargetBox 안착 자세 IK 계산 (q_box_hover, q_box_place)."""
        box_mat = omni.usd.get_world_transform_matrix(env.box_prim)
        box_world_pos = np.array(box_mat.ExtractTranslation())
        rel_box_xy = np.array([box_world_pos[0], box_world_pos[1]]) - self.pivot_xy
        R_box = float(np.linalg.norm(rel_box_xy))
        theta_box = float(np.arctan2(rel_box_xy[1], rel_box_xy[0]))
        pan_box_world = theta_box - float(np.arctan2(0.018, R_box))
        u_box = np.array([np.cos(pan_box_world), np.sin(pan_box_world)])

        pos_box_place = np.array([
            self.pivot_xy[0] + (R_box + 0.015) * u_box[0],
            self.pivot_xy[1] + (R_box + 0.015) * u_box[1],
            float(box_world_pos[2]) + 0.115,  # 상자 벽(4.4cm) 간섭 방지
        ])
        ws_box = np.array([float(np.clip(-pan_box_world, -1.90, 1.90)), np.radians(5.0), np.radians(70.0), np.radians(-60.0), np.radians(90.0)])
        q_box_place, succ_bp = self.kinematics_solver.compute_inverse_kinematics("gripper_frame_link", pos_box_place, None, warm_start=ws_box)
        if not succ_bp:
            return False, None, None
        q_box_place = np.array(q_box_place, copy=True, dtype=np.float32)
        q_box_place[4] = np.radians(90.0)
        q_box_hover = np.copy(q_box_place)
        q_box_hover[1] -= np.radians(28.0)
        q_box_hover[2] -= np.radians(12.0)
        q_box_hover[3] += np.radians(12.0)
        return True, q_box_hover, q_box_place

    async def execute_search_and_pick(
        self,
        env,
        true_cube_x,
        true_cube_y,
        step_callback=None,
        no_cube_mode=False,
        enable_approach_jitter=True,
        max_retries=2,
        intentional_miss=False,
        return_details=False,
    ):
        """
        단일 에피소드 전체 파이프라인 실행:
        - return_details=False (기본, 하위 호환): (is_success, search_triggered, est_xy, err_mm)
        - return_details=True  (수집기 v2):        (is_success, search_triggered, est_xy, err_mm, details_dict)
        """
        app = omni.kit.app.get_app()

        step_counter = [0]

        def _wrapped_cb(q_curr_6, action_6, img_l, img_r):
            step_counter[0] += 1
            if step_callback is not None:
                step_callback(q_curr_6, action_6, img_l, img_r)

        rec_cb = _wrapped_cb if step_callback is not None else None
        details = {
            "retry_count": 0,
            "intentional_miss_used": False,
            "approach_jitter_mm": 0.0,
            "t_search_end": -1,
            "t_retry_start": -1,
            "t_final_grasp_done": -1,
            "t_place_start": -1,
        }

        def _ret(ok, srch, xy, err_mm):
            if return_details:
                return ok, srch, xy, err_mm, details
            return ok, srch, xy, err_mm

        OBSERVATION_POSE = np.array([0.0, np.radians(-60.0), np.radians(40.0), np.radians(85.0), 0.0], dtype=np.float32)
        # IK/FOV 프로브 결과 R=0.41m까지 cv=203~289px로 중앙에 안정 포착되어 기존 피치(58°) 유지
        SCAN_BASE_POSE = np.array([0.0, np.radians(-62.0), np.radians(26.0), np.radians(58.0), 0.0], dtype=np.float32)
        GAZE_PITCH = [float(SCAN_BASE_POSE[1]), float(SCAN_BASE_POSE[2]), float(SCAN_BASE_POSE[3])]

        # 실물 서보 중력 처짐/백래시 대응: 초기 관측 자세 ±1.5° 미세 지터
        obs_jitter = np.radians(np.random.uniform(-1.5, 1.5, size=5)).astype(np.float32)
        obs_jitter[4] = 0.0
        obs_pose_ep = OBSERVATION_POSE + obs_jitter
        obs_pose_ep[3] = float(np.clip(obs_pose_ep[3], np.radians(60.0), np.radians(87.0)))

        # [Phase 0] 관측 자세로 안전 전이 (복귀 구간 비녹화)
        if not await self.move_joints_smoothly(env, obs_pose_ep, duration_sec=1.2, grip_deg=0.0, step_callback=None):
            return _ret(False, False, (0.0, 0.0), 999.0)

        for _ in range(12):
            await app.next_update_async()

        # [Step 1] 현재 홈 포즈에서 큐브 검출 시도
        img_l, img_r = env.get_rgb_frames()
        det_l, px_l, cu_l, cv_l = detect_red_cube(img_l, min_pixels=40)
        det_r, px_r, cu_r, cv_r = detect_red_cube(img_r, min_pixels=40)

        search_triggered = False

        if not (det_l and det_r):
            search_triggered = True
            target_spotted = False
            theta_target_deg = 0.0

            def _spot_from_cams():
                il, ir = env.get_rgb_frames()
                dl, _, clu, clv = detect_red_cube(il, min_pixels=45)
                dr, _, cru, crv = detect_red_cube(ir, min_pixels=45)
                if not (dl or dr):
                    return False, 0.0
                pts = []
                if dl:
                    pts.append(compute_cube_world_from_cam(env.left_cam_prim, clu, clv))
                if dr:
                    pts.append(compute_cube_world_from_cam(env.right_cam_prim, cru, crv))
                p_sp = np.mean(pts, axis=0)
                return True, float(np.degrees(np.arctan2(p_sp[1], p_sp[0])))

            if det_l or det_r:
                est_pts = []
                if det_l:
                    est_pts.append(compute_cube_world_from_cam(env.left_cam_prim, cu_l, cv_l))
                if det_r:
                    est_pts.append(compute_cube_world_from_cam(env.right_cam_prim, cu_r, cv_r))
                p_spot = np.mean(est_pts, axis=0)
                theta_target_deg = float(np.degrees(np.arctan2(p_spot[1], p_spot[0])))
                target_spotted = True
            else:
                q_curr = env.robot_articulation.get_joint_positions()
                q_start = np.array(q_curr[:5], dtype=np.float32) if q_curr is not None and len(q_curr) >= 5 else obs_pose_ep.copy()
                lift_steps = 45
                for i in range(1, lift_steps + 1):
                    if not self.timeline.is_playing():
                        return _ret(False, True, (0.0, 0.0), 999.0)
                    alpha = 0.5 * (1.0 - np.cos(np.pi * (i / lift_steps)))
                    q_full = np.zeros(6, dtype=np.float32)
                    q_full[:5] = q_start + alpha * (SCAN_BASE_POSE - q_start)
                    await self.step_joint_command(env, q_full, step_callback=rec_cb)
                    spotted, th_deg = _spot_from_cams()
                    if spotted:
                        target_spotted = True
                        theta_target_deg = th_deg
                        break

                if not target_spotted:
                    sweep_angles = np.concatenate([
                        np.linspace(0.0, -65.0, 65, endpoint=False),
                        np.linspace(-65.0, 65.0, 130),
                    ])
                    for pan_deg in sweep_angles:
                        if not self.timeline.is_playing():
                            return _ret(False, True, (0.0, 0.0), 999.0)
                        q_full = np.array([np.radians(-pan_deg), GAZE_PITCH[0], GAZE_PITCH[1], GAZE_PITCH[2], 0.0, 0.0], dtype=np.float32)
                        await self.step_joint_command(env, q_full, step_callback=rec_cb)
                        spotted, th_deg = _spot_from_cams()
                        if spotted:
                            target_spotted = True
                            theta_target_deg = th_deg
                            break

                if not target_spotted:
                    if no_cube_mode:
                        await self.move_joints_smoothly(env, obs_pose_ep, duration_sec=1.2, grip_deg=0.0, step_callback=rec_cb)
                        q_hold = np.zeros(6, dtype=np.float32)
                        q_hold[:5] = obs_pose_ep
                        for _ in range(15):
                            await self.step_joint_command(env, q_hold, step_callback=rec_cb)
                        details["t_search_end"] = step_counter[0]
                        return _ret(True, True, (0.0, 0.0), 0.0)
                    print("[ERROR] 능동 탐색 중 큐브를 발견하지 못했습니다.")
                    return _ret(False, True, (0.0, 0.0), 999.0)

            q_face_target = np.array([np.radians(-theta_target_deg), GAZE_PITCH[0], GAZE_PITCH[1], GAZE_PITCH[2], 0.0], dtype=np.float32)
            if not await self.move_joints_smoothly(env, q_face_target, duration_sec=0.8, grip_deg=0.0, step_callback=rec_cb):
                return _ret(False, True, (0.0, 0.0), 999.0)

            for _ in range(10):
                await app.next_update_async()

            found_f, fx, fy, _, _ = self._estimate_cube_xy_stereo(env, min_pixels=40)
            if found_f:
                theta_fine_deg = float(np.degrees(np.arctan2(fy, fx)))
                if abs(theta_fine_deg - theta_target_deg) > 1.5:
                    q_fine = np.array([np.radians(-theta_fine_deg), GAZE_PITCH[0], GAZE_PITCH[1], GAZE_PITCH[2], 0.0], dtype=np.float32)
                    await self.move_joints_smoothly(env, q_fine, duration_sec=0.4, grip_deg=0.0, step_callback=rec_cb)
                    for _ in range(8):
                        await app.next_update_async()

        # [Step 4] 정면 응시 상태에서 양안 융합 3D 위치 인식
        found_init, x_est, y_est, px_l, px_r = self._estimate_cube_xy_stereo(env, min_pixels=40)
        if not found_init:
            print(f"  [SKIP] 정면 응시 시점 양안 큐브 미검출 (L:{px_l}px, R:{px_r}px) — 치팅 폴백 없이 에피소드 제외")
            return _ret(False, search_triggered, (0.0, 0.0), 999.0)

        details["t_search_end"] = step_counter[0]
        err_dist = float(np.hypot(x_est - true_cube_x, y_est - true_cube_y))
        print(f"  ├─ [Vision] Recog: ({x_est:.3f}, {y_est:.3f}) | True: ({true_cube_x:.3f}, {true_cube_y:.3f}) | Err: {err_dist*1000:.1f}mm | L:{px_l}px, R:{px_r}px")

        # 상자 안착 IK 사전 검증 (실패 시 불필요한 접근 생략)
        ok_box, q_box_hover, q_box_place = self._solve_box_place_ik(env)
        if not ok_box:
            print("[ERROR] TargetBox IK Solution failed!")
            return _ret(False, search_triggered, (x_est, y_est), err_dist * 1000.0)

        # [Step 5] Approach 지터 + 시각 재정렬 + 파지 실패 복구 재시도 루프
        max_attempts = 1 + max(0, int(max_retries))
        grasp_succeeded = False
        q_final_lift = None

        for attempt in range(max_attempts):
            is_retry = attempt > 0
            do_intentional_miss = bool(intentional_miss and (attempt == 0))
            dur_scale = float(np.random.uniform(0.85, 1.15))

            if enable_approach_jitter:
                hv_scale = 0.50 if is_retry else 1.0
                hover_j_r = float(np.random.uniform(-0.025, 0.025) * hv_scale)
                hover_j_lat = float(np.random.uniform(-0.025, 0.025) * hv_scale)
                hover_j_z = float(np.random.uniform(-0.015, 0.025) * hv_scale)
                pg_j_r = float(np.random.uniform(-0.015, 0.015) * hv_scale)
                pg_j_lat = float(np.random.uniform(-0.012, 0.012) * hv_scale)
                pg_j_z = float(np.random.uniform(-0.004, 0.010) * hv_scale)
                d_retract = float(np.random.uniform(0.022, 0.045)) if not is_retry else float(np.random.uniform(0.025, 0.036))
            else:
                hover_j_r = hover_j_lat = hover_j_z = 0.0
                pg_j_r = pg_j_lat = pg_j_z = 0.0
                d_retract = 0.028

            if attempt == 0:
                details["approach_jitter_mm"] = round(float(np.linalg.norm([hover_j_r, hover_j_lat, hover_j_z]) * 1000.0), 2)

            if do_intentional_miss:
                details["intentional_miss_used"] = True
                r_cur = float(np.hypot(x_est - self.pivot_xy[0], y_est - self.pivot_xy[1]))
                if (r_cur >= 0.205) and (np.random.rand() < 0.5):
                    # 거리 부족(short miss): 큐브 앞에서 명확히 헛손질 (근거리 IK 플립 방지를 위해 R_cur >= 0.205m에서만 사용)
                    g_j_r = float(np.random.uniform(-0.050, -0.038))
                    g_j_lat = float(np.random.uniform(-0.010, 0.010))
                    miss_tag = "short"
                else:
                    # 측면 편차(side miss): 좌/우로 큐브 폭 밖으로 명확히 비껴서 헛손질
                    g_j_r = float(np.random.uniform(-0.015, 0.005))
                    sign = -1.0 if np.random.rand() < 0.5 else 1.0
                    g_j_lat = float(sign * np.random.uniform(0.038, 0.048))
                    miss_tag = "side"
                g_j_z = float(np.random.uniform(-0.001, 0.002))
                print(f"  ├─ [Attempt {attempt+1}/{max_attempts}] Intentional Miss ({miss_tag}: dR={g_j_r*1000:+.1f}mm, dLat={g_j_lat*1000:+.1f}mm)")
            else:
                tight = 0.003 if is_retry else 0.0035
                g_j_r = float(np.random.uniform(-tight, tight))
                g_j_lat = float(np.random.uniform(-tight, tight))
                g_j_z = float(np.random.uniform(-0.002, 0.002))

            ok_ik, ik_res = self._solve_pick_ik(
                x_est, y_est,
                r_j=g_j_r, lat_j=g_j_lat, z_j=g_j_z,
                d_retract=d_retract,
                pg_j_r=pg_j_r, pg_j_lat=pg_j_lat, pg_j_z=pg_j_z,
                hover_j_r=hover_j_r, hover_j_lat=hover_j_lat, hover_j_z=hover_j_z,
            )
            if not ok_ik:
                print(f"[ERROR] IK Solution failed on attempt {attempt+1} for ({x_est:.3f}, {y_est:.3f})")
                return _ret(False, search_triggered, (x_est, y_est), err_dist * 1000.0)

            # 1) Jittered Pre-Hover 이동
            if not await self.move_joints_smoothly(env, ik_res["q_pre_hover"], duration_sec=1.45 * dur_scale, grip_deg=70.0, step_callback=rec_cb):
                return _ret(False, search_triggered, (x_est, y_est), err_dist * 1000.0)

            # 1.5) Pre-Hover 폐루프 시각 재정렬 (Visual Re-Servoing)
            if not do_intentional_miss:
                for _ in range(4):
                    await app.next_update_async()
                found_re, x_re, y_re, _, _ = self._estimate_cube_xy_stereo(env, min_pixels=35)
                if found_re and np.hypot(x_re - x_est, y_re - y_est) < 0.060:
                    ok_re, ik_re = self._solve_pick_ik(
                        x_re, y_re,
                        r_j=g_j_r, lat_j=g_j_lat, z_j=g_j_z,
                        d_retract=d_retract,
                        pg_j_r=pg_j_r * 0.5, pg_j_lat=pg_j_lat * 0.5, pg_j_z=pg_j_z * 0.5,
                        hover_j_r=0.0, hover_j_lat=0.0, hover_j_z=0.0,
                    )
                    if ok_re:
                        x_est, y_est = x_re, y_re
                        ik_res = ik_re

            # 2) Descending Pre-Grasp (보정된 방향으로 하강)
            if not await self.move_joints_smoothly(env, ik_res["q_pre_grasp"], duration_sec=1.15 * dur_scale, grip_deg=70.0, step_callback=rec_cb):
                return _ret(False, search_triggered, (x_est, y_est), err_dist * 1000.0)

            # 3) Sliding Grasp Depth
            if not await self.move_joints_smoothly(env, ik_res["q_grasp"], duration_sec=1.15 * dur_scale, grip_deg=70.0, step_callback=rec_cb):
                return _ret(False, search_triggered, (x_est, y_est), err_dist * 1000.0)

            # 4) Closing Gripper (13° Clamping)
            for g_deg in np.linspace(70.0, TARGET_GRIP_DEG, 60):
                if not self.timeline.is_playing():
                    return _ret(False, search_triggered, (x_est, y_est), err_dist * 1000.0)
                q_full_clamp = np.zeros(6, dtype=np.float32)
                q_full_clamp[:5] = ik_res["q_grasp"]
                q_full_clamp[5] = np.radians(g_deg)
                await self.step_joint_command(env, q_full_clamp, step_callback=rec_cb)

            for _ in range(35):
                q_full_hold = np.zeros(6, dtype=np.float32)
                q_full_hold[:5] = ik_res["q_grasp"]
                q_full_hold[5] = np.radians(TARGET_GRIP_DEG)
                await self.step_joint_command(env, q_full_hold, step_callback=rec_cb)

            # 5) Lift
            if not await self.move_joints_smoothly(env, ik_res["q_lift"], duration_sec=1.65 * dur_scale, grip_deg=TARGET_GRIP_DEG, step_callback=rec_cb):
                return _ret(False, search_triggered, (x_est, y_est), err_dist * 1000.0)

            # 5.5) Lift 직후 실제 파지 여부 검증
            c_mat = omni.usd.get_world_transform_matrix(env.cube_prim)
            cube_z = float(c_mat.ExtractTranslation()[2])
            if cube_z > 0.055:
                grasp_succeeded = True
                q_final_lift = ik_res["q_lift"]
                details["t_final_grasp_done"] = step_counter[0]
                if is_retry:
                    print(f"  ├─ [RETRY SUCCESS] Attempt {attempt+1} lifted cube (z={cube_z:.3f}m)")
                break

            print(f"  ├─ [GRASP MISS] Attempt {attempt+1}/{max_attempts} (cube_z={cube_z:.3f}m <= 0.055m)")
            if attempt >= max_retries:
                break

            # 재시도 복구: 그리퍼 개방 -> 중간 재관측 자세 후퇴 -> 재검출/국소 스캔
            if details["t_retry_start"] < 0:
                details["t_retry_start"] = step_counter[0]
            details["retry_count"] += 1

            for g_deg in np.linspace(TARGET_GRIP_DEG, 70.0, 20):
                if not self.timeline.is_playing():
                    return _ret(False, search_triggered, (x_est, y_est), err_dist * 1000.0)
                q_open = np.zeros(6, dtype=np.float32)
                q_open[:5] = ik_res["q_lift"]
                q_open[5] = np.radians(g_deg)
                await self.step_joint_command(env, q_open, step_callback=rec_cb)

            theta_prev_deg = ik_res["theta_cube_deg"]
            q_reobs = np.array([np.radians(-theta_prev_deg), GAZE_PITCH[0], GAZE_PITCH[1], GAZE_PITCH[2], 0.0], dtype=np.float32)
            if not await self.move_joints_smoothly(env, q_reobs, duration_sec=1.0, grip_deg=0.0, step_callback=rec_cb):
                return _ret(False, search_triggered, (x_est, y_est), err_dist * 1000.0)
            for _ in range(10):
                await app.next_update_async()

            # 큐브가 아직 테이블 위(그리고 상자 밖)에 있는지 확인
            in_box_now, cpos_now, _, _, _ = env.check_cube_in_box()
            if in_box_now or float(cpos_now[2]) < 0.005:
                print(f"  ├─ [RETRY ABORT] cube off-table or in box (z={float(cpos_now[2]):.3f}m, in_box={in_box_now})")
                break

            found_new, nx, ny, _, _ = self._estimate_cube_xy_stereo(env, min_pixels=40)
            if not found_new:
                # 국소 마이크로 스캔 (이전 방향 기준 ±25°)
                local_angles = np.concatenate([
                    np.linspace(theta_prev_deg, theta_prev_deg - 25.0, 26, endpoint=False),
                    np.linspace(theta_prev_deg - 25.0, theta_prev_deg + 25.0, 51),
                ])
                for ang_deg in local_angles:
                    if not self.timeline.is_playing():
                        return _ret(False, search_triggered, (x_est, y_est), err_dist * 1000.0)
                    q_sw = np.array([np.radians(-ang_deg), GAZE_PITCH[0], GAZE_PITCH[1], GAZE_PITCH[2], 0.0, 0.0], dtype=np.float32)
                    await self.step_joint_command(env, q_sw, step_callback=rec_cb)
                    fn, fx2, fy2, _, _ = self._estimate_cube_xy_stereo(env, min_pixels=45)
                    if fn:
                        found_new, nx, ny = True, fx2, fy2
                        theta_prev_deg = float(ang_deg)
                        break

            if not found_new:
                print("  ├─ [RETRY ABORT] 재관측/국소 스캔에서 큐브 재검출 실패")
                break

            # Fine Gaze 정렬
            theta_new_deg = float(np.degrees(np.arctan2(ny, nx)))
            if abs(theta_new_deg - theta_prev_deg) > 2.0:
                q_fine_r = np.array([np.radians(-theta_new_deg), GAZE_PITCH[0], GAZE_PITCH[1], GAZE_PITCH[2], 0.0], dtype=np.float32)
                await self.move_joints_smoothly(env, q_fine_r, duration_sec=0.45, grip_deg=0.0, step_callback=rec_cb)
                for _ in range(8):
                    await app.next_update_async()
                fn2, nx2, ny2, _, _ = self._estimate_cube_xy_stereo(env, min_pixels=40)
                if fn2:
                    nx, ny = nx2, ny2

            x_est, y_est = nx, ny
            print(f"  ├─ [RETRY RE-DETECT] New Est: ({x_est:.3f}, {y_est:.3f}) -> Re-attempting grasp")

        if not grasp_succeeded:
            return _ret(False, search_triggered, (x_est, y_est), err_dist * 1000.0)

        # 6) Transport over Box
        if not await self.move_joints_smoothly(env, q_box_hover, duration_sec=1.8, grip_deg=TARGET_GRIP_DEG, step_callback=rec_cb):
            return _ret(False, search_triggered, (x_est, y_est), err_dist * 1000.0)

        # 7) Lower into Box
        if not await self.move_joints_smoothly(env, q_box_place, duration_sec=1.2, grip_deg=TARGET_GRIP_DEG, step_callback=rec_cb):
            return _ret(False, search_triggered, (x_est, y_est), err_dist * 1000.0)

        # 8) Releasing Gripper into TargetBox (70° 완전 개방)
        details["t_place_start"] = step_counter[0]
        for g_deg in np.linspace(TARGET_GRIP_DEG, 70.0, 40):
            if not self.timeline.is_playing():
                return _ret(False, search_triggered, (x_est, y_est), err_dist * 1000.0)
            q_full_box = np.zeros(6, dtype=np.float32)
            q_full_box[:5] = q_box_place
            q_full_box[5] = np.radians(g_deg)
            await self.step_joint_command(env, q_full_box, step_callback=rec_cb)

        for _ in range(35):
            await app.next_update_async()

        # 9) Retract Lift
        if not await self.move_joints_smoothly(env, q_box_hover, duration_sec=1.2, grip_deg=70.0, step_callback=rec_cb):
            return _ret(False, search_triggered, (x_est, y_est), err_dist * 1000.0)

        q_box_clear = np.copy(q_box_hover)
        q_box_clear[1] -= np.radians(16.0)
        q_box_clear[2] -= np.radians(10.0)
        if not await self.move_joints_smoothly(env, q_box_clear, duration_sec=0.8, grip_deg=20.0, step_callback=rec_cb):
            return _ret(False, search_triggered, (x_est, y_est), err_dist * 1000.0)

        # 10) Return to Home
        if not await self.move_joints_smoothly(env, OBSERVATION_POSE, duration_sec=1.5, grip_deg=0.0, step_callback=rec_cb):
            return _ret(False, search_triggered, (x_est, y_est), err_dist * 1000.0)

        for _ in range(15):
            await app.next_update_async()

        in_box, cube_pos, box_pos, dx, dy = env.check_cube_in_box()
        if not in_box:
            print(f"  ├─ [DEBUG Placement] in_box={in_box}, dx={dx*100:.1f}cm, dy={dy*100:.1f}cm, cube_pos=({cube_pos[0]:.3f}, {cube_pos[1]:.3f}, {cube_pos[2]:.3f})")
        return _ret(in_box, search_triggered, (x_est, y_est), err_dist * 1000.0)
