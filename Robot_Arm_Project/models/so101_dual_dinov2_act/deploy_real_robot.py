"""SO-101 양안(Dual Eyes) DINOv2 ACT 실시간 자율 추론 및 로봇 배포 스크립트."""

import argparse
from collections import deque
import csv
from dataclasses import dataclass, field
import json
import os
import pickle
import signal
import sys
import time
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
import torch
import torchvision.transforms as transforms

try:
    from hardware.camera_interface import MultiCameraCapture
    from hardware.sts3215_driver import STS3215Driver
    from hardware.identify_arms import find_port_by_serial
except ImportError:
    try:
        from camera_interface import MultiCameraCapture
        from sts3215_driver import STS3215Driver
        from identify_arms import find_port_by_serial
    except ImportError:
        find_port_by_serial = None

from so101_dual_dinov2_act.config import (
    BACKBONE,
    CAMERA_FPS,
    CAMERA_NAMES,
    CHUNK_SIZE,
    CKPT_DIR,
    CONTROL_FPS,
    DEC_LAYERS,
    DIM_FEEDFORWARD,
    ENC_LAYERS,
    FIXED_FOCUS_VALUE,
    HIDDEN_DIM,
    IMAGE_SIZE,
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


def clamp(val, min_val, max_val):
    return max(min_val, min(max_val, val))


def raw_to_rad(raw_val: int, zero_pos: int = 2048, direction: int = 1) -> float:
    dir_sign = -1 if direction < 0 else 1
    return (raw_val - zero_pos) * dir_sign * (2.0 * np.pi / 4096.0)


def rad_to_raw(rad_val: float, zero_pos: int = 2048, direction: int = 1) -> int:
    dir_sign = -1 if direction < 0 else 1
    return int(round(float(zero_pos) + rad_val * dir_sign * (4096.0 / (2.0 * np.pi))))


def compute_hsv_cube_state(bgr: Optional[np.ndarray], min_pixels: int = 40) -> np.ndarray:
    """단일 BGR 프레임에서 HSV 빨간 큐브 [p_vis, u, v, area] 추출."""
    if bgr is None or bgr.size == 0:
        return np.zeros(4, dtype=np.float32)
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    m1 = cv2.inRange(hsv, np.array([0, 90, 50]), np.array([12, 255, 255]))
    m2 = cv2.inRange(hsv, np.array([165, 90, 50]), np.array([180, 255, 255]))
    mask = cv2.bitwise_or(m1, m2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    ys, xs = np.nonzero(mask)
    if len(xs) < min_pixels:
        return np.zeros(4, dtype=np.float32)
    u = float(np.clip((float(xs.mean()) / float(w)) * 2.0 - 1.0, -1.0, 1.0))
    v = float(np.clip((float(ys.mean()) / float(h)) * 2.0 - 1.0, -1.0, 1.0))
    mask_bool = mask > 0
    if (h % 15) == 0 and (w % 20) == 0:
        pgrid = mask_bool.reshape(15, h // 15, 20, w // 20).mean(axis=(1, 3))
        area = float((pgrid >= (3.0 / 196.0)).mean())
    else:
        area = float(mask_bool.mean())
    return np.array([1.0, u, v, area], dtype=np.float32)


OBSERVATION_POSE_RAD = np.array(
    [0.0, np.radians(-60.0), np.radians(40.0), np.radians(85.0), 0.0, 0.0],
    dtype=np.float32,
)

DEFAULT_TORQUE_LIMITS: Dict[int, float] = {
    1: 0.60,
    2: 0.70,
    3: 0.70,
    4: 0.60,
    5: 0.55,
    6: 0.45,
}
ARM_JOINT_IDS = (1, 2, 3, 4, 5)


def _rot_x(a: float) -> np.ndarray:
    c, s = float(np.cos(a)), float(np.sin(a))
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rot_y(a: float) -> np.ndarray:
    c, s = float(np.cos(a)), float(np.sin(a))
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rot_z(a: float) -> np.ndarray:
    c, s = float(np.cos(a)), float(np.sin(a))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _urdf_tf(xyz, rpy) -> np.ndarray:
    t = np.eye(4, dtype=np.float64)
    t[:3, :3] = _rot_z(rpy[2]) @ _rot_y(rpy[1]) @ _rot_x(rpy[0])
    t[:3, 3] = np.array(xyz, dtype=np.float64)
    return t


# Verified against so101_dual_cam.urdf (shoulder_lift -> elbow_flex -> wrist_flex)
_URDF_T2 = _urdf_tf([-0.0303992, -0.0182778, -0.0542], [-np.pi / 2.0, -np.pi / 2.0, 0.0])
_URDF_T3 = _urdf_tf([-0.11257, -0.028, 0.0], [0.0, 0.0, np.pi / 2.0])
_URDF_P4 = np.array([-0.1349, 0.0052, 0.0, 1.0], dtype=np.float64)


def compute_wrist_z_up(q2_rad: float, q3_rad: float) -> float:
    """SO-101 URDF 기구학 기준 J4(wrist_flex) 원점의 상대 상향 높이(+Z up, m)."""
    r2 = np.eye(4, dtype=np.float64)
    r2[:3, :3] = _rot_z(q2_rad)
    r3 = np.eye(4, dtype=np.float64)
    r3[:3, :3] = _rot_z(q3_rad)
    p = _URDF_T2 @ r2 @ _URDF_T3 @ r3 @ _URDF_P4
    return float(0.0624 - p[2])


def get_safe_gripper_bounds(joints_cfg: Dict, gripper_cfg: Dict) -> Tuple[int, int]:
    """gripper.open/close와 joint_6 follower_min/max 교집합 클램프 범위 반환 (L5)."""
    f_open = int(gripper_cfg["follower_open"])
    f_close = int(gripper_cfg["follower_close"])
    g_lo, g_hi = min(f_open, f_close), max(f_open, f_close)

    j6_cfg = joints_cfg.get("joint_6", {})
    j_lo = int(j6_cfg.get("follower_min", j6_cfg.get("min", 0)))
    j_hi = int(j6_cfg.get("follower_max", j6_cfg.get("max", 4095)))

    lo = max(g_lo, j_lo)
    hi = min(g_hi, j_hi)
    if lo <= hi:
        return lo, hi
    return g_lo, g_hi


def sanitize_statuses(
    statuses: Dict[int, Optional[Dict]],
    joints_cfg: Dict,
    gripper_cfg: Dict,
    margin_ticks: int = 150,
    warned_joints: Optional[set] = None,
) -> Dict[int, Optional[Dict]]:
    """손상/범위초과 위치 응답을 None으로 격리해 오동작·급발진 방지 (L2)."""
    cleaned: Dict[int, Optional[Dict]] = {}
    for i in range(1, 7):
        st = statuses.get(i)
        if st is None or st.get("position") is None:
            cleaned[i] = None
            continue
        pos = int(st["position"])
        if i in ARM_JOINT_IDS:
            cfg = joints_cfg[f"joint_{i}"]
            min_lim = int(cfg.get("follower_min", cfg.get("min", 0)))
            max_lim = int(cfg.get("follower_max", cfg.get("max", 4095)))
        else:
            j6_cfg = joints_cfg.get("joint_6", {})
            g_lo, g_hi = get_safe_gripper_bounds(joints_cfg, gripper_cfg)
            min_lim = min(g_lo, int(j6_cfg.get("follower_min", g_lo)))
            max_lim = max(g_hi, int(j6_cfg.get("follower_max", g_hi)))

        if pos < 0 or pos > 4095 or pos < (min_lim - margin_ticks) or pos > (max_lim + margin_ticks):
            if warned_joints is None or i not in warned_joints:
                print(
                    f"\n⚠️  [비정상 위치 응답 격리] J{i} pos={pos} (허용={min_lim - margin_ticks}~{max_lim + margin_ticks}) → 이번 스텝 무효 처리"
                )
                if warned_joints is not None:
                    warned_joints.add(i)
            cleaned[i] = None
        else:
            cleaned[i] = st
    return cleaned


class TemporalEnsembler:
    """메모리 O(chunk) 고정 링버퍼 기반 Temporal Aggregation (H1)."""

    def __init__(self, effective_chunk: int, m: float = TEMPORAL_AGG_M):
        self.effective_chunk = max(1, int(effective_chunk))
        self.weights = torch.from_numpy(np.exp(-float(m) * np.arange(self.effective_chunk))).float()
        self.history: deque = deque(maxlen=self.effective_chunk)

    def reset(self) -> None:
        self.history.clear()

    def update(self, t: int, action_chunk: Optional[torch.Tensor] = None) -> np.ndarray:
        if action_chunk is not None:
            chunk_cpu = action_chunk[: self.effective_chunk].detach().cpu().clone()
            self.history.append((int(t), chunk_cpu))
        candidates = []
        offsets = []
        for t_issue, chunk in self.history:
            offset = int(t) - t_issue
            if 0 <= offset < chunk.shape[0]:
                candidates.append(chunk[offset])
                offsets.append(offset)
        stacked = torch.stack(candidates, dim=0)
        w = self.weights[torch.tensor(offsets, dtype=torch.long)]
        w = w / w.sum()
        return (stacked * w.unsqueeze(-1)).sum(dim=0).numpy()


@dataclass
class SafetyConfig:
    """실물 SO-101 모터 과부하·걸림 방지 안전장치 설정."""

    enabled: bool = True
    torque_limits: Dict[int, float] = field(default_factory=lambda: dict(DEFAULT_TORQUE_LIMITS))
    arm_speed: int = 1600
    arm_acc: int = 50
    max_lead_deg: float = 8.0
    max_load_pct: float = 65.0
    overload_cap_ratio: float = 0.88
    max_current_ma: float = 1400.0
    overload_time_s: float = 0.15
    overload_min_frames: int = 2
    max_follow_err_deg: float = 6.0
    stall_speed_thresh: int = 40
    stall_min_load_pct: float = 25.0
    stall_time_s: float = 0.20
    stall_min_frames: int = 2
    max_temp_c: int = 65
    over_temp_time_s: float = 0.20
    over_temp_min_frames: int = 3
    comm_fail_time_s: float = 0.15
    comm_fail_min_frames: int = 3
    voltage_sag_ratio: float = 0.78
    min_voltage_v: float = 4.5
    retract_j2_deg: float = 7.0
    retract_j3_deg: float = 0.0
    retract_torque_limit: float = 0.50


class SafetyMonitor:
    """실시간 서보 telemetry 기반 과부하·스톨·과열·전압강하·통신두절·하드웨어 오류 감시기."""

    ARM_FATAL_HW_MASK = 0x2F     # 전압(0x01)/센서(0x02)/과열(0x04)/과전류(0x08)/과부하(0x20), 각도비트(0x10) 제외
    GRIPPER_FATAL_HW_MASK = 0x07 # 전압/센서/과열만 즉시 차단

    def __init__(self, cfg: SafetyConfig):
        self.cfg = cfg
        self.reset()

    def reset(self):
        self.overload_streaks: Dict[int, int] = {i: 0 for i in ARM_JOINT_IDS}
        self.overload_time_s: Dict[int, float] = {i: 0.0 for i in ARM_JOINT_IDS}
        self.stall_streaks: Dict[int, int] = {i: 0 for i in ARM_JOINT_IDS}
        self.stall_time_s: Dict[int, float] = {i: 0.0 for i in ARM_JOINT_IDS}
        self.comm_fail_streaks: Dict[int, int] = {i: 0 for i in range(1, 7)}
        self.comm_fail_time_s: Dict[int, float] = {i: 0.0 for i in range(1, 7)}
        self.voltage_sag_frames: Dict[int, int] = {i: 0 for i in range(1, 7)}
        self.voltage_sag_time_s: Dict[int, float] = {i: 0.0 for i in range(1, 7)}
        self.over_temp_frames: Dict[int, int] = {i: 0 for i in range(1, 7)}
        self.over_temp_time_s: Dict[int, float] = {i: 0.0 for i in range(1, 7)}
        self._warned_angle_limit: set = set()
        self.tripped: bool = False
        self.trip_info: Optional[Dict] = None

    def effective_load_threshold(
        self,
        joint_id: int,
        active_limits: Optional[Dict[int, float]] = None,
    ) -> float:
        """관절별 토크 상한에 비례한 실효 부하 임계치 [%] 반환 (C1 해결)."""
        limits = active_limits if active_limits is not None else self.cfg.torque_limits
        cap = float(limits.get(joint_id, 1.0))
        rel_thr = max(20.0, cap * 100.0 * float(self.cfg.overload_cap_ratio))
        return min(float(self.cfg.max_load_pct), rel_thr)

    def effective_follow_err_deg(self) -> float:
        """Anti-Windup max_lead_deg와 자동 연동된 스톨 판정 각도 [deg] 반환 (H4 해결)."""
        if self.cfg.max_lead_deg > 0:
            return min(float(self.cfg.max_follow_err_deg), max(2.0, float(self.cfg.max_lead_deg) * 0.75))
        return float(self.cfg.max_follow_err_deg)

    @staticmethod
    def _is_pushing_down(
        joint: int,
        statuses: Dict[int, Optional[Dict]],
        prev_sent_raw: Dict[int, int],
        joints_cfg: Dict,
    ) -> bool:
        """URDF 순기구학(FK) 기반 팔 전체 하강(-Z up) 가압 여부 판정 (M1 해결)."""
        if joint not in (2, 3, 4):
            return False

        act_rad: Dict[int, float] = {}
        sent_rad: Dict[int, float] = {}
        for j in (2, 3):
            st_j = statuses.get(j)
            act_raw_j = st_j.get("position") if (st_j is not None and st_j.get("position") is not None) else prev_sent_raw.get(j)
            sent_raw_j = prev_sent_raw.get(j, act_raw_j)
            if act_raw_j is None or sent_raw_j is None:
                return False
            cfg_j = joints_cfg[f"joint_{j}"]
            zp = int(cfg_j.get("follower_zero", 2048))
            dr = int(cfg_j.get("direction", 1))
            act_rad[j] = raw_to_rad(int(act_raw_j), zero_pos=zp, direction=dr)
            sent_rad[j] = raw_to_rad(int(sent_raw_j), zero_pos=zp, direction=dr)

        z_sent = compute_wrist_z_up(sent_rad[2], sent_rad[3])
        z_act = compute_wrist_z_up(act_rad[2], act_rad[3])
        return bool((z_sent < z_act - 0.002) or (sent_rad[2] > act_rad[2] + float(np.radians(0.5))))

    def _trip(
        self,
        trip_type: str,
        joint: int,
        message: str,
        statuses: Dict[int, Optional[Dict]],
        prev_sent_raw: Dict[int, int],
        joints_cfg: Dict,
        follow_err_deg: float = 0.0,
    ) -> Dict:
        st = statuses.get(joint)
        self.tripped = True
        self.trip_info = {
            "type": trip_type,
            "joint": joint,
            "message": message,
            "load_pct": float(st.get("load_pct", 0.0)) if st else 0.0,
            "current_ma": float(st.get("current_ma", 0.0)) if st else 0.0,
            "follow_err_deg": float(follow_err_deg),
            "temperature": int(st.get("temperature", 0)) if st else 0,
            "hw_status": int(st.get("hw_status", 0)) if st else 0,
            "pushing_down": self._is_pushing_down(joint, statuses, prev_sent_raw, joints_cfg),
        }
        return self.trip_info

    def check(
        self,
        statuses: Dict[int, Optional[Dict]],
        prev_sent_raw: Dict[int, int],
        joints_cfg: Dict,
        dt_sec: float = 1.0 / 30.0,
        baseline_voltage: Optional[float] = None,
    ) -> Optional[Dict]:
        """매 제어 스텝 상태를 점검하고 안전 이상 시 trip 정보 딕셔너리 반환."""
        if not self.cfg.enabled:
            return None

        step_dt = min(max(float(dt_sec), 0.001), 0.15)
        eff_follow_thr = self.effective_follow_err_deg()

        for i in range(1, 7):
            st = statuses.get(i)
            if st is None:
                self.comm_fail_streaks[i] += 1
                self.comm_fail_time_s[i] += step_dt
                if (
                    self.comm_fail_streaks[i] >= self.cfg.comm_fail_min_frames
                    and self.comm_fail_time_s[i] >= self.cfg.comm_fail_time_s
                ):
                    return self._trip(
                        "COMM_LOST",
                        i,
                        f"J{i} 통신 응답 없음 ({self.comm_fail_streaks[i]}프레임/{self.comm_fail_time_s[i]:.2f}s 연속)",
                        statuses,
                        prev_sent_raw,
                        joints_cfg,
                    )
                continue

            self.comm_fail_streaks[i] = 0
            self.comm_fail_time_s[i] = 0.0
            hw_status = int(st.get("hw_status", 0))
            temp = int(st.get("temperature", 0))
            volt = float(st.get("voltage", 0.0))
            load_pct = float(st.get("load_pct", abs(float(st.get("load", 0))) / 10.0))
            current_ma = float(st.get("current_ma", 0.0))
            actual_raw = int(st["position"])
            speed_mag = abs(float(st.get("speed", 0)))
            follow_err_deg = (
                abs(int(prev_sent_raw[i]) - actual_raw) * 360.0 / 4096.0
                if prev_sent_raw.get(i) is not None
                else 0.0
            )

            # L6: 팔 관절 각도 한계 비트(0x10)만 단독 설정 시 경고만 출력, 치명 비트(0x2F)만 즉시 트립
            if i in ARM_JOINT_IDS:
                if hw_status == 0x10 and i not in self._warned_angle_limit:
                    print(f"\n⚠️  [경고] J{i} EEPROM 각도 한계 비트(0x10) 감지 (치명 오류 아님)")
                    self._warned_angle_limit.add(i)
                hw_bad = (hw_status & self.ARM_FATAL_HW_MASK) != 0
            else:
                hw_bad = (hw_status & self.GRIPPER_FATAL_HW_MASK) != 0

            if hw_bad:
                return self._trip(
                    "HW_ERROR",
                    i,
                    f"J{i} 서보 하드웨어 오류 (hw_status=0x{hw_status:02X})",
                    statuses,
                    prev_sent_raw,
                    joints_cfg,
                    follow_err_deg,
                )

            if temp >= self.cfg.max_temp_c:
                self.over_temp_frames[i] += 1
                self.over_temp_time_s[i] += step_dt
                if (
                    self.over_temp_frames[i] >= self.cfg.over_temp_min_frames
                    and self.over_temp_time_s[i] >= self.cfg.over_temp_time_s
                ):
                    return self._trip(
                        "OVER_TEMP",
                        i,
                        f"J{i} 과열 감지 ({temp}°C >= {self.cfg.max_temp_c}°C, {self.over_temp_frames[i]}프레임/{self.over_temp_time_s[i]:.2f}s 연속)",
                        statuses,
                        prev_sent_raw,
                        joints_cfg,
                        follow_err_deg,
                    )
            else:
                self.over_temp_frames[i] = 0
                self.over_temp_time_s[i] = 0.0

            # 브라운아웃/전원 강하 감시 (H2)
            sag_hit = volt > 0.0 and (
                volt < self.cfg.min_voltage_v
                or (baseline_voltage is not None and baseline_voltage > 0.0 and volt < baseline_voltage * self.cfg.voltage_sag_ratio)
            )
            if sag_hit:
                self.voltage_sag_frames[i] += 1
                self.voltage_sag_time_s[i] += step_dt
                if self.voltage_sag_frames[i] >= 2 and self.voltage_sag_time_s[i] >= 0.08:
                    return self._trip(
                        "VOLTAGE_SAG",
                        i,
                        f"J{i} 전원 전압 급감 감지 ({volt:.1f}V, 기준={baseline_voltage or 0.0:.1f}V)",
                        statuses,
                        prev_sent_raw,
                        joints_cfg,
                        follow_err_deg,
                    )
            else:
                self.voltage_sag_frames[i] = 0
                self.voltage_sag_time_s[i] = 0.0

            if i in ARM_JOINT_IDS:
                eff_load_thr = self.effective_load_threshold(i)
                if load_pct >= eff_load_thr or current_ma >= self.cfg.max_current_ma:
                    self.overload_streaks[i] += 1
                    self.overload_time_s[i] += step_dt
                else:
                    self.overload_streaks[i] = 0
                    self.overload_time_s[i] = 0.0

                if (
                    self.overload_streaks[i] >= self.cfg.overload_min_frames
                    and self.overload_time_s[i] >= self.cfg.overload_time_s
                ):
                    return self._trip(
                        "OVERLOAD",
                        i,
                        f"J{i} 과부하 지속 ({self.overload_streaks[i]}프레임/{self.overload_time_s[i]:.2f}s | "
                        f"load={load_pct:.1f}% >= {eff_load_thr:.1f}%, I={current_ma:.0f}mA)",
                        statuses,
                        prev_sent_raw,
                        joints_cfg,
                        follow_err_deg,
                    )

                if prev_sent_raw.get(i) is not None:
                    is_stalled = (speed_mag <= self.cfg.stall_speed_thresh) and (
                        (follow_err_deg >= eff_follow_thr and load_pct >= self.cfg.stall_min_load_pct)
                        or (follow_err_deg >= eff_follow_thr * 1.5)
                    )
                    if is_stalled:
                        self.stall_streaks[i] += 1
                        self.stall_time_s[i] += step_dt
                    else:
                        self.stall_streaks[i] = 0
                        self.stall_time_s[i] = 0.0

                    if (
                        self.stall_streaks[i] >= self.cfg.stall_min_frames
                        and self.stall_time_s[i] >= self.cfg.stall_time_s
                    ):
                        return self._trip(
                            "STALL",
                            i,
                            f"J{i} 물리적 걸림/스톨 ({self.stall_streaks[i]}프레임/{self.stall_time_s[i]:.2f}s | "
                            f"err={follow_err_deg:.1f}deg >= {eff_follow_thr:.1f}deg, spd={speed_mag:.0f}, load={load_pct:.1f}%)",
                            statuses,
                            prev_sent_raw,
                            joints_cfg,
                            follow_err_deg,
                        )

        return None


def apply_action_safety_clamps(
    follower_goals: Dict[int, int],
    actual_raw: Dict[int, Optional[int]],
    last_sent_raw: Dict[int, int],
    joints_cfg: Dict,
    gripper_cfg: Dict,
    max_step_deg: float,
    max_lead_deg: float,
) -> Dict[int, int]:
    """스텝 변화율 제한 + Anti-Windup + 읽기 실패 시 목표 동결(M2) + 교집합 클램핑(L5)."""
    clamped = {i: int(follower_goals[i]) for i in range(1, 7)}

    # 1. 스텝당 최대 변화량 제한 (이전 지령 기준, 첫 스텝은 실제 위치 기준)
    if max_step_deg > 0:
        arm_max_ticks = max(1, int(round(max_step_deg * (4096.0 / 360.0))))
        grip_max_ticks = max(1, int(round(max_step_deg * 2.0 * (4096.0 / 360.0))))
        for i in range(1, 7):
            prev = last_sent_raw.get(i)
            if prev is None:
                prev = actual_raw.get(i)
            if prev is None:
                prev = clamped[i]
            max_delta = grip_max_ticks if i == 6 else arm_max_ticks
            delta = clamped[i] - int(prev)
            if abs(delta) > max_delta:
                clamped[i] = int(int(prev) + np.sign(delta) * max_delta)

    # 2. Anti-Windup 및 읽기 실패 관절 동결 (M2)
    if max_lead_deg > 0:
        lead_ticks = max(1, int(round(max_lead_deg * (4096.0 / 360.0))))
        for i in ARM_JOINT_IDS:
            act = actual_raw.get(i)
            if act is not None:
                clamped[i] = int(clamp(clamped[i], int(act) - lead_ticks, int(act) + lead_ticks))
            elif last_sent_raw.get(i) is not None:
                # 응답이 None인 관절은 목표각 누적 방지를 위해 직전 송신 위치에 동결
                clamped[i] = int(last_sent_raw[i])

    # 3. 캘리브레이션 안전 한계치 최종 클램핑
    for i in ARM_JOINT_IDS:
        cfg = joints_cfg[f"joint_{i}"]
        min_lim = int(cfg.get("follower_min", cfg.get("min", 0)))
        max_lim = int(cfg.get("follower_max", cfg.get("max", 4095)))
        clamped[i] = int(clamp(clamped[i], min_lim, max_lim))

    grip_min, grip_max = get_safe_gripper_bounds(joints_cfg, gripper_cfg)
    clamped[6] = int(clamp(clamped[6], grip_min, grip_max))

    return clamped


class RealRobotDeployer:
    """학습된 양안 DINOv2 ACT 정책을 실제 SO-101 팔로워 로봇에 배포하는 실시간 자율 제어기."""

    def __init__(
        self,
        ckpt_dir: str = CKPT_DIR,
        ckpt_name: str = "policy_best.pth",
        config_path: str = "configs/calibration.json",
        left_cam_id: int = 2,
        right_cam_id: int = 0,
        focus: int = FIXED_FOCUS_VALUE,
        fps: int = CONTROL_FPS,
        inference_interval: int = 2,
        camera_fps: int = CAMERA_FPS,
        temporal_agg: bool = True,
        effective_chunk: int = None,
        show_preview: bool = True,
        start_obs: bool = False,
        max_step_deg: float = 5.0,
        use_vis_gate: bool = False,
        vis_gate_thr: float = 0.5,
        use_state_act: bool = False,
        use_ssm_act: bool = False,
        perception: str = "dinov2",
        safety_cfg: Optional[SafetyConfig] = None,
        telemetry_log_path: Optional[str] = None,
        unsafe_full_torque: bool = False,
    ):
        self.fps = max(1, int(fps))
        self.dt = 1.0 / self.fps
        self.inference_interval = max(1, int(inference_interval))
        self.camera_fps = max(1, int(camera_fps))
        self.temporal_agg = temporal_agg
        self.effective_chunk = effective_chunk if effective_chunk is not None else CHUNK_SIZE
        if self.effective_chunk > CHUNK_SIZE:
            self.effective_chunk = CHUNK_SIZE
        self.show_preview = show_preview and bool(os.environ.get("DISPLAY"))
        self.start_obs = start_obs
        self.max_step_deg = max_step_deg
        self.use_vis_gate = bool(use_vis_gate)
        self.vis_gate_thr = float(vis_gate_thr)
        self.use_ssm_act = bool(use_ssm_act)
        self.use_state_act = bool(use_state_act) and (not self.use_ssm_act)
        self.perception = str(perception).lower()
        self.safety_cfg = safety_cfg if safety_cfg is not None else SafetyConfig()
        self.unsafe_full_torque = bool(unsafe_full_torque)
        self.safety_monitor = SafetyMonitor(self.safety_cfg)
        self._last_safety_trip: Optional[Dict] = None
        self._baseline_voltage: Optional[float] = None
        self._abort_requested: bool = False
        self._warned_range_joints: set = set()
        self._last_overrun_warn_ts: float = 0.0
        self.telemetry_log_path = telemetry_log_path
        self._telemetry_file = None
        self._telemetry_writer = None
        self._telemetry_rows: int = 0
        self.ckpt_dir = ckpt_dir
        self.ckpt_name = ckpt_name
        self.running = False
        self._stopped = False

        # 1. 캘리브레이션 및 한계치 로드
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"{config_path} 파일이 없습니다.")
        with open(config_path, "r", encoding="utf-8") as f:
            self.config = json.load(f)

        raw_follower_port = self.config.get("follower_port", "/dev/ttyACM0")
        follower_serial = self.config.get("follower_serial", "")
        if find_port_by_serial and follower_serial:
            self.follower_port = find_port_by_serial(follower_serial, default_port=raw_follower_port)
            if self.follower_port != raw_follower_port:
                print(f"🔍 [포트 자동 매칭] 고유 시리얼({follower_serial}) 기반 팔로워 포트: {self.follower_port}")
        else:
            self.follower_port = raw_follower_port

        self.joints_cfg = self.config["joints"]
        self.gripper_cfg = self.config["gripper"]

        # 2. 정규화 통계 로드
        stats_path = os.path.join(ckpt_dir, "dataset_stats.pkl")
        if not os.path.exists(stats_path):
            raise FileNotFoundError(f"{stats_path} 가 없습니다. 먼저 모델을 학습시키세요.")
        with open(stats_path, "rb") as f:
            self.stats = pickle.load(f)

        self.qpos_mean = torch.from_numpy(self.stats["qpos_mean"]).float()
        self.qpos_std = torch.from_numpy(self.stats["qpos_std"]).float()
        self.action_mean = torch.from_numpy(self.stats["action_mean"]).float()
        self.action_std = torch.from_numpy(self.stats["action_std"]).float()

        # 3. 모델 빌드 및 가중치 로드 (State-ACT 병목 분리 모드 vs 기존 DINOv2-ACT)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"⚙️ 추론 연산 장치: {self.device}")

        self.hm_backbone = None
        self.hm_head = None
        self.hm_beta = 20.0
        self.hm_gx = None
        self.hm_gy = None
        self.ssm_backbone = None
        self.ssm_bottleneck = None
        self.ssm_state_dim = 14
        self.ssm_num_keypoints = 2
        self.ssm_num_sink = 2
        self.ssm_use_qpos_film = False
        self.ssm_conf_gate_min = 0.0
        self.ssm_conf_gate_max = 0.0
        self.ssm_film_qpos_mean = None
        self.ssm_film_qpos_std = None
        self.history_len = int(self.stats.get("history_len", 4))
        self.vis_thresh = float(self.stats.get("vis_thresh", 0.45))
        self.ckpt_backbone = BACKBONE
        self.ckpt_img_size = tuple(IMAGE_SIZE)
        self.ckpt_use_cube_aux = True

        if self.use_ssm_act:
            ssm_path = os.path.join(ckpt_dir, "ssm_act_best.pth" if ckpt_name == "policy_best.pth" else ckpt_name)
            if not os.path.exists(ssm_path):
                raise FileNotFoundError(f"{ssm_path} SSM-ACT 가중치가 없습니다.")
            ssm_ckpt = torch.load(ssm_path, map_location=self.device, weights_only=False)
            ckpt_backbone = ssm_ckpt["backbone_name"]
            ckpt_img_size = tuple(ssm_ckpt["image_size"])
            self.ckpt_backbone = ckpt_backbone
            self.ckpt_img_size = ckpt_img_size
            self.ssm_num_keypoints = int(ssm_ckpt["num_keypoints"])
            self.ssm_num_sink = int(ssm_ckpt["num_sink"])
            self.ssm_use_qpos_film = bool(ssm_ckpt.get("use_qpos_film", False))
            film_hidden = int(ssm_ckpt.get("film_hidden", 64))
            self.ssm_conf_gate_min = float(ssm_ckpt.get("conf_gate_min", 0.0))
            self.ssm_conf_gate_max = float(ssm_ckpt.get("conf_gate_max", 0.0))
            fqm = ssm_ckpt.get("film_qpos_mean")
            fqs = ssm_ckpt.get("film_qpos_std")
            self.ssm_film_qpos_mean = torch.from_numpy(np.array(fqm, dtype=np.float32)) if fqm is not None else self.qpos_mean.clone()
            self.ssm_film_qpos_std = torch.from_numpy(np.array(fqs, dtype=np.float32)) if fqs is not None else self.qpos_std.clone()
            self.ssm_state_dim = int(ssm_ckpt["state_dim"])
            actual_chunk = int(ssm_ckpt.get("chunk_size", CHUNK_SIZE))
            self.history_len = int(ssm_ckpt.get("history_len", self.history_len))

            self.ssm_backbone = build_backbone(backbone_name=ckpt_backbone, hidden_dim=512, train_backbone=False).to(self.device)
            self.ssm_backbone.eval()
            self.ssm_bottleneck = SpatialSoftmaxBottleneck(
                self.ssm_backbone.num_channels,
                num_keypoints=self.ssm_num_keypoints,
                num_sink=self.ssm_num_sink,
                use_qpos_film=self.ssm_use_qpos_film,
                state_dim=STATE_DIM,
                film_hidden=film_hidden,
                conf_gate_min=self.ssm_conf_gate_min,
                conf_gate_max=self.ssm_conf_gate_max,
            ).to(self.device)
            self.ssm_bottleneck.load_state_dict(ssm_ckpt["bottleneck_state_dict"])
            self.ssm_bottleneck.eval()

            self.model = StateACTPolicy(
                state_dim=self.ssm_state_dim, action_dim=STATE_DIM, history_len=self.history_len, chunk_size=actual_chunk
            ).to(self.device)
            self.model.load_state_dict(ssm_ckpt["policy_state_dict"])
            self.model.eval()
            print(
                f"✅ [Label-Free SSM-ACT] {ckpt_backbone} (K={self.ssm_num_keypoints}, Sink={self.ssm_num_sink}, "
                f"FiLM={self.ssm_use_qpos_film}, gate=[{self.ssm_conf_gate_min:.2f},{self.ssm_conf_gate_max:.2f}], "
                f"{self.ssm_state_dim}-D, {ckpt_img_size[0]}x{ckpt_img_size[1]}) 로드 완료 ➔ {ssm_path}"
            )
        elif self.use_state_act:
            hm_path = os.path.join(ckpt_dir, "heatmap_head_best.pth")
            sa_path = os.path.join(ckpt_dir, "state_act_best.pth" if ckpt_name == "policy_best.pth" else ckpt_name)
            if not os.path.exists(sa_path):
                raise FileNotFoundError(f"{sa_path} State-ACT 가중치가 없습니다.")

            if self.perception != "hsv":
                if not os.path.exists(hm_path):
                    raise FileNotFoundError(f"{hm_path} 히트맵 헤드 가중치가 없습니다.")
                hm_ckpt = torch.load(hm_path, map_location=self.device, weights_only=False)
                hm_sd = (hm_ckpt.get("model_state_dict") or hm_ckpt.get("head_state_dict") or hm_ckpt) if isinstance(hm_ckpt, dict) else hm_ckpt
                ckpt_backbone = hm_ckpt.get("backbone_name", "dinov2_vits14_reg") if isinstance(hm_ckpt, dict) else "dinov2_vits14_reg"
                ckpt_img_size = tuple(hm_ckpt.get("image_size", get_backbone_input_spec(ckpt_backbone)[0])) if isinstance(hm_ckpt, dict) else get_backbone_input_spec(ckpt_backbone)[0]
                self.ckpt_backbone = ckpt_backbone
                self.ckpt_img_size = ckpt_img_size
                self.hm_beta = float(hm_ckpt.get("beta", 20.0)) if isinstance(hm_ckpt, dict) else 20.0
                self.hm_backbone = build_backbone(backbone_name=ckpt_backbone, hidden_dim=512, train_backbone=False).to(self.device)
                self.hm_backbone.eval()
                self.hm_head = torch.nn.Conv2d(self.hm_backbone.num_channels, 1, kernel_size=1).to(self.device)
                if "cube_heatmap_head.weight" in hm_sd:
                    self.hm_head.load_state_dict({"weight": hm_sd["cube_heatmap_head.weight"], "bias": hm_sd["cube_heatmap_head.bias"]})
                else:
                    self.hm_head.load_state_dict(hm_sd)
                self.hm_head.eval()
                perc_desc = f"히트맵({ckpt_backbone}, {ckpt_img_size[0]}x{ckpt_img_size[1]})"
            else:
                self.ckpt_backbone = "hsv"
                self.ckpt_img_size = tuple(IMAGE_SIZE)
                perc_desc = "HSV Oracle"

            sa_ckpt = torch.load(sa_path, map_location=self.device, weights_only=False)
            actual_chunk = int(sa_ckpt.get("chunk_size", CHUNK_SIZE))
            self.history_len = int(sa_ckpt.get("history_len", self.history_len))
            self.vis_thresh = float(sa_ckpt.get("vis_thresh", self.vis_thresh))
            self.model = StateACTPolicy(
                state_dim=14, action_dim=STATE_DIM, history_len=self.history_len, chunk_size=actual_chunk
            ).to(self.device)
            self.model.load_state_dict(sa_ckpt["model_state_dict"])
            self.model.eval()
            print(f"✅ [Stage 4 State-ACT] {perc_desc} + 14-D State-ACT 로드 완료 ➔ {sa_path}")
        else:
            ckpt_path = os.path.join(ckpt_dir, ckpt_name)
            if not os.path.exists(ckpt_path):
                raise FileNotFoundError(f"{ckpt_path} 가중치 파일이 없습니다.")

            try:
                checkpoint = torch.load(ckpt_path, map_location=self.device, weights_only=False)
            except TypeError:
                checkpoint = torch.load(ckpt_path, map_location=self.device)
            state_dict = checkpoint["model_state_dict"] if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint else checkpoint
            ckpt_backbone = checkpoint.get("backbone_name", self.stats.get("backbone_name", "dinov2_vits14")) if isinstance(checkpoint, dict) else "dinov2_vits14"
            ckpt_img_size = tuple(checkpoint.get("image_size", self.stats.get("image_size", get_backbone_input_spec(ckpt_backbone)[0]))) if isinstance(checkpoint, dict) else get_backbone_input_spec(ckpt_backbone)[0]
            ckpt_use_cube_aux = checkpoint.get("use_cube_aux", "cube_heatmap_head.weight" in state_dict) if isinstance(checkpoint, dict) else ("cube_heatmap_head.weight" in state_dict)
            self.ckpt_backbone = ckpt_backbone
            self.ckpt_img_size = ckpt_img_size
            self.ckpt_use_cube_aux = bool(ckpt_use_cube_aux)
            actual_chunk = state_dict["query_embed.weight"].shape[0] if "query_embed.weight" in state_dict else CHUNK_SIZE

            self.model = build_act_model(
                state_dim=STATE_DIM,
                num_queries=actual_chunk,
                camera_names=CAMERA_NAMES,
                backbone_name=ckpt_backbone,
                hidden_dim=HIDDEN_DIM,
                dim_feedforward=DIM_FEEDFORWARD,
                enc_layers=ENC_LAYERS,
                dec_layers=DEC_LAYERS,
                nheads=NHEADS,
                latent_dim=LATENT_DIM,
                train_backbone=False,
                use_cube_aux=self.ckpt_use_cube_aux,
            )
            self.model.load_state_dict(state_dict, strict=(not self.ckpt_use_cube_aux))
            self.model.to(self.device)
            self.model.eval()
            aux_label = "Aux" if self.ckpt_use_cube_aux else "Vanilla E2E"
            print(f"✅ 양안 {ckpt_backbone} ACT ({aux_label}, {self.ckpt_img_size[0]}x{self.ckpt_img_size[1]}) 로드 완료 ➔ {ckpt_path}")

        # 4. 이미지 전처리 파이프라인 (체크포인트 해상도 기반 Bicubic Resize + ImageNet Normalization)
        self.image_transform = transforms.Compose([
            transforms.Resize(self.ckpt_img_size, interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        # 5. 카메라 인터페이스 및 드라이버 설정 (초점 고정)
        self.cam_ids = {CAMERA_NAMES[0]: left_cam_id, CAMERA_NAMES[1]: right_cam_id}
        focus_dict = {name: focus for name in self.cam_ids}
        self.camera_cap = MultiCameraCapture(
            camera_dict=self.cam_ids,
            width=640,
            height=480,
            fps=self.camera_fps,
            disable_autofocus=True,
            focus_dict=focus_dict,
        )
        self.driver = STS3215Driver(self.follower_port, baudrate=1000000, timeout=0.012)

        # 6. Temporal Ensembling O(chunk) 링버퍼 및 자세 레퍼런스
        self.temporal_ensembler = TemporalEnsembler(self.effective_chunk, m=TEMPORAL_AGG_M)
        self.rest_pos = None
        self.obs_pos = None
        self.home_pos = None

    def _read_all_positions_checked(self, retries: int = 3) -> Dict[int, int]:
        """모든 6개 관절의 초기 위치를 재시도 포함해 안전하게 읽기 (H5)."""
        last_pos: Dict[int, Optional[int]] = {}
        for attempt in range(retries):
            pos = self.driver.read_positions(range(1, 7))
            last_pos = pos
            if all(pos.get(i) is not None and 0 <= int(pos[i]) <= 4095 for i in range(1, 7)):
                return {i: int(pos[i]) for i in range(1, 7)}
            time.sleep(0.02)
        missing = [i for i in range(1, 7) if last_pos.get(i) is None]
        raise RuntimeError(f"초기 관절 위치 읽기 실패 (응답 누락/이상: J{missing}) — 토크 인가 전 안전 중단")

    def _check_eeprom_protection(self) -> None:
        """서보 내장 EEPROM 과부하/최대토크 보호 설정 점검 및 경고 (C2)."""
        loose: List[str] = []
        for sid in range(1, 7):
            cfg = self.driver.read_protection_config(sid)
            if cfg is None:
                continue
            reasons = []
            if cfg["max_torque_limit"] >= 950:
                reasons.append(f"MaxTrq={cfg['max_torque_limit']/10:.0f}%")
            if cfg["overload_torque"] >= 80:
                reasons.append(f"Ovld={cfg['overload_torque']}%")
            if cfg["protection_time"] >= 150:
                reasons.append(f"ProtT={cfg['protection_time']*10}ms")
            if reasons:
                loose.append(f"J{sid}({','.join(reasons)})")
        if loose:
            print(f"⚠️  [EEPROM 내장 보호 미설정 경고] 공장 기본/느슨한 값 감지: {' | '.join(loose)}")
            print("    → PC 스톨 시에도 모터를 보호하려면 `configure_motor_protection.py --apply`로 1회 설정을 권장합니다.")

    def connect(self):
        print("\n" + "=" * 68)
        print(" 🤖 [SO-101 양안(Dual Eyes) DINOv2 ACT 실시간 자율 추론]")
        print(f" 🦾 대상 로봇   : Follower ({self.follower_port})")
        print(f" 👁️ 좌안 카메라 : /dev/video{self.cam_ids[CAMERA_NAMES[0]]}")
        print(f" 👁️ 우안 카메라 : /dev/video{self.cam_ids[CAMERA_NAMES[1]]}")
        if self.use_ssm_act:
            print(f" 🧠 인식 / 정책 : Label-Free SSM+Sink({self.ckpt_backbone}, K={self.ssm_num_keypoints}, Sink={self.ssm_num_sink}) + {self.ssm_state_dim}-D State-ACT")
        elif self.use_state_act:
            perc_label = "HSV Oracle" if self.perception == "hsv" else f"Heatmap({self.ckpt_backbone}, {self.ckpt_img_size[0]}x{self.ckpt_img_size[1]})"
            print(f" 🧠 인식 / 정책 : {perc_label} + 14-D State-ACT")
        else:
            e2e_mode = "Aux E2E ACT" if self.ckpt_use_cube_aux else "Vanilla E2E ACT"
            print(f" 🧠 모델 백본   : {self.ckpt_backbone} (Frozen, {self.ckpt_img_size[0]}x{self.ckpt_img_size[1]}) + {e2e_mode}")
        print(f" ⏱️ 제어 주기   : {self.fps} Hz (추론 간격: {self.inference_interval}스텝 / {self.fps / self.inference_interval:.1f} Hz) | Temporal Ensembling: {'ON' if self.temporal_agg else 'OFF'}")
        print("=" * 68)

        if not self.driver.connect():
            raise ConnectionError(f"팔로워 로봇({self.follower_port}) 연결 실패!")

        # 1. 토크 인가 전 6축 현재 위치 완전 확인 (H5) + 기준 전압/EEPROM 점검
        current_pos = self._read_all_positions_checked(retries=3)
        self.rest_pos = current_pos.copy()
        self.home_pos = current_pos.copy()
        print(f"🏠 휴식/홈 포즈 등록 완료 (초기 정지 위치): {self.rest_pos}")

        init_statuses = sanitize_statuses(
            self.driver.read_statuses(range(1, 7)),
            self.joints_cfg,
            self.gripper_cfg,
            warned_joints=self._warned_range_joints,
        )
        volts = [float(st["voltage"]) for st in init_statuses.values() if st is not None and float(st.get("voltage", 0.0)) > 0.0]
        if volts:
            self._baseline_voltage = float(np.median(volts))
            print(f"🔋 초기 버스 기준 전압: {self._baseline_voltage:.1f}V")

        self._check_eeprom_protection()

        # 2. 안전한 토크 활성화 순서 (M4/H2/M7): 상한 먼저 기록 -> 목표=현재위치 동기화 -> 토크 ON -> 재검증
        if not self.unsafe_full_torque:
            self.driver.set_torque_limits(self.safety_cfg.torque_limits, verify=False)
            self.driver.sync_write_positions(current_pos, speed=600, acc=20)
            time.sleep(0.01)
            self.driver.set_all_torques(range(1, 7), True)
            verify_map = self.driver.set_torque_limits(self.safety_cfg.torque_limits, verify=True)
            failed_caps = [j for j, ok in verify_map.items() if not ok]
            if failed_caps:
                self.driver.set_all_torques(range(1, 7), False)
                raise RuntimeError(f"토크 상한 Read-Back 검증 실패 (J{failed_caps}) — 안전을 위해 토크를 해제하고 중단합니다.")
            lim_str = ", ".join(f"J{k}:{int(v*100)}%" for k, v in sorted(self.safety_cfg.torque_limits.items()))
            print(f"✅ 팔로워 토크 활성화 + 관절별 상한 Read-Back 검증 완료 ({lim_str})")
        else:
            self.driver.sync_write_positions(current_pos, speed=600, acc=20)
            self.driver.set_all_torques(range(1, 7), True)
            self.driver.set_torque_limit(6, 0.45)
            print("⚠️  [UNSAFE FULL TORQUE] --unsafe-full-torque 지정으로 팔 관절 100% 토크 실행")

        if self.safety_cfg.enabled:
            print(
                f"🛡️  안전 가드 ON | lead<={self.safety_cfg.max_lead_deg:.1f}° (stall>={self.safety_monitor.effective_follow_err_deg():.1f}°) | "
                f"load<상한×{int(self.safety_cfg.overload_cap_ratio*100)}%(max {self.safety_cfg.max_load_pct:.0f}%) | "
                f"I<{self.safety_cfg.max_current_ma:.0f}mA | ovld_t={self.safety_cfg.overload_time_s:.2f}s | "
                f"speed={self.safety_cfg.arm_speed}, acc={self.safety_cfg.arm_acc}"
            )
        else:
            print("⚠️  [소프트웨어 안전 감시 OFF] (--disable-safety) — 하드웨어 토크 상한·속도 제한은 계속 유지됩니다.")

        self.camera_cap.start()
        print("✅ 양안 카메라 실시간 캡처 준비 완료")

    def _build_hold_positions(
        self,
        statuses: Dict[int, Optional[Dict]],
        fallback_pos: Dict[int, Optional[int]],
        exclude_none: bool = False,
    ) -> Dict[int, int]:
        """현재 실제 관절 각도로 목표값을 고정하기 위한 딕셔너리 생성 (L3)."""
        hold_pos: Dict[int, int] = {}
        ref_pos = self.rest_pos if self.rest_pos is not None else self.home_pos
        for i in range(1, 7):
            st = statuses.get(i)
            if st is not None and st.get("position") is not None:
                hold_pos[i] = int(st["position"])
            elif exclude_none:
                continue
            elif fallback_pos.get(i) is not None:
                hold_pos[i] = int(fallback_pos[i])
            elif ref_pos and ref_pos.get(i) is not None:
                hold_pos[i] = int(ref_pos[i])
            else:
                cfg_key = f"joint_{i}"
                hold_pos[i] = int(self.joints_cfg[cfg_key].get("follower_zero", 2048))
        return hold_pos

    def _handle_safety_trip(
        self,
        trip: Dict,
        statuses: Dict[int, Optional[Dict]],
        fallback_pos: Dict[int, Optional[int]],
        prev_sent_raw: Dict[int, int],
    ) -> None:
        """안전 이상 감지 시 즉시 현재 위치 고정 + 하강 걸림 시 FK 검증 후 소폭 상향 후퇴."""
        self._last_safety_trip = trip
        print(f"\n\n🛑 [SAFETY TRIP - {trip['type']}] {trip['message']}")

        if not (self.driver and self.driver.ser and self.driver.ser.is_open):
            return

        # L3: COMM_LOST 시 응답 없는 ID는 홀드 지령에서 제외
        is_comm_lost = trip["type"] == "COMM_LOST"
        hold_pos = self._build_hold_positions(statuses, fallback_pos, exclude_none=is_comm_lost)
        if hold_pos:
            self.driver.sync_write_positions(hold_pos, speed=800, acc=30)

        # J2/J3/J4가 하강(-Z up) 가압 중 걸렸을 때만 감시하에 상향 후퇴 (M1/H7)
        if (
            trip["type"] in ("OVERLOAD", "STALL")
            and trip["joint"] in (2, 3, 4)
            and trip.get("pushing_down", False)
            and 2 in hold_pos
            and 3 in hold_pos
        ):
            retract_j2 = float(self.safety_cfg.retract_j2_deg)
            retract_j3 = float(self.safety_cfg.retract_j3_deg)
            if retract_j2 <= 0.0 and retract_j3 <= 0.0:
                return

            cur_rad = {}
            up_rad = {}
            retract_target = dict(hold_pos)
            for j, delta_deg in ((2, retract_j2), (3, retract_j3)):
                cfg_j = self.joints_cfg[f"joint_{j}"]
                zero_pos = int(cfg_j.get("follower_zero", 2048))
                direction = int(cfg_j.get("direction", 1))
                min_lim = int(cfg_j.get("follower_min", cfg_j.get("min", 0)))
                max_lim = int(cfg_j.get("follower_max", cfg_j.get("max", 4095)))
                cur_rad[j] = raw_to_rad(hold_pos[j], zero_pos=zero_pos, direction=direction)
                cand_rad = cur_rad[j] - float(np.radians(delta_deg))
                tgt_raw = int(clamp(rad_to_raw(cand_rad, zero_pos=zero_pos, direction=direction), min_lim, max_lim))
                retract_target[j] = tgt_raw
                up_rad[j] = raw_to_rad(tgt_raw, zero_pos=zero_pos, direction=direction)

            z_before = compute_wrist_z_up(cur_rad[2], cur_rad[3])
            z_after = compute_wrist_z_up(up_rad[2], up_rad[3])
            if z_after <= z_before + 0.001:
                print(f"⚠️  [상향 후퇴 생략] 한계 각도 제약으로 실질 상향(+Z) 불가 (dz={(z_after - z_before)*1000:.1f}mm) → 현재 위치 홀드 유지")
                return

            print(
                f"⬆️  [안전 상향 후퇴] J{trip['joint']} 하강 걸림 감지 (예상 상승 +{(z_after - z_before)*1000:.1f}mm) → "
                f"J2 -{retract_j2:.1f}°, J3 -{retract_j3:.1f}° 부드럽게 들어 올립니다..."
            )
            retract_lim = float(self.safety_cfg.retract_torque_limit)
            self.driver.set_torque_limits({2: retract_lim, 3: retract_lim})

            retract_rel_thr = max(20.0, retract_lim * 100.0 * float(self.safety_cfg.overload_cap_ratio))
            steps = 10
            retract_fail_streak = 0
            aborted_retract = False
            for step in range(1, steps + 1):
                alpha = step / float(steps)
                cmd = dict(hold_pos)
                for j in (2, 3):
                    cmd[j] = int(round(hold_pos[j] + (retract_target[j] - hold_pos[j]) * alpha))
                self.driver.sync_write_positions(cmd, speed=600, acc=25)
                time.sleep(0.035)

                r_stat = sanitize_statuses(
                    self.driver.read_statuses(list(ARM_JOINT_IDS)),
                    self.joints_cfg,
                    self.gripper_cfg,
                    warned_joints=self._warned_range_joints,
                )
                over = False
                for j in ARM_JOINT_IDS:
                    st_j = r_stat.get(j)
                    if st_j is None:
                        over = True
                        break
                    ld = float(st_j.get("load_pct", 0.0))
                    cur = float(st_j.get("current_ma", 0.0))
                    hw = int(st_j.get("hw_status", 0))
                    spd = abs(float(st_j.get("speed", 0)))
                    ld_thr = retract_rel_thr if j in (2, 3) else self.safety_monitor.effective_load_threshold(j)
                    if (hw & SafetyMonitor.ARM_FATAL_HW_MASK) != 0 or ld >= ld_thr or cur >= self.safety_cfg.max_current_ma:
                        over = True
                        break
                    # H7: 0.50 토크 상한에서 무진전 스톨도 함께 감지
                    if step >= 3 and j in (2, 3):
                        rem_err_deg = abs(cmd[j] - int(st_j["position"])) * 360.0 / 4096.0
                        if rem_err_deg >= 3.0 and spd <= self.safety_cfg.stall_speed_thresh:
                            over = True
                            break

                if over:
                    retract_fail_streak += 1
                    if retract_fail_streak >= 2:
                        print("⚠️  [안전 후퇴 중단] 후퇴 중 부하/무진전 감지 → 즉시 현재 위치에 정지합니다.")
                        abort_hold = self._build_hold_positions({**statuses, **r_stat}, hold_pos, exclude_none=True)
                        if abort_hold:
                            self.driver.sync_write_positions(abort_hold, speed=600, acc=25)
                        aborted_retract = True
                        break
                else:
                    retract_fail_streak = 0

            if not aborted_retract and not self.unsafe_full_torque:
                self.driver.set_torque_limits({
                    2: self.safety_cfg.torque_limits.get(2, 0.70),
                    3: self.safety_cfg.torque_limits.get(3, 0.70),
                })

    def _init_telemetry_logger(self):
        if not self.telemetry_log_path or self._telemetry_writer is not None:
            return
        base, ext = os.path.splitext(self.telemetry_log_path)
        ts_tag = time.strftime("%Y%m%d_%H%M%S")
        actual_path = f"{base}_{ts_tag}{ext or '.csv'}"
        log_dir = os.path.dirname(os.path.abspath(actual_path))
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
        self._telemetry_file = open(actual_path, "w", newline="", encoding="utf-8")
        self._telemetry_writer = csv.writer(self._telemetry_file)
        self._telemetry_writer.writerow([
            "timestamp", "ep_idx", "step", "dt_step_ms", "read_ms", "joint",
            "pos_raw", "goal_raw", "speed", "load_pct",
            "current_ma", "temp_c", "hw_status", "voltage_v", "follow_err_deg",
        ])
        self._telemetry_file.flush()
        print(f"📝 [Telemetry CSV] 실시간 모터 로그 기록 시작: {actual_path}")

    def _log_telemetry_step(
        self,
        ep_idx: int,
        step: int,
        dt_step_ms: float,
        read_ms: float,
        statuses: Dict[int, Optional[Dict]],
        goals: Dict[int, int],
        prev_sent_raw: Dict[int, int],
    ):
        if self._telemetry_writer is None:
            return
        now = time.time()
        for i in range(1, 7):
            st = statuses.get(i)
            pos_raw = st.get("position") if st else ""
            spd = st.get("speed") if st else ""
            load_pct = f"{st.get('load_pct', 0.0):.1f}" if st else ""
            cur_ma = f"{st.get('current_ma', 0.0):.1f}" if st else ""
            temp_c = st.get("temperature") if st else ""
            hw_st = st.get("hw_status") if st else ""
            volt_v = f"{st.get('voltage', 0.0):.1f}" if st else ""
            err_deg = (
                f"{abs(int(prev_sent_raw[i]) - int(pos_raw)) * 360.0 / 4096.0:.2f}"
                if (st and prev_sent_raw.get(i) is not None)
                else "0.00"
            )
            self._telemetry_writer.writerow([
                f"{now:.3f}", ep_idx, step, f"{dt_step_ms:.1f}", f"{read_ms:.1f}", i,
                pos_raw, goals.get(i, ""), spd, load_pct,
                cur_ma, temp_c, hw_st, volt_v, err_deg,
            ])
        self._telemetry_rows += 1
        if (self._telemetry_rows % 30) == 0 and self._telemetry_file is not None:
            self._telemetry_file.flush()

    def _soft_release_torques(self) -> None:
        """종료 직전 토크 상한을 단계적으로 낮춰 중력 급락과 기어 역구동 충격 완화 (H6)."""
        if not (self.driver and self.driver.ser and self.driver.ser.is_open):
            return
        try:
            if not self.unsafe_full_torque:
                for ratio in (0.45, 0.30, 0.18, 0.08):
                    self.driver.set_torque_limits({i: ratio for i in ARM_JOINT_IDS}, verify=False)
                    time.sleep(0.12)
            self.driver.set_all_torques(range(1, 7), False)
            print("💤 팔로워 모터 토크 해제 완료 (대기 모드)")
        except Exception as e:
            print(f"[경고] 토크 해제 중 예외: {e}")

    def return_to_home(self, duration: float = 2.5, target_pos: Optional[Dict[int, int]] = None) -> bool:
        """종료/대기 복귀 시 휴식 포즈(rest_pos)로 S-Curve 보간 이동 (H5/H6)."""
        goal_pos = target_pos if target_pos is not None else (self.rest_pos if self.rest_pos is not None else self.home_pos)
        if goal_pos is None or any(goal_pos.get(i) is None for i in range(1, 7)):
            return False
        if not (self.driver and self.driver.ser and self.driver.ser.is_open):
            return False

        print("\n🏠 [휴식 포즈 복귀] 안전한 착지 자세(rest_pos)로 부드럽게 이동합니다...")
        start_pos = None
        for _ in range(3):
            p = self.driver.read_positions(range(1, 7))
            if all(p.get(i) is not None and 0 <= int(p[i]) <= 4095 for i in range(1, 7)):
                start_pos = {i: int(p[i]) for i in range(1, 7)}
                break
            time.sleep(0.015)

        move_spd = 1200 if not self.unsafe_full_torque else 0
        move_acc = 40 if not self.unsafe_full_torque else 0
        if start_pos is None:
            print("⚠️  [홈 복귀 중단] 시작 관절 위치를 읽을 수 없어 이동을 건너뜁니다.")
            return False

        steps = max(10, int(duration * self.fps))
        dt = duration / steps
        move_monitor = SafetyMonitor(self.safety_cfg)
        prev_sent = dict(start_pos)
        fallback_pos = dict(start_pos)
        last_tick = time.time()

        for step in range(1, steps + 1):
            now_t = time.time()
            step_dt = now_t - last_tick
            last_tick = now_t
            if self.safety_cfg.enabled:
                statuses = sanitize_statuses(
                    self.driver.read_statuses(range(1, 7)),
                    self.joints_cfg,
                    self.gripper_cfg,
                    warned_joints=self._warned_range_joints,
                )
                for k, st in statuses.items():
                    if st is not None:
                        fallback_pos[k] = int(st["position"])
                trip = move_monitor.check(
                    statuses, prev_sent, self.joints_cfg, dt_sec=step_dt, baseline_voltage=self._baseline_voltage
                )
                if trip is not None:
                    self._handle_safety_trip(trip, statuses, fallback_pos, prev_sent)
                    return False

            alpha = 0.5 * (1.0 - np.cos(np.pi * (step / steps)))
            interp_goals = {}
            for i in range(1, 7):
                p0 = int(start_pos[i])
                p1 = int(goal_pos[i])
                interp_goals[i] = int(round(p0 + (p1 - p0) * alpha))

            self.driver.sync_write_positions(interp_goals, speed=move_spd, acc=move_acc)
            prev_sent = interp_goals
            time.sleep(dt)

        print("✅ 휴식 포즈 복귀 완료.")
        time.sleep(0.3)
        return True

    def _extract_state_act_cube_state(
        self, cam_frames: Dict[str, Optional[np.ndarray]]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """양안 프레임에서 8-D State-ACT 큐브 상태와 비교용 HSV 기준 상태를 추출합니다."""
        hsv_cs_8d = np.concatenate(
            [
                compute_hsv_cube_state(cam_frames.get(CAMERA_NAMES[0])),
                compute_hsv_cube_state(cam_frames.get(CAMERA_NAMES[1])),
            ],
            axis=0,
        ).astype(np.float32)
        if self.perception == "hsv":
            return hsv_cs_8d.copy(), hsv_cs_8d

        cam_tensors = []
        for name in CAMERA_NAMES:
            frame = cam_frames.get(name)
            if frame is None:
                frame = np.zeros((480, 640, 3), dtype=np.uint8)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img_t = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
            cam_tensors.append(self.image_transform(img_t))
        img_batch = torch.stack(cam_tensors, dim=0).to(self.device)
        with torch.inference_mode():
            feats, _ = self.hm_backbone(img_batch)
            hm = self.hm_head(feats[0]).squeeze(1)
            if self.hm_gx is None:
                self.hm_gy, self.hm_gx = make_grid(hm.shape[1], hm.shape[2], device=self.device, dtype=hm.dtype)
            cs_8d = (
                compute_cube_state_from_heatmap(hm, self.hm_gx, self.hm_gy, beta=self.hm_beta)
                .cpu()
                .numpy()
                .reshape(8)
                .astype(np.float32)
            )
        return cs_8d, hsv_cs_8d

    def _render_preview(
        self,
        cam_frames: Dict[str, Optional[np.ndarray]],
        hud_text: str,
        bar_color: Tuple[int, int, int] = (0, 140, 0),
        cube_state: Optional[np.ndarray] = None,
        hsv_state: Optional[np.ndarray] = None,
    ) -> int:
        """양안 프리뷰 창을 렌더링하고 눌린 키 코드를 반환합니다."""
        if not self.show_preview:
            return -1

        left_img = cam_frames.get("cam_left")
        right_img = cam_frames.get("cam_right")
        target_w, target_h = 480, 360
        left_vis = cv2.resize(left_img, (target_w, target_h)) if left_img is not None else np.zeros((target_h, target_w, 3), dtype=np.uint8)
        right_vis = cv2.resize(right_img, (target_w, target_h)) if right_img is not None else np.zeros((target_h, target_w, 3), dtype=np.uint8)

        views = [
            (left_vis, "LEFT", (40, 160, 40), 0),
            (right_vis, "RIGHT", (20, 120, 240), 4),
        ]
        for vis, eye_label, hdr_color, off in views:
            cv2.rectangle(vis, (0, 0), (target_w, 28), hdr_color, -1)
            label_text = f"{eye_label} EYE"
            hp = hu = hv = None
            if hsv_state is not None and len(hsv_state) >= off + 4:
                hp, hu, hv = float(hsv_state[off]), float(hsv_state[off + 1]), float(hsv_state[off + 2])
                if hp >= 0.45:
                    hx = int(round((hu + 1.0) * 0.5 * target_w))
                    hy = int(round((hv + 1.0) * 0.5 * target_h))
                    cv2.circle(vis, (hx, hy), 10, (0, 255, 255), 2)
            if cube_state is not None and len(cube_state) >= off + 4:
                p_val = float(cube_state[off])
                u_val = float(cube_state[off + 1])
                v_val = float(cube_state[off + 2])
                area_val = float(cube_state[off + 3])
                px = int(round((u_val + 1.0) * 0.5 * target_w))
                py = int(round((v_val + 1.0) * 0.5 * target_h))
                if p_val >= self.vis_thresh:
                    cv2.drawMarker(vis, (px, py), (0, 255, 0), cv2.MARKER_CROSS, 18, 2)
                    cv2.circle(vis, (px, py), 7, (0, 255, 0), 1)
                    err_str = ""
                    if hp is not None and hp >= 0.45:
                        err_px = float(np.hypot((u_val - hu) * 320.0, (v_val - hv) * 240.0))
                        err_str = f" err={err_px:.0f}px"
                    label_text = f"{eye_label} [{self.perception}] p={p_val:.2f} a={area_val:.2f}{err_str}"
                else:
                    cv2.drawMarker(vis, (px, py), (0, 120, 255), cv2.MARKER_TILTED_CROSS, 12, 1)
                    label_text = f"{eye_label} [{self.perception}] p={p_val:.2f} [MASK]"
            cv2.putText(vis, label_text, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 2)

        combined = np.hstack([left_vis, right_vis])
        h, w = combined.shape[:2]
        cv2.rectangle(combined, (0, h - 38), (w, h), bar_color, -1)
        cv2.putText(combined, hud_text, (15, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2)

        win_name = "SO-101 Dual-Eyes DINOv2 ACT [Autonomous]"
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        cv2.imshow(win_name, combined)
        return cv2.waitKey(1) & 0xFF

    def move_to_observation_pose(self, duration: float = 2.0, settle_sec: float = 0.5) -> bool:
        """Active Search 추론 시작 전 시뮬레이션 OBSERVATION_POSE로 부드럽게 이동 (rest_pos 보존)."""
        if not (self.driver and self.driver.ser and self.driver.ser.is_open):
            return False

        obs_targets = {}
        for i in range(1, 7):
            cfg = self.joints_cfg[f"joint_{i}"]
            zero_pos = int(cfg.get("follower_zero", 2048))
            direction = int(cfg.get("direction", 1))
            min_lim = int(cfg.get("follower_min", cfg.get("min", 0)))
            max_lim = int(cfg.get("follower_max", cfg.get("max", 4095)))
            raw_t = rad_to_raw(float(OBSERVATION_POSE_RAD[i - 1]), zero_pos=zero_pos, direction=direction)
            obs_targets[i] = int(clamp(raw_t, min_lim, max_lim))

        self.obs_pos = obs_targets.copy()
        print(f"\n🎯 [관측 자세 이동] OBSERVATION_POSE로 {duration:.1f}초간 부드럽게 이동합니다...")
        start_pos = None
        for _ in range(3):
            p = self.driver.read_positions(range(1, 7))
            if all(p.get(i) is not None and 0 <= int(p[i]) <= 4095 for i in range(1, 7)):
                start_pos = {i: int(p[i]) for i in range(1, 7)}
                break
            time.sleep(0.015)

        if start_pos is None:
            print("⚠️  [관측 자세 이동 중단] 시작 위치를 읽을 수 없어 이동을 건너뜁니다.")
            return False

        steps = max(10, int(duration * self.fps))
        dt = duration / steps
        move_spd = 1200 if not self.unsafe_full_torque else 0
        move_acc = 40 if not self.unsafe_full_torque else 0
        move_monitor = SafetyMonitor(self.safety_cfg)
        prev_sent = dict(start_pos)
        fallback_pos = dict(start_pos)
        last_tick = time.time()

        for step in range(1, steps + 1):
            if not self.running:
                return False
            now_t = time.time()
            step_dt = now_t - last_tick
            last_tick = now_t
            if self.safety_cfg.enabled:
                statuses = sanitize_statuses(
                    self.driver.read_statuses(range(1, 7)),
                    self.joints_cfg,
                    self.gripper_cfg,
                    warned_joints=self._warned_range_joints,
                )
                for k, st in statuses.items():
                    if st is not None:
                        fallback_pos[k] = int(st["position"])
                trip = move_monitor.check(
                    statuses, prev_sent, self.joints_cfg, dt_sec=step_dt, baseline_voltage=self._baseline_voltage
                )
                if trip is not None:
                    self._handle_safety_trip(trip, statuses, fallback_pos, prev_sent)
                    return False

            alpha = 0.5 * (1.0 - np.cos(np.pi * (step / steps)))
            interp_goals = {}
            for i in range(1, 7):
                p0 = int(start_pos[i])
                p1 = int(obs_targets[i])
                interp_goals[i] = int(round(p0 + (p1 - p0) * alpha))
            self.driver.sync_write_positions(interp_goals, speed=move_spd, acc=move_acc)
            prev_sent = interp_goals
            key = self._render_preview(
                self.camera_cap.read_all(),
                "MOVING TO OBSERVATION POSE... [Q/ESC]=Quit",
                (180, 110, 0),
            )
            if key in (ord("q"), 27):
                self.running = False
                return False
            time.sleep(dt)

        settle_steps = max(1, int(settle_sec * self.fps))
        for _ in range(settle_steps):
            if not self.running:
                return False
            key = self._render_preview(
                self.camera_cap.read_all(),
                "SETTLING AT OBSERVATION POSE... [Q/ESC]=Quit",
                (180, 110, 0),
            )
            if key in (ord("q"), 27):
                self.running = False
                return False
            time.sleep(dt)
        print("✅ OBSERVATION_POSE 도착 완료.")
        return True

    def _resume_from_safety_trip(self) -> bool:
        """안전 정지 후 재개 전 서보 건강 점검 및 래치된 보호 상태 해제 검증 (M3)."""
        if not (self.driver and self.driver.ser and self.driver.ser.is_open):
            return False

        statuses = sanitize_statuses(
            self.driver.read_statuses(range(1, 7)),
            self.joints_cfg,
            self.gripper_cfg,
            warned_joints=self._warned_range_joints,
        )
        for i in range(1, 7):
            st = statuses.get(i)
            if st is None:
                print(f"❌ [재개 거부] J{i} 응답 없음")
                return False
            temp = int(st.get("temperature", 0))
            if temp >= self.safety_cfg.max_temp_c:
                print(f"❌ [재개 거부] J{i} 아직 과열 상태 ({temp}°C >= {self.safety_cfg.max_temp_c}°C)")
                return False
            hw = int(st.get("hw_status", 0))
            if (hw & 0x07) != 0:
                print(f"❌ [재개 거부] J{i} 치명 하드웨어 오류 지속 (hw_status=0x{hw:02X})")
                return False

        present_pos = {i: int(statuses[i]["position"]) for i in range(1, 7)}
        self.driver.sync_write_positions(present_pos, speed=600, acc=20)
        time.sleep(0.01)
        # 래치된 overload(0x20)/overcurrent(0x08) 해제를 위해 토크 OFF -> ON 사이클
        self.driver.set_all_torques(range(1, 7), False)
        time.sleep(0.05)
        if not self.unsafe_full_torque:
            self.driver.set_torque_limits(self.safety_cfg.torque_limits, verify=False)
        self.driver.sync_write_positions(present_pos, speed=600, acc=20)
        self.driver.set_all_torques(range(1, 7), True)
        if not self.unsafe_full_torque:
            verify_map = self.driver.set_torque_limits(self.safety_cfg.torque_limits, verify=True)
            if not all(verify_map.values()):
                print(f"❌ [재개 거부] 토크 상한 재검증 실패: {verify_map}")
                return False

        recheck = sanitize_statuses(
            self.driver.read_statuses(range(1, 7)),
            self.joints_cfg,
            self.gripper_cfg,
            warned_joints=self._warned_range_joints,
        )
        for i in ARM_JOINT_IDS:
            st = recheck.get(i)
            if st is None or (int(st.get("hw_status", 0)) & SafetyMonitor.ARM_FATAL_HW_MASK) != 0:
                print(f"❌ [재개 거부] J{i} 재점검 실패 (hw_status={st.get('hw_status') if st else None})")
                return False

        self._last_safety_trip = None
        print("✅ [재개 허용] 전 관절 상태·토크 상한 재검증 완료.")
        return True

    def _wait_for_start_or_quit(self, ep_idx: int, safety_trip: Optional[Dict] = None) -> bool:
        """대기 상태(STANDBY)에서 [SPACE] 입력 시 True, [Q/ESC] 종료 시 False 반환."""
        if safety_trip is not None:
            print(f"\n⚠️  [안전 정지 상태 - Ep #{ep_idx}] 장애물/모터 점검 후 [SPACE]=재개 또는 [Q/ESC]=종료 ({safety_trip['message']})")
            hud_text = f"SAFETY STOP ({safety_trip['type']} J{safety_trip['joint']}) | Clear obstacle -> [SPACE]=Retry [Q/ESC]=Quit"
            bar_color = (0, 0, 200)
        else:
            print(f"\n⏸️  [대기 상태 - Ep #{ep_idx}] 프리뷰 창에서 [SPACE]를 누르면 추론을 시작합니다. ([Q / ESC] 또는 [Ctrl+C] 종료)")
            hud_text = f"STANDBY [Ep #{ep_idx}] | [SPACE]=Start Inference | [Q/ESC]=Quit"
            bar_color = (180, 100, 0)

        if not self.show_preview:
            try:
                ans = input("  ▶ [Enter] 추론 시작 | [q] 종료: ").strip().lower()
                return ans != "q"
            except EOFError:
                return False

        while self.running:
            cam_frames = self.camera_cap.read_all()
            cs_diag = hsv_diag = None
            if self.use_state_act:
                cs_diag, hsv_diag = self._extract_state_act_cube_state(cam_frames)
            key = self._render_preview(cam_frames, hud_text, bar_color, cube_state=cs_diag, hsv_state=hsv_diag)
            if key == ord(" "):
                return True
            if key in (ord("q"), 27):
                self.running = False
                return False
            time.sleep(0.02)
        return False

    def _run_episode(self, max_timesteps: int, ep_idx: int) -> str:
        """단일 에피소드 자율 추론 실행. 반환값: 'done' | 'standby' | 'safety_stop' | 'quit'."""
        self.temporal_ensembler.reset()

        loop_start_time = time.time()
        prev_iter_time = loop_start_time
        last_raw_qpos: Dict[int, int] = {}
        last_sent_raw: Dict[int, int] = {}
        self.safety_monitor.reset()
        in_search_phase = self.use_vis_gate
        vis_hit_streak = 0
        hist_buf = deque(maxlen=self.history_len)
        last_action_chunk = None
        last_chunk_t = 0
        last_p_vis = None
        last_inf_ms = 0.0
        last_cam_frames = None
        last_cube_state = None
        last_hsv_state = None

        for t in range(max_timesteps):
            if not self.running:
                return "quit"
            t0 = time.time()
            measured_dt = max(0.001, t0 - prev_iter_time) if t > 0 else self.dt
            prev_iter_time = t0

            # 1. 팔로워 현재 상태(위치, 속도, 부하, 전류, 온도, hw_status) 일괄 읽기 + 이상 범위 격리(L2)
            t_read_0 = time.time()
            if self.safety_cfg.enabled or self.telemetry_log_path:
                raw_statuses = self.driver.read_statuses(range(1, 7))
                statuses = sanitize_statuses(
                    raw_statuses, self.joints_cfg, self.gripper_cfg, warned_joints=self._warned_range_joints
                )
                f_pos = {i: (int(statuses[i]["position"]) if statuses.get(i) is not None else None) for i in range(1, 7)}
            else:
                f_pos = self.driver.read_positions(range(1, 7))
                raw_statuses = {
                    i: ({"position": f_pos[i]} if f_pos.get(i) is not None else None)
                    for i in range(1, 7)
                }
                statuses = sanitize_statuses(
                    raw_statuses, self.joints_cfg, self.gripper_cfg, warned_joints=self._warned_range_joints
                )
                f_pos = {i: (int(statuses[i]["position"]) if statuses.get(i) is not None else None) for i in range(1, 7)}
            read_ms = (time.time() - t_read_0) * 1000.0

            trip = self.safety_monitor.check(
                statuses,
                last_sent_raw,
                self.joints_cfg,
                dt_sec=measured_dt,
                baseline_voltage=self._baseline_voltage,
            )
            if trip is not None:
                self._handle_safety_trip(trip, statuses, last_raw_qpos, last_sent_raw)
                return "safety_stop"

            # H2: 10스텝마다 라운드-로빈으로 RAM 토크 상한 드리프트(브라운아웃 리셋) 검증
            if self.safety_cfg.enabled and not self.unsafe_full_torque and t > 0 and (t % 10) == 0:
                check_j = ARM_JOINT_IDS[(t // 10) % len(ARM_JOINT_IDS)]
                rb_limit = self.driver.read_torque_limit(check_j)
                exp_limit = float(self.safety_cfg.torque_limits.get(check_j, 0.70))
                if rb_limit is not None and rb_limit > exp_limit + 0.05:
                    self.driver.set_torque_limits(self.safety_cfg.torque_limits, verify=False)
                    reset_trip = {
                        "type": "BROWNOUT_RESET",
                        "joint": check_j,
                        "message": f"J{check_j} RAM 토크 상한 이탈 감지 ({rb_limit*100:.0f}% > {exp_limit*100:.0f}% — 서보 리셋 의심)",
                        "load_pct": float(statuses[check_j].get("load_pct", 0.0)) if statuses.get(check_j) else 0.0,
                        "current_ma": float(statuses[check_j].get("current_ma", 0.0)) if statuses.get(check_j) else 0.0,
                        "follow_err_deg": 0.0,
                        "temperature": int(statuses[check_j].get("temperature", 0)) if statuses.get(check_j) else 0,
                        "hw_status": int(statuses[check_j].get("hw_status", 0)) if statuses.get(check_j) else 0,
                        "pushing_down": False,
                    }
                    self._handle_safety_trip(reset_trip, statuses, last_raw_qpos, last_sent_raw)
                    return "safety_stop"

            curr_qpos = []
            for i in range(1, 7):
                cfg = self.joints_cfg[f"joint_{i}"]
                zero_pos = int(cfg.get("follower_zero", 2048))
                direction = int(cfg.get("direction", 1))
                val = f_pos.get(i)
                if val is None and last_raw_qpos.get(i) is not None:
                    val = last_raw_qpos[i]
                if val is None:
                    val = zero_pos
                last_raw_qpos[i] = val
                curr_qpos.append(raw_to_rad(val, zero_pos=zero_pos, direction=direction))

            do_infer = (t % self.inference_interval == 0) or (last_action_chunk is None)
            if do_infer:
                qpos_tensor = torch.from_numpy(np.array(curr_qpos, dtype=np.float32))
                qpos_norm = (qpos_tensor - self.qpos_mean) / self.qpos_std
                qpos_input = qpos_norm.unsqueeze(0).to(self.device)

                # 2. 실시간 양안 카메라 프레임 캡처
                cam_frames = self.camera_cap.read_all()

                # 3. ACT 모델 추론 (State-ACT 또는 기존 DINOv2-ACT)
                t_inf_start = time.time()
                p_vis = None
                if self.use_ssm_act:
                    cam_tensors = []
                    for name in CAMERA_NAMES:
                        frame = cam_frames.get(name)
                        if frame is None:
                            frame = np.zeros((480, 640, 3), dtype=np.uint8)
                        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        img_t = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
                        cam_tensors.append(self.image_transform(img_t))
                    img_input = torch.stack(cam_tensors, dim=0).unsqueeze(0).to(self.device)
                    with torch.inference_mode():
                        fmaps = extract_frozen_backbone_maps(self.ssm_backbone, img_input, use_amp=True)
                        q_film_in = ((qpos_tensor - self.ssm_film_qpos_mean) / self.ssm_film_qpos_std).unsqueeze(0).to(self.device)
                        vis_vec, info = self.ssm_bottleneck(fmaps, apply_reg=False, qpos_norm=q_film_in)
                        p_vis = float(info["conf"].max().item())
                        st_ssm = np.concatenate([qpos_norm.numpy(), vis_vec[0].cpu().numpy()], axis=0).astype(np.float32)
                        while len(hist_buf) < self.history_len:
                            hist_buf.append(st_ssm)
                        hist_buf.append(st_ssm)
                        st_in = torch.from_numpy(np.stack(list(hist_buf), axis=0)).unsqueeze(0).to(self.device)
                        a_hat, _ = self.model(st_in)
                elif self.use_state_act:
                    cs, hsv_cs = self._extract_state_act_cube_state(cam_frames)
                    last_cube_state = cs
                    last_hsv_state = hsv_cs
                    p_vis = float(max(cs[0], cs[4]))
                    cs_masked = mask_cube_state(cs, vis_thresh=self.vis_thresh)
                    st_14 = np.concatenate([qpos_norm.numpy(), cs_masked], axis=0).astype(np.float32)
                    while len(hist_buf) < self.history_len:
                        hist_buf.append(st_14)
                    hist_buf.append(st_14)
                    st_in = torch.from_numpy(np.stack(list(hist_buf), axis=0)).unsqueeze(0).to(self.device)
                    with torch.inference_mode():
                        a_hat, _ = self.model(st_in)
                else:
                    cam_tensors = []
                    for name in CAMERA_NAMES:
                        frame = cam_frames.get(name)
                        if frame is None:
                            frame = np.zeros((480, 640, 3), dtype=np.uint8)
                        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        img_t = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
                        cam_tensors.append(self.image_transform(img_t))
                    img_input = torch.stack(cam_tensors, dim=0).unsqueeze(0).to(self.device)
                    with torch.inference_mode():
                        a_hat, _, _ = self.model(qpos=qpos_input, image=img_input)
                        if getattr(self.model, "last_aux", None) is not None and "vis_logit" in self.model.last_aux:
                            p_vis = float(torch.sigmoid(self.model.last_aux["vis_logit"]).item())
                inf_ms = (time.time() - t_inf_start) * 1000.0

                # 역정규화
                a_hat_cpu = a_hat.squeeze(0).cpu()
                action_chunk = a_hat_cpu * self.action_std + self.action_mean
                last_action_chunk = action_chunk
                last_chunk_t = t
                last_p_vis = p_vis
                last_inf_ms = inf_ms
                last_cam_frames = cam_frames

                # 4. 액션 결정 (O(chunk) 링버퍼 Temporal Aggregation 적용)
                if self.temporal_agg:
                    target_action = self.temporal_ensembler.update(t, action_chunk)
                else:
                    target_action = action_chunk[0].numpy()
            else:
                inf_ms = 0.0
                p_vis = last_p_vis
                if self.temporal_agg:
                    target_action = self.temporal_ensembler.update(t, None)
                else:
                    chunk_off = min(t - last_chunk_t, last_action_chunk.shape[0] - 1)
                    target_action = last_action_chunk[chunk_off].numpy()

            # 4.5 선택적 탐색 단계 한정 Grasp 게이트 (--vis-gate 활성화 시에만 동작, 기본 OFF)
            gate_active = False
            if in_search_phase and p_vis is not None:
                if p_vis >= self.vis_gate_thr:
                    if do_infer:
                        vis_hit_streak += 1
                        if vis_hit_streak >= 3:
                            in_search_phase = False
                            if self.temporal_agg and last_action_chunk is not None:
                                self.temporal_ensembler.reset()
                                target_action = self.temporal_ensembler.update(t, last_action_chunk)
                            print(f"\n🔓 [vis-gate 해제] 큐브 포착 확정 (p_vis={p_vis:.2f}, t={t+1}) — 스윕 앙상블 리셋")
                else:
                    if do_infer:
                        vis_hit_streak = 0
                    gate_active = True
                    # Pan(0) 스캔 회전은 유지하고 Lift/Elbow 하강 및 Gripper 개방만 차단
                    target_action = target_action.copy()
                    target_action[1] = min(float(target_action[1]), float(np.radians(-58.0)))
                    target_action[2] = min(float(target_action[2]), float(np.radians(42.0)))
                    target_action[3] = max(float(target_action[3]), float(np.radians(55.0)))
                    target_action[5] = 0.0

            # 5. 관절 안전 한계값 클램핑 및 하드웨어 목표각 전송
            follower_goals = {}
            for i in range(1, 6):
                cfg = self.joints_cfg[f"joint_{i}"]
                raw_target = rad_to_raw(
                    target_action[i - 1],
                    zero_pos=int(cfg.get("follower_zero", 2048)),
                    direction=int(cfg.get("direction", 1)),
                )
                min_lim = cfg.get("follower_min", cfg.get("min", 0))
                max_lim = cfg.get("follower_max", cfg.get("max", 4095))
                follower_goals[i] = int(clamp(raw_target, min_lim, max_lim))

            # 그리퍼 교집합 클램핑 (L5)
            grip_j_cfg = self.joints_cfg["joint_6"]
            grip_raw = rad_to_raw(
                target_action[5],
                zero_pos=int(grip_j_cfg.get("follower_zero", 2048)),
                direction=int(grip_j_cfg.get("direction", 1)),
            )
            grip_min, grip_max = get_safe_gripper_bounds(self.joints_cfg, self.gripper_cfg)
            follower_goals[6] = int(clamp(grip_raw, grip_min, grip_max))

            # 스텝당 최대 변화량 제한 + Anti-Windup + 읽기 실패 동결 + 한계 클램핑
            follower_goals = apply_action_safety_clamps(
                follower_goals=follower_goals,
                actual_raw=f_pos,
                last_sent_raw=last_sent_raw,
                joints_cfg=self.joints_cfg,
                gripper_cfg=self.gripper_cfg,
                max_step_deg=self.max_step_deg,
                max_lead_deg=self.safety_cfg.max_lead_deg if self.safety_cfg.enabled else 0.0,
            )

            cmd_speed = self.safety_cfg.arm_speed if not self.unsafe_full_torque else 0
            cmd_acc = self.safety_cfg.arm_acc if not self.unsafe_full_torque else 0
            self.driver.sync_write_positions(follower_goals, speed=cmd_speed, acc=cmd_acc)

            # 6. 실시간 양안 프리뷰 및 HUD (추론 스텝마다 25Hz 프리뷰 갱신으로 비추론 스텝 20ms 예산 확보)
            elapsed = time.time() - loop_start_time
            if do_infer and last_cam_frames is not None:
                vis_str = f" | Vis:{p_vis:.2f}{'[GATE]' if gate_active else ''}" if p_vis is not None else ""
                load_str = ""
                if self.safety_cfg.enabled:
                    peak_j, peak_ld, peak_ma = max(
                        (
                            (
                                j,
                                float(statuses[j].get("load_pct", 0.0)) if statuses.get(j) else 0.0,
                                float(statuses[j].get("current_ma", 0.0)) if statuses.get(j) else 0.0,
                            )
                            for j in ARM_JOINT_IDS
                        ),
                        key=lambda x: x[1],
                    )
                    load_str = f" | MaxLd:J{peak_j} {peak_ld:.0f}% {peak_ma:.0f}mA"
                hud = f"RUNNING Ep #{ep_idx} [Step {t+1:3d}/{max_timesteps} | {elapsed:4.1f}s | {last_inf_ms:4.1f}ms{vis_str}{load_str}] - [R]=Standby, [Q/ESC]=Quit"
                key = self._render_preview(
                    last_cam_frames,
                    hud,
                    (0, 140, 0),
                    cube_state=last_cube_state,
                    hsv_state=last_hsv_state,
                )
                if key == ord("r"):
                    self._log_telemetry_step(ep_idx, t, (time.time() - t0) * 1000.0, read_ms, statuses, follower_goals, last_sent_raw)
                    print("\n↩️  현재 추론을 중단하고 대기 상태로 복귀합니다.")
                    return "standby"
                if key in (ord("q"), 27):
                    self._log_telemetry_step(ep_idx, t, (time.time() - t0) * 1000.0, read_ms, statuses, follower_goals, last_sent_raw)
                    print("\n⏹️  사용자가 프리뷰 창에서 Q/ESC를 눌러 프로그램을 종료합니다.")
                    self.running = False
                    return "quit"

            dt_work = time.time() - t0
            self._log_telemetry_step(ep_idx, t, dt_work * 1000.0, read_ms, statuses, follower_goals, last_sent_raw)
            last_sent_raw.update(follower_goals)

            if dt_work > self.dt * 1.5 and (time.time() - self._last_overrun_warn_ts) > 5.0:
                print(
                    f"\n⚠️  [제어주기 지연] step_dt={dt_work*1000:.1f}ms > 목표 {self.dt*1000:.1f}ms "
                    f"(serial={read_ms:.1f}ms, inf={inf_ms:.1f}ms)"
                )
                self._last_overrun_warn_ts = time.time()

            sys.stdout.write(f"\r  🤖 자율 주행 실행 중... 스텝: {t+1:3d}/{max_timesteps} ({elapsed:4.1f}초, 추론: {last_inf_ms:4.1f}ms, 읽기: {read_ms:4.1f}ms)")
            sys.stdout.flush()

            # 제어 주기 유지
            sleep_time = self.dt - dt_work
            if sleep_time > 0:
                time.sleep(sleep_time)

        print(f"\n✅ [Ep #{ep_idx}] 추론 완료! 대기 상태로 복귀합니다 (토크 유지).")
        return "done"

    def run(self, max_timesteps: int = 600):
        try:
            self.connect()
            self._init_telemetry_logger()
            self.running = True

            print("\n" + "-" * 68)
            print(" 🟢 [자율 주행 준비] 카메라 프리뷰 확인 후 [SPACE]로 추론을 시작합니다.")
            print(f" 📦 [청크 설정] 모델 청크: {CHUNK_SIZE}스텝 | 실효 윈도우: {self.effective_chunk}스텝 ({self.effective_chunk * self.dt:.2f}초)")
            print("    ([SPACE]: 추론 시작 | [R]: 추론 중 대기 복귀 | [Q/ESC / Ctrl+C]: 종료 및 토크 해제)")
            print("-" * 68 + "\n")

            # 모델 GPU 웜업
            print("⚡ [모델 웜업] 첫 스텝 지연 방지를 위해 사전 웜업을 수행합니다...")
            with torch.inference_mode():
                if self.use_ssm_act:
                    dummy_img = torch.zeros(1, len(CAMERA_NAMES), 3, self.ckpt_img_size[0], self.ckpt_img_size[1], device=self.device)
                    fmaps = extract_frozen_backbone_maps(self.ssm_backbone, dummy_img, use_amp=True)
                    dummy_qf = torch.zeros(1, STATE_DIM, device=self.device)
                    _ = self.ssm_bottleneck(fmaps, apply_reg=False, qpos_norm=dummy_qf)
                    dummy_st = torch.zeros(1, self.history_len, self.ssm_state_dim, device=self.device)
                    self.model(dummy_st)
                elif self.use_state_act:
                    if self.hm_backbone is not None and self.hm_head is not None:
                        dummy_img = torch.zeros(len(CAMERA_NAMES), 3, self.ckpt_img_size[0], self.ckpt_img_size[1], device=self.device)
                        feats, _ = self.hm_backbone(dummy_img)
                        _ = self.hm_head(feats[0])
                    dummy_st = torch.zeros(1, self.history_len, 14, device=self.device)
                    self.model(dummy_st)
                else:
                    dummy_qpos = torch.zeros(1, STATE_DIM, device=self.device)
                    dummy_img = torch.zeros(1, len(CAMERA_NAMES), 3, self.ckpt_img_size[0], self.ckpt_img_size[1], device=self.device)
                    self.model(qpos=dummy_qpos, image=dummy_img)
            print("✅ 모델 GPU 웜업 완료.")

            # 로봇 이동 전부터 카메라 프리뷰 창 즉시 표시
            if self.show_preview:
                self._render_preview(self.camera_cap.read_all(), "INITIALIZING...", (100, 100, 100))

            if self.start_obs and self.running:
                self.move_to_observation_pose(duration=2.0, settle_sec=0.5)

            ep_idx = 1
            while self.running:
                if not self._wait_for_start_or_quit(ep_idx, safety_trip=self._last_safety_trip):
                    break

                if self._last_safety_trip is not None:
                    if not self._resume_from_safety_trip():
                        continue
                    if self.start_obs:
                        if not self.move_to_observation_pose(duration=1.8, settle_sec=0.3):
                            ep_idx += 1
                            continue

                print(f"\n🚀 [Ep #{ep_idx}] 자율 추론 시작!")
                outcome = self._run_episode(max_timesteps=max_timesteps, ep_idx=ep_idx)
                if outcome == "quit" or not self.running:
                    break

                if outcome == "safety_stop":
                    print("⚠️  [안전 정지] 자동 홈/관측자세 복귀를 생략하고 현재 위치에서 대기합니다.")
                elif self.start_obs:
                    self.move_to_observation_pose(duration=1.8, settle_sec=0.3)
                else:
                    self.return_to_home(duration=1.8, target_pos=self.rest_pos)
                ep_idx += 1
        finally:
            self.stop()

    def stop(self):
        if self._stopped:
            return
        self._stopped = True
        self.running = False

        if self._telemetry_file is not None:
            try:
                self._telemetry_file.flush()
                self._telemetry_file.close()
            except Exception:
                pass
            self._telemetry_file = None
            self._telemetry_writer = None

        if self.show_preview:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass

        if self._last_safety_trip is not None:
            print(
                f"\n⚠️  [안전 정지 상태 종료] {self._last_safety_trip['type']} "
                f"(J{self._last_safety_trip['joint']}) 이력이 있어 강제 복귀를 생략하고 바로 토크를 해제합니다."
            )
        elif self._abort_requested:
            print("\n⚠️  [Ctrl+C 중단 종료] 강제 복귀를 생략하고 현재 위치에서 바로 토크를 해제합니다.")
        else:
            try:
                self.return_to_home(target_pos=self.rest_pos)
            except Exception as e:
                print(f"[경고] 휴식 포즈 복귀 중 예외: {e}")

        self._soft_release_torques()
        self.driver.close()
        self.camera_cap.stop()
        print("\n🏁 자율 주행 세션이 정상 종료되었습니다.")


def main():
    parser = argparse.ArgumentParser(description="SO-101 양안 DINOv2 ACT 실 로봇 자율 배포")
    parser.add_argument("--ckpt", type=str, default="policy_best.pth", help="가중치 파일 이름 (기본값: policy_best.pth)")
    parser.add_argument("--ckpt-dir", type=str, default=CKPT_DIR, help=f"체크포인트 디렉토리 (기본값: {CKPT_DIR})")
    parser.add_argument("--config", type=str, default="configs/calibration.json", help="캘리브레이션 JSON 경로")
    parser.add_argument("--left-cam", type=int, default=2, help="좌안 카메라 인덱스 (기본값: 2)")
    parser.add_argument("--right-cam", type=int, default=0, help="우안 카메라 인덱스 (기본값: 0)")
    parser.add_argument("--focus", type=int, default=FIXED_FOCUS_VALUE, help="초점 고정 값 (0~255, 기본값: 25)")
    parser.add_argument("--fps", type=int, default=CONTROL_FPS, help=f"제어 주기 FPS (기본값: {CONTROL_FPS})")
    parser.add_argument("--inference-interval", type=int, default=2, help="모델 추론 간격 [스텝] (기본값: 2, 50Hz 기준 25Hz 추론)")
    parser.add_argument("--camera-fps", type=int, default=CAMERA_FPS, help=f"웹캠 캡처 스레드 FPS (기본값: {CAMERA_FPS})")
    parser.add_argument("--max-steps", type=int, default=600, help="최대 실행 스텝 수 (기본값: 600, 약 20초)")
    parser.add_argument("--no-agg", action="store_true", help="Temporal Aggregation 비활성화 (단일 청크 스텝)")
    parser.add_argument("--chunk", type=int, default=None, help="실효 청크 윈도우 크기 (기본값: 전체 CHUNK_SIZE)")
    parser.add_argument("--no-preview", action="store_true", help="프리뷰 창 끄기 (터미널 모드)")
    parser.add_argument("--start-obs", action="store_true", help="추론 시작 전 OBSERVATION_POSE로 먼저 이동")
    parser.add_argument("--max-step-deg", type=float, default=5.0, help="스텝당 최대 관절 변화량 [deg] (0=제한 없음, 기본: 5.0)")
    parser.add_argument("--vis-gate", dest="vis_gate", action="store_true", default=False, help="초기 탐색 중 보조 헤드 p_vis < thr일 때 하강/개방 차단 게이트 활성화 (기본: OFF)")
    parser.add_argument("--no-vis-gate", dest="vis_gate", action="store_false", help="vis-gate 비활성화")
    parser.add_argument("--vis-gate-thr", type=float, default=0.5, help="vis-gate 큐브 보임 판정 임계값 (기본: 0.5)")
    parser.add_argument("--state-act", dest="state_act", action="store_true", default=False, help="Stage 4 14차원 State-ACT + 히트맵 헤드 모드 활성화")
    parser.add_argument("--ssm-act", dest="ssm_act", action="store_true", default=False, help="무라벨 SpatialSoftmax + Background Sink + State-ACT 모드 활성화")
    parser.add_argument("--e2e-act", dest="state_act", action="store_false", help="End-to-End DETR-VAE ACT 모드 강제")
    parser.add_argument("--perception", type=str, choices=["dinov2", "heatmap", "resnet18", "hsv"], default="dinov2", help="State-ACT 큐브 인식기 선택 (dinov2 | heatmap | resnet18 | hsv, 기본값: dinov2)")
    parser.add_argument("--disable-safety", action="store_true", default=False, help="소프트웨어 부하/스톨 감시 및 Anti-Windup만 비활성화 (하드웨어 토크·속도 상한 유지)")
    parser.add_argument("--unsafe-full-torque", action="store_true", default=False, help="위험: 팔 관절 100%% 토크 및 무제한 속도/가속도 허용 (권장하지 않음)")
    parser.add_argument("--arm-torque-limit", type=float, default=None, help="팔 관절(1~5) 일괄 최대 토크 비율 (0.1~1.0, 미지정 시 관절별 기본값)")
    parser.add_argument("--arm-speed", type=int, default=1600, help="팔 관절 목표 속도 상한 (기본: 1600)")
    parser.add_argument("--arm-acc", type=int, default=50, help="팔 관절 가속도 상한 (기본: 50)")
    parser.add_argument("--max-lead-deg", type=float, default=8.0, help="Anti-Windup 실제 위치 대비 목표각 최대 선행각 [deg] (기본: 8.0)")
    parser.add_argument("--max-load-pct", type=float, default=65.0, help="팔 관절 과부하 트립 상한 [%%] (관절 토크 상한×0.88과 min 적용, 기본: 65.0)")
    parser.add_argument("--max-current-ma", type=float, default=1400.0, help="팔 관절 과전류 트립 임계 [mA] (기본: 1400.0)")
    parser.add_argument("--log-telemetry", type=str, default=None, help="실시간 모터 부하/전류/추종오차 CSV 저장 경로")
    args = parser.parse_args()

    torque_limits = dict(DEFAULT_TORQUE_LIMITS)
    if args.arm_torque_limit is not None:
        lim = max(0.1, min(1.0, float(args.arm_torque_limit)))
        for j_id in ARM_JOINT_IDS:
            torque_limits[j_id] = lim

    arm_speed = int(args.arm_speed)
    arm_acc = int(args.arm_acc)
    if not args.unsafe_full_torque:
        if arm_speed <= 0:
            arm_speed = 1600
        if arm_acc <= 0:
            arm_acc = 50

    safety_cfg = SafetyConfig(
        enabled=not args.disable_safety,
        torque_limits=torque_limits,
        arm_speed=arm_speed,
        arm_acc=arm_acc,
        max_lead_deg=float(args.max_lead_deg),
        max_load_pct=float(args.max_load_pct),
        max_current_ma=float(args.max_current_ma),
    )

    deployer = RealRobotDeployer(
        ckpt_dir=args.ckpt_dir,
        ckpt_name=args.ckpt,
        config_path=args.config,
        left_cam_id=args.left_cam,
        right_cam_id=args.right_cam,
        focus=args.focus,
        fps=args.fps,
        inference_interval=args.inference_interval,
        camera_fps=args.camera_fps,
        temporal_agg=not args.no_agg,
        effective_chunk=args.chunk,
        show_preview=not args.no_preview,
        start_obs=args.start_obs,
        max_step_deg=args.max_step_deg,
        use_vis_gate=args.vis_gate,
        vis_gate_thr=args.vis_gate_thr,
        use_state_act=args.state_act,
        use_ssm_act=args.ssm_act,
        perception=args.perception,
        safety_cfg=safety_cfg,
        telemetry_log_path=args.log_telemetry,
        unsafe_full_torque=args.unsafe_full_torque,
    )

    def sigint_handler(sig, frame):
        # M6: 시그널 핸들러 내부에서는 시리얼 I/O 금지 — 플래그만 설정 후 메인 루프 finally에서 안전 종료
        if deployer._abort_requested:
            raise KeyboardInterrupt
        deployer._abort_requested = True
        deployer.running = False
        print("\n⚠️  [Ctrl+C 수신] 현재 스텝 종료 후 즉시 토크를 해제하고 안전 종료합니다 (재입력 시 즉시 중단).")

    signal.signal(signal.SIGINT, sigint_handler)
    deployer.run(max_timesteps=args.max_steps)


if __name__ == "__main__":
    main()
