#!/usr/bin/env python3
"""[Tool / Test] SO-101 실물 로봇 추론 안전장치 및 STS3215 15바이트 상태 디코딩 오프라인 단위 테스트.

[실행 방법]
  ~/isaacsim/python.sh scripts/tools/test_real_safety.py
"""

import json
import os
import sys
import unittest
from unittest.mock import MagicMock

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACE_DIR = os.path.dirname(os.path.dirname(SCRIPT_DIR))
PROJECT_ROOT = os.path.join(WORKSPACE_DIR, "Robot_Arm_Project")
MODELS_ROOT = os.path.join(PROJECT_ROOT, "models")

ISAACSIM_ROOT = os.environ.get("ISAACSIM_ROOT", os.path.expanduser("~/isaacsim"))
for p in (
    PROJECT_ROOT,
    MODELS_ROOT,
    os.path.join(ISAACSIM_ROOT, "extsDeprecated/omni.isaac.ml_archive/pip_prebundle"),
    os.path.join(ISAACSIM_ROOT, "exts/isaacsim.pip.nv/pip_prebundle"),
    "/usr/lib/python3/dist-packages",
):
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import torch
from hardware.configure_motor_protection import is_loose_factory_protection
from hardware.read_motor_memory import (
    format_compare_table,
    format_raw_hex_dump,
    format_single_motor_table,
    read_section_memory,
)
from hardware.sts3215_driver import STS3215_CONTROL_TABLE, STS3215_MEMORY_SIZE, STS3215Driver
from so101_dual_dinov2_act.deploy_real_robot import (
    ARM_JOINT_IDS,
    RealRobotDeployer,
    SafetyConfig,
    SafetyMonitor,
    TemporalEnsembler,
    apply_action_safety_clamps,
    compute_hsv_cube_state,
    compute_wrist_z_up,
    get_safe_gripper_bounds,
    rad_to_raw,
    raw_to_rad,
    sanitize_statuses,
)


class _MockSerial:
    """STS3215Driver._read_response 검증용 인메모리 시리얼 모의 객체."""

    def __init__(self, rx_bytes: bytes):
        self._buf = bytearray(rx_bytes)
        self._pos = 0
        self.is_open = True
        self.tx_packets = []

    def flushInput(self):
        pass

    def flushOutput(self):
        pass

    def flush(self):
        pass

    def write(self, data):
        self.tx_packets.append(bytes(data))

    def read(self, n: int) -> bytes:
        chunk = bytes(self._buf[self._pos : self._pos + n])
        self._pos += len(chunk)
        return chunk


def _build_status_packet(
    servo_id: int,
    pos: int,
    speed_raw: int,
    load_raw: int,
    volt_raw: int,
    temp: int,
    hw_status: int,
    moving: int,
    current_raw: int,
) -> bytes:
    """주소 56~70 (15바이트) 응답 프레임 생성."""
    params = [
        pos & 0xFF,
        (pos >> 8) & 0xFF,
        speed_raw & 0xFF,
        (speed_raw >> 8) & 0xFF,
        load_raw & 0xFF,
        (load_raw >> 8) & 0xFF,
        volt_raw & 0xFF,
        temp & 0xFF,
        0,  # addr 64: async write flag
        hw_status & 0xFF,
        moving & 0xFF,
        0,
        0,  # addr 67~68
        current_raw & 0xFF,
        (current_raw >> 8) & 0xFF,
    ]
    length = len(params) + 2  # len + err(0) = 17
    err = 0
    checksum = STS3215Driver._calc_checksum(servo_id, length, err, params)
    return bytes([0xFF, 0xFF, servo_id, length, err] + params + [checksum])


def _load_real_calib():
    cfg_path = os.path.join(PROJECT_ROOT, "configs", "calibration.json")
    with open(cfg_path, "r", encoding="utf-8") as f:
        return json.load(f)


class TestSTS3215Driver(unittest.TestCase):
    def test_decode_sign_magnitude(self):
        self.assertEqual(STS3215Driver.decode_sign_magnitude(250, 10), 250)
        self.assertEqual(STS3215Driver.decode_sign_magnitude(0x0400 | 250, 10), -250)
        self.assertEqual(STS3215Driver.decode_sign_magnitude(300, 15), 300)
        self.assertEqual(STS3215Driver.decode_sign_magnitude(0x8000 | 300, 15), -300)

    def test_read_status_15byte_packet_and_err_or(self):
        # speed = -120 (bit15), load = -685 (-68.5%, bit10), volt = 7.4V, temp = 42C,
        # hw_status = 0x20 (overload bit), moving = 1, current = -200 * 6.5mA = -1300mA (bit15)
        # err byte = 0x01 (voltage error) -> OR'd into hw_status => 0x21 (M8)
        params = [
            2048 & 0xFF, (2048 >> 8) & 0xFF,
            (0x8000 | 120) & 0xFF, ((0x8000 | 120) >> 8) & 0xFF,
            (0x0400 | 685) & 0xFF, ((0x0400 | 685) >> 8) & 0xFF,
            74, 42, 0, 0x20, 1, 0, 0,
            (0x8000 | 200) & 0xFF, ((0x8000 | 200) >> 8) & 0xFF,
        ]
        length = len(params) + 2
        err = 0x01
        checksum = STS3215Driver._calc_checksum(3, length, err, params)
        pkt = bytes([0xFF, 0xFF, 3, length, err] + params + [checksum])

        drv = STS3215Driver("/dev/null")
        drv.ser = _MockSerial(pkt)

        st = drv.read_status(3)
        self.assertIsNotNone(st)
        self.assertEqual(st["id"], 3)
        self.assertEqual(st["position"], 2048)
        self.assertEqual(st["speed"], -120)
        self.assertEqual(st["load"], -685)
        self.assertAlmostEqual(st["load_pct"], 68.5, places=3)
        self.assertAlmostEqual(st["voltage"], 7.4, places=3)
        self.assertEqual(st["temperature"], 42)
        self.assertEqual(st["hw_status"], 0x21)
        self.assertEqual(st["moving"], 1)
        self.assertAlmostEqual(st["current_signed_ma"], -1300.0, places=2)
        self.assertAlmostEqual(st["current_ma"], 1300.0, places=2)

    def test_corrupted_length_byte_returns_none_cleanly(self):
        # L1: length 0, 1, 99 must not raise IndexError or block
        for bad_len in (0, 1, 99):
            pkt = bytes([0xFF, 0xFF, 3, bad_len, 0, 0, 0, 0, 0])
            drv = STS3215Driver("/dev/null")
            drv.ser = _MockSerial(pkt)
            self.assertIsNone(drv.read_status(3))
            drv.ser = _MockSerial(pkt)
            self.assertIsNone(drv.read_position(3))

    def test_bit15_signed_position_decoded(self):
        # L2: 0x8005 -> -5 instead of 32773
        pkt = _build_status_packet(3, 0x8005, 0, 0, 74, 30, 0, 0, 0)
        drv = STS3215Driver("/dev/null")
        drv.ser = _MockSerial(pkt)
        st = drv.read_status(3)
        self.assertIsNotNone(st)
        self.assertEqual(st["position"], -5)

    def test_set_torque_limits_verify_and_eeprom_config(self):
        drv = STS3215Driver("/dev/null")
        drv.ser = _MockSerial(b"")
        drv.set_torque_limit = MagicMock(return_value=True)
        drv.read_torque_limit = MagicMock(side_effect=[0.70, 0.99, 0.60])  # J1 match, J4 retry->match
        res = drv.set_torque_limits({1: 0.70, 4: 0.60}, verify=True)
        self.assertEqual(res, {1: True, 4: True})
        self.assertEqual(drv.set_torque_limit.call_count, 3)

        drv2 = STS3215Driver("/dev/null")
        drv2.ser = _MockSerial(b"")
        drv2.set_torque = MagicMock(return_value=True)
        drv2.write_byte = MagicMock(return_value=True)
        drv2.write_word = MagicMock(return_value=True)
        drv2.read_protection_config = MagicMock(return_value={
            "max_torque_limit": 700,
            "unloading_condition": 0x2D,
            "protection_current": 260,
            "protective_torque": 20,
            "protection_time": 40,
            "overload_torque": 60,
        })
        ok = drv2.configure_eeprom_protection(3, 700, 60, 40, 20, 260, 0x2D)
        self.assertTrue(ok)
        # Ensure EEPROM lock(55) unlocked then re-locked
        lock_calls = [c.args for c in drv2.write_byte.call_args_list if c.args[1] == STS3215Driver.ADDR_LOCK]
        self.assertEqual(lock_calls, [(3, STS3215Driver.ADDR_LOCK, 0), (3, STS3215Driver.ADDR_LOCK, 1)])
        self.assertGreater(len(is_loose_factory_protection({"max_torque_limit": 1000, "overload_torque": 80, "protection_time": 200})), 0)
        self.assertEqual(is_loose_factory_protection({"max_torque_limit": 700, "overload_torque": 60, "protection_time": 40}), [])


class TestTemporalAndSanitize(unittest.TestCase):
    def test_temporal_ensembler_matches_original_matrix(self):
        torch.manual_seed(0)
        chunk_sz = 20
        steps = 120
        m = 0.01
        chunks = [torch.randn(chunk_sz, 6) for _ in range(steps)]

        # Reference O(T^2) matrix (newest chunk at t gets exp(0)=1.0, older at i get exp(-m*(t-i)))
        mat = torch.zeros([steps + chunk_sz, steps + chunk_sz, 6])
        w_ref = torch.exp(-m * torch.arange(chunk_sz, dtype=torch.float32))
        ref_out = []
        for t in range(steps):
            mat[[t], t : t + chunk_sz] = chunks[t]
            col = mat[:, t]
            active_idx = torch.nonzero(torch.all(col != 0, axis=1), as_tuple=False).squeeze(-1)
            pop = col[active_idx]
            offsets = t - active_idx
            w = w_ref[offsets]
            w = w / w.sum()
            ref_out.append((pop * w.unsqueeze(-1)).sum(dim=0).numpy())

        ens = TemporalEnsembler(effective_chunk=chunk_sz, m=m)
        for t in range(steps):
            got = ens.update(t, chunks[t])
            self.assertTrue(all(abs(a - b) < 1e-5 for a, b in zip(got.tolist(), ref_out[t].tolist())))

        # Verify newest chunk receives strictly greater weight than uniform (0.1) or oldest-first (<0.1)
        ens2 = TemporalEnsembler(effective_chunk=10, m=0.1)
        for t in range(9):
            ens2.update(t, torch.zeros(10, 6))
        got_jump = ens2.update(9, torch.ones(10, 6))
        self.assertGreater(float(got_jump[0]), 0.10)

    def test_temporal_ensembler_interval_2_matches_sim_eval(self):
        torch.manual_seed(42)
        chunk_sz = 30
        steps = 120
        m = 0.02
        chunks = [torch.randn(chunk_sz, 6) for _ in range(steps)]

        # Reference O(T^2) matrix matching scripts/04_eval_sim.py (inference_interval=2)
        all_time_actions = torch.zeros([steps, steps + chunk_sz, 6])
        action_pop = [False] * steps
        ens = TemporalEnsembler(effective_chunk=chunk_sz, m=m)

        for t in range(steps):
            if t % 2 == 0:
                all_time_actions[t, t : t + chunk_sz] = chunks[t]
                action_pop[t] = True
                got = ens.update(t, chunks[t])
            else:
                got = ens.update(t, None)

            h_start = max(0, t - chunk_sz + 1)
            acts, ws = [], []
            for i in range(h_start, t + 1):
                if action_pop[i]:
                    acts.append(all_time_actions[i, t])
                    ws.append(torch.exp(torch.tensor(-m * (t - i), dtype=torch.float32)))
            w_t = torch.stack(ws)
            w_t = w_t / w_t.sum()
            ref = (torch.stack(acts, dim=0) * w_t.unsqueeze(-1)).sum(dim=0)
            self.assertTrue(all(abs(float(a) - float(b)) < 1e-5 for a, b in zip(got.tolist(), ref.tolist())))

    def test_sanitize_statuses_rejects_corrupted_positions(self):
        calib = _load_real_calib()
        statuses = {
            1: {"position": 2000},
            2: {"position": 2000},
            3: {"position": -5},     # decoded from 0x8005
            4: {"position": 4095},   # far outside j4 follower_max (3300+150)
            5: {"position": 1800},
            6: {"position": 1400},
        }
        cleaned = sanitize_statuses(statuses, calib["joints"], calib["gripper"])
        self.assertIsNotNone(cleaned[1])
        self.assertIsNone(cleaned[3])
        self.assertIsNone(cleaned[4])
        self.assertIsNotNone(cleaned[6])

    def test_compute_hsv_cube_state_empty_and_red_box(self):
        self.assertEqual(compute_hsv_cube_state(None).tolist(), [0.0, 0.0, 0.0, 0.0])
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        self.assertEqual(compute_hsv_cube_state(blank).tolist(), [0.0, 0.0, 0.0, 0.0])

        img = np.zeros((480, 640, 3), dtype=np.uint8)
        # Centered at (x=480, y=120) -> u=+0.5, v=-0.5; size 40x40
        img[100:141, 460:501] = (10, 10, 220)
        st = compute_hsv_cube_state(img)
        self.assertEqual(float(st[0]), 1.0)
        self.assertAlmostEqual(float(st[1]), 0.5, delta=0.02)
        self.assertAlmostEqual(float(st[2]), -0.5, delta=0.02)
        self.assertGreater(float(st[3]), 0.0)


class TestActionSafetyClamps(unittest.TestCase):
    def setUp(self):
        calib = _load_real_calib()
        self.joints_cfg = calib["joints"]
        self.gripper_cfg = calib["gripper"]

    def test_free_motion_step_rate_limit(self):
        j3_mid = (self.joints_cfg["joint_3"]["follower_min"] + self.joints_cfg["joint_3"]["follower_max"]) // 2
        actual = {i: 2000 for i in range(1, 7)}
        actual[3] = j3_mid
        actual[6] = 1500
        last_sent = dict(actual)
        raw_goals = {1: 2300, 2: 2000, 3: j3_mid, 4: 2000, 5: 2000, 6: 2200}

        out = apply_action_safety_clamps(
            raw_goals, actual, last_sent, self.joints_cfg, self.gripper_cfg, max_step_deg=5.0, max_lead_deg=8.0
        )
        arm_ticks = int(round(5.0 * 4096.0 / 360.0))
        grip_ticks = int(round(10.0 * 4096.0 / 360.0))
        self.assertEqual(out[1], 2000 + arm_ticks)
        self.assertEqual(out[6], 1500 + grip_ticks)

    def test_anti_windup_pins_goal_near_actual_while_gripper_free(self):
        j3_start = (self.joints_cfg["joint_3"]["follower_min"] + self.joints_cfg["joint_3"]["follower_max"]) // 2
        actual = {1: 2000, 2: 2000, 3: j3_start, 4: 2000, 5: 2000, 6: 1350}
        last_sent = {}
        lead_ticks = int(round(8.0 * 4096.0 / 360.0))

        # J3이 j3_start에 끼어 움직이지 않는 동안 정책이 계속 크게 아래(j3_start + 700)를 지령 + 그리퍼는 개방(2450) 지령
        for _ in range(50):
            goals = {1: 2000, 2: 2000, 3: j3_start + 700, 4: 2000, 5: 2000, 6: 2450}
            clamped = apply_action_safety_clamps(
                goals, actual, last_sent, self.joints_cfg, self.gripper_cfg, max_step_deg=5.0, max_lead_deg=8.0
            )
            last_sent.update(clamped)

        # J3 목표값은 실제 위치 j3_start + lead_ticks(91)에서 더 이상 불어나지 않아야 함
        self.assertEqual(last_sent[3], j3_start + lead_ticks)
        # 그리퍼(ID 6)는 joint_6와 gripper 범위의 교집합 상한(2421)으로 안전 클램프됨 (L5)
        _, grip_hi = get_safe_gripper_bounds(self.joints_cfg, self.gripper_cfg)
        self.assertEqual(grip_hi, 2421)
        self.assertEqual(last_sent[6], 2421)

    def test_none_read_freezes_goal_instead_of_windup(self):
        # M2: J3 응답이 None일 때 last_sent[3]에서 멈춰야 함 (max_step_deg 누적 금지)
        j3_mid = (self.joints_cfg["joint_3"]["follower_min"] + self.joints_cfg["joint_3"]["follower_max"]) // 2
        j3_prev = j3_mid + 91
        actual = {1: 2000, 2: 2000, 3: None, 4: 2000, 5: 2000, 6: 1500}
        last_sent = {1: 2000, 2: 2000, 3: j3_prev, 4: 2000, 5: 2000, 6: 1500}
        goals = {1: 2000, 2: 2000, 3: j3_mid + 500, 4: 2000, 5: 2000, 6: 1500}
        clamped = apply_action_safety_clamps(
            goals, actual, last_sent, self.joints_cfg, self.gripper_cfg, max_step_deg=5.0, max_lead_deg=8.0
        )
        self.assertEqual(clamped[3], j3_prev)

    def test_joint_limit_clamping_with_negative_direction(self):
        joints_cfg = json.loads(json.dumps(self.joints_cfg))
        joints_cfg["joint_3"]["direction"] = -1
        j3_hi = joints_cfg["joint_3"]["follower_max"]
        actual = {i: 2000 for i in range(1, 7)}
        actual[3] = j3_hi - 12
        actual[6] = 1350
        goals = {1: 2000, 2: 2000, 3: j3_hi + 300, 4: 2000, 5: 2000, 6: 1200}

        clamped = apply_action_safety_clamps(
            goals, actual, {}, joints_cfg, self.gripper_cfg, max_step_deg=5.0, max_lead_deg=8.0
        )
        self.assertEqual(clamped[3], j3_hi)
        self.assertEqual(clamped[6], self.gripper_cfg["follower_close"])


class TestSafetyMonitor(unittest.TestCase):
    def setUp(self):
        self.calib = _load_real_calib()
        self.joints_cfg = self.calib["joints"]
        self.cfg = SafetyConfig()

    @staticmethod
    def _healthy_statuses(pos_map=None):
        st = {}
        for i in range(1, 7):
            p = pos_map[i] if pos_map else 2000
            st[i] = {
                "id": i,
                "position": p,
                "speed": 100,
                "load": 100,
                "load_pct": 10.0,
                "voltage": 7.4,
                "temperature": 35,
                "hw_status": 0,
                "moving": 1,
                "current_ma": 200.0,
            }
        return st

    def test_transient_load_spike_does_not_trip(self):
        mon = SafetyMonitor(self.cfg)
        prev = {i: 2000 for i in range(1, 7)}
        st = self._healthy_statuses()
        st[3]["load_pct"] = 85.0
        st[3]["current_ma"] = 1800.0
        self.assertIsNone(mon.check(st, prev, self.joints_cfg))
        st_ok = self._healthy_statuses()
        self.assertIsNone(mon.check(st_ok, prev, self.joints_cfg))
        self.assertEqual(mon.overload_streaks[3], 0)

    def test_sustained_overload_trips_on_time_and_j2_descent_fk(self):
        mon = SafetyMonitor(self.cfg)
        # C1: J2=0.70 cap -> 61.6% threshold; real descent J2 +10deg pushes EE down -> pushing_down=True
        j2_act = rad_to_raw(0.2, self.joints_cfg["joint_2"]["follower_zero"], self.joints_cfg["joint_2"]["direction"])
        j2_sent = rad_to_raw(0.35, self.joints_cfg["joint_2"]["follower_zero"], self.joints_cfg["joint_2"]["direction"])
        prev = {i: 2000 for i in range(1, 7)}
        prev[2] = j2_sent
        pos_map = {i: 2000 for i in range(1, 7)}
        pos_map[2] = j2_act

        for _ in range(4):
            st = self._healthy_statuses(pos_map)
            st[2]["load_pct"] = 63.0
            self.assertIsNone(mon.check(st, prev, self.joints_cfg, dt_sec=0.033))
        st = self._healthy_statuses(pos_map)
        st[2]["load_pct"] = 63.0
        trip = mon.check(st, prev, self.joints_cfg, dt_sec=0.033)
        self.assertIsNotNone(trip)
        self.assertEqual(trip["type"], "OVERLOAD")
        self.assertEqual(trip["joint"], 2)
        self.assertTrue(trip["pushing_down"])

    def test_overload_fires_on_j1_j4_j5_with_default_torque_caps(self):
        # C1: J5 cap=0.55 -> thr=48.4%, J4 cap=0.60 -> thr=52.8%, J1 cap=0.60 -> thr=52.8%
        for joint_id, load_val in ((1, 55.0), (4, 55.0), (5, 51.0)):
            mon = SafetyMonitor(SafetyConfig())
            prev = {i: 2000 for i in range(1, 7)}
            trip = None
            for _ in range(6):
                st = self._healthy_statuses()
                st[joint_id]["load_pct"] = load_val
                trip = mon.check(st, prev, self.joints_cfg, dt_sec=0.04)
                if trip is not None:
                    break
            self.assertIsNotNone(trip, f"Expected OVERLOAD trip on J{joint_id} at {load_val}%")
            self.assertEqual(trip["type"], "OVERLOAD")
            self.assertEqual(trip["joint"], joint_id)

    def test_time_based_streaks_at_10hz_and_scaled_follow_err(self):
        # H3 & H4: 10Hz (dt=0.10s) -> 2 frames reach 0.20s; max_lead_deg=5.0 auto-scales follow err to 3.75deg
        cfg = SafetyConfig(max_lead_deg=5.0)
        mon = SafetyMonitor(cfg)
        self.assertAlmostEqual(mon.effective_follow_err_deg(), 3.75, places=2)

        prev = {i: 2000 for i in range(1, 7)}
        prev[3] = 2050  # ~4.4deg >= 3.75deg
        st1 = self._healthy_statuses()
        st1[3]["speed"] = 5
        st1[3]["load_pct"] = 35.0
        self.assertIsNone(mon.check(st1, prev, self.joints_cfg, dt_sec=0.10))
        st2 = self._healthy_statuses()
        st2[3]["speed"] = 5
        st2[3]["load_pct"] = 35.0
        trip = mon.check(st2, prev, self.joints_cfg, dt_sec=0.10)
        self.assertIsNotNone(trip)
        self.assertEqual(trip["type"], "STALL")
        self.assertEqual(trip["joint"], 3)

    def test_j3_descent_fk_pushing_down_matches_expert_policy(self):
        # M1: expert pre_grasp->grasp lowers EE by decreasing J3 (e.g. 95deg -> 81deg at q2=23.3deg)
        j2_raw = rad_to_raw(float(__import__("numpy").radians(23.3)), self.joints_cfg["joint_2"]["follower_zero"], self.joints_cfg["joint_2"]["direction"])
        j3_act = rad_to_raw(float(__import__("numpy").radians(95.0)), self.joints_cfg["joint_3"]["follower_zero"], self.joints_cfg["joint_3"]["direction"])
        j3_sent = rad_to_raw(float(__import__("numpy").radians(81.0)), self.joints_cfg["joint_3"]["follower_zero"], self.joints_cfg["joint_3"]["direction"])
        st = self._healthy_statuses({1: 2000, 2: j2_raw, 3: j3_act, 4: 2000, 5: 2000, 6: 1500})
        prev = {1: 2000, 2: j2_raw, 3: j3_sent, 4: 2000, 5: 2000, 6: 1500}
        self.assertTrue(SafetyMonitor._is_pushing_down(3, st, prev, self.joints_cfg))

        # Lifting J3 up (75deg -> 90deg at fixed J2=23.3deg increases wrist_z_up) => False
        j3_act_low = rad_to_raw(float(__import__("numpy").radians(75.0)), self.joints_cfg["joint_3"]["follower_zero"], self.joints_cfg["joint_3"]["direction"])
        j3_sent_up = rad_to_raw(float(__import__("numpy").radians(90.0)), self.joints_cfg["joint_3"]["follower_zero"], self.joints_cfg["joint_3"]["direction"])
        st_low = self._healthy_statuses({1: 2000, 2: j2_raw, 3: j3_act_low, 4: 2000, 5: 2000, 6: 1500})
        prev_up = {1: 2000, 2: j2_raw, 3: j3_sent_up, 4: 2000, 5: 2000, 6: 1500}
        self.assertFalse(SafetyMonitor._is_pushing_down(3, st_low, prev_up, self.joints_cfg))

    def test_blocked_stall_trips_under_anti_windup(self):
        mon = SafetyMonitor(self.cfg)
        prev = {i: 2000 for i in range(1, 7)}
        prev[3] = 2091  # 8.0deg 선행 (>= eff_follow_err 6.0)
        for _ in range(5):
            st = self._healthy_statuses()
            st[3]["speed"] = 5
            st[3]["load_pct"] = 35.0
            self.assertIsNone(mon.check(st, prev, self.joints_cfg, dt_sec=0.034))
        st = self._healthy_statuses()
        st[3]["speed"] = 5
        st[3]["load_pct"] = 35.0
        trip = mon.check(st, prev, self.joints_cfg, dt_sec=0.034)
        self.assertIsNotNone(trip)
        self.assertEqual(trip["type"], "STALL")
        self.assertEqual(trip["joint"], 3)

    def test_gripper_load_and_arm_angle_limit_bit_do_not_false_trip(self):
        mon = SafetyMonitor(self.cfg)
        prev = {i: 2000 for i in range(1, 7)}
        prev[6] = 1300
        for _ in range(12):
            st = self._healthy_statuses()
            st[6]["position"] = 1480
            st[6]["speed"] = 0
            st[6]["load_pct"] = 90.0
            st[6]["current_ma"] = 1600.0
            st[6]["hw_status"] = 0x20  # 그리퍼 overload bit
            st[3]["hw_status"] = 0x10  # L6: 팔 각도 한계 비트 단독 설정은 치명 트립 안 함
            self.assertIsNone(mon.check(st, prev, self.joints_cfg, dt_sec=0.04))

        # 그리퍼 전압/센서/과열 비트(0x01~0x04)는 즉시 차단
        st = self._healthy_statuses()
        st[6]["hw_status"] = 0x04
        trip = mon.check(st, prev, self.joints_cfg, dt_sec=0.04)
        self.assertIsNotNone(trip)
        self.assertEqual(trip["type"], "HW_ERROR")
        self.assertEqual(trip["joint"], 6)

    def test_hw_error_temp_sag_and_comm_loss(self):
        mon = SafetyMonitor(self.cfg)
        prev = {i: 2000 for i in range(1, 7)}

        st = self._healthy_statuses()
        st[3]["hw_status"] = 0x08  # 과전류 비트
        trip = mon.check(st, prev, self.joints_cfg, dt_sec=0.034)
        self.assertIsNotNone(trip)
        self.assertEqual(trip["type"], "HW_ERROR")

        mon.reset()
        # 1프레임 150°C ADC 노이즈 스파이크는 트립하지 않고 정상 온도 복귀 시 카운터 초기화
        st = self._healthy_statuses()
        st[2]["temperature"] = 150
        self.assertIsNone(mon.check(st, prev, self.joints_cfg, dt_sec=0.034))
        st_ok = self._healthy_statuses()
        st_ok[2]["temperature"] = 31
        self.assertIsNone(mon.check(st_ok, prev, self.joints_cfg, dt_sec=0.034))
        self.assertEqual(mon.over_temp_frames[2], 0)
        self.assertEqual(mon.over_temp_time_s[2], 0.0)

        # 연속 3프레임 & 0.20s 이상 과열 지속 시 OVER_TEMP 트립
        for _ in range(2):
            st = self._healthy_statuses()
            st[2]["temperature"] = 66
            self.assertIsNone(mon.check(st, prev, self.joints_cfg, dt_sec=0.07))
        st = self._healthy_statuses()
        st[2]["temperature"] = 66
        trip = mon.check(st, prev, self.joints_cfg, dt_sec=0.07)
        self.assertIsNotNone(trip)
        self.assertEqual(trip["type"], "OVER_TEMP")
        self.assertEqual(trip["joint"], 2)

        mon.reset()
        for _ in range(2):
            st = self._healthy_statuses()
            st[3]["voltage"] = 5.2  # 5.2V < 7.4V * 0.78 (= 5.77V)
            self.assertIsNone(mon.check(st, prev, self.joints_cfg, dt_sec=0.03, baseline_voltage=7.4))
        st = self._healthy_statuses()
        st[3]["voltage"] = 5.2
        trip = mon.check(st, prev, self.joints_cfg, dt_sec=0.03, baseline_voltage=7.4)
        self.assertIsNotNone(trip)
        self.assertEqual(trip["type"], "VOLTAGE_SAG")

        mon.reset()
        for _ in range(4):
            st = self._healthy_statuses()
            st[3] = None
            self.assertIsNone(mon.check(st, prev, self.joints_cfg, dt_sec=0.034))
        st = self._healthy_statuses()
        st[3] = None
        trip = mon.check(st, prev, self.joints_cfg, dt_sec=0.034)
        self.assertIsNotNone(trip)
        self.assertEqual(trip["type"], "COMM_LOST")
        self.assertEqual(trip["joint"], 3)


class TestRecoveryAndStopBehavior(unittest.TestCase):
    def _make_deployer(self, direction_j2: int = 1, direction_j3: int = 1):
        calib = _load_real_calib()
        calib["joints"]["joint_2"]["direction"] = direction_j2
        calib["joints"]["joint_3"]["direction"] = direction_j3
        d = RealRobotDeployer.__new__(RealRobotDeployer)
        d.fps = 30
        d.dt = 1.0 / 30.0
        d.joints_cfg = calib["joints"]
        d.gripper_cfg = calib["gripper"]
        d.safety_cfg = SafetyConfig()
        d.unsafe_full_torque = False
        d.safety_monitor = SafetyMonitor(d.safety_cfg)
        d._last_safety_trip = None
        d._baseline_voltage = 7.4
        d._abort_requested = False
        d._warned_range_joints = set()
        d._last_overrun_warn_ts = 0.0
        d.rest_pos = {i: 2000 for i in range(1, 7)}
        d.obs_pos = {i: 1500 for i in range(1, 7)}
        d.home_pos = dict(d.rest_pos)
        d.show_preview = False
        d._stopped = False
        d.running = True
        d._telemetry_file = None
        d._telemetry_writer = None
        d._telemetry_rows = 0
        d.camera_cap = MagicMock()
        d.driver = MagicMock()
        d.driver.ser = MagicMock()
        d.driver.ser.is_open = True
        return d

    def test_downward_jam_retracts_upward_via_j2_even_with_dir_minus_1(self):
        for direction_j2 in (1, -1):
            d = self._make_deployer(direction_j2=direction_j2, direction_j3=1)
            j2_cur = rad_to_raw(0.4, d.joints_cfg["joint_2"]["follower_zero"], direction_j2)
            statuses = {
                i: {"position": 2000, "speed": 100, "load_pct": 10.0, "current_ma": 200.0, "hw_status": 0}
                for i in range(1, 7)
            }
            statuses[2]["position"] = j2_cur
            # 후퇴 중 정상 부하 응답 (1~5번 팔 관절 전체 응답)
            d.driver.read_statuses.return_value = {
                j: {"position": (j2_cur if j == 2 else 2000), "speed": 100, "load_pct": 15.0, "current_ma": 250.0, "hw_status": 0}
                for j in ARM_JOINT_IDS
            }
            trip = {"type": "OVERLOAD", "joint": 3, "message": "test jam", "pushing_down": True}
            d._handle_safety_trip(trip, statuses, {i: 2000 for i in range(1, 7)}, {2: j2_cur, 3: 2080})

            calls = d.driver.sync_write_positions.call_args_list
            self.assertGreaterEqual(len(calls), 11)  # 1 hold + 10 retract steps
            first_hold = calls[0].args[0]
            self.assertEqual(first_hold[2], j2_cur)
            self.assertEqual(first_hold[3], 2000)

            final_cmd = calls[-1].args[0]
            j2_cfg = d.joints_cfg["joint_2"]
            j3_cfg = d.joints_cfg["joint_3"]
            r2_start = raw_to_rad(j2_cur, j2_cfg["follower_zero"], direction_j2)
            r2_end = raw_to_rad(final_cmd[2], j2_cfg["follower_zero"], direction_j2)
            r3 = raw_to_rad(final_cmd[3], j3_cfg["follower_zero"], 1)
            self.assertLess(r2_end, r2_start)
            self.assertGreater(compute_wrist_z_up(r2_end, r3), compute_wrist_z_up(r2_start, r3))

    def test_retract_aborts_at_0_50_cap_load_or_no_progress(self):
        # H7: 0.50 cap에서 46% 부하 (기존 65% 미만) 시 step2 중단(4회) + 무진전 스톨 시 step6 중단(8회 < 전체 11회)
        for bad_load, bad_spd, bad_pos2, expected_max in (
            (46.0, 100, 1995, 4),
            (20.0, 5, 2000, 8),
        ):
            d = self._make_deployer()
            statuses = {
                i: {"position": 2000, "speed": 0, "load_pct": 10.0, "current_ma": 200.0, "hw_status": 0}
                for i in range(1, 7)
            }
            d.driver.read_statuses.return_value = {
                j: {"position": bad_pos2 if j == 2 else 2000, "speed": bad_spd, "load_pct": bad_load, "current_ma": 900.0, "hw_status": 0}
                for j in ARM_JOINT_IDS
            }
            trip = {"type": "STALL", "joint": 3, "message": "test jam", "pushing_down": True}
            d._handle_safety_trip(trip, statuses, {i: 2000 for i in range(1, 7)}, {3: 2080})
            self.assertLessEqual(len(d.driver.sync_write_positions.call_args_list), expected_max)
            self.assertLess(len(d.driver.sync_write_positions.call_args_list), 11)

    def test_comm_lost_hold_omits_lost_joint_id(self):
        # L3: COMM_LOST 시 응답 없는 J3은 sync_write_positions에서 제외
        d = self._make_deployer()
        statuses = {i: {"position": 2100} for i in range(1, 7)}
        statuses[3] = None
        trip_comm = {"type": "COMM_LOST", "joint": 3, "message": "lost j3", "pushing_down": False}
        d._handle_safety_trip(trip_comm, statuses, {i: 2100 for i in range(1, 7)}, {3: 2100})
        sent_dict = d.driver.sync_write_positions.call_args_list[0].args[0]
        self.assertNotIn(3, sent_dict)
        self.assertIn(2, sent_dict)

    def test_pan_jam_or_upward_jam_only_holds(self):
        d = self._make_deployer()
        statuses = {i: {"position": 2100} for i in range(1, 7)}
        trip_pan = {"type": "STALL", "joint": 1, "message": "pan jam", "pushing_down": False}
        d._handle_safety_trip(trip_pan, statuses, {i: 2100 for i in range(1, 7)}, {1: 2180})
        self.assertEqual(len(d.driver.sync_write_positions.call_args_list), 1)
        d.driver.read_statuses.assert_not_called()

    def test_stop_returns_to_rest_pos_not_obs_pos_and_soft_releases(self):
        # H6: 정상 종료 시 obs_pos가 아니라 초기 rest_pos로 복귀 후 단계적 토크 감압 + 해제
        d = self._make_deployer()
        d.return_to_home = MagicMock(return_value=True)
        d.stop()
        d.return_to_home.assert_called_once_with(target_pos=d.rest_pos)
        self.assertEqual(d.driver.set_torque_limits.call_count, 4)  # 0.45, 0.30, 0.18, 0.08
        d.driver.set_all_torques.assert_called_once()
        self.assertFalse(d.driver.set_all_torques.call_args.args[1])

    def test_stop_skips_homing_after_safety_trip_or_abort(self):
        for flag in ("trip", "abort"):
            d = self._make_deployer()
            if flag == "trip":
                d._last_safety_trip = {"type": "OVERLOAD", "joint": 3, "message": "jam"}
            else:
                d._abort_requested = True
            d.return_to_home = MagicMock()
            d.stop()
            d.return_to_home.assert_not_called()
            d.driver.set_all_torques.assert_called_once()

    def test_read_positions_checked_and_return_to_home_rejects_none_reads(self):
        # H5: 읽기 실패 시 connect/return_to_home이 None 산술로 크래시하지 않고 안전 중단
        d = self._make_deployer()
        d.driver.read_positions.return_value = {1: 2000, 2: 2000, 3: None, 4: 2000, 5: 2000, 6: 1400}
        with self.assertRaises(RuntimeError):
            d._read_all_positions_checked(retries=2)
        self.assertFalse(d.return_to_home(duration=0.3))
        d.driver.sync_write_positions.assert_not_called()

    def test_resume_from_safety_trip_checks_health_and_reapplies_caps(self):
        # M3: 과열 또는 치명 비트 지속 시 재개 거부, 정상 시 래치 해제 및 토크 상한 재검증 후 허용
        d = self._make_deployer()
        d._last_safety_trip = {"type": "OVER_TEMP", "joint": 3, "message": "hot"}
        d.driver.read_statuses.return_value = {
            i: {"position": 2000, "temperature": 68 if i == 3 else 35, "hw_status": 0}
            for i in range(1, 7)
        }
        self.assertFalse(d._resume_from_safety_trip())
        self.assertIsNotNone(d._last_safety_trip)

        # 정상 온도 + 래치 해제 가능 상태 -> OFF/ON 사이클 + verify -> 재개 성공
        healthy = {
            i: {"position": 2000, "temperature": 38, "hw_status": 0x20 if i == 3 else 0}
            for i in range(1, 7)
        }
        cleared = {i: {"position": 2000, "temperature": 38, "hw_status": 0} for i in range(1, 7)}
        d.driver.read_statuses.side_effect = [healthy, cleared]
        d.driver.set_torque_limits.return_value = {i: True for i in range(1, 7)}
        self.assertTrue(d._resume_from_safety_trip())
        self.assertIsNone(d._last_safety_trip)
        self.assertEqual(d.driver.set_all_torques.call_count, 2)  # False then True


class _MemoryMockSerial:
    """STS3215 INST_READ 요청 패킷 체크섬을 검증하고 0..70 바이트 메모리 응답을 생성하는 모의 시리얼."""

    def __init__(self, mem_bytes, drop_once_addr=None):
        self.mem = [int(b) & 0xFF for b in mem_bytes]
        self.drop_once_addr = drop_once_addr
        self._dropped = False
        self._rx = bytearray()
        self._pos = 0
        self.is_open = True
        self.read_requests = []

    def flushInput(self):
        self._rx.clear()
        self._pos = 0

    def flushOutput(self):
        pass

    def flush(self):
        pass

    def write(self, data):
        pkt = list(bytes(data))
        if len(pkt) < 8 or pkt[0] != 0xFF or pkt[1] != 0xFF:
            raise AssertionError(f"Malformed packet header: {pkt}")
        sid, length, inst = pkt[2], pkt[3], pkt[4]
        params = pkt[5:-1]
        chk = pkt[-1]
        expected_chk = STS3215Driver._calc_checksum(sid, length, inst, params)
        if chk != expected_chk:
            raise AssertionError(f"Bad TX checksum: got={chk:#x}, expected={expected_chk:#x}")
        if inst != STS3215Driver.INST_READ or len(params) != 2:
            raise AssertionError(f"Expected INST_READ(2 params), got inst={inst}, params={params}")

        start_addr, read_len = params[0], params[1]
        self.read_requests.append((sid, start_addr, read_len))

        if self.drop_once_addr is not None and start_addr == self.drop_once_addr and not self._dropped:
            self._dropped = True
            self._rx = bytearray()
            self._pos = 0
            return len(pkt)

        payload = self.mem[start_addr : start_addr + read_len]
        resp_len = len(payload) + 2
        resp_chk = STS3215Driver._calc_checksum(sid, resp_len, 0, payload)
        self._rx = bytearray([0xFF, 0xFF, sid, resp_len, 0] + payload + [resp_chk])
        self._pos = 0
        return len(pkt)

    def read(self, n: int) -> bytes:
        chunk = bytes(self._rx[self._pos : self._pos + n])
        self._pos += len(chunk)
        return chunk


def _build_sample_memory(servo_id: int = 3, homing_raw: int = 125) -> list:
    """검증용 STS3215 71바이트(EEPROM 0..39 + RAM 40..70) 샘플 메모리 생성."""
    mem = [0] * STS3215_MEMORY_SIZE
    mem[0], mem[1], mem[3], mem[4] = 3, 10, 9, 3  # Firmware 3.10, Servo 9.3
    mem[5] = servo_id
    mem[6] = 0  # Baud 0 = 1Mbps
    mem[7] = 0
    mem[8] = 1
    mem[9], mem[10] = 107 & 0xFF, (107 >> 8) & 0xFF
    mem[11], mem[12] = 2073 & 0xFF, (2073 >> 8) & 0xFF
    mem[13] = 70
    mem[14], mem[15] = 140, 40
    mem[16], mem[17] = 600 & 0xFF, (600 >> 8) & 0xFF  # Max_Torque_Limit = 600 (60.0%)
    mem[18] = 0x0C
    mem[19] = 0x2D  # Volt | Temp | Current | Overload
    mem[20] = 0x2F
    mem[21], mem[22], mem[23] = 32, 32, 0
    mem[24], mem[25] = 16, 0
    mem[26], mem[27] = 1, 1
    mem[28], mem[29] = 260 & 0xFF, (260 >> 8) & 0xFF
    mem[30] = 1
    mem[31], mem[32] = homing_raw & 0xFF, (homing_raw >> 8) & 0xFF
    mem[33] = 0  # Operating_Mode = Position
    mem[34], mem[35], mem[36] = 20, 40, 60
    mem[37], mem[38], mem[39] = 10, 200, 10
    # RAM 40..70
    mem[40] = 1  # Torque_Enable = ON
    mem[41] = 50
    mem[42], mem[43] = 2048 & 0xFF, (2048 >> 8) & 0xFF
    mem[44], mem[45] = 0, 0
    mem[46], mem[47] = 1600 & 0xFF, (1600 >> 8) & 0xFF
    mem[48], mem[49] = 700 & 0xFF, (700 >> 8) & 0xFF
    mem[55] = 1  # Lock = Locked
    mem[56], mem[57] = 2048 & 0xFF, (2048 >> 8) & 0xFF  # Present_Position
    mem[58], mem[59] = 0, 0
    load_raw = 0x0400 | 255  # bit10 sign-magnitude -> -255 (-25.5%)
    mem[60], mem[61] = load_raw & 0xFF, (load_raw >> 8) & 0xFF
    mem[62] = 123  # Present_Voltage = 12.3 V
    mem[63] = 38   # Present_Temperature = 38 °C
    mem[64] = 0
    mem[65] = 0
    mem[66] = 0
    tgt_raw = 0x8000 | 120  # bit15 sign-magnitude -> -120
    mem[67], mem[68] = tgt_raw & 0xFF, (tgt_raw >> 8) & 0xFF
    cur_raw = 0x8000 | 40   # bit15 sign-magnitude -> -40 (-260.0 mA)
    mem[69], mem[70] = cur_raw & 0xFF, (cur_raw >> 8) & 0xFF
    return mem


class TestSTS3215MemoryDump(unittest.TestCase):
    def test_control_table_covers_0_to_70_contiguously(self):
        seen = {}
        for spec in STS3215_CONTROL_TABLE:
            for a in range(spec["addr"], spec["addr"] + spec["size"]):
                self.assertNotIn(a, seen, f"Duplicate control table byte at addr={a}")
                seen[a] = spec["area"]
                if a < 40:
                    self.assertEqual(spec["area"], "EEPROM")
                else:
                    self.assertEqual(spec["area"], "RAM")
        self.assertEqual(sorted(seen.keys()), list(range(STS3215_MEMORY_SIZE)))

    def test_chunked_read_and_retry_across_71_bytes(self):
        mem = _build_sample_memory(servo_id=3, homing_raw=0x0800 | 570)
        drv = STS3215Driver("/dev/null", timeout=0.01)
        mock_ser = _MemoryMockSerial(mem, drop_once_addr=32)
        drv.ser = mock_ser

        dump = drv.read_all_memory(3)
        self.assertIsNotNone(dump)
        self.assertEqual(dump["raw_bytes"], mem)
        # 32 + 32(drop->retry 32) + 7 = 4번의 read 요청 발생
        self.assertEqual(mock_ser.read_requests, [(3, 0, 32), (3, 32, 32), (3, 32, 32), (3, 64, 7)])

        ee = drv.read_eeprom(3)
        ram = drv.read_ram(3)
        self.assertIsNotNone(ee)
        self.assertIsNotNone(ram)
        self.assertEqual(sum(r["size"] for r in ee), 40)
        self.assertEqual(sum(r["size"] for r in ram), 31)

    def test_parse_memory_dump_encodings_and_formats(self):
        for homing_raw, expected_homing in ((125, 125), (0x0800 | 570, -570)):
            mem = _build_sample_memory(servo_id=3, homing_raw=homing_raw)
            by_name = {r["name"]: r for r in STS3215Driver.parse_memory_dump(mem, base_addr=0)}
            self.assertEqual(by_name["Homing_Offset"]["value"], expected_homing)
            self.assertEqual(by_name["Present_Load"]["value"], -255)
            self.assertIn("-25.5%", by_name["Present_Load"]["formatted"])
            self.assertEqual(by_name["Present_Position"]["value"], 2048)
            self.assertEqual(by_name["Target_Position"]["value"], -120)
            self.assertEqual(by_name["Present_Current"]["value"], -40)
            self.assertIn("-260.0 mA", by_name["Present_Current"]["formatted"])
            self.assertEqual(by_name["Max_Torque_Limit"]["value"], 600)
            self.assertIn("60.0%", by_name["Max_Torque_Limit"]["formatted"])
            self.assertIn("12.3 V", by_name["Present_Voltage"]["formatted"])
            self.assertEqual(by_name["Unloading_Condition"]["formatted"], "0x2D (Volt, Temp, Current, Overload)")
            self.assertEqual(by_name["Baud_Rate"]["formatted"], "0 (1,000,000 bps)")
            self.assertEqual(by_name["Operating_Mode"]["formatted"], "0 (Position)")
            self.assertEqual(by_name["Lock"]["formatted"], "1 (Locked)")

    def test_cli_table_and_hex_formatters(self):
        drv1 = STS3215Driver("/dev/null", timeout=0.01)
        drv1.ser = _MemoryMockSerial(_build_sample_memory(servo_id=1, homing_raw=0))
        d1 = read_section_memory(drv1, 1, "all")

        drv3 = STS3215Driver("/dev/null", timeout=0.01)
        drv3.ser = _MemoryMockSerial(_build_sample_memory(servo_id=3, homing_raw=0x0800 | 570))
        d3 = read_section_memory(drv3, 3, "all")

        single_all = format_single_motor_table(d3, section="all", hide_reserved=False)
        single_no_res = format_single_motor_table(d3, section="eeprom", hide_reserved=True)
        self.assertIn("Homing_Offset", single_all)
        self.assertIn("Reserved_50", single_all)
        self.assertNotIn("Reserved_02", single_no_res)
        self.assertNotIn("Present_Position", single_no_res)

        cmp_txt = format_compare_table({1: d1, 3: d3}, section="all", hide_reserved=True)
        self.assertIn("ID 1", cmp_txt)
        self.assertIn("ID 3", cmp_txt)
        self.assertIn("* 31..32", cmp_txt)  # Homing_Offset differs across motors

        hex_txt = format_raw_hex_dump(d3["raw_bytes"], base_addr=0)
        self.assertIn("0x00 (00):", hex_txt)
        self.assertIn("0x40 (64):", hex_txt)


if __name__ == "__main__":
    unittest.main(verbosity=2)
