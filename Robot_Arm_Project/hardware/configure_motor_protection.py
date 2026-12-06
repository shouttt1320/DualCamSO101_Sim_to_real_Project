#!/usr/bin/env python3
"""Feetech STS3215 내장 EEPROM 과부하·최대토크 보호 레지스터 점검 및 설정 CLI.

기본 실행(인자 없음)은 읽기 전용으로 현재 EEPROM 설정값과 공장 기본값 잔존 여부만 점검합니다.
실제로 서보 EEPROM에 안전 보호값을 기록하고 검증하려면 `--apply`를 지정하세요.
"""

import argparse
import json
import os
import sys
import time
from typing import Dict, List

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

try:
    from hardware.identify_arms import find_port_by_serial
    from hardware.sts3215_driver import STS3215Driver
except ImportError:
    from identify_arms import find_port_by_serial
    from sts3215_driver import STS3215Driver


RECOMMENDED_EEPROM_PROFILE: Dict[int, Dict[str, int]] = {
    1: {"max_torque_limit": 600, "overload_torque": 55, "protection_time": 40, "protective_torque": 20, "protection_current": 230, "unloading_condition": 0x2D},
    2: {"max_torque_limit": 700, "overload_torque": 60, "protection_time": 40, "protective_torque": 20, "protection_current": 260, "unloading_condition": 0x2D},
    3: {"max_torque_limit": 700, "overload_torque": 60, "protection_time": 40, "protective_torque": 20, "protection_current": 260, "unloading_condition": 0x2D},
    4: {"max_torque_limit": 600, "overload_torque": 55, "protection_time": 40, "protective_torque": 20, "protection_current": 230, "unloading_condition": 0x2D},
    5: {"max_torque_limit": 550, "overload_torque": 50, "protection_time": 40, "protective_torque": 20, "protection_current": 215, "unloading_condition": 0x2D},
    6: {"max_torque_limit": 450, "overload_torque": 40, "protection_time": 40, "protective_torque": 15, "protection_current": 185, "unloading_condition": 0x2D},
}


def is_loose_factory_protection(cfg: Dict[str, int]) -> List[str]:
    """공장 기본값처럼 너무 느슨한 EEPROM 보호 설정 항목 목록 반환."""
    warnings: List[str] = []
    if cfg["max_torque_limit"] >= 950:
        warnings.append(f"MaxTorque={cfg['max_torque_limit'] / 10:.0f}%")
    if cfg["overload_torque"] >= 80:
        warnings.append(f"Overload={cfg['overload_torque']}%")
    if cfg["protection_time"] >= 150:
        warnings.append(f"ProtTime={cfg['protection_time'] * 10}ms")
    return warnings


def resolve_port(config_path: str, explicit_port: str = None) -> str:
    if explicit_port:
        return explicit_port
    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        raw_port = cfg.get("follower_port", "/dev/ttyACM0")
        serial_id = cfg.get("follower_serial", "")
        if serial_id:
            return find_port_by_serial(serial_id, default_port=raw_port)
        return raw_port
    return "/dev/ttyACM0"


def print_table(driver: STS3215Driver, servo_ids: List[int]) -> None:
    print("\n" + "-" * 94)
    print(f"{'ID':^4} | {'MaxTrq(16)':^10} | {'Ovld%(36)':^9} | {'Time(35)':^10} | {'Prot%(34)':^9} | {'Cur(28)':^11} | {'Unload(19)':^10} | {'진단'}")
    print("-" * 94)
    for sid in servo_ids:
        cfg = driver.read_protection_config(sid)
        if cfg is None:
            print(f"{sid:^4} | {'응답없음':^10} | {'-':^9} | {'-':^10} | {'-':^9} | {'-':^11} | {'-':^10} | FAIL")
            continue
        warns = is_loose_factory_protection(cfg)
        diag = "OK (보호 활성)" if not warns else "WARN (" + ", ".join(warns) + ")"
        cur_ma = cfg["protection_current"] * STS3215Driver.CURRENT_SCALE_MA
        print(
            f"{sid:^4} | {cfg['max_torque_limit']/10.0:8.1f}%  | {cfg['overload_torque']:7d}%  | "
            f"{cfg['protection_time']*10:7d}ms | {cfg['protective_torque']:7d}%  | "
            f"{cur_ma:8.0f}mA | 0x{cfg['unloading_condition']:02X}       | {diag}"
        )
    print("-" * 94)


def main():
    default_cfg = os.path.join(PROJECT_ROOT, "configs", "calibration.json")
    parser = argparse.ArgumentParser(description="STS3215 내장 EEPROM 과부하 보호 점검/설정 도구")
    parser.add_argument("--config", type=str, default=default_cfg, help="calibration.json 경로")
    parser.add_argument("--port", type=str, default=None, help="시리얼 포트 직접 지정 (예: /dev/ttyACM0)")
    parser.add_argument("--ids", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6], help="대상 모터 ID 목록 (기본: 1~6)")
    parser.add_argument("--apply", action="store_true", help="권장 EEPROM 보호 설정을 실제로 기록 및 검증")
    parser.add_argument("--protection-time-ms", type=int, default=400, help="--apply 시 보호 지연 시간 [ms] (기본: 400ms)")
    args = parser.parse_args()

    port = resolve_port(args.config, args.port)
    driver = STS3215Driver(port=port, baudrate=1000000, timeout=0.03)
    if not driver.connect():
        print(f"[FAIL] 포트 연결 실패: {port}")
        sys.exit(1)

    try:
        print(f"[STS3215 EEPROM 점검] 포트: {port} | 대상 ID: {args.ids}")
        print_table(driver, args.ids)

        if not args.apply:
            print("\n안내: 현재는 읽기 전용 점검 모드입니다. 권장 보호 설정을 기록하려면 `--apply` 옵션을 붙여 실행하세요.")
            return

        prot_time_10ms = max(5, min(250, int(round(args.protection_time_ms / 10.0))))
        print(f"\n[EEPROM 쓰기 시작] 토크 해제 -> 잠금 해제(55=0) -> 기록 -> 잠금(55=1) -> 재확인 (ProtTime={prot_time_10ms*10}ms)")
        all_ok = True
        for sid in args.ids:
            prof = RECOMMENDED_EEPROM_PROFILE.get(sid, RECOMMENDED_EEPROM_PROFILE[4])
            ok = driver.configure_eeprom_protection(
                servo_id=sid,
                max_torque_limit=prof["max_torque_limit"],
                overload_torque=prof["overload_torque"],
                protection_time_10ms=prot_time_10ms,
                protective_torque=prof["protective_torque"],
                protection_current_raw=prof["protection_current"],
                unloading_condition=prof["unloading_condition"],
            )
            print(f"  - ID {sid}: {'PASS (검증 완료)' if ok else 'FAIL (응답 없음 또는 불일치)'}")
            if not ok:
                all_ok = False
            time.sleep(0.02)

        print_table(driver, args.ids)
        if not all_ok:
            print("[WARN] 일부 모터 EEPROM 설정 검증에 실패했습니다.")
            sys.exit(1)
        print("[DONE] 모든 대상 모터의 EEPROM 과부하 보호 설정 및 검증이 완료되었습니다.")
    finally:
        driver.close()


if __name__ == "__main__":
    main()
