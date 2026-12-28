#!/usr/bin/env python3
"""Feetech STS3215 전체 EEPROM(0~39) 및 RAM(40~70) 메모리 읽기 전용 진단 CLI.

어떤 레지스터나 토크 상태도 변경하지 않는 순수 읽기 전용 도구입니다.

[실행 예시]
  python3 Robot_Arm_Project/hardware/read_motor_memory.py
  python3 Robot_Arm_Project/hardware/read_motor_memory.py --ids 3 --raw-hex
  python3 Robot_Arm_Project/hardware/read_motor_memory.py --compare --section eeprom
  python3 Robot_Arm_Project/hardware/read_motor_memory.py --arm leader --json-out logs/leader_memory.json
"""

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

try:
    from hardware.identify_arms import find_port_by_serial
    from hardware.sts3215_driver import (
        STS3215Driver,
        STS3215_EEPROM_SIZE,
        STS3215_MEMORY_SIZE,
        STS3215_RAM_SIZE,
        STS3215_RAM_START,
    )
except ImportError:
    from identify_arms import find_port_by_serial
    from sts3215_driver import (
        STS3215Driver,
        STS3215_EEPROM_SIZE,
        STS3215_MEMORY_SIZE,
        STS3215_RAM_SIZE,
        STS3215_RAM_START,
    )


SECTION_RANGES: Dict[str, Tuple[int, int]] = {
    "all": (0, STS3215_MEMORY_SIZE),
    "eeprom": (0, STS3215_EEPROM_SIZE),
    "ram": (STS3215_RAM_START, STS3215_RAM_SIZE),
}


def resolve_arm_port(config_path: str, arm: str, explicit_port: Optional[str] = None) -> str:
    """calibration.json의 시리얼 번호 또는 기본 포트를 이용해 대상 시리얼 포트 경로를 결정."""
    if explicit_port:
        return explicit_port
    default_port = "/dev/ttyACM0" if arm == "follower" else "/dev/ttyACM1"
    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        raw_port = cfg.get(f"{arm}_port", default_port)
        serial_id = cfg.get(f"{arm}_serial", "")
        if serial_id:
            return find_port_by_serial(serial_id, default_port=raw_port)
        return raw_port
    return default_port


def _filter_registers(regs: List[Dict[str, Any]], section: str, hide_reserved: bool) -> List[Dict[str, Any]]:
    """section('all'|'eeprom'|'ram') 및 reserved 숨김 옵션에 따라 레지스터 목록 필터링."""
    target_area = None if section == "all" else section.upper()
    filtered: List[Dict[str, Any]] = []
    for r in regs:
        if target_area is not None and r["area"] != target_area:
            continue
        if hide_reserved and r.get("reserved", False):
            continue
        filtered.append(r)
    return filtered


def _addr_label(reg: Dict[str, Any]) -> str:
    return f"{reg['addr']:02d}..{reg['end_addr']:02d}" if reg["size"] > 1 else f"{reg['addr']:02d}"


def format_raw_hex_dump(raw_bytes: List[int], base_addr: int = 0) -> str:
    """바이트 배열을 16바이트 단위 클래식 Hex 덤프 문자열로 포맷."""
    lines: List[str] = []
    for offset in range(0, len(raw_bytes), 16):
        chunk = raw_bytes[offset : offset + 16]
        addr = base_addr + offset
        hex_part = " ".join(f"{b & 0xFF:02X}" for b in chunk)
        ascii_part = "".join(chr(b) if 32 <= b < 127 else "." for b in chunk)
        lines.append(f"  0x{addr:02X} ({addr:02d}): {hex_part:<47s}  |{ascii_part}|")
    return "\n".join(lines)


def format_single_motor_table(
    dump: Dict[str, Any],
    section: str = "all",
    hide_reserved: bool = False,
) -> str:
    """단일 모터의 EEPROM/RAM 레지스터 덤프를 가독성 있는 표 문자열로 포맷."""
    regs = _filter_registers(dump["registers"], section=section, hide_reserved=hide_reserved)
    sid = dump["id"]
    sep = "=" * 94
    lines = [
        f"\n{sep}",
        f" [Motor ID {sid}] STS3215 Memory Table (section={section}, count={len(regs)})",
        sep,
        f" {'Addr':<7} | {'Area':<6} | {'RW':<2} | {'Register Name':<28} | {'Raw':<6} | {'Value':<7} | {'Decoded'}",
        "-" * 94,
    ]
    prev_area: Optional[str] = None
    for reg in regs:
        if prev_area is not None and reg["area"] != prev_area:
            lines.append("-" * 94)
        prev_area = reg["area"]
        lines.append(
            f" {_addr_label(reg):<7} | {reg['area']:<6} | {reg['access']:<2} | "
            f"{reg['name']:<28} | {reg['raw_hex']:<6} | {reg['value']:<7} | {reg['formatted']}"
        )
    lines.append(sep)
    return "\n".join(lines)


def format_compare_table(
    dumps: Dict[int, Dict[str, Any]],
    section: str = "all",
    hide_reserved: bool = False,
) -> str:
    """여러 모터의 레지스터 값을 나란히 비교하는 표 생성 (모터 간 값 불일치 시 '*' 표시)."""
    ids = sorted(dumps.keys())
    if not ids:
        return "[WARN] 비교할 모터 데이터가 없습니다."

    base_regs = _filter_registers(dumps[ids[0]]["registers"], section=section, hide_reserved=hide_reserved)
    col_w = 18
    total_w = 48 + len(ids) * (col_w + 3)
    sep = "=" * total_w
    id_headers = " | ".join(f"{'ID ' + str(sid):^{col_w}}" for sid in ids)
    lines = [
        f"\n{sep}",
        f" STS3215 Multi-Motor Comparison (IDs={ids}, section={section}, '*' = differs across motors)",
        sep,
        f" {'D':<1} {'Addr':<6} | {'Area':<6} | {'Register Name':<28} | {id_headers}",
        "-" * total_w,
    ]

    prev_area: Optional[str] = None
    for base_reg in base_regs:
        if prev_area is not None and base_reg["area"] != prev_area:
            lines.append("-" * total_w)
        prev_area = base_reg["area"]

        name = base_reg["name"]
        vals = [dumps[sid]["by_name"][name]["value"] for sid in ids]
        differs = "*" if len(set(vals)) > 1 else " "
        cells: List[str] = []
        for sid in ids:
            reg = dumps[sid]["by_name"][name]
            cell = reg["formatted"]
            if len(cell) > col_w:
                cell = f"{reg['value']} ({reg['raw_hex']})"
            cells.append(f"{cell:<{col_w}}"[:col_w])
        lines.append(
            f" {differs:<1} {_addr_label(base_reg):<6} | {base_reg['area']:<6} | {name:<28} | " + " | ".join(cells)
        )

    lines.append(sep)
    return "\n".join(lines)


def read_section_memory(driver: STS3215Driver, servo_id: int, section: str) -> Optional[Dict[str, Any]]:
    """요청 영역(all|eeprom|ram)의 바이트를 읽어 파싱된 딕셔너리로 반환."""
    base_addr, length = SECTION_RANGES[section]
    raw = driver.read_bytes(servo_id, base_addr, length)
    if raw is None:
        return None
    regs = driver.parse_memory_dump(raw, base_addr=base_addr)
    return {
        "id": int(servo_id),
        "section": section,
        "base_addr": base_addr,
        "raw_bytes": raw,
        "eeprom": [r for r in regs if r["area"] == "EEPROM"],
        "ram": [r for r in regs if r["area"] == "RAM"],
        "registers": regs,
        "by_name": {r["name"]: r for r in regs},
    }


def main() -> None:
    default_cfg = os.path.join(PROJECT_ROOT, "configs", "calibration.json")
    parser = argparse.ArgumentParser(description="STS3215 전체 EEPROM/RAM 메모리 읽기 전용 진단 도구")
    parser.add_argument("--config", type=str, default=default_cfg, help="calibration.json 경로")
    parser.add_argument("--arm", choices=["follower", "leader"], default="follower", help="대상 로봇팔 (기본: follower)")
    parser.add_argument("--port", type=str, default=None, help="시리얼 포트 직접 지정 (예: /dev/ttyACM0)")
    parser.add_argument("--baud", type=int, default=1000000, help="통신 속도 (기본: 1000000)")
    parser.add_argument("--ids", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6], help="대상 모터 ID 목록 (기본: 1~6)")
    parser.add_argument("--section", choices=["all", "eeprom", "ram"], default="all", help="조회 영역 (기본: all)")
    parser.add_argument("--compare", action="store_true", help="모든 모터 레지스터 값을 표 하나로 나란히 비교")
    parser.add_argument("--hide-reserved", action="store_true", help="Reserved_* 바이트 숨김")
    parser.add_argument("--raw-hex", action="store_true", help="원시 바이트 16바이트 단위 Hex 덤프 함께 출력")
    parser.add_argument("--json-out", type=str, default=None, help="조회 결과를 JSON 파일로 저장할 경로")
    args = parser.parse_args()

    port = resolve_arm_port(args.config, args.arm, args.port)
    driver = STS3215Driver(port=port, baudrate=args.baud, timeout=0.04)
    if not driver.connect():
        print(f"[FAIL] 포트 연결 실패: {port}", file=sys.stderr)
        sys.exit(1)

    dumps: Dict[int, Dict[str, Any]] = {}
    failed_ids: List[int] = []
    try:
        print(f"[STS3215 Memory Inspector (READ-ONLY)] arm={args.arm} | port={port} | ids={args.ids} | section={args.section}")
        for sid in args.ids:
            dump = read_section_memory(driver, sid, args.section)
            if dump is None:
                print(f"[WARN] ID {sid}: 메모리 읽기 실패 (응답 없음 또는 체크섬 불일치)", file=sys.stderr)
                failed_ids.append(sid)
            else:
                dumps[sid] = dump
            time.sleep(0.01)
    finally:
        driver.close()

    if not dumps:
        print("[FAIL] 응답한 모터가 없습니다.", file=sys.stderr)
        sys.exit(1)

    if args.compare:
        print(format_compare_table(dumps, section=args.section, hide_reserved=args.hide_reserved))
        if args.raw_hex:
            for sid in sorted(dumps.keys()):
                print(f"\n[Raw Hex - ID {sid}]")
                print(format_raw_hex_dump(dumps[sid]["raw_bytes"], base_addr=dumps[sid]["base_addr"]))
    else:
        for sid in sorted(dumps.keys()):
            print(format_single_motor_table(dumps[sid], section=args.section, hide_reserved=args.hide_reserved))
            if args.raw_hex:
                print(f"[Raw Hex - ID {sid}]")
                print(format_raw_hex_dump(dumps[sid]["raw_bytes"], base_addr=dumps[sid]["base_addr"]))

    if args.json_out:
        out_dir = os.path.dirname(os.path.abspath(args.json_out))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        payload = {
            "arm": args.arm,
            "port": port,
            "section": args.section,
            "motors": {str(sid): dumps[sid] for sid in sorted(dumps.keys())},
            "failed_ids": failed_ids,
        }
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        print(f"\n[SAVED] JSON 스냅샷 저장 완료 -> {args.json_out}")

    if failed_ids:
        sys.exit(2)


if __name__ == "__main__":
    main()
