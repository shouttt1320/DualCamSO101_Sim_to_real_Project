"""Feetech STS3215 스마트 시리얼 서보 모터 경량 통신 드라이버.

SO-101(SO-ARM100) 로봇팔 제어를 위해 pyserial 기반으로 패킷 송수신을 직접 처리합니다.
"""

import time
import serial
from typing import Dict, List, Optional, Tuple, Union


class STS3215Driver:
    # Instruction 코딩
    INST_PING = 0x01
    INST_READ = 0x02
    INST_WRITE = 0x03
    INST_REG_WRITE = 0x04
    INST_ACTION = 0x05
    INST_SYNC_WRITE = 0x83

    # 레지스터 주소 (EEPROM / RAM)
    ADDR_ID = 5
    ADDR_BAUDRATE = 6
    ADDR_MAX_TORQUE_LIMIT = 16
    ADDR_UNLOADING_CONDITION = 19
    ADDR_PROTECTION_CURRENT = 28
    ADDR_PROTECTIVE_TORQUE = 34
    ADDR_PROTECTION_TIME = 35
    ADDR_OVERLOAD_TORQUE = 36
    ADDR_TORQUE_ENABLE = 40
    ADDR_ACC = 41
    ADDR_GOAL_POSITION = 42
    ADDR_GOAL_SPEED = 46
    ADDR_TORQUE_LIMIT = 48
    ADDR_LOCK = 55
    ADDR_PRESENT_POSITION = 56
    ADDR_PRESENT_SPEED = 58
    ADDR_PRESENT_LOAD = 60
    ADDR_PRESENT_VOLTAGE = 62
    ADDR_PRESENT_TEMPERATURE = 63
    ADDR_SERVO_STATUS = 65
    ADDR_MOVING = 66
    ADDR_PRESENT_CURRENT = 69

    # STS3215 특성
    RESOLUTION = 4096  # 0 ~ 4095 (12-bit)
    CENTER_POSITION = 2048
    CURRENT_SCALE_MA = 6.5

    def __init__(self, port: str, baudrate: int = 1000000, timeout: float = 0.05):
        self.port = port
        self.baudrate = baudrate
        self.timeout = timeout
        self.ser: Optional[serial.Serial] = None
        self.last_packet_error: int = 0

    def connect(self) -> bool:
        """시리얼 포트 연결"""
        try:
            self.ser = serial.Serial(
                port=self.port,
                baudrate=self.baudrate,
                timeout=self.timeout,
                bytesize=serial.EIGHTBITS,
                parity=serial.PARITY_NONE,
                stopbits=serial.STOPBITS_ONE,
            )
            self.ser.flushInput()
            self.ser.flushOutput()
            return True
        except serial.SerialException as err:
            print(f"[STS3215] 포트 열기 실패 ({self.port}): {err}")
            self.ser = None
            return False

    def close(self):
        """시리얼 포트 닫기"""
        if self.ser and self.ser.is_open:
            self.ser.close()
            self.ser = None

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    @staticmethod
    def _calc_checksum(servo_id: int, length: int, instruction: int, params: List[int]) -> int:
        """체크섬 계산 (~(ID + Length + Instruction + sum(Params)) & 0xFF)"""
        val = servo_id + length + instruction + sum(params)
        return (~val) & 0xFF

    @staticmethod
    def decode_sign_magnitude(raw: int, sign_bit: int) -> int:
        """STS3215 sign-magnitude 레지스터 디코딩 (speed/current: bit 15, load: bit 10)."""
        mask = (1 << sign_bit) - 1
        mag = raw & mask
        return -mag if (raw & (1 << sign_bit)) else mag

    def _send_packet(self, servo_id: int, instruction: int, params: List[int]) -> bool:
        """패킷 구성 후 시리얼 전송"""
        if not self.ser or not self.ser.is_open:
            return False
        length = len(params) + 2
        checksum = self._calc_checksum(servo_id, length, instruction, params)
        packet = bytearray([0xFF, 0xFF, servo_id, length, instruction] + params + [checksum])
        self.ser.write(packet)
        return True

    def _read_response(self, expected_id: int, expected_data_len: int = 0) -> Optional[List[int]]:
        """서보 모터 응답 수신 파싱"""
        self.last_packet_error = 0
        if not self.ser or not self.ser.is_open:
            return None

        # 헤더 0xFF, 0xFF 탐색
        start_time = time.time()
        head_match = 0
        while head_match < 2:
            if time.time() - start_time > self.timeout:
                return None
            b = self.ser.read(1)
            if not b:
                return None
            if b[0] == 0xFF:
                head_match += 1
            else:
                head_match = 0

        # 헤더 이후 기본 정보 읽기: ID(1), Length(1), Error(1)
        header_rem = self.ser.read(3)
        if len(header_rem) < 3:
            return None
        res_id, length, err = header_rem[0], header_rem[1], header_rem[2]

        if expected_id != 0xFE and res_id != expected_id:
            return None
        if length < 2 or length > 64 or (expected_data_len > 0 and length != expected_data_len + 2):
            return None

        # 데이터(length - 2 바이트) 및 체크섬(1 바이트) 읽기
        data_len = length - 2
        data_and_check = self.ser.read(data_len + 1)
        if len(data_and_check) < data_len + 1:
            return None

        params = list(data_and_check[:data_len])
        checksum = data_and_check[-1]

        # 체크섬 검증
        calc_check = self._calc_checksum(res_id, length, err, params)
        if calc_check != checksum:
            return None

        self.last_packet_error = int(err)
        return params

    def ping(self, servo_id: int) -> bool:
        """모터 연결 여부 Ping 확인"""
        if not self.ser or not self.ser.is_open:
            return False
        self.ser.flushInput()
        self._send_packet(servo_id, self.INST_PING, [])
        res = self._read_response(servo_id)
        return res is not None

    def set_torque(self, servo_id: int, enable: bool) -> bool:
        """서보 모터 토크 ON/OFF 설정 (enable=False 시 수동 조작 가능)"""
        val = 1 if enable else 0
        if not self.ser or not self.ser.is_open:
            return False
        self.ser.flushInput()
        ok = self._send_packet(servo_id, self.INST_WRITE, [self.ADDR_TORQUE_ENABLE, val])
        self.ser.flush()
        return ok

    def set_torque_limit(self, servo_id: int, limit_ratio: float) -> bool:
        """서보 모터 최대 출력 토크 비율 제한 (0.0 ~ 1.0 -> 0 ~ 1000)"""
        if not self.ser or not self.ser.is_open:
            return False
        ratio = max(0.0, min(1.0, float(limit_ratio)))
        limit_val = int(round(ratio * 1000.0))
        lim_l = limit_val & 0xFF
        lim_h = (limit_val >> 8) & 0xFF
        self.ser.flushInput()
        ok = self._send_packet(servo_id, self.INST_WRITE, [self.ADDR_TORQUE_LIMIT, lim_l, lim_h])
        self.ser.flush()
        return ok

    def read_byte(self, servo_id: int, addr: int) -> Optional[int]:
        """지정 주소에서 1바이트 레지스터 읽기."""
        if not self.ser or not self.ser.is_open:
            return None
        self.ser.flushInput()
        self._send_packet(servo_id, self.INST_READ, [addr & 0xFF, 1])
        res = self._read_response(servo_id, expected_data_len=1)
        if res and len(res) == 1:
            return int(res[0])
        return None

    def read_word(self, servo_id: int, addr: int) -> Optional[int]:
        """지정 주소에서 2바이트(Little-endian) 레지스터 읽기."""
        if not self.ser or not self.ser.is_open:
            return None
        self.ser.flushInput()
        self._send_packet(servo_id, self.INST_READ, [addr & 0xFF, 2])
        res = self._read_response(servo_id, expected_data_len=2)
        if res and len(res) == 2:
            return int(res[0] | (res[1] << 8))
        return None

    def write_byte(self, servo_id: int, addr: int, value: int) -> bool:
        """지정 주소에 1바이트 레지스터 쓰기."""
        if not self.ser or not self.ser.is_open:
            return False
        self.ser.flushInput()
        ok = self._send_packet(servo_id, self.INST_WRITE, [addr & 0xFF, int(value) & 0xFF])
        self.ser.flush()
        return ok

    def write_word(self, servo_id: int, addr: int, value: int) -> bool:
        """지정 주소에 2바이트(Little-endian) 레지스터 쓰기."""
        if not self.ser or not self.ser.is_open:
            return False
        val = int(value) & 0xFFFF
        self.ser.flushInput()
        ok = self._send_packet(servo_id, self.INST_WRITE, [addr & 0xFF, val & 0xFF, (val >> 8) & 0xFF])
        self.ser.flush()
        return ok

    def read_torque_limit(self, servo_id: int) -> Optional[float]:
        """RAM 토크 상한(addr 48, 0~1000 -> 0.0~1.0) 읽기."""
        val = self.read_word(servo_id, self.ADDR_TORQUE_LIMIT)
        if val is None:
            return None
        return max(0.0, min(1.0, (val & 0x03FF) / 1000.0))

    def set_torque_limits(
        self,
        id_limit_dict: Dict[int, float],
        verify: bool = False,
    ) -> Dict[int, bool]:
        """여러 서보 모터의 최대 출력 토크 비율을 순차 제한 및 선택적 검증."""
        results: Dict[int, bool] = {}
        for sid, ratio in id_limit_dict.items():
            target = max(0.0, min(1.0, float(ratio)))
            ok = self.set_torque_limit(sid, target)
            time.sleep(0.005)
            if verify and ok:
                rb = self.read_torque_limit(sid)
                if rb is None or abs(rb - target) > 0.03:
                    # 1회 재시도
                    self.set_torque_limit(sid, target)
                    time.sleep(0.008)
                    rb = self.read_torque_limit(sid)
                ok = (rb is not None) and (abs(rb - target) <= 0.03)
            results[sid] = bool(ok)
        return results

    def read_protection_config(self, servo_id: int) -> Optional[Dict[str, int]]:
        """EEPROM 과부하·토크·전류 보호 설정 레지스터 읽기."""
        max_tl = self.read_word(servo_id, self.ADDR_MAX_TORQUE_LIMIT)
        unload = self.read_byte(servo_id, self.ADDR_UNLOADING_CONDITION)
        prot_cur = self.read_word(servo_id, self.ADDR_PROTECTION_CURRENT)
        prot_trq = self.read_byte(servo_id, self.ADDR_PROTECTIVE_TORQUE)
        prot_time = self.read_byte(servo_id, self.ADDR_PROTECTION_TIME)
        ovld_trq = self.read_byte(servo_id, self.ADDR_OVERLOAD_TORQUE)
        if any(v is None for v in (max_tl, unload, prot_cur, prot_trq, prot_time, ovld_trq)):
            return None
        return {
            "max_torque_limit": int(max_tl),
            "unloading_condition": int(unload),
            "protection_current": int(prot_cur),
            "protective_torque": int(prot_trq),
            "protection_time": int(prot_time),
            "overload_torque": int(ovld_trq),
        }

    def configure_eeprom_protection(
        self,
        servo_id: int,
        max_torque_limit: int,
        overload_torque: int,
        protection_time_10ms: int,
        protective_torque: int,
        protection_current_raw: Optional[int] = None,
        unloading_condition: Optional[int] = None,
    ) -> bool:
        """EEPROM 내장 과부하·최대토크 보호 설정 기록 후 read-back 검증 (토크 OFF 상태에서 수행)."""
        if not self.ser or not self.ser.is_open:
            return False

        max_tl = max(100, min(1000, int(max_torque_limit)))
        ovld = max(10, min(100, int(overload_torque)))
        ptime = max(1, min(254, int(protection_time_10ms)))
        ptrq = max(0, min(100, int(protective_torque)))

        self.set_torque(servo_id, False)
        time.sleep(0.02)
        if not self.write_byte(servo_id, self.ADDR_LOCK, 0):
            return False
        time.sleep(0.02)

        try:
            self.write_word(servo_id, self.ADDR_MAX_TORQUE_LIMIT, max_tl)
            time.sleep(0.01)
            self.write_byte(servo_id, self.ADDR_OVERLOAD_TORQUE, ovld)
            time.sleep(0.01)
            self.write_byte(servo_id, self.ADDR_PROTECTION_TIME, ptime)
            time.sleep(0.01)
            self.write_byte(servo_id, self.ADDR_PROTECTIVE_TORQUE, ptrq)
            time.sleep(0.01)
            if protection_current_raw is not None:
                self.write_word(servo_id, self.ADDR_PROTECTION_CURRENT, max(50, min(1023, int(protection_current_raw))))
                time.sleep(0.01)
            if unloading_condition is not None:
                self.write_byte(servo_id, self.ADDR_UNLOADING_CONDITION, int(unloading_condition) & 0xFF)
                time.sleep(0.01)
        finally:
            self.write_byte(servo_id, self.ADDR_LOCK, 1)
            time.sleep(0.02)

        rb = self.read_protection_config(servo_id)
        if rb is None:
            return False
        if (
            rb["max_torque_limit"] != max_tl
            or rb["overload_torque"] != ovld
            or rb["protection_time"] != ptime
            or rb["protective_torque"] != ptrq
        ):
            return False
        if protection_current_raw is not None and rb["protection_current"] != max(50, min(1023, int(protection_current_raw))):
            return False
        if unloading_condition is not None and rb["unloading_condition"] != (int(unloading_condition) & 0xFF):
            return False
        return True

    def set_all_torques(self, servo_ids: List[int], enable: bool):
        """여러 서보 모터의 토크 일괄 설정 (브로드캐스트 + 개별 확인사살)"""
        if not self.ser or not self.ser.is_open:
            return
        val = 1 if enable else 0
        
        # 1. 브로드캐스트 ID(0xFE)로 버스 전체에 한 번에 명령 전송
        self.ser.flushInput()
        self._send_packet(0xFE, self.INST_WRITE, [self.ADDR_TORQUE_ENABLE, val])
        self.ser.flush()
        time.sleep(0.01)

        # 2. 각 모터별로도 개별 전송하여 누락 방지 (패킷 간 5ms 딜레이)
        for sid in servo_ids:
            self.set_torque(sid, enable)
            time.sleep(0.005)

        # 3. 토크 해제(False)일 경우, 완전히 풀리도록 브로드캐스트 한 번 더 재전송
        if not enable:
            time.sleep(0.01)
            self._send_packet(0xFE, self.INST_WRITE, [self.ADDR_TORQUE_ENABLE, 0])
            self.ser.flush()
            time.sleep(0.02)

    def read_position(self, servo_id: int) -> Optional[int]:
        """현재 모터 위치 (0 ~ 4095, bit15 부호 해석 포함) 읽기"""
        if not self.ser or not self.ser.is_open:
            return None
        self.ser.flushInput()
        # ADDR_PRESENT_POSITION 주소에서 2바이트 읽기
        self._send_packet(servo_id, self.INST_READ, [self.ADDR_PRESENT_POSITION, 2])
        res = self._read_response(servo_id, expected_data_len=2)
        if res and len(res) == 2:
            pos_raw = res[0] | (res[1] << 8)
            return self.decode_sign_magnitude(pos_raw, 15)
        return None

    def read_positions(self, servo_ids: List[int]) -> Dict[int, Optional[int]]:
        """여러 모터의 현재 위치 순차 읽기"""
        positions = {}
        for sid in servo_ids:
            positions[sid] = self.read_position(sid)
        return positions

    def write_position(self, servo_id: int, position: int, speed: int = 0, acc: int = 0) -> bool:
        """단일 모터 목표 위치 지령 (position: 0~4095, speed: 0~4095, acc: 0~254)"""
        position = max(0, min(4095, int(position)))
        pos_l = position & 0xFF
        pos_h = (position >> 8) & 0xFF
        time_l = 0
        time_h = 0
        spd_l = speed & 0xFF
        spd_h = (speed >> 8) & 0xFF

        # [ADDR_ACC, acc, pos_l, pos_h, time_l, time_h, spd_l, spd_h]
        params = [self.ADDR_ACC, acc, pos_l, pos_h, time_l, time_h, spd_l, spd_h]
        return self._send_packet(servo_id, self.INST_WRITE, params)

    def sync_write_positions(
        self,
        id_pos_dict: Dict[int, int],
        speed: int = 0,
        acc: int = 0,
    ) -> bool:
        """여러 모터에 목표 위치를 동시(Sync Write) 지령.
        id_pos_dict: {servo_id: goal_position}
        """
        if not self.ser or not self.ser.is_open or not id_pos_dict:
            return False

        # 레지스터: ADDR_ACC부터 총 7바이트 (acc 1B + pos 2B + time 2B + speed 2B)
        data_len_per_servo = 7
        sync_params = [self.ADDR_ACC, data_len_per_servo]

        for sid, pos in id_pos_dict.items():
            pos = max(0, min(4095, int(pos)))
            sync_params.extend([
                sid,
                acc,
                pos & 0xFF,
                (pos >> 8) & 0xFF,
                0,
                0,  # time
                speed & 0xFF,
                (speed >> 8) & 0xFF,  # speed
            ])

        # Sync write는 브로드캐스트 ID(0xFE)로 전송
        return self._send_packet(0xFE, self.INST_SYNC_WRITE, sync_params)

    def read_status(self, servo_id: int) -> Optional[Dict[str, Union[int, float]]]:
        """모터 상태 상세 진단 (위치, 속도, 부하, 전압, 온도, 하드웨어 상태, 이동, 전류 15바이트 연속 읽기)."""
        if not self.ser or not self.ser.is_open:
            return None
        self.ser.flushInput()
        # ADDR_PRESENT_POSITION(56) ~ ADDR_PRESENT_CURRENT+1(70) 총 15바이트 한 번에 읽기
        self._send_packet(servo_id, self.INST_READ, [self.ADDR_PRESENT_POSITION, 15])
        res = self._read_response(servo_id, expected_data_len=15)
        if res and len(res) >= 15:
            pos_raw = res[0] | (res[1] << 8)
            pos = self.decode_sign_magnitude(pos_raw, 15)
            speed_raw = res[2] | (res[3] << 8)
            speed = self.decode_sign_magnitude(speed_raw, 15)
            load_raw = res[4] | (res[5] << 8)
            load = self.decode_sign_magnitude(load_raw, 10)
            load_pct = abs(load) / 10.0
            volt = res[6] / 10.0  # 0.1V 단위
            temp = res[7]  # 섭씨 도
            hw_status = int(res[9]) | int(self.last_packet_error)  # addr 65 + 응답 err 비트 결합
            moving = res[10]  # ADDR_MOVING(66)
            current_raw = res[13] | (res[14] << 8)
            current_signed = self.decode_sign_magnitude(current_raw, 15)
            current_signed_ma = current_signed * self.CURRENT_SCALE_MA
            current_ma = abs(current_signed_ma)
            return {
                "id": servo_id,
                "position": pos,
                "position_raw": pos_raw,
                "speed": speed,
                "speed_raw": speed_raw,
                "load": load,
                "load_raw": load_raw,
                "load_pct": load_pct,
                "voltage": volt,
                "temperature": temp,
                "hw_status": hw_status,
                "moving": moving,
                "current_raw": current_raw,
                "current_signed_ma": current_signed_ma,
                "current_ma": current_ma,
            }
        return None

    def read_statuses(self, servo_ids: List[int]) -> Dict[int, Optional[Dict[str, Union[int, float]]]]:
        """여러 모터의 상세 상태를 순차 읽기."""
        statuses = {}
        for sid in servo_ids:
            statuses[sid] = self.read_status(sid)
        return statuses
