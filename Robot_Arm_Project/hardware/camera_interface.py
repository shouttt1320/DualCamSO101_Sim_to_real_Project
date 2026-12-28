"""지연(Latency) 없는 멀티스레드 멀티카메라 캡처 인터페이스.

일반 OpenCV cap.read()의 내부 버퍼 지연(Lag)을 방지하기 위해,
각 카메라마다 백그라운드 스레드를 실행하여 항상 최신 프레임을 실시간 유지합니다.
"""

import glob
import os
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np


def get_video_device_info(dev_id: int) -> Dict[str, Any]:
    """sysfs(/sys/class/video4linux)에서 비디오 노드의 스트림 index, USB 포트 경로, USB 속도, 이름 조회."""
    base = f"/sys/class/video4linux/video{int(dev_id)}"
    info: Dict[str, Any] = {"index": None, "usb_path": None, "usb_speed_mbps": None, "name": None}
    if not os.path.isdir(base):
        return info
    try:
        with open(os.path.join(base, "index"), "r", encoding="utf-8", errors="ignore") as f:
            info["index"] = int(f.read().strip())
    except Exception:
        pass
    try:
        with open(os.path.join(base, "name"), "r", encoding="utf-8", errors="ignore") as f:
            info["name"] = f.read().strip()
    except Exception:
        pass
    try:
        dev_link = os.path.join(base, "device")
        if os.path.exists(dev_link):
            real_if_dir = os.path.realpath(dev_link)
            info["usb_path"] = os.path.basename(real_if_dir)
            speed_file = os.path.join(os.path.dirname(real_if_dir), "speed")
            if os.path.exists(speed_file):
                with open(speed_file, "r", encoding="utf-8", errors="ignore") as f:
                    info["usb_speed_mbps"] = int(float(f.read().strip()))
    except Exception:
        pass
    return info


def list_capture_video_ids() -> List[int]:
    """실제 영상 캡처 스트림(sysfs index == 0)인 /dev/video* ID 목록을 오름차순 반환."""
    ids: List[int] = []
    paths = glob.glob("/sys/class/video4linux/video*")
    for p in sorted(paths, key=lambda x: int(os.path.basename(x).replace("video", ""))):
        try:
            dev_id = int(os.path.basename(p).replace("video", ""))
        except ValueError:
            continue
        if get_video_device_info(dev_id).get("index") == 0:
            ids.append(dev_id)
    return ids


def find_capture_device_by_usb_path(usb_path: str) -> Optional[int]:
    """물리 USB 포트 경로(예: '1-3.1:1.0')에 매핑된 현재 캡처(index==0) 디바이스 ID 탐색."""
    if not usb_path:
        return None
    for dev_id in list_capture_video_ids():
        if get_video_device_info(dev_id).get("usb_path") == usb_path:
            return dev_id
    return None


def _is_valid_capture_node(dev_id: int) -> bool:
    """디바이스가 존재하며 메타데이터 노드가 아닌 실제 캡처 노드인지 확인."""
    if not os.path.exists(f"/dev/video{dev_id}"):
        return False
    sys_dir = f"/sys/class/video4linux/video{dev_id}"
    if not os.path.isdir(sys_dir):
        return True
    return get_video_device_info(dev_id).get("index") == 0


def auto_detect_camera_indices(default_top: int = 4, default_wrist: int = 7) -> Tuple[int, int]:
    """시스템에 연결된 Top/Wrist 카메라의 video 디바이스 번호를 이름 기반 자동 탐색"""
    top_id, wrist_id = None, None
    for dev_path in sorted(glob.glob('/sys/class/video4linux/video*'), key=lambda p: int(os.path.basename(p).replace('video', ''))):
        try:
            idx = int(os.path.basename(dev_path).replace('video', ''))
            with open(os.path.join(dev_path, 'name'), 'r', encoding='utf-8', errors='ignore') as f:
                name = f.read().strip().lower()
            if 'innomaker' in name:
                if wrist_id is None:
                    wrist_id = idx
            elif ('pc cam' in name or 'usb 2.0 camera' in name) and 'asus' not in name:
                if top_id is None:
                    top_id = idx
        except Exception:
            pass

    final_top = top_id if top_id is not None else default_top
    final_wrist = wrist_id if wrist_id is not None else default_wrist
    return final_top, final_wrist


class ThreadedCamera:
    """단일 카메라 전용 고속 백그라운드 캡처 스레드 (MJPG 대역폭 절감·초점 고정·USB 자동 재연결 지원)"""

    def __init__(
        self,
        device_id: int,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        disable_autofocus: bool = True,
        focus_value: Optional[int] = 25,
        use_mjpg: bool = True,
        auto_reconnect: bool = True,
        stale_timeout_s: float = 0.6,
    ):
        self.device_id = int(device_id)
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.disable_autofocus = bool(disable_autofocus)
        self.focus_value = focus_value
        self.use_mjpg = bool(use_mjpg)
        self.auto_reconnect = bool(auto_reconnect)
        self.stale_timeout_s = float(stale_timeout_s)

        dev_info = get_video_device_info(self.device_id)
        self.usb_path: Optional[str] = dev_info.get("usb_path")
        self.usb_speed_mbps: Optional[int] = dev_info.get("usb_speed_mbps")
        self.fourcc: str = "UNKNOWN"
        self.last_frame_ts: float = 0.0
        self.reconnect_count: int = 0

        self.cap = self._open_capture(self.device_id)

        self.frame: Optional[np.ndarray] = None
        self.running = False
        self.lock = threading.Lock()
        self.thread: Optional[threading.Thread] = None

    @staticmethod
    def _decode_fourcc(val: float) -> str:
        iv = int(val)
        chars = [chr((iv >> (8 * i)) & 0xFF) for i in range(4)]
        out = "".join(c for c in chars if 32 <= ord(c) < 127).strip()
        return out or "UNKNOWN"

    def _open_capture(self, dev_id: int) -> cv2.VideoCapture:
        cap = cv2.VideoCapture(dev_id, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap = cv2.VideoCapture(dev_id)
        if not cap.isOpened():
            raise RuntimeError(f"카메라 /dev/video{dev_id} 를 열 수 없습니다.")

        # 공유 USB 2.0 허브 대역폭 절감을 위해 해상도/FPS 설정 전에 MJPG 코덱 우선 지정
        if self.use_mjpg:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if self.disable_autofocus:
            cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
            if self.focus_value is not None:
                cap.set(cv2.CAP_PROP_FOCUS, float(self.focus_value))

        self.fourcc = self._decode_fourcc(cap.get(cv2.CAP_PROP_FOURCC))
        return cap

    def get_fourcc(self) -> str:
        """활성 비디오 코덱 FOURCC 문자열 반환."""
        return self.fourcc

    def is_stale(self) -> bool:
        """최근 프레임 수신 이후 stale_timeout_s를 초과했는지 여부 반환."""
        return (self.last_frame_ts <= 0.0) or ((time.time() - self.last_frame_ts) > self.stale_timeout_s)

    def get_actual_resolution(self) -> Tuple[int, int]:
        """현재 캡처 프레임 또는 V4L2 스트림의 실제 (width, height) 반환."""
        with self.lock:
            frame = self.frame
        if frame is not None and getattr(frame, "ndim", 0) >= 2:
            h, w = frame.shape[:2]
            if w > 0 and h > 0:
                return int(w), int(h)
        if self.cap is not None:
            w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            return w, h
        return 0, 0

    def set_autofocus(self, enable: bool) -> bool:
        """오토포커스 On/Off (False: 오토포커스 해제 및 수동 고정)"""
        val = 1 if enable else 0
        return self.cap.set(cv2.CAP_PROP_AUTOFOCUS, val)

    def set_focus(self, focus_val: int) -> bool:
        """수동 초점 값 설정 (0~255) 및 오토포커스 해제"""
        self.set_autofocus(False)
        return self.cap.set(cv2.CAP_PROP_FOCUS, float(focus_val))

    def get_focus(self) -> float:
        """현재 초점 값 조회"""
        return self.cap.get(cv2.CAP_PROP_FOCUS)

    def get_autofocus(self) -> bool:
        """현재 오토포커스 활성화 여부 조회"""
        return bool(self.cap.get(cv2.CAP_PROP_AUTOFOCUS))

    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._update, daemon=True)
        self.thread.start()
        # 첫 번째 프레임이 읽힐 때까지 최대 2초 대기
        start_t = time.time()
        while self.frame is None and time.time() - start_t < 2.0:
            time.sleep(0.02)
        if self.frame is None:
            raise RuntimeError(f"카메라 /dev/video{self.device_id} 에서 첫 프레임을 읽지 못했습니다.")

    def _try_reconnect(self) -> bool:
        """USB 순간 단선 시 동일 물리 USB 포트 기준으로 캡처 디바이스 자동 재연결."""
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None

        for _ in range(25):
            if not self.running:
                return False
            cand = find_capture_device_by_usb_path(self.usb_path) if self.usb_path else None
            if cand is None and _is_valid_capture_node(self.device_id):
                cand = self.device_id
            if cand is not None:
                try:
                    new_cap = self._open_capture(cand)
                    ret, frame = new_cap.read()
                    if ret and frame is not None:
                        self.cap = new_cap
                        self.device_id = cand
                        self.reconnect_count += 1
                        cand_info = get_video_device_info(cand)
                        if cand_info.get("usb_path"):
                            self.usb_path = cand_info["usb_path"]
                        self.usb_speed_mbps = cand_info.get("usb_speed_mbps")
                        with self.lock:
                            self.frame = frame
                            self.last_frame_ts = time.time()
                        speed_str = f", {self.usb_speed_mbps}Mbps" if self.usb_speed_mbps is not None else ""
                        print(
                            f"\n🔄 [/dev/video{cand}] 카메라 자동 재연결 성공 "
                            f"({self.fourcc}@{self.fps}fps{speed_str}, USB={self.usb_path}, 재연결 #{self.reconnect_count})"
                        )
                        return True
                    new_cap.release()
                except Exception:
                    pass
            time.sleep(0.20)
        return False

    def _update(self):
        fail_streak = 0
        while self.running:
            cap = self.cap
            if cap is not None and cap.isOpened():
                ret, frame = cap.read()
            else:
                ret, frame = False, None

            if ret and frame is not None:
                fail_streak = 0
                with self.lock:
                    self.frame = frame
                    self.last_frame_ts = time.time()
            else:
                fail_streak += 1
                if self.auto_reconnect and fail_streak >= 15:
                    print(
                        f"\n⚠️ [/dev/video{self.device_id}] 프레임 수신 중단 "
                        f"({fail_streak}회 연속 실패, USB={self.usb_path}) -> 재연결 시도..."
                    )
                    self._try_reconnect()
                    fail_streak = 0
                else:
                    time.sleep(0.01)

    def read(self) -> Optional[np.ndarray]:
        with self.lock:
            return None if self.frame is None else self.frame.copy()

    def stop(self):
        self.running = False
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=1.5)
        if self.cap and self.cap.isOpened():
            self.cap.release()


class MultiCameraCapture:
    """여러 대의 카메라(Top, Wrist, 양안 등)를 통합 관리하는 인터페이스 (MJPG·시차 오픈·자동 복구 지원)"""

    def __init__(
        self,
        camera_dict: Dict[str, int],
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        disable_autofocus: bool = True,
        focus_dict: Optional[Dict[str, int]] = None,
        use_mjpg: bool = True,
        auto_reconnect: bool = True,
    ):
        """
        camera_dict: {'cam_left': 4, 'cam_right': 6} 형식의 카메라 이름-디바이스ID 딕셔너리
        disable_autofocus: 오토포커스 비활성화 및 초점 고정 여부
        focus_dict: {'cam_left': 25, 'cam_right': 25} 형식의 카메라별 고정 초점 값
        """
        self.camera_dict = camera_dict
        self.width = width
        self.height = height
        self.fps = fps
        self.disable_autofocus = disable_autofocus
        self.focus_dict = focus_dict or {}
        self.use_mjpg = bool(use_mjpg)
        self.auto_reconnect = bool(auto_reconnect)
        self.cameras: Dict[str, ThreadedCamera] = {}

    def start(self):
        print("\n[카메라 연결 시작]")
        used_ids = set()
        valid_requested_ids = {int(v) for v in self.camera_dict.values() if _is_valid_capture_node(int(v))}

        for cam_idx, (name, dev_id) in enumerate(list(self.camera_dict.items())):
            if cam_idx > 0:
                time.sleep(0.30)

            dev_id = int(dev_id)
            dev_path = f"/dev/video{dev_id}"
            if not _is_valid_capture_node(dev_id):
                name_l = name.lower()
                if "left" in name_l or "right" in name_l:
                    avail_caps = list_capture_video_ids()
                    reserved = used_ids | valid_requested_ids
                    remaining = [cid for cid in avail_caps if cid not in reserved]
                    if len(remaining) == 1:
                        new_id = remaining[0]
                        print(
                            f"⚠️ [{name}] {dev_path} 사용 불가(미존재 또는 메타데이터 노드) -> "
                            f"남은 단일 캡처 장치 /dev/video{new_id} 로 자동 매칭합니다."
                        )
                        dev_id = new_id
                        self.camera_dict[name] = dev_id
                    else:
                        avail_desc = [
                            f"/dev/video{cid}(USB={get_video_device_info(cid).get('usb_path')})"
                            for cid in avail_caps
                        ]
                        raise RuntimeError(
                            f"[{name}] {dev_path} 를 사용할 수 없습니다. "
                            f"현재 캡처(index==0) 장치: {avail_desc}"
                        )
                else:
                    auto_top, auto_wrist = auto_detect_camera_indices()
                    fallback_id = auto_wrist if "wrist" in name_l else auto_top
                    if fallback_id in used_ids or not _is_valid_capture_node(fallback_id):
                        raise RuntimeError(
                            f"[{name}] {dev_path} 없음 및 대체 디바이스(/dev/video{fallback_id}) 사용 불가"
                        )
                    print(f"⚠️ [{name}] {dev_path} 없음 -> 자동 탐색된 /dev/video{fallback_id} 로 대체 연결합니다.")
                    dev_id = fallback_id
                    self.camera_dict[name] = dev_id

            used_ids.add(dev_id)

            target_focus = self.focus_dict.get(name, 25)
            print(f" - [{name}] 카메라 초기화 중... (/dev/video{dev_id}, Focus 고정={self.disable_autofocus}, Focus값={target_focus})")
            cam = ThreadedCamera(
                dev_id,
                width=self.width,
                height=self.height,
                fps=self.fps,
                disable_autofocus=self.disable_autofocus,
                focus_value=target_focus,
                use_mjpg=self.use_mjpg,
                auto_reconnect=self.auto_reconnect,
            )
            cam.start()
            self.cameras[name] = cam
            cur_focus = cam.get_focus()
            cur_af = "AUTO" if cam.get_autofocus() else "LOCKED"
            actual_w, actual_h = cam.get_actual_resolution()
            speed_str = f"{cam.usb_speed_mbps}Mbps" if cam.usb_speed_mbps is not None else "?Mbps"
            print(
                f"   ✅ [{name}] 연결 성공! "
                f"(/dev/video{dev_id}, {cam.get_fourcc()}@{cam.fps}fps, {actual_w}x{actual_h}, {speed_str}, USB={cam.usb_path}, 초점 상태: {cur_af}, Focus: {cur_focus})"
            )
            if (cam.usb_speed_mbps is not None and cam.usb_speed_mbps < 480) or (
                (actual_w, actual_h) != (self.width, self.height)
            ):
                print(
                    f"   ⚠️  [{name}] USB/해상도 대역폭 저하 감지 "
                    f"(속도={speed_str}, 실제={actual_w}x{actual_h}, 목표={self.width}x{self.height} MJPG@480Mbps). "
                    f"무전원 USB 허브 전력/신호 불안정으로 USB 1.1(12Mbps)로 강등되었을 수 있습니다. "
                    f"해당 카메라를 허브에서 한 번 뺐다 다시 꽂거나(또는 유전원 USB 허브·호스트 별도 포트 연결), "
                    f"다시 실행하여 480Mbps(MJPG {self.width}x{self.height})로 복구하는 것을 권장합니다."
                )

    def read_all(self) -> Dict[str, Optional[np.ndarray]]:
        """모든 카메라의 최신 프레임을 딕셔너리로 반환"""
        frames = {}
        for name, cam in self.cameras.items():
            frames[name] = cam.read()
        return frames

    def stop(self):
        print("\n모든 카메라 연결을 해제합니다...")
        for name, cam in self.cameras.items():
            cam.stop()
        self.cameras.clear()
        print("카메라 정리 완료.")
