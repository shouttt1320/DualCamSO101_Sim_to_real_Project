# SO-101 Dual-Cam Active Search & Label-Free Zero-Shot Sim-to-Real

[![NVIDIA Isaac Sim](https://img.shields.io/badge/NVIDIA-Isaac%20Sim%206.2.0-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/isaac-sim)
[![PyTorch](https://img.shields.io/badge/PyTorch-ResNet--18%20%7C%20DINOv2-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Policy](https://img.shields.io/badge/Policy-Label--Free%20SSM--ACT%20%7C%20State--ACT-orange)](https://tonyzhaozh.github.io/aloha/)
[![Hardware](https://img.shields.io/badge/Robot-SO--101%20%7C%20STS3215-0081FB)](https://github.com/TheRobotStudio/SO-ARM100)
[![Archive](https://img.shields.io/badge/GitHub%20Pages-Research%20Archive%20%26%20Guides-2563eb)](https://shouttt1320.github.io/DualCamSO101_Sim_to_real_Project/)

저가형 5-DOF + 그리퍼 로봇팔(**SO-101**)에 **손목 일체형 양안 스테레오 카메라**를 개량·장착하고, **실물 로봇 시연 데이터 0건 · 타깃 물체 마스크/좌표 라벨 0건**으로 NVIDIA Isaac Sim에서 학습한 정책을 실물 로봇에 **Zero-Shot Sim-to-Real** 배포해 **시야 밖 능동 탐색(Active Visual Search) 및 픽앤플레이스**를 달성한 프로젝트입니다.

기존 600-패치 End-to-End ACT가 시뮬레이션 배경에 과적합되어 OOD·실물에서 붕괴하던 문제를 단계적으로 해결하며, **지도 8-D `State-ACT`**를 거쳐 **무라벨 `Spatial Softmax + Background Sink + qpos FiLM + SODA + 분리 Confidence Gate` (`v3_focus_gated`)** 파이프라인으로 발전시켰습니다.

> **Interactive Research Archive & Deep-Dive Guides (GitHub Pages)**
> - 전체 연구 아카이브 · 벤치마크 대시보드: [DualCam SO-101 Archive](https://shouttt1320.github.io/DualCamSO101_Sim_to_real_Project/)
> - 인터랙티브 가이드 3종:
>   1. [Spatial Softmax & K=4 기본 원리](https://shouttt1320.github.io/DualCamSO101_Sim_to_real_Project/spatial_softmax_k4_guide.html)
>   2. [Stage 1 집중력 개선 (qpos FiLM · SODA · K=4)](https://shouttt1320.github.io/DualCamSO101_Sim_to_real_Project/stage1_focus_upgrade_guide.html)
>   3. [Confidence Gate & 유령 좌표 차단 원리](https://shouttt1320.github.io/DualCamSO101_Sim_to_real_Project/confidence_gate_guide.html)

---

## Key Metrics at a Glance

| 지표 | 결과 | 비고 |
|:---|:---|:---|
| **In-Domain 18-pt (시뮬)** | **파지 `16/18 (88.9%)` · 안착 `15~16/18`** | `v3_focus` 안착 `16/18`, `v3_focus_gated` 안착 `15/18` (`7.61ms`) |
| **OOD 낯선 배경 18-pt (시뮬)** | **파지 `17/18 (94.4%)` · 안착 `15/18 (83.3%)`** | `R=0.35m` `6/6G·5/6P` · `E2E` 2종 안착 `0/18`, 지도 DINO `2/18` |
| **실물 SO-101 28회 검증 (`v3_focus_gated`)** | **상자 투하 `21/21 (100.0%)` · `Ep #15~#28` `14/14` 연속** | 전체 `21/28 (75.0%)` · `33cm` 이내 대부분 성공 · `dt 13.4ms` · 안전 트립 `0` |
| **배경 흡수 & 유령 좌표 차단** | **빈 책상 Sink `99.54% / 99.58%` · 왜곡 `0.0000°`** | 분리 `Confidence Gate [0.05, 0.20]`, 실시간-캐시 차 `3e-8` |
| **하드웨어 안전 단위 테스트** | **`33 / 33 Pass`** | 6축 전 관절 과부하 가드 · STS3215 EEPROM/RAM 진단 포함 |

---

## Demo Media

### Simulation Active Search & Pick (`Isaac Sim`)
![Simulation Active Search and Pick Demo](docs/media/sim_active_search_demo.gif)

- 전체 원본 영상: [docs/능동탐색피킹.webm](docs/%EB%8A%A5%EB%8F%99%ED%83%90%EC%83%89%ED%94%BC%ED%82%B9.webm)

### Real-World SO-101 Zero-Shot Sim-to-Real Pick-and-Place
![Real-World SO-101 Sim-to-Real Pick-and-Place Demo](docs/media/real_sim2real_demo.gif)

- 전체 원본 영상 (1080p MP4): [docs/media/real_sim2real_demo.mp4](docs/media/real_sim2real_demo.mp4)

---

## Project Evolution (Phase 1 → Phase 5-G)

| 단계 | 핵심 내용 | 주요 결과 및 검증 |
|:---:|:---|:---|
| **Phase 1–2** | Onshape CAD → USD 디지털 트윈, Lula IK 수집, 600-패치 DINOv2-ACT 베이스라인 | 20-pt 접근 `100.0%`, 파지/리프트 `85.0%` · 관절 커닝(Causal Confusion) 해소 |
| **Phase 3–4** | 능동 시각 탐색, Digital Twin 룸 빌더, DR, `0-tok` 인과 검증 | 600-패치 배경 과적합 인과 입증(`0.1°` 차) → 정보 병목 분리 결정 |
| **Phase 5-A/B** | 실물 4장면 카메라 자동 정렬 + 지도 8-D 히트맵 `14-D State-ACT` + 백본 Ablation | 좌안 IoU `0.436 → 0.774`, 치팅 폴백 `54/87` 제거, **첫 실물 자율 파지 성공** |
| **Phase 5-C** | 동일 `112`ep 2×2 통제 실험 (`State-ACT` vs `E2E` × `DINOv2` vs `ResNet-18`) + 50Hz 동기화 | `dinov2_state_act` 실물 `3/4 (75.0%)` 1위 vs `E2E` 2종 조기 투하 `0/4` |
| **Phase 5-D** | **무라벨 `Spatial Softmax + Background Sink`** 및 결정적 OOD 룸(`ood_bg_test`) 구축 | `resnet18_sink_ssm_act` OOD 파지 **`15/18 (하락 0.0%p)`** vs `E2E 0/18` |
| **Phase 5-E/F** | `v2` 수직 꽂기 IK 버그 복구(`0/156`) · 무재시도 `131`ep 분리 · `v3_focus` (`K=4+FiLM+SODA`) | 빈 책상 Sink **`99.54%/99.58%`**, OOD `Fg2 16.48px`, **ID `16/18 (88.9%)`** |
| **Phase 5-G** | 꺼진 핀 유령 좌표 누수 규명 · **분리 `Confidence Gate [0.05, 0.20]`** (`v3_focus_gated`) | 유령 왜곡 **`0.0000°`**, **OOD `17/18G · 15/18P`**, **실물 28회 투하 `21/21` (`14/14` 연속)** |

---

## System Architecture

### Label-Free Perception-Control Bottleneck (`38-D SSM-ACT`, `v3_focus_gated`)

```mermaid
flowchart LR
    Env["Real SO-101 / Isaac Sim (50Hz)"] --> Cams["Dual Wrist Cameras (640x480 MJPG)"]
    Env --> Qpos["6-DOF Joint Angles (qpos)"]
    Cams --> BB["Frozen ResNet-18 (layer4, 512x15x20)"]
    Qpos --> FiLM["qpos FiLM (~67K)"]
    BB --> FiLM
    FiLM --> Conv["1x1 Conv (K=4 Fg + R=2 Sink)"]
    Conv -->|"Channel Softmax: Sink discarded"| SSM["Spatial Softmax (beta) -> 4 x [conf, u, v, spread] x 2"]
    SSM -->|"Decoupled Confidence Gate [0.05, 0.20]<br/>(Stage A ungated; Extract/Eval/Deploy exact-zero)"| State32["32-D Gated Visual State"]
    Qpos --> Buf["4-Frame History (4 x 38-D)"]
    State32 --> Buf
    Buf --> ACT["State-ACT Policy (9.88M params, ~7.6ms)"]
    ACT --> Ens["TemporalEnsembler O(chunk) + --vis-gate Reset"]
    Ens --> Guard["4-Layer 6-DOF STS3215 Safety Guard (33/33 tests)"]
    Guard --> Motors["SO-101 Servos (J1~J6)"]
```

*(기존 지도 `14-D State-ACT` 파이프라인도 동일 제어·평가 스크립트에서 계속 지원됩니다.)*

### Hardware & Sensor Specs
| 항목 | 사양 / 설정 |
|:---|:---|
| **로봇 기구부** | 5-DOF + Gripper SO-101 (`shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, `gripper`) |
| **액추에이터** | Feetech STS3215 1 Mbps 반이중 시리얼 서보 (`sts3215_driver.py`, `read_motor_memory.py`) |
| **양안 카메라** | 손목 일체형 듀얼 USB 웹캠 (`640x480` MJPG, 고정 초점 `25`, USB 2.0 480Mbps 직결) |
| **정렬 카메라 파라미터** | `REAL_CAMERA_CALIBRATION` (`scripts/core/env_configs.py`): Left `f=17.01mm`, Right `f=16.25mm` |
| **제어 / 추론 주기** | `50Hz` 제어 / `25Hz` 추론(`inference_interval=2`), 실물 평균 `dt=13.4ms (p95 16.7ms)` |

---

## Key Engineering Highlights & Quantitative Results

### 1. 무라벨 `Spatial Softmax + Background Sink` & OOD 배경 일반화 (`v1 → v3_focus_gated`)
큐브 마스크·정답 좌표·빨간색 보호 증강을 일절 쓰지 않고, `K`개 전경 핀과 버리는 배경 전용 `Sink(R=2)` 채널을 채널 축 Softmax로 경쟁시켜 배경 노이즈를 폐기했습니다([spatial_softmax_act.py](Robot_Arm_Project/models/so101_dual_dinov2_act/models/spatial_softmax_act.py)).
기하·물리는 동일하되 책상(월넛)·벽(블루)·조명(3400K)·상자(틸)·소품 7종을 전면 교체한 `ood_bg_test`([ood_room_builder.py](scripts/core/ood_room_builder.py))에서 압도적인 일반화 격차를 확인했습니다.

| 모델 / 버전 | 감독 방식 · 구조 | 빈 책상 Sink (실물 / OOD) | ID 18-pt (G / P) | OOD 18-pt (G / P) | Far38 6-pt | 추론 Mean |
|:---|:---|:---:|:---:|:---:|:---:|:---:|
| `dinov2_e2e_act` | 무라벨 E2E (600패치, 90.0M) | — | `12/18 · 12/18` | `4/18 · 0/18 (0.0%)` | — | `16.05ms` |
| `resnet18_e2e_act` | 무라벨 E2E (600패치, 90.1M) | — | `11/18 · 10/18` | `1/18 · 0/18 (0.0%)` | — | `13.10ms` |
| `dinov2_state_act` | 지도 8-D 히트맵 (`14-D`, 9.87M) | — | `15/18 · 15/18` | `4/18 · 2/18 (11.1%)` | — | `9.27ms` |
| `SSM-ACT v1` (`112ep`) | 무라벨 `K=2, R=2` (`22-D`) | `89.86% / 84.66%` | `15/18 · 15/18` | `15/18 · 12/18 (66.7%)` | — | `7.64ms` |
| `clean v2` (`180ep`, 수직 `0/156`) | 무라벨 `K=2, R=2` + 재시도 포함 | `89.06% / 87.23%` | `14/18 · 13/18` | `15/18 · 12/18 (66.7%)` | `2/6 · 1/6` | `7.39ms` |
| `v3_focus` (`131ep` 무재시도) | `K=4, R=2` + `qpos FiLM` + `SODA` | **`99.54% / 99.58%`** | **`16/18 · 16/18`** | `13/18 · 11/18 (61.1%)` | `2/6 · 1/6` | `7.60ms` |
| `v3_gated` *(Ablation)* | Stage A 내부 게이트 *(배포 제외)* | `58.22% / 65.31%` | 프로브 정지로 생략 | 프로브 정지로 생략 | 생략 | — |
| **`v3_focus_gated`** *(최종)* | **Stage A 비게이트 + 분리 Gate `[0.05,0.20]`** | **`99.54% / 99.58%`** | **`16/18 · 15/18`** | **`17/18 (94.4%) · 15/18 (83.3%)`** | **`3/6 · 2/6`** | **`7.57ms`** |

- `v3_focus_gated`는 OOD 원거리(`R=0.35m`)에서도 `v3_focus` 대비 **`2/6G·1/6P → 6/6G·5/6P`**로 크게 회복했습니다.

| Real-World Left Overlays (`v3_focus_gated`) | OOD Walnut Desk Left Overlays (`v3_focus_gated`) |
|:---:|:---:|
| ![Real Left Overlays](docs/images/v3_focus_gated_real_overlays_left.png) | ![OOD Left Overlays](docs/images/v3_focus_gated_ood_overlays_left.png) |

---

### 2. 꺼진 핀 유령 좌표 규명 · 분리 `Confidence Gate` & 실물 SO-101 28회 검증
- **원인 규명:** `v3_focus`의 첫 실물 테스트(8회)에서 상자 위 투하 정지(`0/7`)가 발생했습니다. 원인은 `conf < 0.05`로 꺼진 핀(`73~95%`)이 공간 Softmax 정규화(`Σ attn = 1.0`) 때문에 비영 랜덤 좌표 `(u, v, spread)`를 그대로 흘려보낸 **유령 좌표 누수**였습니다(반사실 리플레이에서 `v3_focus` 원본 `-3.7°/+17.2°` 정지 → 마스킹만으로 `+11.0°/+70.1°` 즉시 투하).
- **Stage A 분리 원칙:** 게이트를 Stage A 내부에 넣은 `v3_gated`는 `∂L_delta/∂conf`가 희소성(`0.02`)을 압도해 **Sink가 `99.54% → 58.22%`로 붕괴**했습니다. 이에 **Stage A는 비게이트로 유지**하고 Extract/Stage B/Eval/Deploy에만 `[0.05, 0.20]` 선형 램프 게이트(`exact-zero`, 실시간 대비 `max_abs_diff = 3e-8`) + SODA 3D/4D 버그 수정 + `--vis-gate` 해제 시 `TemporalEnsembler.reset()`을 적용했습니다.

| 실물 SO-101 검증 모델 | 로그 횟수 | 상자 투하 (파지 유지 건) | 전체 완주 (원거리 포함) | 후반 연속 완주 | `dt` med / p95 | 안전 트립 |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| `v3_focus` (`2026-12-23`) | `8 ep` | `0 / 7 (0.0%)` | `0 / 8 (0.0%)` | — | `12.3~13.8ms` | `0` |
| **`v3_focus_gated` (`2026-12-28`)** | **`28 ep`** | **`21 / 21 (100.0%)`** | **`21 / 28 (75.0%)`** | **`Ep #15~#28: 14 / 14`** | **`13.4ms / 16.7ms`** | **`0`** |

- 유령 좌표 왜곡 `J1 3.6° / J2 9.1° (max 26.3°) → 0.0000°`, 오프라인 프로브 `5/5 PASS`, 빈 책상 오탐 파지 `0`건. (잔여 우측 `dJ1=+7.9°~+11.7°` 조기 진입 미스 `3`건(`Ep #4, #5, #14`)은 후속 보강 대상)

---

### 3. Real-to-Sim 카메라 정렬 · 수평 IK 가드 · 백본 Cross-Over 규명
- **카메라 기하 자동 정렬 ([optimize_real_cameras.py](scripts/tools/optimize_real_cameras.py)):** 실물 4장면 50% 오버레이 최적화로 좌안 그리퍼 IoU `0.436 → 0.753~0.774`, 우안 `0.206 → 0.625~0.635`, 측면 큐브 오차 좌안 `6.4px` / 우안 `17.1px` 달성.
- **수평 IK Hard Guard ([search_and_pick_policy.py](scripts/core/search_and_pick_policy.py)):** 위치 전용 `Pre-Hover` IK가 `v2` 초기 데이터의 `87.7%`를 수직 자세로 오염시키던 버그를 규명·차단해 클린 `v2` 수직 자세 **`0/156`** 확보 및 실물 바닥 꽂기 해소.
- **2×2 백본×아키텍처 Cross-Over ([phase5_4way_sim_real_comparison.md](docs/notion/phase5_4way_sim_real_comparison.md)):** 단일 프레임 오차는 `ResNet-18 Frozen (15.7px, 2.83ms)`가 1위이나, 지도 `State-ACT` 폐루프에서는 `area` 동적 범위가 넓은 `DINOv2`가 실물 `3/4`로 1위(`ResNet-18 1/4`), 반면 무라벨 `SSM+Sink`에서는 `ResNet-18`이 OOD와 속도 모두 우위를 보임을 규명.

![Camera Alignment Overlay](docs/images/camera_align_side_left.png)

---

### 4. 6축 전 관절 4겹 하드웨어 안전장치 (`STS3215` 보호)
실물 파지 하강 중 서보 과부하를 방지하기 위해 4겹 안전장치와 EEPROM/RAM 전체 진단 도구([read_motor_memory.py](Robot_Arm_Project/hardware/read_motor_memory.py))를 구현하고 오프라인 단위 테스트 **`33/33`**으로 검증했습니다([test_real_safety.py](scripts/tools/test_real_safety.py)).

1. **6축 차등 토크 상한 & EEPROM 보호:** `J1~J6` 차등 토크 제한(`45%~70%`), Read-Back 검증, 10스텝 주기 브라운아웃 리셋 감시, EEPROM 설정 CLI([configure_motor_protection.py](Robot_Arm_Project/hardware/configure_motor_protection.py)).
2. **Anti-Windup 목표각 클램핑:** 실제 측정 관절 위치 기준 `±max_lead_deg` 제한 및 읽기 실패 시 목표각 동결.
3. **15바이트 통합 텔레메트리 감시:** 위치·속도·부하·전압·온도·에러·전류를 1패킷으로 읽어 과부하·스톨·전압 강하·과열 감지 (`over_temp_min_frames=3` 디바운스로 28회 세션 중 시리얼 온도 글리치 `69`건 오트립 차단).
4. **URDF FK 안전 상향 후퇴 & 연착륙 종료:** 하강 가압 판정 시 `J2(-7°)` 감시 후퇴, 종료 시 `rest_pos` 복귀 및 토크 감압 해제.

---

## Repository Structure

```text
RobotArm_SimtoReal/
├── dual_cam_so101_redcube.usd              # Isaac Sim 물리/양안 카메라 스테이지
├── so101_dual_cam.urdf                     # SO-101 Dual-Cam URDF 모델
├── scripts/                                # [메인 흐름] 01~05 순서대로 실행
│   ├── 01_collect_demos.sh / .py           # [1] 3x3 계층화 Active-Search 데모 수집
│   ├── 02_inspect_dataset.sh / .py         # [2] 무결성·분포·수직 자세(J5>=85°) 자동 검수
│   ├── 03_train_state_act.sh               # [3] 지도 14-D State-ACT 학습 래퍼
│   ├── 04_eval_sim.sh / .py                # [4] 시뮬 ID / OOD / Far38 폐루프 벤치마크 (--model_type ssm_act 지원)
│   ├── 04_eval_real_heatmap.py             # [4] 실물 4장면 히트맵 검증
│   ├── 05_deploy_real.sh                   # [5] 실물 SO-101 자율 배포 (--ssm-act / --state-act)
│   ├── core/                               # 시뮬 환경·정책 공용 모듈
│   │   ├── env_configs.py / env_manager.py #   환경 프리셋 (real_wall_twin_aligned, ood_bg_test)
│   │   ├── real_room_builder.py            #   실물 작업실 디지털 트윈 빌더
│   │   ├── ood_room_builder.py             #   결정적 OOD 배경 테스트 룸 빌더 (월넛·블루·소품 7종)
│   │   ├── domain_randomizer.py            #   도메인 랜덤화
│   │   ├── search_and_pick_policy.py       #   수평 IK Hard Guard 탑재 전문가 정책
│   │   └── dataset_recorder.py             #   HDF5 에피소드 레코더
│   ├── tools/                              # 캘리브레이션·진단·안전 테스트 도구
│   │   ├── capture_real_ref_frames.*       #   실물 기준 프레임 캡처
│   │   ├── align_real_cameras.py / optimize_real_cameras.py
│   │   ├── compare_perception_backbones.py #   DINOv2 vs ResNet-18 백본 비교
│   │   ├── probe_spatial_softmax.py        #   무라벨 SSM + Sink 사전 진단 프로브
│   │   ├── test_real_safety.py             #   안전장치·드라이버 33종 오프라인 단위 테스트
│   │   └── test_scan_and_pick.*            #   단건 스캔·피킹 검증
│   └── legacy/                             # 구버전 및 일회성 스크립트
├── Robot_Arm_Project/
│   ├── configs/calibration.json            # 실물 서보 영점·방향·가동범위
│   ├── hardware/                           # STS3215 드라이버, MJPG 카메라, 메모리/보호 CLI
│   │   ├── sts3215_driver.py / camera_interface.py
│   │   ├── configure_motor_protection.py / read_motor_memory.py
│   │   └── preflight_check.py / scan_motors.py
│   ├── models/so101_dual_dinov2_act/
│   │   ├── models/spatial_softmax_act.py   # 무라벨 SSM+Sink+FiLM+SODA+Confidence Gate
│   │   ├── models/state_act.py             # StateACTPolicy (14-D / 22-D / 38-D 공용)
│   │   ├── train_spatial_softmax.py        # 무라벨 SSM-ACT 3단계 파이프라인 (Stage A / Extract / B)
│   │   ├── train_heatmap.py / train_state_act.py / train.py
│   │   └── deploy_real_robot.py            # 50Hz 실물 자율 추론 제어기 (4겹 안전장치 + vis-gate 리셋)
│   └── ckpt/so101_active_search/exp_compare/ # 통제 실험 에피소드 목록 및 ssm_diag_metrics.json
└── docs/
    ├── index.html                          # GitHub Pages 전체 연구 아카이브
    ├── spatial_softmax_k4_guide.html       # 인터랙티브 가이드 ①: SSM & K=4
    ├── stage1_focus_upgrade_guide.html     # 인터랙티브 가이드 ②: FiLM · SODA · K=4
    ├── confidence_gate_guide.html          # 인터랙티브 가이드 ③: Confidence Gate & 유령 좌표
    ├── images/ / media/                    # 검증 오버레이·차트·시뮬/실물 데모 미디어
    └── notion/                             # Phase 1~5 상세 개발·트러블슈팅 리포트 (16편)
```

---

## Quickstart Pipeline

> 기본 Isaac Sim 경로는 `$HOME/isaacsim`이며, 다른 경로일 경우 `ISAACSIM_ROOT=/path/to/isaacsim`을 지정합니다.

### Step 1. 데이터 수집 & 무결성 검수
```bash
bash scripts/01_collect_demos.sh --headless --env real_wall_twin_aligned --num_episodes 180
bash scripts/02_inspect_dataset.sh --env real_wall_twin_aligned
```

### Step 2. 무라벨 `SSM-ACT (v3_focus_gated)` 학습
```bash
# Stage A (비게이트로 Sink 학습) -> Extract (Confidence Gate [0.05, 0.20]) -> Stage B -> Diag
PYTHONPATH="Robot_Arm_Project:Robot_Arm_Project/models:${ISAACSIM_ROOT:-$HOME/isaacsim}/extsDeprecated/omni.isaac.ml_archive/pip_prebundle:${ISAACSIM_ROOT:-$HOME/isaacsim}/exts/isaacsim.pip.nv/pip_prebundle" \
  "${ISAACSIM_ROOT:-$HOME/isaacsim}/python.sh" Robot_Arm_Project/models/so101_dual_dinov2_act/train_spatial_softmax.py \
  --stage all --backbone resnet18 --num_keypoints 4 --num_sink 2 \
  --data_dir Robot_Arm_Project/data/so101_active_search/real_wall_twin_aligned_v2 \
  --episode_list Robot_Arm_Project/ckpt/so101_active_search/exp_compare/episodes_v2_clean_131.txt \
  --use_qpos_film --conf_weighted_div --div_weight 0.05 --sparsity_weight 0.02 --soda_weight 0.20 \
  --drop_q_prob 0.0 --qpos_noise_std 0.09 --conf_gate_min 0.05 --conf_gate_max 0.20 \
  --ckpt_dir Robot_Arm_Project/ckpt/so101_active_search/exp_compare/resnet18_sink_ssm_act_v3_focus_gated

# (선택) 기존 지도 14-D State-ACT 학습
bash scripts/03_train_state_act.sh --env real_wall_twin_aligned
```

### Step 3. 시뮬레이션 ID / OOD 벤치마크
```bash
# In-Domain 18-pt 평가
bash scripts/04_eval_sim.sh --headless --model_type ssm_act --r_list 0.23 0.29 0.35 \
  --ckpt_dir Robot_Arm_Project/ckpt/so101_active_search/exp_compare/resnet18_sink_ssm_act_v3_focus_gated

# OOD 낯선 배경 18-pt 평가 (ood_bg_test)
bash scripts/04_eval_sim.sh --headless --model_type ssm_act --env ood_bg_test --r_list 0.23 0.29 0.35 \
  --ckpt_dir Robot_Arm_Project/ckpt/so101_active_search/exp_compare/resnet18_sink_ssm_act_v3_focus_gated
```

### Step 4. 실물 안전 점검 & 자율 배포
```bash
# 1. 오프라인 안전장치 · 드라이버 단위 테스트 (33개 케이스)
~/isaacsim/python.sh scripts/tools/test_real_safety.py

# 2. 서보 EEPROM 과부하 보호 점검 및 전체 메모리(0..70) 덤프
python3 Robot_Arm_Project/hardware/configure_motor_protection.py
python3 Robot_Arm_Project/hardware/read_motor_memory.py --ids 1 2 3 4 5 6

# 3. 실물 SO-101 자율 배포 (v3_focus_gated, 50Hz, 텔레메트리 CSV 기록)
bash scripts/05_deploy_real.sh --ssm-act \
  --ckpt-dir Robot_Arm_Project/ckpt/so101_active_search/exp_compare/resnet18_sink_ssm_act_v3_focus_gated \
  --left-cam 2 --right-cam 0 --log-telemetry logs/safety_telemetry.csv
```

---

## Engineering Reports Index

단계별 문제 진단, 수식, 실험 로그 및 의사결정 근거는 [`docs/notion/`](docs/notion/) (16편) 및 [GitHub Pages 아카이브](https://shouttt1320.github.io/DualCamSO101_Sim_to_real_Project/)에 정리되어 있습니다.

| Phase | 문서 | 핵심 주제 |
|:---:|:---|:---|
| Design | [01_so101_vision_policy_pipeline.md](docs/01_so101_vision_policy_pipeline.md), [02_phase1_1_detailed_implementation_plan.md](docs/02_phase1_1_detailed_implementation_plan.md) | 초기 파이프라인 설계 및 상세 구현 계획 |
| Phase 1–2 | [phase1_1_vision_pick_complete.md](docs/notion/phase1_1_vision_pick_complete.md), [phase1_2_data_collection_and_policy_learning.md](docs/notion/phase1_2_data_collection_and_policy_learning.md), [phase2_policy_optimization_and_inference_report.md](docs/notion/phase2_policy_optimization_and_inference_report.md), [phase2_benchmark_and_gripper_release_analysis.md](docs/notion/phase2_benchmark_and_gripper_release_analysis.md) | Isaac Sim 디지털 트윈, Lula IK 수집, DINOv2-ACT 및 관절 커닝 해결 |
| Phase 3–4 | [phase3_active_search_and_benchmark_report.md](docs/notion/phase3_active_search_and_benchmark_report.md), [phase3_active_search_domain_randomization.md](docs/notion/phase3_active_search_domain_randomization.md), [phase4_v3_heatmap_diagnosis_and_v4_design.md](docs/notion/phase4_v3_heatmap_diagnosis_and_v4_design.md), [phase4_v4_training_and_causal_analysis.md](docs/notion/phase4_v4_training_and_causal_analysis.md) | 능동 탐색, DR, 600-패치 `0-tok` 과적합 인과 분석 |
| Phase 5-A/B/C | [phase5_ab_real2sim_and_bottleneck_plan.md](docs/notion/phase5_ab_real2sim_and_bottleneck_plan.md), [phase5_state_act_sim2real_report.md](docs/notion/phase5_state_act_sim2real_report.md), [phase5_backbone_ablation_dinov2_vs_resnet18.md](docs/notion/phase5_backbone_ablation_dinov2_vs_resnet18.md), [phase5_4way_sim_real_comparison.md](docs/notion/phase5_4way_sim_real_comparison.md) | Real-to-Sim 정렬, `14-D State-ACT` 첫 실물 성공, 백본 Ablation 및 2×2 통제 실험 |
| Phase 5-D/E | [phase5_label_free_ssm_sink_ood_report.md](docs/notion/phase5_label_free_ssm_sink_ood_report.md), [phase5_v2_recollection_ik_debug_report.md](docs/notion/phase5_v2_recollection_ik_debug_report.md) | 무라벨 `SSM + Background Sink`, `ood_bg_test`, `v2` 수직 꽂기 IK 복구 |
| Phase 5-F/G | [phase5_v3_focus_gated_confidence_gate_report.md](docs/notion/phase5_v3_focus_gated_confidence_gate_report.md) | `v3_focus` (`K=4+FiLM+SODA`), 분리 `Confidence Gate`, 실물 28회 검증 |

---

## Acknowledgments

- **Simulator:** [NVIDIA Isaac Sim](https://developer.nvidia.com/isaac-sim)
- **Policy Framework:** [Action Chunking with Transformers (ACT)](https://github.com/tonyzhaozh/act)
- **Vision Backbones:** [TorchVision ResNet](https://pytorch.org/vision/stable/models.html), [Meta DINOv2](https://github.com/facebookresearch/dinov2)
- **Robot Arm:** [TheRobotStudio SO-ARM100 / SO-101](https://github.com/TheRobotStudio/SO-ARM100)
