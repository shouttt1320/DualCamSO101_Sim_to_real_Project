# SO-101 Dual-Cam Active Search & Sim-to-Real Manipulation

[![NVIDIA Isaac Sim](https://img.shields.io/badge/NVIDIA-Isaac%20Sim-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/isaac-sim)
[![PyTorch](https://img.shields.io/badge/PyTorch-DINOv2%20%7C%20ResNet--18-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Policy](https://img.shields.io/badge/Policy-14D%20State--ACT-orange)](https://tonyzhaozh.github.io/aloha/)
[![Hardware](https://img.shields.io/badge/Robot-SO--101%20%7C%20STS3215-0081FB)](https://github.com/TheRobotStudio/SO-ARM100)

NVIDIA Isaac Sim 디지털 트윈 환경과 실물 6-DOF **SO-101 로봇 암**(손목 장착형 양안 스테레오 카메라 + Feetech STS3215 서보)을 기반으로, **시야 밖 물체 능동 탐색(Active Visual Search) 및 픽앤플레이스(Pick-and-Place) Zero-Shot Sim-to-Real 전이**를 달성한 프로젝트입니다.

기존 600-패치 원본 이미지 입력 ACT 정책이 시뮬레이션 배경·조명·카메라 화각 차이에 과적합되어 실물 전이에 실패하던 문제를 **(1) 실물 4장면 기반 카메라 기하 자동 정렬**, **(2) 정보 병목 분리(동결 백본 히트맵 8차원 상태 추출 + 14차원 `State-ACT`)**, **(3) 데이터 수집 치팅 폴백 제거**, **(4) 4겹 STS3215 모터 하드웨어 안전장치**로 해결했습니다.

---

## Demo Media

### Simulation Active Search & Pick (`Isaac Sim`)
![Simulation Active Search and Pick Demo](docs/media/sim_active_search_demo.gif)

- 전체 원본 영상: [docs/능동탐색피킹.webm](docs/%EB%8A%A5%EB%8F%99%ED%83%90%EC%83%89%ED%94%BC%ED%82%B9.webm)

### Real-World SO-101 Sim-to-Real Pick-and-Place
![Real-World SO-101 Sim-to-Real Pick-and-Place Demo](docs/media/real_sim2real_demo.gif)

- 전체 원본 영상 (1080p MP4): [docs/media/real_sim2real_demo.mp4](docs/media/real_sim2real_demo.mp4)

---

## Project Evolution (Phase 1 -> Phase 5)

| 단계 | 핵심 내용 | 주요 결과 및 검증 |
|:---:|:---|:---|
| **Phase 1–2** | Onshape CAD → USD 디지털 트윈, Lula IK 데모 수집, 600-패치 DINOv2-ACT 베이스라인 | 20포인트 시뮬 벤치마크 접근 `100.0%`, 파지/리프트 `85.0%` |
| **Phase 3–4** | Pan/Wrist-Pitch 능동 탐색, Digital Twin 룸 빌더, 도메인 랜덤화, `WebcamDegradation` | 시뮬 OOD 강건성 확보 및 기존 End-to-End 정책의 실물 과적합 원인 규명 |
| **Phase 5 (Camera + State-ACT)** | 실물 4장면 50% 오버레이 카메라 자동 정렬 + 동결 DINOv2 히트맵(8-D) + 14-D `State-ACT` | 확장 18포인트(`0.23~0.35m`) 벤치마크 **파지 `16/18 (88.9%)` · 안착 `13/18 (72.2%)`**, **실물 SO-101 첫 자율 파지 성공** |
| **Phase 5+ (Backbone & Safety)** | DINOv2 vs ResNet-18 백본 Ablation + 4겹 STS3215 과부하/스톨 안전장치 구축 | **ResNet-18 Frozen** 실물 오차 `15.7px` (`2.83ms`), 안전장치 오프라인 단위 테스트 `27/27` 통과 |

---

## System Architecture

### Decoupled Perception-Control Pipeline (`14-D State-ACT`)

```mermaid
flowchart LR
    Env["Real SO-101 / Isaac Sim"] --> Cams["Dual Wrist Cameras (640x480)"]
    Env --> Qpos["6-DOF Joint Angles (qpos)"]
    Cams --> BB["Frozen Vision Backbone (DINOv2 / ResNet-18)"]
    BB --> HM["1x1 Conv Heatmap Head (15x20 Grid)"]
    HM -->|"Spatial Softmax (beta=20)"| State8["8-D Cube State: p_vis, u, v, area x 2"]
    Qpos --> Buf["4-Frame State History (4 x 14-D)"]
    State8 -->|"Mask if p_vis < 0.45"| Buf
    Buf --> ACT["State-ACT Policy (9.87M params)"]
    ACT --> Ens["TemporalEnsembler O(chunk)"]
    Ens --> Guard["4-Layer STS3215 Safety Guard"]
    Guard --> Motors["SO-101 Servos (1~6)"]
```

### Hardware & Sensor Specs
| 항목 | 사양 / 설정 |
|:---|:---|
| **로봇 기구부** | 6-DOF SO-101 (`shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, `gripper`) |
| **액추에이터** | Feetech STS3215 1 Mbps 반이중 시리얼 서보 (`Robot_Arm_Project/hardware/sts3215_driver.py`) |
| **양안 카메라** | 손목 일체형 듀얼 USB 웹캠 (`640x480`, 오토포커스 OFF, 고정 초점 `25`) |
| **정렬 카메라 파라미터** | `REAL_CAMERA_CALIBRATION` (`scripts/core/env_configs.py`): Left `f=17.01mm`, Right `f=16.25mm` |
| **입력 해상도** | DINOv2(`dinov2_vits14_reg`): `210x280` (`stride=14` → `15x20`) / ResNet-18(`layer4`): `480x640` (`stride=32` → `15x20`) |

---

## Key Engineering Highlights & Quantitative Results

### 1. Real-to-Sim 카메라 기하 자동 정렬 (Stage 1)
실물 4개 기준 장면(`01_obs_empty`, `02_obs_cube_front`, `03_obs_cube_side`, `04_pregrasp_closeup`)과 동일한 관절각을 Isaac Sim에서 재현한 뒤, 파란 그리퍼와 빨간 큐브 HSV 마스크의 50% 반투명 오버레이 오차를 줄이도록 카메라 `focalLength`·`Translate`·`RotateXYZ`를 자동 최적화했습니다([optimize_real_cameras.py](scripts/tools/optimize_real_cameras.py)).

- **좌안 그리퍼 IoU:** `0.436 → 0.753~0.774` (화면 점유 비율 `Sim 10.9% → 4.8~5.0%`, `Real 4.8%`)
- **우안 그리퍼 IoU:** `0.206 → 0.625~0.635` (화면 점유 비율 `Sim 13.6% → 6.1~6.3%`, `Real 6.0%`)
- **측면 큐브 중심 오차(`03_obs_cube_side`):** 좌안 `74.6px → 6.4px`, 우안 `36.8px → 17.1px`

![Camera Alignment Overlay](docs/images/camera_align_side_left.png)

---

### 2. 정보 병목 분리(`14-D State-ACT`) 및 티처 치팅 폴백 제거 (Stage 2–4)
- **정보 병목 분리:** 600개 이미지 토큰을 정책에서 차단하고, 동결 백본 위 `385`-파라미터 `1x1` 컨볼루션 히트맵 헤드(`train_heatmap.py`)가 뽑은 8차원 요약 상태와 관절 6차원을 결합한 4프레임 히스토리(`4 x 14-D`)만 경량 `StateACTPolicy`(`9,871,430` params)에 입력했습니다.
- **실물 헛손질 원인 규명 및 데이터 재수집:** 초기 데이터에서 정면 미검출 시 시뮬레이터 정답 좌표로 몰래 폴백하던 `true_cube_x/y` 버그(`54/87` 에피소드)를 제거하고, 큐브 포착 즉시 탐색을 중단하도록 개선한 뒤 3x3 거리×각도 균등 계층화 샘플링으로 **`112`개 무결성 에피소드**(파지 `94` + 빈 책상 `18`, 폴백 `0`건)를 재수집했습니다.
- **확장 18포인트 벤치마크(`R = 0.23 / 0.29 / 0.35m` × `-45°..+30°`):**
  - **파지 성공률 `16 / 18 (88.9%)`**, **상자 안착 성공률 `13 / 18 (72.2%)`** ([state_act_benchmark.csv](Robot_Arm_Project/ckpt/so101_active_search/real_wall_twin_aligned/state_act_benchmark.csv))
  - 실물 배포(`deploy_real_robot.py --state-act`)에서 정면 `R <= 32cm` 범위 첫 Zero-Shot 자율 파지 성공

![Dataset Distribution](docs/images/dataset_distribution.png)

---

### 3. 인식기 백본 비교 Ablation: `DINOv2` vs `ResNet-18`
동일한 `112`개 데이터셋, `15x20` 공간 격자, `WebcamDegradation` 증강 및 실물 기준 4장면(좌/우 8프레임) Zero-Shot 평가 조건에서 DINOv2와 원본 ACT 백본(ResNet-18)을 비교했습니다([compare_perception_backbones.py](scripts/tools/compare_perception_backbones.py)).

| 모델 | Sim Val VisAcc | 빈 책상 Max `p_vis` (기준 0.45) | 실물 큐브 평균 오차 | 실물 근접(Closeup) 오차 | 스테레오 GPU 지연 |
|:---|:---:|:---:|:---:|:---:|:---:|
| `DINOv2 Frozen (Stage3)` | `95.9%` | `0.440` (통과, 경계) | `24.3px` | **`10.6px`** | `4.27ms` |
| `DINOv2 Frozen (15ep)` | `92.4%` | `0.538` (오탐 FP) | `30.8px` | `51.0px` | `4.29ms` |
| **`ResNet-18 Frozen (15ep)`** | `91.2%` | **`0.358` (통과)** | **`15.7px` (1위)** | `12.0px` | **`2.83ms`** |
| `ResNet-18 Fine-tuned (15ep)` | **`98.5%`** | **`0.001`** | `31.5px` | `59.0px` (우안 `101.6px`) | **`2.82ms`** |

- **`ResNet-18 Frozen`**은 시뮬레이션 과적합 없이 색상·질감 대비를 유지해 배경 오탐을 억제하면서 실물 평균 오차 `15.7px`와 `1.5배` 빠른 추론(`2.83ms`)을 기록했습니다.
- 반면 **`ResNet-18 Fine-tuned`**는 시뮬레이션 검증 정확도(`98.5%`)는 최고였으나, 실물 근접 가림 프레임(`04_pregrasp_closeup` 우안)에서 `101.6px` 크게 빗나가 소규모 시뮬 데이터에서의 백본 미세조정 위험을 확인했습니다.

![Backbone Summary Chart](docs/images/backbone_summary_chart.png)

| Left Eye Heatmap Comparison | Right Eye Heatmap Comparison |
|:---:|:---:|
| ![Left Camera Heatmaps](docs/images/heatmap_compare_left.png) | ![Right Camera Heatmaps](docs/images/heatmap_compare_right.png) |

---

### 4. 실물 로봇 4겹 하드웨어 안전장치 (`STS3215` 보호)
실물 파지 하강 중 그리퍼 끝이 큐브에 걸려 3번 모터 기어에 과부하가 누적되던 사고 원인을 제거하기 위해, 4겹 안전장치를 구현하고 오프라인 단위 테스트(`27/27`)로 검증했습니다([test_real_safety.py](scripts/tools/test_real_safety.py)).

1. **하드웨어 토크·속도 제한 & EEPROM 보호:** 팔 관절 `1~5`번 차등 토크 상한(`60%~70%`), `arm_speed=1600`/`arm_acc=50`, 접속 시 Read-Back 검증, 10스텝 주기 브라운아웃 리셋 감시, 내장 EEPROM 과부하 설정 도구([configure_motor_protection.py](Robot_Arm_Project/hardware/configure_motor_protection.py)) 제공.
2. **Anti-Windup 목표각 클램핑:** 이전 지령이 아닌 **실제 측정 관절 위치** 기준으로 선행량(`±max_lead_deg`)을 제한하고 읽기 실패(`None`) 시 목표각을 동결해 압박 누적 차단.
3. **15바이트 통합 텔레메트리 감시:** STS3215 `56..70`번지(위치·속도·부하 bit10·전압·온도·에러비트·전류 bit15)를 1패킷으로 읽어 **토크 상한 비례 과부하(`88%`)·실측 시간 기반 스톨(`0.15~0.20s`)·전압 강하·과열**을 즉시 감지 (그리퍼 6번은 파지 오탐 방지 제외).
4. **URDF FK 기반 안전 상향 후퇴 & 연착륙 종료:** `so101_dual_cam.urdf` 순기구학으로 하강 가압 여부(`pushing_down`)를 판정해 J2(`-7°`)만 감시하에 들어 올리고, 종료 시 `rest_pos` 복귀 및 토크 단계적 감압 후 해제; `TemporalEnsembler`를 `O(chunk)` 링버퍼로 교체해 장기 주행 OOM 위험 제거.

---

## Repository Structure

```text
RobotArm_SimtoReal/
├── dual_cam_so101_redcube.usd           # Isaac Sim 물리/양안 카메라 스테이지
├── so101_dual_cam.urdf                  # SO-101 Dual-Cam URDF 모델
├── scripts/                             # [메인 흐름] 01~05 순서대로 실행
│   ├── 01_collect_demos.sh / .py        # [1] 데이터 수집: 3x3 계층화 Active-Search 데모 수집
│   ├── 02_inspect_dataset.sh / .py      # [2] 수집 데이터 확인: 무결성·분포·도메인 랜덤화 검수
│   ├── 03_train_state_act.sh            # [3] 학습: Stage 3 히트맵 학습/추출 → Stage 4 14-D State-ACT
│   ├── 04_eval_sim.sh / .py             # [4] 학습 결과 확인: 시뮬레이션 18포인트 폐루프 벤치마크
│   ├── 04_eval_real_heatmap.py          # [4] 학습 결과 확인: 실물 기준 4장면 히트맵 Zero-Shot 검증
│   ├── 05_deploy_real.sh                # [5] 실물 추론: SO-101 14-D State-ACT 자율 배포 실행기
│   ├── core/                            # 시뮬레이션 환경·정책 공용 라이브러리 모듈
│   │   ├── env_configs.py               #   환경 프리셋 및 REAL_CAMERA_CALIBRATION
│   │   ├── env_manager.py               #   Isaac Sim 씬/도메인 랜덤화 환경 매니저
│   │   ├── real_room_builder.py         #   실물 작업실/테이블/큐브 디지털 트윈 빌더
│   │   ├── domain_randomizer.py         #   방해물·조명·바닥·카메라 지터 랜덤화
│   │   ├── search_and_pick_policy.py    #   포착 즉시 정지 Active Search 전문가 정책
│   │   └── dataset_recorder.py          #   HDF5 에피소드 레코더
│   ├── tools/                           # 보조 도구 (카메라 정렬·Ablation·안전성/동작 테스트)
│   │   ├── capture_real_ref_frames.*    #   실물 4장면 양안+관절 기준 프레임 캡처
│   │   ├── align_real_cameras.py        #   50% 오버레이 및 IoU 정렬 검증
│   │   ├── optimize_real_cameras.py     #   Real-to-Sim 카메라 기하 자동 최적화
│   │   ├── compare_perception_backbones.py # DINOv2 vs ResNet-18 백본 Ablation
│   │   ├── test_real_safety.py          #   모터 안전장치 & 드라이버 27종 오프라인 테스트
│   │   └── test_scan_and_pick.*         #   단건 능동 탐색·피킹 동작 확인
│   └── legacy/                          # 구버전 및 일회성 스크립트
│       ├── phase1_2_baseline/           #   능동탐색 이전 고정 시야 Phase 1-2 파이프라인
│       └── active_search_v1_v4/         #   초기 600-패치 능동탐색 및 텍스처 준비 스크립트
├── Robot_Arm_Project/
│   ├── configs/calibration.json         # 실물 서보 영점·방향·가동범위 캘리브레이션
│   ├── hardware/
│   │   ├── sts3215_driver.py            # STS3215 시리얼 드라이버 (15B 텔레메트리/EEPROM)
│   │   ├── configure_motor_protection.py # EEPROM 내장 과부하 보호 점검/설정 CLI
│   │   ├── preflight_check.py           # 실물 서보·카메라 사전 점검 도구
│   │   └── scan_motors.py               # 서보 ID/전압/온도 스캐너
│   ├── models/so101_dual_dinov2_act/
│   │   ├── dataset.py                   # WebcamDegradation·RedProtectedBorderErasing
│   │   ├── models/state_act.py          # 14-D StateACTPolicy 아키텍처
│   │   ├── train_heatmap.py             # Stage 3 히트맵 헤드 단독 학습 및 8-D 캐시 추출
│   │   ├── train_state_act.py           # Stage 4 State-ACT 학습 (상태 공간 노이즈 주입)
│   │   └── deploy_real_robot.py         # 실물 자율 추론 제어기 (4겹 안전장치 탑재)
│   └── ckpt/so101_active_search/real_wall_twin_aligned/state_act_benchmark.csv
└── docs/
    ├── images/                          # README 및 리포트용 검증 그래프·히트맵 비교 이미지
    ├── media/                           # 시뮬레이션·실물 데모 GIF 및 MP4
    └── notion/                          # Phase 1~5 개발 및 트러블슈팅 리포트 (12편)
```

---

## Quickstart Pipeline

> 기본 Isaac Sim 경로는 `$HOME/isaacsim`이며, 다른 위치에 설치된 경우 `ISAACSIM_ROOT=/path/to/isaacsim` 환경변수를 지정하면 됩니다.

### Step 1. 데이터 수집
```bash
bash scripts/01_collect_demos.sh --headless --env real_wall_twin_aligned --num_episodes 100
```

### Step 2. 수집 데이터 확인
```bash
bash scripts/02_inspect_dataset.sh --env real_wall_twin_aligned
```

### Step 3. 학습 (히트맵 학습/추출 → 14-D State-ACT)
```bash
# 전체 3단계 일괄 실행 (--stage heatmap|extract|act 로 단계별 단독 실행 가능)
bash scripts/03_train_state_act.sh --env real_wall_twin_aligned
```

### Step 4. 학습 결과 확인 (시뮬 18-pt 벤치마크 + 실물 히트맵 검증)
```bash
bash scripts/04_eval_sim.sh --headless
~/isaacsim/python.sh scripts/04_eval_real_heatmap.py
```

### Step 5. 실물 추론 (안전 점검 & 자율 배포)
```bash
# 1. 오프라인 안전장치 단위 테스트 (27개 케이스)
~/isaacsim/python.sh scripts/tools/test_real_safety.py

# 2. 서보 EEPROM 내장 과부하 보호 점검 (쓰기 적용 시 --apply 추가)
python3 Robot_Arm_Project/hardware/configure_motor_protection.py

# 3. 실물 로봇 자율 배포 (실시간 부하 텔레메트리 CSV 기록 포함)
bash scripts/05_deploy_real.sh --left-cam 1 --right-cam 0 --log-telemetry logs/safety_telemetry.csv
```

### Optional Tools (`scripts/tools/`)
```bash
# 실물-시뮬 카메라 정렬 (기준 프레임 캡처 -> 파라미터 자동 최적화 -> 50% 오버레이 계측)
bash scripts/tools/capture_real_ref_frames.sh
~/isaacsim/python.sh scripts/tools/optimize_real_cameras.py
~/isaacsim/python.sh scripts/tools/align_real_cameras.py

# 인식기 백본 비교 (DINOv2 Frozen vs ResNet-18 Frozen/Fine-tuned)
~/isaacsim/python.sh scripts/tools/compare_perception_backbones.py

# 시뮬레이션 단건 능동 탐색·피킹 동작 확인
bash scripts/tools/test_scan_and_pick.sh --theta 45.0 --r 0.32
```

---

## Engineering Reports Index

단계별 문제 진단, 실험 로그, 수식 및 의사결정 근거는 [`docs/notion/`](docs/notion/)에 정리되어 있습니다.

| Phase | 문서 | 핵심 주제 |
|:---:|:---|:---|
| Design | [01_so101_vision_policy_pipeline.md](docs/01_so101_vision_policy_pipeline.md), [02_phase1_1_detailed_implementation_plan.md](docs/02_phase1_1_detailed_implementation_plan.md) | 초기 파이프라인 설계 및 상세 구현 계획 |
| Phase 1–2 | [phase1_1_vision_pick_complete.md](docs/notion/phase1_1_vision_pick_complete.md), [phase1_2_data_collection_and_policy_learning.md](docs/notion/phase1_2_data_collection_and_policy_learning.md), [phase2_policy_optimization_and_inference_report.md](docs/notion/phase2_policy_optimization_and_inference_report.md), [phase2_benchmark_and_gripper_release_analysis.md](docs/notion/phase2_benchmark_and_gripper_release_analysis.md) | Isaac Sim 디지털 트윈 구축, Lula IK 수집, DINOv2-ACT 학습 및 벤치마크 분석 |
| Phase 3 | [phase3_active_search_and_benchmark_report.md](docs/notion/phase3_active_search_and_benchmark_report.md), [phase3_active_search_domain_randomization.md](docs/notion/phase3_active_search_domain_randomization.md) | 능동 시각 탐색 및 도메인 랜덤화 |
| Phase 4 | [phase4_v3_heatmap_diagnosis_and_v4_design.md](docs/notion/phase4_v3_heatmap_diagnosis_and_v4_design.md), [phase4_v4_training_and_causal_analysis.md](docs/notion/phase4_v4_training_and_causal_analysis.md) | 600-패치 과적합 원인 규명 및 히트맵 기반 4차 개선 |
| Phase 5 | [phase5_ab_real2sim_and_bottleneck_plan.md](docs/notion/phase5_ab_real2sim_and_bottleneck_plan.md), [phase5_state_act_sim2real_report.md](docs/notion/phase5_state_act_sim2real_report.md), [phase5_backbone_ablation_dinov2_vs_resnet18.md](docs/notion/phase5_backbone_ablation_dinov2_vs_resnet18.md) | Real-to-Sim 정렬, 14-D State-ACT 첫 실물 성공·88.9% 고도화, DINOv2 vs ResNet-18 비교 |

---

## Acknowledgments

- **Simulator:** [NVIDIA Isaac Sim](https://developer.nvidia.com/isaac-sim)
- **Policy Framework:** [Action Chunking with Transformers (ACT)](https://github.com/tonyzhaozh/act)
- **Vision Backbones:** [Meta DINOv2](https://github.com/facebookresearch/dinov2), [TorchVision ResNet](https://pytorch.org/vision/stable/models.html)
- **Robot Arm:** [TheRobotStudio SO-ARM100 / SO-101](https://github.com/TheRobotStudio/SO-ARM100)
