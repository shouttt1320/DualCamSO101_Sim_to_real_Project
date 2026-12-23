# 26/12/19 Phase 5 무라벨 Spatial Softmax + Background Sink 정책 학습 및 OOD 배경 과적합 검증

> **작성일:** 2026-12-19  
> **선행 보고서:** [26/12/14 Phase 5 4종(2×2) 아키텍처·백본 통제 실험: State-ACT vs Vanilla E2E (DINOv2 · ResNet-18) 시뮬·실물 비교](phase5_4way_sim_real_comparison.md)  
> **핵심 결론:** 큐브 정답 마스크·좌표 라벨과 빨간색 보호 증강을 전혀 사용하지 않고(순수 무라벨, 라벨 사용 0건) **Spatial Softmax(좌표 핀 추출)**에 **Background Sink(배경 전용 휴지통)**를 결합한 결과, `resnet18_sink_ssm_act`가 **In-Domain 공동 1위(`15/18, 83.3%`, 추론 `7.64ms`)**와 **OOD(낯선 배경) 파지 1위(`15/18, 83.3%`, 하락 `0.0%p`) · 안착 1위(`12/18, 66.7%`)**를 동시에 기록했다. 같은 OOD 환경에서 `Vanilla E2E ACT` 2종은 모두 안착 **`0/18 (0.0%)`**으로 무너졌고, 기존 지도 학습 `dinov2_state_act`도 `15/18`에서 **`2/18 (11.1%)`**로 급락했다.

---

## 1. 핵심 개념 쉽게 이해하기 (직관적 용어 가이드)

이번 실험에서 쓴 주요 개념을 일상적인 비유와 함께 정리했다.

### 1.1 정보 병목 (Information Bottleneck = 핵심 메모만 보고 문제 풀기)
- 기존 `Vanilla E2E ACT`는 카메라 화면을 잘게 나눈 **600개 조각 전체**를 정책 신경망에 그대로 넘긴다.
- 이렇게 하면 로봇이 "빨간 큐브 위치"만 보는 게 아니라, 책상 무늬·중앙 접힘선·흰 벽지·검은 상자 모양까지 통째로 외워버린다(**배경 과적합**). 그래서 처음 보는 낯선 방(OOD)으로 옮기면 바로 길을 잃는다.
- **정보 병목**은 화면 전체를 통째로 보여주지 않고, 중간에 **꼭 필요한 숫자 몇 개로 압축한 짧은 메모**만 정책 신경망에 전달하는 구조다. 배경 디테일이 메모를 통과하지 못하게 막아서 새로운 환경에서도 흔들리지 않게 한다.

### 1.2 Spatial Softmax (공간 소프트맥스 = 화면 속 중요 지점을 좌표 핀으로 찍기)
- 비전 모델(`DINOv2`, `ResNet-18`)은 카메라 화면을 `15 x 20`(**300칸짜리 바둑판**) 특징 지도로 바꾼다.
- **Spatial Softmax**는 각 칸이 "얼마나 중요한가?"를 점수(히트맵)로 매긴 뒤, 그 점수의 **무게중심**을 계산해 화면 위에 **좌표 핀**을 하나 꽂는 방법이다.
- 핀 1개당 나오는 숫자는 딱 4개뿐이라 사람이 보기도 직관적이다.
  - **확신도(`conf`):** 이 지점에 정말 찾을 물건이 있는지 여부 (`0`이면 없음, `1`에 가까우면 확신)
  - **가로·세로 위치(`u, v`):** 핀이 꽂힌 화면상 좌표 (`-1` ~ `+1`)
  - **퍼짐 정도(`spread`):** 관심 영역이 한 점에 뾰족하게 모였는지(작음), 여기저기 넓게 흐트러졌는지(큼)
- 기존 `State-ACT`는 사람이 정답 위치를 알려주며 "여기 빨간 큐브를 찍어라"고 훈련시켰다(**지도 학습**). 반면 이번 **무라벨 Spatial Softmax**는 정답 좌표를 주지 않고, 오직 "미래 로봇 움직임을 맞히려면 화면 어디를 봐야 할까?"를 스스로 찾아 핀을 찍도록 학습시켰다.

### 1.3 Background Sink (배경 흡수통 = 쓸모없는 배경을 버리는 전용 휴지통)
- **문제 (휴지통이 없을 때):** 좌표 핀에게 "꼭 어딘가는 찍어라"고만 시키면, 빈 책상이나 큐브 외 남는 핀이 **항상 같은 자리에 있는 배경(책상 중앙 접힘선)**에 달라붙어 버린다. 실제 사전 실험에서 `ResNet-18`의 2번 핀이 책상 접힘선에 고정(`front -> side` 이동량 `9.3px`)되었다.
- **해결 (전용 휴지통 추가):** 전경 핀(`K=2`개) 옆에 **배경 흡수통(`Sink`, `R=2`개)**을 나란히 두고, 300칸 각각에서 전경 핀과 휴지통이 경쟁하게 만들었다(채널 축 Softmax).
  - 로봇 행동 예측에 **꼭 필요한 물체(큐브 등)** 칸은 전경 핀이 가져간다.
  - **책상·벽·그림자처럼 움직임과 무관한 배경** 칸은 휴지통(`Sink`)이 통째로 삼킨다.
  - 가장 중요한 규칙: **휴지통에 담긴 정보는 로봇 정책 신경망에 절대 전달하지 않고 버린다.**
- `DINOv2-reg`에서 노이즈를 흡수하는 Register 토큰 개념을 2D 공간 히트맵의 배경 버리기 구조로 응용한 방식이다.

### 1.4 무라벨 미래 움직임 예측 (Stage A 학습 원리)
- 정답 라벨 없이 핀이 큐브를 알아서 찾게 하려면, "현재 화면 + 현재 관절 각도"만으로 **미래 로봇 관절 변화량(`action[t+h] - qpos[t]`)**을 맞히게 하면 된다.
- 예측 시점은 `0.2초 / 0.5초 / 1.0초 / 1.6초` 뒤(`50Hz` 기준 `h=10, 25, 50, 80`) 네 구간을 동시에 사용한다.
- **꼼수 방지 장치 2가지:**
  - **관절 각도 눈가리개(`qpos dropout`, `20%`):** 팔 각도만 보고 "대충 앞으로 가겠지"라고 외우지 못하도록, 학습 중 20% 확률로 현재 관절 각도를 0으로 가려 화면을 꼭 보게 만든다.
  - **화면 미세 흔들기(`affine_shift=0.05`):** 학습 화면을 무작위로 `±5%` 확대·축소하거나 살짝 밀어, "책상 왼쪽 3cm에 고정된 접힘선" 같은 배경 위치 꼼수를 막는다.

### 1.5 OOD 검증 환경 (Out-of-Distribution = 처음 가보는 낯선 방 시험장)
- 학습할 때 본 방(`In-Domain`: 아이보리 접이식 테이블·흰 벽지·검은 상자)에서 점수가 높아도, 배경을 외운 건지 정말 큐브를 찾은 건지 구분하기 어렵다.
- **OOD 환경(`ood_bg_test`)**은 로봇의 움직임·카메라 위치·타깃 상자 실제 좌표·빨간 큐브 크기는 **그대로 두고**, 눈에 보이는 배경(책상·벽·바닥·조명 색/방향·상자 색·주변 소품)만 완전히 바꾼 시험장이다.
- 여기서 점수가 크게 떨어지면 "배경을 외웠다(과적합)"는 뜻이고, 잘 버티면 "진짜 큐브를 보고 움직인다"는 뜻이다.

---

## 2. 사전 진단 실험: 일반 Spatial Softmax vs Background Sink (`probe_spatial_softmax.py`)

전체 정책을 학습하기 전에, 경량 진단 프로브(`25` 에포크, 순수 무라벨)로 `real_ref_frames/` 실물 4장면(빈 책상 / 정면 큐브 / 측면 큐브 / 근접 클로즈업)에서 **Background Sink 유무**가 실제로 배경 과적합을 막는지 먼저 확인했다.

| 백본 | 설정 | Stage A Val L1 (학습 시간) | 최적 핀 실물 오차 (`mean / closeup`) | 빈 책상 -> 큐브 확신도 변화 (`delta`) | 정적 자세 이동 (`front -> side`, GT `209.6px`) | Sink 배경 흡수율 (빈 책상 / 큐브) | Ridge 가시 판별 정확도 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `dinov2_vits14_reg` | 일반 (`K=4, R=0, affine=0.0`) | `0.1190` (`201.3s`) | `101.87px / 117.10px` (우안 측면 `237.4px`) | `0.197 -> 0.416` (`+0.219`) | `116.7px` | 미사용 | `37.5%` (`real_vis_gap +0.467`) |
| **`dinov2_vits14_reg`** | **Sink (`K=2, R=2, affine=0.05`)** | `0.1334` (`205.0s`) | **`46.50px / 93.10px`** (우안 측면 `42.4px`) | **`0.065 -> 0.510` (`+0.445`)** | **`195.0px`** | `86.1% / 87.5%` | **`87.5%`** (`closeup 55.25px`) |
| `resnet18` | 일반 (`K=4, R=0, affine=0.0`) | `0.1185` (`316.1s`) | `19.50px / 30.63px` (`Ch2` 접힘선 고정 `9.3px`) | `0.915 -> 0.990` (`+0.076`) | `207.5px` | 미사용 | `75.0%` (`real_vis_gap +0.473`) |
| **`resnet18`** | **Sink (`K=2, R=2, affine=0.05`)** | `0.1438` (`306.7s`) | `Fg1` 원·측면 `10.8-43.8px` (`90.79px`) / `Fg0` 근접 `16.81px` | **`0.207 -> 0.618` (`+0.410`)** | `186.2px` | `91.6% / 85.2%` | `62.5%` (`real_vis_gap +0.165`) |

- **확인된 핵심 효과:**
  1. `DINOv2`에서 Sink와 미세 이동 증강을 넣자 실물 평균 오차가 `101.87px -> 46.50px`(우안 측면 `237.4px -> 42.4px`)로 절반 이하로 줄고, 빈 책상 확신도가 `0.197 -> 0.065`로 내려갔다.
  2. `ResNet-18`에서 발생하던 책상 중앙 접힘선 고정(`Ch2 shift 9.3px`)이 해소되었고, `Fg1` 빈 책상 확신도가 `0.915 -> 0.207`로 크게 낮아졌으며 `Fg0`이 근접 클로즈업(`16.81px`, `p=1.00`)을 담당하는 역할 분담이 나타났다.

---

## 3. 무라벨 `SpatialSoftmax + Background Sink + State-ACT` 파이프라인 및 학습 결과

사전 진단에서 효과가 검증된 `K=2, R=2 Sink, affine_shift=0.05` 구성을 그대로 본 정책 학습 파이프라인(`spatial_softmax_act.py`, `train_spatial_softmax.py`)에 구현했다.

- **학습 데이터 및 분할:** 선행 4종 비교와 동일한 `real_wall_twin_aligned` `112`개 에피소드(`episodes_112.txt`, `RandomState(42)` `train=101, val=11`). 큐브 마스크·`gt_hm`·`gt_vis`·빨간색 보호 증강 **0건**.
- **3단계 학습 구조:**
  1. **Stage A (`bottleneck`, `35 ep`, `40 steps/ep`):** 동결 백본 위 `SpatialSoftmaxBottleneck(K=2, R=2)` + `ActionDeltaMLPHead`를 미래 관절 변위(`h=10, 25, 50, 80`) 예측 손실 + Diversity Loss(`div_weight=0.02`)로 학습.
  2. **Stage Extract (`extract`):** 112개 전 에피소드에 대해 원본(clean)과 약한 무라벨 GPU 증강(`affine_shift=0.03`) **이중 캐시**(`ssm_states_cache.pkl`) 추출.
  3. **Stage B (`policy`, `300 ep`, `80 steps/ep`):** 최근 `4`프레임의 **`22-D` 상태**(`[qpos 6-D + 양안 SSM 16-D]`, Sink 채널 제외)만으로 `100-step` 관절 궤적을 예측하는 `StateACTPolicy` 학습. 학습 시 한쪽 눈 가림(`10%`) 및 단일 키포인트 드롭아웃(`10%`) 적용.
- **구현 트러블슈팅:** `ResNet-18`이 BF16 혼합정밀에서 `bfloat16` 특징 맵을 반환할 때 `GroupNorm(FP32)`과 타입이 충돌하던 문제를 `extract_frozen_backbone_maps()`의 `.float()` 캐스팅으로 방지했다.

### 학습 지표 및 사후 진단 오버레이 (`train.log`, `stage_a_log.csv`, `train_log.csv`, `ssm_diag_metrics.json`)

| 모델 | 입력 해상도 | 학습 / 전체 파라미터 | Stage A Val L1 (시간) | Extract 시간 | Stage B Best Val L1 (Ep / 시간) | 실물 4장면 핵심 핀 오차 (`delta_conf`) | OOD 시뮬 프레임 핵심 핀 오차 (`delta_conf`) | Sink 빈 책상 흡수율 (실물 / OOD) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :--- | :---: |
| `dinov2_sink_ssm_act` | `210x280` | `9,877,836 / 31,935,948` | `0.1106` (`Ep 33 / 556.0s`) | `685.6s` | **`0.0292`** (`Ep 300 / 1304.6s`) | `Fg1`: `54.23px` (좌안 `front 12px / side 14px`, `+0.383`) | `Fg1`: **`10.63px`** (좌안 `front 2px / side 4px`, `+0.729`) | `86.41% / 92.02%` |
| `resnet18_sink_ssm_act` | `480x640` | `9,878,604 / 21,055,116` | `0.1123` (`Ep 35 / 595.5s`) | `943.9s` | `0.0329` (`Ep 300 / 1311.6s`) | `Fg0`: **`17.37px`** (좌안 `front 5px / side 16px / closeup 7px`, `+0.325`) | `Fg0`: `14.58px` (좌안 `front 14px / side 26px`, `+0.747`) | `89.86% / 84.66%` |

- `dinov2_sink_ssm_act`는 기존 모든 비교 모델(`0.0312` - `0.0384`)보다 낮은 `Stage B Best Val L1 = 0.0292`에 도달했다.
- `resnet18_sink_ssm_act`의 OOD 오버레이에서는 `Sink0`이 큐브 주변 그림자 영역까지 흡수하고 `Sink1`이 월넛 책상 전체를 흡수하는 역할 분담이 관찰됐다.

---

## 4. 배경 과적합 검증용 OOD 환경 (`ood_bg_test`) 구성

모든 모델(기존 4종 + 신규 2종)을 같은 조건에서 평가하기 위해 랜덤화 없는 **결정적(Deterministic) OOD 시각 배경**(`scripts/core/ood_room_builder.py`)을 구축했다.

| 항목 | 학습 환경 (`real_wall_twin_aligned`) | OOD 검증 환경 (`ood_bg_test`) |
| :--- | :--- | :--- |
| 기하·물리 불변 요소 | `REAL_CAMERA_CALIBRATION`, 테이블 상단 `Z=0.0`, `TargetBox [0.130, 0.255, 0.0]`, `3cm` 빨간 천 큐브, 파란 로봇팔 | **동일** (`TargetBox` 위치 오차 `0.00mm`, 큐브 `realred1.jpg`) |
| 책상 외관 | 아이보리 접이식 테이블 (`0.545x0.545m`) + 중앙 접힘선·테두리 홈 | 다크 월넛 우드 (`0.78x0.80m`, 접힘선 없음) + 브라운 가죽 데스크 매트 |
| 벽면 · 바닥 | 흰색 엠보싱 벽지 + 좌측 베이지 나무 몰딩(`Y=+0.285`) + 회백색 우드 마루 | 웨더드 블루 플라스터 벽 + 다크 슬레이트 패널 2개(`Y=-0.18, +0.06`) + 틸 가로 띠 + 페인팅 콘크리트 바닥 |
| 조명 | 차가운 천장 소프트 면광원 (`4200-6200K`) | 결정적 웜 텅스텐 사선 조명 (`3400K`, `RectLight (0.40, 0.48, 1.15)` + `DomeLight 700, 3800K`) |
| 타깃 상자 외관 | 무광 검은색 상자 (`blackbox.jpg` + 걸이 탭) | 동일 규격(`9.6x8.3x4.4cm`) 무광 틸-그린 상자 |
| 주변 방해 소품 | 에피소드별 콘센트·피아노·전선 랜덤 | 작업 반경 밖 비충돌·비적색 소품 7종 고정 배치 (노란/틸 원기둥, 초록/보라/차콜 블록, 시안 바, 머스터드 슬랩) |

- **환경 구축 트러블슈팅:** 초기 `KeyRectLight` 위치(`X=0.65`)가 `BackWall`(`X=0.56`) 바깥에 놓여 렌더 평균 밝기가 `14.7`로 어둡게 나왔고, 광원을 벽 안쪽(`X=0.40, Y=0.48, Z=1.15`)으로 옮기고 월넛 `diffuse_tint`를 조정해 적정 노출(좌안 `67.4` / 우안 `65.2`)을 확보했다. 또한 `env_manager.py`에서 `real_wall_twin` 외 모드가 `TargetBox` 좌표를 옮기지 않던 함정을 `OODBackgroundRoomBuilder`에서 명시적 `Translate(0.130, 0.255, 0.0)`으로 차단했다.

---

## 5. 6종 모델 In-Domain vs OOD 18포인트 벤치마크 비교 및 인과 분석

동일 그리드(`R = 0.23, 0.29, 0.35m` × `theta = -45, -30, -15, 0, +15, +30 deg`, 총 18포인트)에서 평가한 전체 결과(`ood_comparison_summary.csv`)는 다음과 같다.

| 모델 | 감독 방식 | 학습 파라미터 | Val L1 | 추론 평균 / p95 (ID) | In-Domain 파지 / 안착 | OOD 배경 파지 / 안착 | Δ 파지 | Δ 안착 (유지율) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`resnet18_sink_ssm_act`** | 무라벨 16-D SSM+Sink | `9.88M` | `0.0329` | **`7.64ms / 8.00ms`** | **`15/18 (83.3%)` / `15/18 (83.3%)`** | **`15/18 (83.3%)` / `12/18 (66.7%)`** | **`+0.0%p`** | `-16.7%p` (`80.0%`) |
| `resnet18_state_act` | 지도 8-D 히트맵 | `9.87M` | `0.0384` | `8.08ms / 8.41ms` | `13/18 (72.2%)` / `13/18 (72.2%)` | `11/18 (61.1%)` / `11/18 (61.1%)` | `-11.1%p` | **`-11.1%p` (`84.6%`)** |
| **`dinov2_sink_ssm_act`** | 무라벨 16-D SSM+Sink | `9.88M` | **`0.0292`** | `8.21ms / 9.00ms` | `12/18 (66.7%)` / `12/18 (66.7%)` | **`12/18 (66.7%)`** / `8/18 (44.4%)` | **`+0.0%p`** | `-22.2%p` (`66.7%`) |
| `dinov2_state_act` | 지도 8-D 히트맵 | `9.87M` | `0.0323` | `9.27ms / 9.66ms` | `15/18 (83.3%)` / `15/18 (83.3%)` | `4/18 (22.2%)` / `2/18 (11.1%)` | `-61.1%p` | `-72.2%p` (`13.3%`) |
| `dinov2_e2e_act` | 무라벨 E2E | `90.01M` | `0.0312` | `16.05ms / 16.42ms` | `12/18 (66.7%)` / `12/18 (66.7%)` | `4/18 (22.2%)` / **`0/18 (0.0%)`** | `-44.4%p` | `-66.7%p` (`0.0%`) |
| `resnet18_e2e_act` | 무라벨 E2E | `90.07M` | `0.0312` | `13.10ms / 13.39ms` | `11/18 (61.1%)` / `10/18 (55.6%)` | `1/18 (5.6%)` / **`0/18 (0.0%)`** | `-55.6%p` | `-55.6%p` (`0.0%`) |

### 거리별 세부 성적 (`R=0.23m / R=0.29m / R=0.35m`, 각 `파지 / 안착`)

| 모델 | ID `R=0.23` | ID `R=0.29` | ID `R=0.35` | OOD `R=0.23` | OOD `R=0.29` | OOD `R=0.35` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`resnet18_sink_ssm_act`** | `6/6 / 6/6` | `6/6 / 6/6` | `3/6 / 3/6` | `5/6 / 4/6` | `6/6 / 4/6` | **`4/6 / 4/6`** |
| `resnet18_state_act` | `6/6 / 6/6` | `5/6 / 5/6` | `2/6 / 2/6` | `5/6 / 5/6` | `4/6 / 4/6` | `2/6 / 2/6` |
| `dinov2_sink_ssm_act` | `6/6 / 6/6` | `5/6 / 5/6` | `1/6 / 1/6` | `3/6 / 1/6` | `6/6 / 5/6` | `3/6 / 2/6` |
| `dinov2_state_act` | `6/6 / 6/6` | `6/6 / 6/6` | `3/6 / 3/6` | `1/6 / 0/6` | `2/6 / 1/6` | `1/6 / 1/6` |
| `dinov2_e2e_act` | `6/6 / 6/6` | `6/6 / 6/6` | `0/6 / 0/6` | `2/6 / 0/6` | `1/6 / 0/6` | `1/6 / 0/6` |
| `resnet18_e2e_act` | `5/6 / 4/6` | `6/6 / 6/6` | `0/6 / 0/6` | `1/6 / 0/6` | `0/6 / 0/6` | `0/6 / 0/6` |

### 핵심 분석 4가지
1. **`Vanilla E2E ACT`의 배경 과적합 완전 붕괴 확인:** 600패치 전체가 정책으로 들어가는 E2E 모델 2종은 OOD 배경에서 안착이 모두 **`0/18 (0.0%)`**로 떨어졌다. 이는 선행 실물 실험(`26/12/14`)에서 실물 타깃 상자 앞 조기 투하로 `0/4` 실패했던 현상과 동일한 메커니즘이다.
2. **`Background Sink`로 두 백본 모두 OOD 파지 하락 `0.0%p` 달성:** `resnet18_sink_ssm_act`(`15/18 -> 15/18`)와 `dinov2_sink_ssm_act`(`12/18 -> 12/18`)는 낯선 월넛 책상·블루 플라스터 벽·소품 환경에서도 파지 성공률을 그대로 유지했다. 오히려 원거리 `R=0.35m`에서는 두 모델 모두 OOD 성적이 상승했다(`resnet18`: `3/6 -> 4/6`, `dinov2`: `1/6 -> 3/6 Grasp / 2/6 Place`).
3. **지도 `dinov2_state_act` vs 무라벨 `dinov2_sink_ssm_act` 반전:** 기존 In-Domain 1위였던 지도 학습 `dinov2_state_act`는 OOD에서 **`4/18 Grasp · 2/18 Place (-72.2%p)`**로 급락한 반면, 같은 동결 `DINOv2` 백본에 `SSM+Sink`만 붙인 `dinov2_sink_ssm_act`는 OOD 파지 **`12/18 (+0.0%p)`**를 지켰다. 기존 `dinov2_state_act`의 지도 `1x1` 히트맵 헤드(`385` params)가 학습 방의 밝은 아이보리 책상·조명 특성에 더 민감하게 반응했을 가능성을 시사한다.
4. **남은 한계와 `resnet18_sink_ssm_act`의 종합 우위:** `resnet18_sink_ssm_act`는 큐브 라벨 없이 In-Domain 공동 1위(`15/18`), OOD 파지(`15/18`) · 안착(`12/18`) 1위, 추론 속도 1위(`7.64ms`)를 기록했다. 다만 두 `SSM+Sink` 모델에서 발생한 OOD 파지 후 안착 실패(`resnet18` 3건, `dinov2` 4건)는 대부분 **`theta = +15 deg, +30 deg` 구역**(타깃 상자가 틸-그린으로 바뀌고 좌측 뒤편 `CharcoalBlock`이 보이는 방향, `max_z = 0.133-0.259m`)에 몰려 있어, 색이 바뀐 상자나 좌측 소품이 이송·투하 궤적에 일부 영향을 준 것으로 확인됐다.

---

## 6. 결론, 실물 배포 명령 및 근거 파일

### 다음 단계
- 실물 SO-101에서 **`resnet18_sink_ssm_act`**와 **`dinov2_sink_ssm_act`**를 기존 4-pt 좌표 및 다른 배경(책상 매트 등)에서 교차 검증한다.
- 실행 명령:

```bash
bash scripts/05_deploy_real.sh \
  --ssm-act \
  --ckpt-dir Robot_Arm_Project/ckpt/so101_active_search/exp_compare/resnet18_sink_ssm_act \
  --left-cam 2 --right-cam 0 --log-telemetry logs/safety_telemetry.csv
```

*(단위 테스트 확인: `deploy_real_robot.py` `--ssm-act` 연동 후 `scripts/tools/test_real_safety.py` **`33/33`** 통과)*

### 근거 파일
- 집계 결과표: `Robot_Arm_Project/ckpt/so101_active_search/exp_compare/ood_comparison_summary.csv`
- 사전 진단 지표: `Robot_Arm_Project/data/so101_active_search/real_ref_frames/ssm_probe/probe_metrics.json`, `Robot_Arm_Project/data/so101_active_search/real_ref_frames/ssm_probe_sink/probe_metrics.json`
- 학습 로그 및 사후 진단: `Robot_Arm_Project/ckpt/so101_active_search/exp_compare/{dinov2_sink_ssm_act,resnet18_sink_ssm_act}/{train.log,stage_a_log.csv,train_log.csv,ssm_diag_metrics.json,real_overlays_left.png,ood_overlays_left.png}`
- 개별 벤치마크 CSV: `Robot_Arm_Project/ckpt/so101_active_search/exp_compare/*/benchmark_{indomain,ood,results}.csv`
- OOD 환경 프리뷰 및 구현: `Robot_Arm_Project/data/so101_active_search/real_ref_frames/ood_sim_frames/ood_bg_test_preview.png`, `scripts/core/ood_room_builder.py`, `scripts/core/env_configs.py`, `scripts/core/env_manager.py`
- 학습·평가·배포 코드: `Robot_Arm_Project/models/so101_dual_dinov2_act/models/spatial_softmax_act.py`, `Robot_Arm_Project/models/so101_dual_dinov2_act/train_spatial_softmax.py`, `Robot_Arm_Project/models/so101_dual_dinov2_act/deploy_real_robot.py`, `scripts/04_eval_sim.py`, `scripts/tools/probe_spatial_softmax.py`
