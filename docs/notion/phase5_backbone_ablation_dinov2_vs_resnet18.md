# 26/12/06 Phase 5 백본 비교: DINOv2 vs ResNet-18 큐브 인식기 Sim-to-Real 검증

## 핵심 요약
이전 [Phase 5 보고서](https://app.notion.com/p/42c531cd664281ce8debeebc0234053b)에서 구축한 Real-to-Sim 정렬 데이터셋(`real_wall_twin_aligned`, 112개 에피소드)과 8차원 큐브 상태 추출 파이프라인을 기반으로, 현재 인식기 백본인 DINOv2(`dinov2_vits14_reg`)와 원본 ACT가 사용하는 ResNet-18(`layer4`)을 동일 조건(`15x20` 공간 격자)에서 비교 실험했다. 실험 결과, **ImageNet 사전학습 가중치를 동결한 ResNet-18 Frozen (15ep)이 실물 Zero-Shot 큐브 평균 오차 15.7px로 1위를 기록하고 빈 책상 오탐 없이(max p_vis = 0.358 < 0.45) DINOv2 대비 약 1.5배 빠른 속도(2.83ms vs 4.27ms)를 달성했다.** 반면 ResNet-18 백본까지 시뮬레이션 데이터로 미세조정(`ResNet-18 Fine-tuned`)하면 시뮬레이션 검증 정확도는 98.5%까지 오르지만, 시뮬레이션의 가림·조명 패턴에 과적합되어 실물 근접 가림 프레임 오른쪽 카메라에서 오차가 101.6px까지 크게 빗나갔다.

---

## 1. 실험 배경 및 비교 설계

### 개념 요약
DINOv2는 객체·파트 단위의 의미론적 표현을 풍부하게 추출하는 대신, 실물 환경에서는 파란 그리퍼나 배경 틈새·테두리에도 잔여 반응이 남아 오탐 위험을 높일 수 있다는 가설을 검증했다. 이를 확인하기 위해 두 백본이 정확히 동일한 공간 해상도(`15x20` 패치 격자), 동일한 데이터 분할과 웹캠 열화 증강, 동일한 `1x1` 컨볼루션 히트맵 헤드 및 손실 함수를 사용하도록 통제해 순수 백본 특성과 동결/미세조정 효과를 비교했다.

### 구체적 실험 조건
- **데이터셋 및 분할 (`scripts/active_search/compare_perception_backbones.py`)**:
  - `Robot_Arm_Project/data/so101_active_search/real_wall_twin_aligned` 총 `112`개 에피소드 (`train=101`, `val=11`, `RandomState(42)` 기반 90/10 분할, `steps_per_episode=15`).
- **전처리·증강 및 정답 히트맵 생성**:
  - 학습 증강: `ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.04)`, `WebcamDegradation(p=0.55)`, `HorizontalMotionBlur(kernels=(5, 7, 9), p=0.30)`, `GaussianBlur(kernel_size=3, sigma=(0.1, 1.0), p=0.20)`, `RedProtectedBorderErasing(p=0.35, area_range=(0.02, 0.10))` 후 ImageNet 정규화(`mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]`).
  - 정답 격자 생성: 두 입력 해상도 모두 각 패치 영역(`patch_stride` x `patch_stride`) 내 빨간색 마스크 비율이 `3/196 (~1.53%)` 이상인 셀을 1로 설정해 `15x20` 정답 히트맵 생성.
- **공통 헤드·손실 함수·학습 설정**:
  - 헤드: `nn.Conv2d(C, 1, kernel_size=1)` (`C=384` DINOv2, `C=512` ResNet-18).
  - 손실 함수: `0.5 * BCEWithLogits(hm_logit, gt_hm) + 1.2 * BCEWithLogits(vis_logit, gt_vis)` (`beta=20.0`).
  - 최적화: `AdamW(weight_decay=1e-4)` 및 `CosineAnnealingLR(T_max=15, eta_min=1e-5)`, `15` 에포크 학습.
- **비교 대상 4개 모델**:
  1. `DINOv2 Frozen (Stage3)`: 기존 Phase 5 Stage 3 체크포인트 (`dinov2_vits14_reg`, 입력 `210x280`, `stride=14`).
  2. `DINOv2 Frozen (15ep)`: 동결 `dinov2_vits14_reg` 백본 + 헤드 `15` 에포크 재학습 (`batch=32`, `lr=1e-3`, `669s`).
  3. `ResNet-18 Frozen (15ep)`: 동결 ImageNet 사전학습 `resnet18` (`ResNet18_Weights.DEFAULT`) `layer4` + 헤드 `15` 에포크 학습 (원본 ACT 입력 `480x640`, `stride=32`, `batch=32`, `lr=1e-3`, best epoch `13` / `596s`, 총 `689s`).
  4. `ResNet-18 Fine-tuned (15ep)`: `resnet18` 백본(`lr=1e-4`) + 헤드(`lr=1e-3`) 전체 `15` 에포크 미세조정 (`480x640`, `stride=32`, `batch=16`, best epoch `14` / `652s`, 총 `695s`).
- **실물 평가 및 지연 시간 측정 기준**:
  - 실물 기준 4장면 x 양안 2프레임 = 총 `8`프레임 (`01_obs_empty`, `02_obs_cube_front`, `03_obs_cube_side`, `04_pregrasp_closeup`).
  - 정답 중심점(GT): HSV 빨간색 마스크(`H 0~12` 또는 `165~180`, `S>=90`, `V>=50`) 무게중심(`640x480` 기준 유클리드 픽셀 오차).
  - GPU 추론 지연: 스테레오 쌍(`batch=2`) 입력으로 30회 워밍업 후 50회 평균 측정.

---

## 2. 정량 비교 결과

### 개념 요약
시뮬레이션 검증 정확도(`Sim Val VisAcc`)와 실제 실물 Zero-Shot 성능 사이에 뚜렷한 역전 현상이 나타났다. 시뮬레이션 수치만 보면 백본까지 미세조정한 `ResNet-18 Fine-tuned`가 압도적 1위지만, 실물 테스트에서는 백본을 동결한 `ResNet-18 Frozen`이 가장 일관되고 낮은 위치 오차와 안정적인 오탐 억제력을 보였다.

### 종합 지표 표

| 모델 | Sim Val VisAcc | Val Loss | 빈 책상 Max p_vis (임계 0.45) | 실물 큐브 평균 오차 | 실물 근접(Closeup) 오차 | GPU 추론 지연 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `DINOv2 Frozen (Stage3)` | 95.9% | 0.1524 | 0.440 (통과, 경계) | 24.3px | 10.6px | 4.27ms |
| `DINOv2 Frozen (15ep)` | 92.4% | 0.3098 | 0.538 (오탐 FP) | 30.8px | 51.0px | 4.29ms |
| `ResNet-18 Frozen (15ep)` | 91.2% | 0.3377 | 0.358 (통과) | **15.7px (1위)** | 12.0px | 2.83ms |
| `ResNet-18 Fine-tuned (15ep)` | **98.5% (시뮬 최고)** | 0.0898 | **0.001 (완벽 억제)** | 31.5px | 59.0px | 2.82ms |

![Backbone Summary Chart](../images/backbone_summary_chart.png)

### 실물 4장면(좌/우 8프레임) 상세 수치

| 장면 / 카메라 | DINOv2 (Stage3) | DINOv2 Frozen (15ep) | ResNet-18 Frozen (15ep) | ResNet-18 Fine-tuned (15ep) |
| :--- | :---: | :---: | :---: | :---: |
| `01_obs_empty` Left | `p=0.152` (OK) | `p=0.447` (OK) | `p=0.358` (OK) | `p=0.001` (OK) |
| `01_obs_empty` Right | `p=0.440` (OK) | `p=0.538` (FP) | `p=0.339` (OK) | `p=0.001` (OK) |
| `02_obs_cube_front` Left | `p=0.994`, `32.1px` | `p=0.977`, `32.1px` | `p=1.000`, `19.0px` | `p=1.000`, `13.5px` |
| `02_obs_cube_front` Right | `p=0.995`, `11.3px` | `p=0.984`, `11.9px` | `p=1.000`, `11.9px` | `p=1.000`, `11.9px` |
| `03_obs_cube_side` Left | `p=0.995`, `59.1px` | `p=0.990`, `16.8px` | `p=1.000`, `16.9px` | `p=1.000`, `23.4px` |
| `03_obs_cube_side` Right | `p=0.999`, `22.2px` | `p=0.997`, `22.2px` | `p=0.999`, `22.2px` | `p=1.000`, `22.2px` |
| `04_pregrasp_closeup` Left | `p=0.976`, `16.2px` | `p=0.954`, `20.6px` | `p=0.957`, `18.9px` | `p=1.000`, `16.4px` |
| `04_pregrasp_closeup` Right | `p=0.982`, `5.1px` | `p=0.965`, `81.4px` | `p=0.941`, `5.1px` | `p=0.956`, **`101.6px`** |

---

## 3. 실물 히트맵 시각화 및 원인 분석

### 개념 요약
실물 양안 카메라 이미지에 예측 확률 맵(`sigmoid(hm_logit)`)과 예측 중심점(초록 십자)·실제 빨간색 중심(노란 원)을 겹쳐 본 결과, 백본 특성에 따라 세 가지 뚜렷한 패턴이 확인되었다. (1) DINOv2는 파란 그리퍼와 어두운 경계선 등 비큐브 영역에도 잔여 의미 반응을 남겨 빈 책상 오탐 여유가 좁았고, (2) ResNet-18 Frozen은 색상·질감 대비를 시뮬 과적합 없이 깨끗하게 분리해 배경 노이즈가 적었으며, (3) ResNet-18 Fine-tuned는 시뮬 가림 패턴에 과적합되어 실물 근접 가림에서 엉뚱한 위치를 지목했다.

![Heatmap Compare Left Camera](../images/heatmap_compare_left.png)

![Heatmap Compare Right Camera](../images/heatmap_compare_right.png)

### 구체적 모델별 상세 관찰
- **DINOv2 (`dinov2_vits14_reg` Frozen)**:
  - `01_obs_empty` 오른쪽 카메라에서 책상 경계 및 파란 그리퍼 부근에 옅은 활성화가 남아 `p_vis=0.440` (`Stage3`), `0.538` (`15ep`, 임계 0.45 초과 오탐)까지 상승했다.
  - 또한 `Stage3` 모델은 `03_obs_cube_side` 왼쪽 프레임에서 `59.1px` 오차가 발생했고, `15ep` 모델은 `04_pregrasp_closeup` 오른쪽 프레임에서 `81.4px`로 중심이 밀려 재현 안정성이 낮았다.
- **ResNet-18 Frozen (`15ep`)**:
  - ImageNet 사전학습 CNN의 `layer4` 특징이 빨간색 큐브와 파란색 그리퍼·흰색 벽을 시뮬레이션 조명 과적합 없이 안정적으로 분리해, 큐브가 없는 배경 히트맵이 어둡고 깨끗하게 유지된다(`01_obs_empty` 좌 `0.358`, 우 `0.339`).
  - 정면·측면·근접 전 장면에서 크게 튀는 프레임 없이 `5.1px ~ 22.2px` 범위(전체 평균 `15.7px`, 근접 평균 `12.0px`)로 가장 일관된 정밀도를 보였다.
- **ResNet-18 Fine-tuned (`15ep`)**:
  - 백본의 Conv 필터와 BatchNorm을 101개 시뮬레이션 에피소드에 맞춰 end-to-end로 업데이트하자 시뮬레이션 검증 정확도는 `98.5%`, 빈 책상 `p_vis`는 `0.001`까지 개선되었다.
  - 그러나 실물 `04_pregrasp_closeup` 오른쪽 카메라처럼 파란 그리퍼가 빨간 큐브 일부를 가린 근접 장면에서 실제 큐브(`px ~ [365.9, 436.7]`) 대신 우측 영역(`px ~ [460.7, 400.0]`)을 강하게 활성화해 **`101.6px`의 치명적 오차**가 발생했다.

---

## 4. 엔지니어링 결론 및 후속 방향

### 개념 요약
"DINOv2보다 ResNet이 실물에서 덜 헷갈릴 수 있다"는 직관은 **ImageNet 가중치를 동결한 ResNet-18 (`ResNet-18 Frozen`)을 사용할 때** 정확히 성립했다. 반대로 원본 End-to-End ACT처럼 ResNet-18 백본을 시뮬레이션 데이터로 미세조정하면 시뮬 지표는 좋아지지만 Sim-to-Real 일반화력은 오히려 깨진다는 실증 근거를 확보했다.

### 구체적 결론 및 다음 단계
1. **8차원 큐브 인식기 백본 교체 후보 확정**:
   - `ResNet-18 Frozen`은 `DINOv2 (Stage3)` 대비 실물 평균 픽셀 오차를 `24.3px -> 15.7px`로 줄이고, 빈 책상 오탐 여유를 `0.440 -> 0.358`로 넓히며, 추론 시간도 `4.27ms -> 2.83ms`로 단축한다.
2. **End-to-End ACT 학습에 대한 시사점**:
   - 만약 이미지에서 직접 행동을 출력하는 End-to-End ResNet-18 ACT를 사용하더라도 백본 미세조정은 소규모 시뮬레이션 데이터(112개) 환경에서 근접 가림 오차를 키울 수 있으므로 주의가 필요하다.
3. **권장 후속 실험**:
   - `train_heatmap.py` 및 `State-ACT` 추론 파이프라인에 `ResNet-18 Frozen` 백본을 연결해 시뮬 벤치마크와 실물 SO-101 자율 탐색·파지 성공률을 직접 검증한다.

---

## 5. 근거 파일
- 비교 실험 스크립트: `scripts/active_search/compare_perception_backbones.py`
- 학습·평가 전체 로그: `compare_backbones.log`
- 정량 메트릭 JSON: `Robot_Arm_Project/data/so101_active_search/real_ref_frames/backbone_compare/comparison_metrics.json`
- 시각화 이미지:
  - `Robot_Arm_Project/data/so101_active_search/real_ref_frames/backbone_compare/backbone_summary_chart.png`
  - `Robot_Arm_Project/data/so101_active_search/real_ref_frames/backbone_compare/heatmap_compare_left.png`
  - `Robot_Arm_Project/data/so101_active_search/real_ref_frames/backbone_compare/heatmap_compare_right.png`
- 비교 실험 체크포인트: `Robot_Arm_Project/ckpt/so101_active_search/backbone_ablation/`
