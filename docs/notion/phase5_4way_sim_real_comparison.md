# 26/12/14 Phase 5 4종(2×2) 아키텍처·백본 통제 실험: State-ACT vs Vanilla E2E (DINOv2 · ResNet-18) 시뮬·실물 비교

> **작성일:** 2026-12-14  
> **선행 보고서:** [26/12/06 Phase 5 백본 비교: DINOv2 vs ResNet-18 큐브 인식기 Sim-to-Real 검증](phase5_backbone_ablation_dinov2_vs_resnet18.md)  
> **핵심 결론:** 동일 `112`개 시뮬레이션 데이터셋·동결(Frozen) 백본 조건으로 4종(`DINOv2 / ResNet-18` × `14-D State-ACT / Vanilla E2E ACT`)을 시뮬(18-pt)과 실물 SO-101(4-pt)에서 교차 검증한 결과, **아키텍처×백본 교차 효과(Cross-Over)**가 명확히 드러났다. **Vanilla E2E에서는 `ResNet-18`이 `DINOv2`보다 실물 접근·파지(`4/4 · 3/4` vs `1/4 · 1/4`)가 크게 우수했으나 둘 다 타깃 상자 위 투하 실패(`0/4`)로 안착하지 못했고**, 반면 **14-D State-ACT에서는 `DINOv2`가 시뮬 `15/18 (83.3%)`·실물 `3/4 (75.0%)`로 전체 1위**를 기록했다. 이는 `ResNet-18` 단일 프레임 히트맵의 높은 중심 정확도에도 불구하고 `80,140`프레임 State-ACT 학습 캐시에서 `area` 거리 단서의 동적 범위(`2.24x` vs DINOv2 `4.81x`)와 가시성 불확실도(`41.49%` vs `32.06%`)가 부족했기 때문이다.

---

## 1. 실험 배경 및 사전 안정화 (12/07 - 12/14)

직전 보고서(`12/06`)에서는 단일 프레임 `real_ref_frames` 오차 기준 `ResNet-18 Frozen (15.7px)`이 `DINOv2 Frozen`보다 우수하게 나타나, **실제 State-ACT 정책과 Vanilla E2E ACT 정책까지 연결한 종단간 Sim-to-Real 성능 검증**이 필요했다. 4종 비교에 앞서 실물 하드웨어·제어·학습 파이프라인의 병목을 먼저 제거했다.

1. **하드웨어 정비 및 전체 관절 과부하 보호 확장**
   - J3(Elbow) 서보 모터 교체 후 `Robot_Arm_Project/configs/calibration.json` 재캘리브레이션 수행(J3 영점 `1553 -> 983`, `-570` 기어 톱니 편차 확인 및 추론 오프셋 보정 반영).
   - 6축 전 관절 토크 상한·Read-Back 검증(`J1:60%, J2:70%, J3:70%, J4:60%, J5:55%, J6:45%`), `lead<=8.0 deg (stall>=6.0 deg)`, `load<상한x88%(max 65%)`, `I<1400mA`, `ovld_t=0.15s` 보호 로직 및 단위 테스트 `test_real_safety.py` `29/29` 통과 확인.
2. **제어 주기·추론 리듬·USB 카메라 동기화**
   - 실물 추론 제어 주기를 시뮬레이션과 동일한 **`50 Hz` (추론 간격 2스텝 / `25.0 Hz`)**로 일치시키고 `Temporal Ensembling` 가중치를 최신 청크 우선으로 조정해 동작 지연을 줄였다.
   - 듀얼 웹캠(`/dev/video2`, `/dev/video0`, `Focus=25` 고정)을 `MJPG` 압축 캡처로 전환해 USB 대역폭 경합과 우안 프레임 드롭·흐림 현상을 해소했다.
3. **2×2 통제 실험 파이프라인 및 학습 가속**
   - `Robot_Arm_Project/models/so101_dual_dinov2_act/` 내 `models/backbone.py`, `models/__init__.py`, `models/detr_vae.py`, `dataset.py`, `train_heatmap.py`, `train.py`, `scripts/04_eval_sim.py`, `deploy_real_robot.py`를 4종 공통 규격으로 통합했다.
   - `dataset.py` Vectorized GPU 증강(`--gpu_aug`)과 `train.py` BF16 혼합정밀(`--amp`) 적용으로 E2E 학습 속도를 에포크당 `122s -> 52s`(약 2.35배)로 단축했다.

---

## 2. 실험 설계: 4종(2×2) 통제 조건

- **학습 데이터:** `real_wall_twin_aligned` 동일 `112`개 에피소드(`episodes_112.txt`, 총 `80,140` 프레임), `RandomState(42)` 분할(`train=101, val=11`).
- **공통 조건:** 모든 백본 가중치 동결(`Frozen`), 동일 `WebcamDegradation` + `RedProtectedBorderErasing` 증강, 동일 Action Chunking (`chunk_size=100`).
- **비교 대상:**
  1. `dinov2_state_act`: `dinov2_vits14_reg` (`210x280`) + `14-D State-ACT` (기존 Baseline)
  2. `resnet18_state_act`: `resnet18` (`480x640`) + `14-D State-ACT`
  3. `dinov2_e2e_act`: `dinov2_vits14_reg` (`210x280`) + `Vanilla E2E ACT` (600 패치)
  4. `resnet18_e2e_act`: `resnet18` (`480x640`) + `Vanilla E2E ACT` (600 패치)

---

## 3. 정량 결과: 학습 지표 · Isaac Sim 18-pt 벤치마크 · 실물 4-pt 검증

### 3.1 학습 및 Isaac Sim 18-pt 벤치마크 (`comparison_summary.csv`)

| 모델 | 백본 | 아키텍처 | 입력 해상도 | 학습 파라미터 / 전체 | Best Ep (Val L1) | 학습 시간 | Sim Grasp (18-pt) | Sim Place (18-pt) | R=0.23m (G/P) | R=0.29m (G/P) | R=0.35m (G/P) | 추론 Mean / P95 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`dinov2_state_act`** | `dinov2_vits14_reg` | State-ACT (14-D) | `210x280` | `9.87M / 31.93M` | `340` (`0.0323`) | Stage3 1500s + Extract 612s + Stage4 1510s | **`15/18 (83.3%)`** | **`15/18 (83.3%)`** | `6/6 / 6/6` | `6/6 / 6/6` | **`3/6 / 3/6`** | `9.27ms / 9.66ms` |
| `resnet18_state_act` | `resnet18` | State-ACT (14-D) | `480x640` | `9.87M / 21.05M` | `310` (`0.0384`) | Extract 14.3m (858.5s) + Stage4 28.6m (1717s) | `13/18 (72.2%)` | `13/18 (72.2%)` | `6/6 / 6/6` | `5/6 / 5/6` | `2/6 / 2/6` | **`8.08ms / 8.41ms`** |
| `dinov2_e2e_act` | `dinov2_vits14_reg` | Vanilla E2E ACT | `210x280` | `90.01M / 112.07M` | `135` (`0.0312`) | `109.1m` | `12/18 (66.7%)` | `12/18 (66.7%)` | `6/6 / 6/6` | `6/6 / 6/6` | `0/6 / 0/6` | `16.05ms / 16.42ms` |
| `resnet18_e2e_act` | `resnet18` | Vanilla E2E ACT | `480x640` | `90.07M / 101.25M` | `144` (`0.0312`) | `130.4m` | `11/18 (61.1%)` | `10/18 (55.6%)` | `5/6 / 4/6` | `6/6 / 6/6` | `0/6 / 0/6` | `13.10ms / 13.39ms` |

- **Sim 원거리(`R=0.35m`) 분기점:** `Vanilla E2E` 2종은 원거리 `0/6`으로 전패했으나, `State-ACT`는 `dinov2_state_act` `3/6`, `resnet18_state_act` `2/6`를 성공해 정보 병목 분리의 원거리 일반화 이점을 재확인했다.
- **E2E 구간별 검증 L1 차이:** 두 E2E 모델 모두 전체 Best `val_l1`은 `0.0312`로 같았으나 세부 수렴 패턴이 달랐다.
  - `dinov2_e2e_act` (Ep 135): `Search=0.0298, Grasp=0.0268, Trans=0.0354, Place=0.0290, Pan=0.0520, Grip=0.0184` (Last 20ep avg `val_l1=0.0474, Grasp=0.0433`).
  - `resnet18_e2e_act` (Ep 144): `Search=0.0372, Grasp=0.0357, Trans=0.0246, Place=0.0206, Pan=0.0404, Grip=0.0235` (Last 20ep avg `val_l1=0.0433, Grasp=0.0328`). `ResNet-18`이 후반 `Trans/Place/Pan` 정밀도와 에포크 후반 안정성이 더 좋았다.

### 3.2 실물 SO-101 4-pt 테스트 및 텔레메트리 (`Robot_Arm_Project/logs/eval_*.csv`)

실물 검증은 초기 시야 내 1점(`(0, 24)`)과 초기 시야 밖 원거리·측면 3점(`(0, 35)`, `(13.5, 33)`, `(-13.5, 33)`) 총 4개 좌표(`(X, Y)` cm)에서 수행했다. 특히 `(-13.5, 33)`은 베이스 기준 `R ≈ 35.7cm, Theta ≈ +22.3 deg`로 좌측 검은색 타깃 상자와 인접한 최난도 위치다.

| 모델 | `(0, 24)` 정면 시야 내 | `(0, 35)` 정면 시야 밖 | `(13.5, 33)` 우측 시야 밖 | `(-13.5, 33)` 좌측 상자 인접 | 접근 / 파지 / 최종 안착 | 텔레메트리 요약 (`eval_*.csv`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`dinov2_state_act`** | **성공 (`O`)** | **성공 (`O`)** | **성공 (`O`)** | 파지 실패 (`X`, 근접 접근) | **`3/4` / `3/4` / `3/4 (75.0%)`** | `8 eps (44,496 rows)`, `J1 min -68.5 to -69.4 deg`, `maxLd 27.2-28.8%`, `maxI 202-260mA`, `dt 9.3-10.0ms`, `14.9-22.8s` |
| `resnet18_state_act` | **성공 (`O`)** | `approach X` | `grasp X` | `grasp X` (큐브로 손 뻗음) | `3/4` / `1/4` / **`1/4 (25.0%)`** | `8 eps (31,248 rows)`, `J1 min -68.5 to -68.9 deg` (Ep#6 `-33.0 deg`), `maxLd 28.0-29.6%`, `maxI 195-299mA`, `dt 9.3-9.6ms`, `9.7-16.8s` |
| `dinov2_e2e_act` | `drop X` | `approach X` | `approach X` | `approach X` | `1/4` / `1/4` / **`0/4 (0.0%)`** | `4 eps (19,248 rows)`, `J1 min -55.2 / -17.5 / -15.8 / -36.9 deg`, `maxLd 24.4-36.4%`, `maxI 78-351mA`, `dt 11.2-11.3ms` |
| `resnet18_e2e_act` | `drop X` | `drop X` | `drop X` | `grasp X` (Re-grasp 관찰) | **`4/4`** / `3/4` / **`0/4 (0.0%)`** | `4 eps (42,888 rows)`, `J1 min -57.6 / -58.0 / -59.6 / -49.5 deg`, `maxLd 25.6-29.2%`, `maxI 240-266mA`, `dt 10.4-10.5ms`, `24.2-53.9s` |

---

## 4. 핵심 분석: Cross-Over 현상과 실패 메커니즘 규명

### 4.1 왜 Vanilla E2E에서는 ResNet-18이, 14-D State-ACT에서는 DINOv2가 앞섰는가?

1. **Vanilla E2E (`ResNet-18 > DINOv2` in Real): CNN 국소 필터 + `480x640` 해상도의 배경 강건성**
   - `dinov2_e2e_act`는 600개 전역 ViT Self-Attention 패치 토큰을 `90M` 파라미터 정책이 직접 해석한다. 큐브가 초기 시야에 없을 때(`(0, 35)`, `(13.5, 33)`, `(-13.5, 33)`) 실물 책상·벽면 배경 분포 변화로 능동 탐색 회전이 꺾여(`Ep#2 J1 min -17.5 deg`, `Ep#3 J1 [-15.8..+0.2 deg]`) 모두 `approach X`로 끝났다.
   - 반면 `resnet18_e2e_act`는 `480x640` 고해상도와 CNN의 국소 색상·에지 필터 덕분에 배경 변화에도 큐브 방향을 추적해 **4개 지점 모두 접근(`4/4`) 및 3개 지점 파지(`3/4`)**를 해냈다. 특히 `(-13.5, 33)` 및 투하 실패 상황에서도 시야에 빨간 큐브가 다시 보이면 멈춰 있던 에피소드를 이어 재파지(Closed-loop Re-grasp, Ep#1 `2693 steps / 53.9s`)를 수행하는 반응성을 보였다.
2. **14-D State-ACT (`DINOv2 > ResNet-18` in Sim & Real): `8-D` 거리(`area`) 변별력과 `p_vis` 안정성 차이**
   - `14-D State-ACT`는 원시 이미지 600패치를 차단하고 **`8-D` 인식 요약(`vis, u, v, area` × 2)**만 `9.87M` 정책에 넘긴다. 동일 `112`에피소드(`80,140`프레임)의 `cube_states_cache.pkl`을 전수 비교한 결과는 다음과 같다.

| `8-D` 캐시 지표 (`80,140` 프레임) | `dinov2_state_act` | `resnet18_state_act` | 해석 |
| :--- | :---: | :---: | :--- |
| 가시 비율 (`visL / visR / any / both`) | `73.9% / 70.2% / 81.2% / 62.9%` | `66.1% / 69.6% / 76.2% / 59.5%` | 좌안 기준 DINOv2 단독 가시 `12.16%` vs R18 `4.31%` |
| 불확실 구간 (`0.2 < p_vis < 0.8`) 비율 | **`32.06%`** | `41.49%` (`+9.43%p`) | R18 캐시의 경계 떨림이 더 큼 |
| 연속 프레임 가시성 반전율 (`vis flip rate`) | **`5.172%`** | `6.123%` | R18이 시계열 입력 `p_vis`에서 더 잦은 깜빡임 발생 |
| 가시 프레임 `area_L` 평균 (표준편차) | `0.1093` (**`std=0.0705`**) | `0.1349` (`std=0.0399`) | DINOv2가 원근에 따른 크기 변화 분산이 1.77배 큼 |
| 가시 프레임 `area_L` 분위수 (`p10 / p50 / p90`) | `0.0405 / 0.1007 / 0.1949` | `0.0913 / 0.1365 / 0.2045` | DINOv2 **`p90/p10 = 4.81x`** vs R18 **`2.24x`** |

   - `ResNet-18` 히트맵 헤드는 `sigmoid(hm).mean()`을 `area`로 계산한다. `12/06` 단일 프레임 비교에서도 확인된 것처럼 `resnet18_frozen_15ep`는 `sim val_vis_acc = 91.2%`, `sim_cube_err_px = 65.7px`였으며, 실물 근접 시(`02_obs_cube_front` `area=0.1255(L)/0.1206(R)` -> `04_pregrasp_closeup` `0.0631(L)/0.0723(R)`) 오히려 `area` 값이 절반으로 **역전**되는 현상이 나타났다.
   - 양안 동일 가시 프레임(`Left 61.8%, Right 64.5%`)끼리 비교해도 UV 중심 차이는 `median 33.9px (L) / 45.3px (R)`, `area` 비율은 `R18/DINO median 1.45x (L) / 1.46x (R)`로 어긋났다. 결과적으로 `ResNet-18` 단일 프레임은 중앙 정렬 시 픽셀 오차가 작더라도, `State-ACT`가 거리·접근 종료 판단에 의존하는 **`area` 단서와 `p_vis` 일관성에서 DINOv2보다 열세**였다(`Sim 13/18`, `Real 1/4`).

### 4.2 왜 Vanilla E2E 2종은 실물 투하(`drop`)에서 모두 실패(`0/4`)했는가?

- 텔레메트리가 원인을 직접 보여준다. 성공한 `dinov2_state_act`와 `resnet18_state_act`가 좌측 타깃 상자 위에서 `J1(Pan) = -68.5 deg to -69.4 deg`까지 회전한 반면,
- **`dinov2_e2e_act` (`J1 min -55.2 deg`)와 `resnet18_e2e_act` (`J1 min -49.5 deg to -59.6 deg`)는 약 `10 deg`가량 덜 회전한 위치에서 멈춰 그리퍼를 열었다.**
- 원인은 **정보 병목 유무**다. `State-ACT`는 이송·투하 구간에서 원시 이미지 패치를 차단하므로 실물 검은색 타깃 상자·좌측 벽면의 시각적 차이(Domain Shift)에 흔들리지 않고 학습된 궤적 각도(`-68.8 deg`)까지 도달했다. 반면 `Vanilla E2E`는 이송 마지막 순간에도 실물 타깃 상자 주변의 배경 패치를 보고 상자 테두리 앞에서 조기 투하해 버렸다.

### 4.3 공통 한계 지점: `(-13.5, 33)` 좌측 원거리 코너

- 4종 모델 모두 `(-13.5, 33)`에서는 안착에 실패했다 (`dinov2_state_act` 접근 후 파지 실패, `resnet18_state_act` · `resnet18_e2e_act` `grasp X`, `dinov2_e2e_act` `approach X`).
- 해당 좌표는 `R ≈ 35.7cm`로 학습/벤치마크 외곽(`R=35cm`, Sim 최고성적 `3/6`) 경계를 벗어나며 좌측 타깃 상자와 인접해 자세·조명·가림 변수가 겹치는 한계 영역이다.

---

## 5. 결론 및 향후 과제

1. **현시점 실물 배포 권장 구성 확정:** **`dinov2_state_act`** (`DINOv2 Frozen` + `14-D State-ACT`, `50Hz/interval=2`, `MJPG`, 6축 안전 가드) — 시뮬 `15/18 (83.3%)`, 실물 초기 시야 밖 원거리·측면 포함 **`3/4 (75.0%)`** 완주 달성.
2. **단기 개선 과제 (데이터 및 인식기 보완):**
   - `(-13.5, 33)` 등 `R=34-37cm` 좌·우 외곽 사각지대 및 근접 재접근 시연 데이터 보강.
   - `ResNet-18` 히트맵 헤드의 `area` 산출식을 `sigmoid(hm).mean()` 단일 평균에서 온도 스케일링·피크 주변 적분 또는 `bbox` 회귀 헤드로 개선해 근접 거리 단서 역전(`0.1255 -> 0.0631`) 문제 해결.
3. **중장기 아키텍처 방향:**
   - 이번 실험은 **동결 백본(2D) + 수동 정의 `8-D` 병목**이 단일 Red Cube 피킹에서 E2E 대비 강력한 Sim-to-Real 이점을 주지만, 다물체·복합 태스크에서는 task-specific 병목 재설계 한계가 있음을 보여준다. 향후에는 E2E에 **Background Masking / Spatial Softmax Bottleneck / Tactile-Force State** 등을 결합해 일반화 가능한 표현 학습을 검토한다.

---

## 6. 근거 파일

- 실험 종합 수치표: `Robot_Arm_Project/ckpt/so101_active_search/exp_compare/comparison_summary.csv`
- E2E 학습 로그: `Robot_Arm_Project/ckpt/so101_active_search/exp_compare/dinov2_e2e_act/train_log.csv`, `Robot_Arm_Project/ckpt/so101_active_search/exp_compare/resnet18_e2e_act/train_log.csv`
- 실물 4-pt 텔레메트리: `Robot_Arm_Project/logs/eval_dinov2_state_act_20261214_201507.csv`, `Robot_Arm_Project/logs/eval_resnet18_state_act_20261214_202523.csv`, `Robot_Arm_Project/logs/eval_dinov2_e2e_act_20261214_202948.csv`, `Robot_Arm_Project/logs/eval_resnet18_e2e_act_20261214_203244.csv`
- 실물 기준 프레임 비교 지표: `Robot_Arm_Project/data/so101_active_search/real_ref_frames/backbone_compare/comparison_metrics.json`
- 캘리브레이션 및 안전 테스트: `Robot_Arm_Project/configs/calibration.json`, `scripts/tools/test_real_safety.py`
- 주요 수정 코드: `Robot_Arm_Project/models/so101_dual_dinov2_act/models/backbone.py`, `Robot_Arm_Project/models/so101_dual_dinov2_act/models/__init__.py`, `Robot_Arm_Project/models/so101_dual_dinov2_act/models/detr_vae.py`, `Robot_Arm_Project/models/so101_dual_dinov2_act/dataset.py`, `Robot_Arm_Project/models/so101_dual_dinov2_act/train_heatmap.py`, `Robot_Arm_Project/models/so101_dual_dinov2_act/train.py`, `Robot_Arm_Project/models/so101_dual_dinov2_act/deploy_real_robot.py`, `Robot_Arm_Project/hardware/camera_interface.py`, `scripts/04_eval_sim.py`, `scripts/05_deploy_real.sh`
