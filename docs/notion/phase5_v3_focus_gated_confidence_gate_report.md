# Phase 5-G: 꺼진 핀 유령 좌표 누수 해소 (분리 Confidence Gate) 및 실물 SO-101 28회 검증

- **작성일:** 2026-12-28
- **대상 모델:** `resnet18_sink_ssm_act_v3_focus_gated` (비교군: `v3_focus`, `v3_gated`, `v1`, `clean v2`)
- **핵심 결론:** `v3_focus` 실물 실패(상자 위 투하 정지 `0/7`, 탐색 중 헛손질)의 주원인이 **꺼진 핀(`conf < 0.05`)의 비영(non-zero) 유령 좌표 `(u, v, spread)` 누수**와 **`--vis-gate` 해제 시 `TemporalEnsembler`의 스캔 잔류**임을 반사실 실험으로 입증했다. Stage A는 게이트 없이 유지해 Background Sink(`99.5%`)를 보존하고 Extract 이후에만 `Confidence Gate [0.05, 0.20]`를 적용한 `v3_focus_gated`로 **유령 좌표 왜곡 `0.0000°`**, **Isaac Sim OOD 파지 `17/18 (94.4%)` · 안착 `15/18 (83.3%)`**, **실물 SO-101 상자 투하 `21/21 (100.0%)` · `Ep #15~#28` `14/14` 연속 완주**를 달성했다.

---

## 1. 개요 및 배경 (`clean v2` → `v3_focus` 경과 및 실물 실패 2증상)

### 1.1 직전 이후 경과: `clean v2` 검증 및 `v3_focus` (Stage 1, 2026-12-22)
- **`clean v2` 검증 및 오재시도 규명:** `180`개 클린 재수집 데이터에서 수직 자세 `0/156`을 확인해 실물 바닥 꽂기는 해소됐다(`ID 14/18G · 13/18P`, `OOD 15/18G · 12/18P`, `Far38 2/6G · 1/6P`, 추론 `7.39ms`). 그러나 실물 테스트에서 파지 후 오재시도가 발생했고, 반사실 프로브로 파지 중 `J6=17~21°`가 시뮬 재시도 개방(`13° -> 70°`)과 겹치고 `Fg0`가 파란 집게에 낭비돼 `Fg1_p=0.25`에서 오재시도가 `0% -> 29.5%~38.5%` 폭증함을 규명했다(우안 `/dev/video0` USB 1.1 `12Mbps` 강등도 함께 확인).
- **클린 분리 및 Stage 1 4대 개선 (`v3_focus`):** 의도적 빗나가기·재시도를 제거한 클린 `131`개(`episodes_v2_clean_131.txt`, `no_cube 24 + 1-shot 107`)를 분리하고, ① `drop_q=0.0 + σ=0.09`, ② `K=4` + `conf_i·conf_j` 가중 `div(0.05)` + 희소성 `0.02`, ③ `qpos FiLM(~67K, 항등 초기화)`, ④ `SODA` 2뷰 일관성(`0.20`)을 적용해 학습했다(`Stage A Best Val L1 = 0.1382`, `Stage B Best Val L1 = 0.0842`).
- **`v3_focus` 정량 결과:** 빈 책상 `Sink` 점유율 `99.54% (실물) / 99.58% (OOD)`, OOD `Fg2` 평균 오차 `16.48px (Δconf=+0.983)`, **ID `16/18 (88.9%)`**(`7.60ms`), OOD `13/18G · 11/18P`(`R=0.29m 6/6` 안착), Far38 `2/6G · 1/6P`.

### 1.2 `v3_focus` 실물 실패 2증상 (`2026-12-23`, 8 에피소드)
직전 단계(`Phase 5-F`, `v3_focus`)에서 `K=4` + `qpos FiLM` + `SODA`로 빈 책상 `Sink` `99.54% / 99.58%`와 Isaac Sim In-Domain `16/18 (88.9%)`를 기록했으나, 2026-12-23 실물 SO-101 배포(`Robot_Arm_Project/logs/safety_telemetry_20261223_233845.csv`, `8` 에피소드)에서는 두 가지 문제가 발생했다.

1. **초기 시야 밖 탐색 실패 (파지 미스):** 초기 자세에서 큐브가 보이는 `Ep #2`와 좌회전 탐색 `Ep #7`만 파지에 성공(`J6=+20.4° / +17.8°, ld6=15%`)했고, 나머지 탐색 6회(`Ep #1, #3, #4, #5, #6, #8`)는 큐브 근처에서 빗나갔다(`J6=+12.8°~+13.2°, ld6=0~2%`, 우측 스윕 편차 `Ep #4:+28.1°, Ep #5:+26.1°, Ep #8:+16.8°` vs 시뮬 평균 탐색 `dJ1=4.6°, p90=10.2°`).
2. **상자 위 투하 정지 (`0/7`):** 상자까지 이동한 7회(`Ep #1~#5, #7, #8`) 전부 상자 위에서 내려와 집게를 열지 않고 `maxJ2=-3.3°~+0.7°`, `maxG6=+17.3°~+24.7°`에서 멈추거나 위로 되돌아갔다. 특히 `Ep #2`는 `pos=[-67.2°, -8.8°]`, `goal=[-67.1°, -9.8°, g6=+13.4°]` 상태로 `540`스텝(`t=760..1300`) 정지했다.

하드웨어 상태는 정상이었다(`USB 480 Mbps`, 제어 주기 `dt med 12.3~13.8ms`, 안전 트립 `0`건).

---

## 2. 원인 규명 (유령 좌표 누수 · 반사실 재현 · SODA 버그)

### 2.1 꺼진 핀의 비영(non-zero) 유령 좌표 누수
`SpatialSoftmaxBottleneck`은 각 핀 `k`에 대해 `[conf, u, v, spread]` 4개 값을 출력한다. `v3_focus`에서는 `conf < 0.05`인 사실상 꺼진(dead) 핀이라도 `u, v, spread`가 `0`이 아니라 **임의의 배경/노이즈 좌표**를 그대로 Stage B 정책에 넘겼다.

- **`t_open` 시점 꺼진 핀 비율:** `73.3%`
- **상자 위 정지 시점:** `75.0%`
- **`t_open+60..80` 시점:** `95%` 초과
- **대조군 (`v1`, `v2`):** 동일 조건에서 꺼진 핀(`conf < 0.05`) 누수 비율 **`0.0%`** (기존 `K=2`에서는 핀들이 항상 높은 `conf`를 유지해 빈 핀 노이즈 학습/오염이 적었음)

### 2.2 반사실 폐루프 검증 (`v1` / `v2` / `v3_focus` vs 마스킹)
실물 기준 프레임(`01_obs_empty`, `05_extra`)과 동일 텔레메트리 상태로 폐루프 리플레이를 수행한 결과는 다음과 같다.

| 실험 조건 | `01_obs_empty` (`maxJ2 / maxG6`) | `05_extra` (`maxJ2 / maxG6`) | 판정 |
|---|---|---|---|
| `v3_focus` 원본 (마스킹 없음) | `-3.7° / +17.2°` | `-3.5° / +17.9°` | 실물 정지 현상 그대로 재현 |
| `v1` (`K=2, R=2`) | `+11.2° / +70.2°` | `+11.1° / +70.2°` | 정상 투하 |
| `v2` (`clean v2`) | `+10.5° / +69.8°` | `+11.0° / +70.3°` | 정상 투하 |
| `v3_focus` 동일 가중치 + `conf < 0.1 -> 0` 마스킹 | **`+11.0° / +70.1°`** | **`+10.9° / +70.1°`** | 재학습 없이도 정지 즉시 해소 |

추가로 `t_open` (`scan_sweep`) 시점에 꺼진 핀(`conf < 0.05`)의 좌표만 실물 `01_obs_empty` 출력으로 교체해 본 유령 좌표 민감도(ghost shift) 테스트 결과:
- **`v3_focus`:** `J1` 평균 **`3.6°` (최대 `11.7°`)**, `J2` 평균 **`9.1°` (최대 `26.3°`)** 흔들림
- **`v1` / `v2`:** `0.0° / 0.0°`
- **`v3_focus` Stage B `t_open` MAE:** `obs_vis 1.37°`, `scan_lift 1.57°`, `scan_sweep 3.03°` (`J2 4.24°`)
- **빈 책상 스캔(`vis_gate=False`, `01_obs_empty`/`05_extra`):** `v3_focus`가 `t=48/90`에서 오탐 파지(`maxJ2=+24.1°/+12.6°, g6=+16°~+70°`)를 일으킴
- **부차 요인 2건:**
  1. `calibration.json`의 `J5` 상한이 `2827 (+88.2°)`로 시뮬(`+90.9°~+91.9°`) 대비 약 `3°` 클램프됨. 단 마스킹만으로 `J5 <= 88.2°` 상태에서 정상 투하됐으므로 주원인은 아님.
  2. `04_pregrasp_closeup`의 `PREGRASP` 자세에서 빈 배경(`01_obs_empty`/`05_extra`)에 대해 `R Fg0 = 0.67 / 0.61` 오탐 존재.

### 2.3 `compute_soda_consistency_loss()` 3D/4D 슬라이싱 버그 및 `--vis-gate` 앙상블 잔류
- **SODA 버그 (`spatial_softmax_act.py`):** 3D 텐서 `(B, nc, K*4)`를 직접 슬라이싱하고 있어 `K=4` 중 `Fg0`만 일관성 손실이 걸리고 있었다. `(B, nc, K, 4)`로 reshape 후 대칭 가중 `w_on = max(tgt_a[..., 0:1], per_cam_b[..., 0:1].detach()).clamp(min=0.05)`로 수정해 4개 핀 전부에 gradient가 흐르도록 복구했다(`Fg0~3` 기울기 `[0.5139, 0.4861, 0.5417, 0.4583]`).
- **`--vis-gate` 해제 시 스캔 관성 (`deploy_real_robot.py`):** 큐브 포착 확정(`vis_hit_streak >= 3`) 순간 `TemporalEnsembler` 버퍼에 이전 우측 스캔 청크가 남아 있어 접근 초기에 오른쪽으로 끌렸다. 해제 시 `self.temporal_ensembler.reset()` 후 최신 청크로 즉시 `update`하도록 수정했다.

---

## 3. 1차 시도 (`v3_gated`) 교훈 — Stage A 내부 게이팅의 Sink 붕괴

초기에는 `Stage A` 학습 내부부터 선형 램프 게이트 `gate = ((conf - 0.05) / (0.20 - 0.05)).clamp(0, 1)`를 곱해 `v3_gated`를 끝까지 학습했다(`logs/train_v3_gated_20261224.log`, `1h3m53s`, `Stage A 0.1374` / `Stage B 0.0863`).

결과는 **실패(Ablation 기록으로만 보존, 배포 제외)**였다.
- **배경 흡수율(Sink) 붕괴:** 실물 빈 책상 `99.54% -> 58.22%`, OOD 빈 책상 `99.58% -> 65.31%`
- **빈 책상 전경 핀 과활성:** 실물 `Fg2=0.670`, `Fg3=0.873` (OOD `0.686 / 0.636`), 시뮬 `no_cube` 스캔 빈 책상 `L=[0.0, 0.0, 0.786, 0.326], R=[0.0, 0.0, 0.656, 0.358]`
- **오프라인 상자 투하 프로브 정지 재발:** `01_obs_empty` `maxJ2=-3.4° / maxG6=+15.8°`, `05_extra` `maxJ2=-3.2° / maxG6=+16.6°` (`Ep #1 empty`: `maxG6=+21.0° / +18.0°`)
- **원인:** 미분 가능한 `u * gate(conf)`가 Stage A 내부에 들어가자 주 손실 `∂L1/∂conf`(가중치 `1.0`)가 희소성 손실(`sparsity_weight=0.02`)을 Epoch 1부터 압도하며 모든 핀을 억지로 켜 놓았다(`VaSp 0.177 -> 0.329`, `all-4-OFF = 0.0%`).

---

## 4. 최종 해법 (`v3_focus_gated`) — Stage A 비게이트 분리 + Extract 이후 Confidence Gate

핵심 설계는 **표현 학습(Stage A)과 저신뢰 차단(Extract / Stage B / Eval / Deploy)의 분리**다.

1. **Stage A (비게이트 유지):** `run_stage_a`에서는 `conf_gate_min=0.0, conf_gate_max=0.0`으로 고정해 기존 `v3_focus`의 `Background Sink 99.54% / 99.58%`와 희소 활성 특성(`all-4-OFF = 35.1%`)을 그대로 보존한다. `ssm_bottleneck_best.pth`에는 후처리용 `conf_gate_min=0.05, conf_gate_max=0.20` 메타데이터만 함께 기록한다.
2. **선형 램프 게이트 (`spatial_softmax_act.py`):**
   - `gate = ((conf - 0.05) / (0.20 - 0.05)).clamp(0.0, 1.0)`
   - `[conf, u, v, spread]` 4개 값 전체에 `gate`를 곱해 `conf <= 0.05`일 때 **정확히 `[0, 0, 0, 0]`**이 출력되도록 강제(`apply_reg`의 `uv` 노이즈도 `gate_4d`로 마스킹).
   - `div_loss`와 `sparsity_loss`는 기존 raw `conf, u, v` 기준으로 계산하고 `info`에 `raw_conf`, `gate`를 함께 노출한다.
3. **Exact-Zero 불변식 (`train_spatial_softmax.py`):** `SSMACTEpisodicDataset`에서 `active_mask = v_hist[..., 0] > 0`을 유지하고 `conf < conf_gate_min`인 핀의 4개 차원을 모두 `0`으로 유지한다. 오버레이 시각화도 꺼진 핀의 노란/시안 십자선을 생략하고 `Fg{k} OFF (raw=...)`를 표시한다.
4. **캐시 비트 단위 정합 검증:** `v3_focus/ssm_bottleneck_best.pth` + `[0.05, 0.20]` 게이트 캐시 추출 결과와 실시간 `SpatialSoftmaxBottleneck` 출력을 `episode_0000.hdf5[:32]`에서 비교해 **`max_abs_diff = 0.00000003`**, `leak_violations = 0`, `all-4-OFF = 31,874 / 90,721 (35.1%)`를 확인했다.
5. **Stage B 재학습:** `300` 에포크(`logs/train_v3_focus_gated_20261224.log`, `25m3s`), **`Best Val L1 = 0.0833`** (Ep 290, `v3_focus` `0.0842` 대비 소폭 개선).

---

## 5. 정량 검증 결과

### 5.1 인식 진단 (`ssm_diag_metrics.json`) 및 오프라인 반사실 검증
- **빈 책상 Sink 점유율:** 실물 `99.54%` (큐브 장면 `83.97%`), OOD `99.58%` (큐브 장면 `92.64%`) — `v3_focus`의 배경 흡수율 완전 보존.
- **OOD `Fg2` (월넛 책상):** `empty_conf = 0.000`, `cube_conf = 1.000`, `Δconf = +1.000`, 평균 오차 **`16.48px`** (`Fg0/1/3`: `0.0 / 0.0` 완전 휴면).
- **실물 4장면 평균 (`Fg0~Fg3`, `04_pregrasp_closeup` 포함):** `Fg0: empty 0.000 / cube 0.332 (33.09px)`, `Fg1: 0.000 / 0.000`, `Fg2: empty 0.001 / cube 0.666 (Δ=+0.664, 118.56px — 근접 가림 장면 포함 평균)`, `Fg3: empty 0.000 / cube 0.238`.
- **오프라인 상자 투하 프로브:** **`5/5 PASS`** (`Ep #2 held`: `01_obs_empty` `+10.9°/+70.1°`, `05_extra` `+10.9°/+70.1°`, `04_closeup` `+11.0°/+70.2°`; `Ep #1 empty`: `01_obs_empty` `+10.8°/+70.1°`, `05_extra` `+10.6°/+70.1°`).
- **유령 좌표 민감도 (`t_open`, `n=93`, `dead_ch=73.1%`):** **`0.0000° / 0.0000°`** (완전 차단).
- **빈 책상 스캔 (`vis_gate=True/False`, `01_obs_empty`/`05_extra`):** `J1=[-62.1°, +63.8°]`, `maxJ2=-60.0°`, `t_g6_open=-1` (오탐 파지 **`0`건**).
- **`t_open` Stage B MAE:** `obs_vis 1.84°`, `scan_lift 2.88°`, `scan_sweep 3.18°`.

### 5.2 Isaac Sim 3종 벤치마크 비교 (`SSM-ACT v1 -> v3_focus_gated`)

| 버전 | 데이터 / 구조 | StA / StB Val L1 | Sink (실물 / OOD) | ID 18-pt | OOD 18-pt (`0.23 / 0.29 / 0.35`) | Far38 6-pt | 추론 Mean / p95 |
|---|---|---|---|---|---|---|---|
| `v1` | 112ep · K=2, R=2 · drop_q 20% | `0.1123 / 0.0329` | `89.86% / 84.66%` | `15/18 G · 15/18 P` | `15/18 G · 12/18 P` (`5/4 · 6/4 · 4/4`) | — | `7.64ms / 8.00ms` |
| `clean v2` | 180ep (수직 0/156) · 재시도 포함 | `0.1499 / 0.0667` | `89.06% / 87.23%` | `14/18 G · 13/18 P` | `15/18 G · 12/18 P` (`5/5 · 6/4 · 4/3`) | `2/6 G · 1/6 P` | `7.39ms / 7.76ms` |
| `v3_focus` | 131ep 무재시도 · K=4, FiLM, SODA | `0.1382 / 0.0842` | `99.54% / 99.58%` | `16/18 G · 16/18 P` | `13/18 G · 11/18 P` (`5/4 · 6/6 · 2/1`) | `2/6 G · 1/6 P` | `7.60ms / 7.97ms` |
| `v3_gated` (Ablation) | Stage A 내부 게이트 (배포 제외) | `0.1374 / 0.0863` | `58.22% / 65.31%` | 프로브 정지로 생략 | 프로브 정지로 생략 | 생략 | — |
| **`v3_focus_gated`** | **131ep · 분리 게이트 `[0.05, 0.20]`** | **`0.1382 / 0.0833`** | **`99.54% / 99.58%`** | **`16/18 G · 15/18 P`** | **`17/18 (94.4%) G · 15/18 (83.3%) P`** (`5/4 · 6/6 · 6/5`) | **`3/6 G · 2/6 P`** | `7.57~7.62ms / 7.93~7.99ms` |

- `v3_focus_gated`의 OOD 원거리(`R=0.35m`) 성능이 `v3_focus` 대비 **`2/6 G · 1/6 P -> 6/6 G · 5/6 P`**로 크게 회복되었다.
- 세부 실패 지점:
  - ID (`benchmark_indomain.csv`): `(0.23, 0° z=0.054 FAIL)`, `(0.35, -30° z=0.023)`, `(0.35, +30° z=0.033)`
  - OOD (`benchmark_ood.csv`): `(0.23, -15° z=0.028)`, `(0.23, 0° z=0.128 FAIL)`, `(0.35, +30° z=0.062 FAIL)`
  - Far38 (`benchmark_far38_indomain.csv`): WIN `-25° (z=0.224)`, `+15° (z=0.243)`; G-only `+25° (z=0.259)`

### 5.3 실물 SO-101 검증 (`2026-12-28`, 28 에피소드)
- **로그:** `Robot_Arm_Project/logs/safety_telemetry_20261228_204641.csv` (`117,372`행, `Ep #1~#28`, `19,562` 스텝)
- **사용자 관찰:** 테스트한 모든 경우에서 큐브 방향으로 그리퍼를 뻗었으며, `33cm` 이내에서는 약 `20`회 테스트 중 우측 배치 `3`건 내외를 제외하고 거의 모두 파지·안착에 성공.
- **텔레메트리 정량 비교:**

| 항목 | `v3_focus` (`2026-12-23`, 8 ep) | `v3_focus_gated` (`2026-12-28`, 28 ep) |
|---|---|---|
| 상자 위 투하 완료 (파지 유지 건 기준) | `0 / 7 (0.0%)` | **`21 / 21 (100.0%)`** (`maxJ2 +11.2°~+11.6°`, `maxG6 +70.0°~+70.1°`) |
| 전체 로그 완주율 (원거리 시도 포함) | `0 / 8 (0.0%)` | **`21 / 28 (75.0%)`** (`Ep #1~#3, #6, #8, #10, #12, #15~#28`) |
| 후반 연속 완주 | — | **`Ep #15~#28`: `14 / 14 (100.0%)`** (`J1 -24.4°~+54.7°`) |
| 제어 주기 (`dt med / p95`) | `12.3~13.8ms` | `13.4ms / 16.7ms` |
| 안전 트립 | `0`건 | `0`건 (일시 시리얼 `temp_c >= 60°C` 글리치 `69`건은 `over_temp_min_frames=3`으로 오트립 차단) |

- **잔여 우측 실패 패턴 분석:**
  - `Ep #4, #5, #14`는 상자 개방 전 `[R]`로 수동 중단된 미스/슬립 건(`Ep #5`: 중단 직전 `ld6=19%, g6=+24.4°`; `Ep #4`: `ld6=2%, g6=+13.0°`; `Ep #14`: `ld6=0%, g6=+13.0°`).
  - `dJ1` 비교: 실패 `Ep #4` (`t_op=63, J1=+25.1°->+33.0°, dJ1=+7.9°`), `Ep #5` (`t_op=67, +22.7°->+34.4°, dJ1=+11.7°`), `Ep #14` (`t_op=53, +21.4°->+32.9°, dJ1=+11.4°`) vs 우측 성공 `Ep #6` (`+32.2°->+35.2°, dJ1=+3.0°`), `Ep #26` (`+31.9°->+35.3°, dJ1=+3.4°`).
  - 기타 미스: `Ep #7` (전면 좌측, `dJ1=+10.2°`), `Ep #9` (전면, `J2=+59.8°`), `Ep #11` (`N=299` 조기 중단), `Ep #13` (우측, `dJ1=+19.1°`).
  - 해석: 우측 탐색 직후 `dJ1` 회전 관성이 큰 구간(`+7.9°~+11.7°`)에서 조기 접근/파지가 시작되는 경향이 남아 있다.

---

## 6. 변경 파일 · 실행 근거 · 후속 과제

### 6.1 주요 코드 및 검증 로그
- **모델 / 학습 / 배포:**
  - `Robot_Arm_Project/models/so101_dual_dinov2_act/models/spatial_softmax_act.py` (`compute_soda_consistency_loss` 4D 수정, `conf_gate_min/max`)
  - `Robot_Arm_Project/models/so101_dual_dinov2_act/train_spatial_softmax.py` (Stage A 비게이트 분리, `--conf_gate_min/max`, `SSMACTEpisodicDataset` exact-zero, OFF 핀 시각화)
  - `scripts/04_eval_sim.py` (`conf_gate_min/max` 로드 및 로그 출력)
  - `Robot_Arm_Project/models/so101_dual_dinov2_act/deploy_real_robot.py` (`conf_gate_min/max` 로드, `--vis-gate` 해제 시 `temporal_ensembler.reset()`)
- **회귀 테스트:** `scripts/tools/test_real_safety.py` **`33/33` 통과**, `SpatialSoftmaxBottleneck` exact-zero / SODA gradient / legacy 호환 단위 테스트 통과.
- **학습 · 벤치마크 · 실물 로그:**
  - `logs/train_v3_gated_20261224.log` (Ablation)
  - `logs/train_v3_focus_gated_20261224.log`
  - `logs/eval_v3_focus_gated_{id,ood,far38}.log`
  - `Robot_Arm_Project/ckpt/so101_active_search/exp_compare/resnet18_sink_ssm_act_v3_focus_gated/{ssm_diag_metrics.json,benchmark_indomain.csv,benchmark_ood.csv,benchmark_far38_indomain.csv}`
  - `Robot_Arm_Project/logs/safety_telemetry_20261223_233845.csv` (`v3_focus`)
  - `Robot_Arm_Project/logs/safety_telemetry_20261228_204641.csv` (`v3_focus_gated`)
- **시각화 자료:**
  - `docs/images/v3_focus_gated_real_overlays_left.png`
  - `docs/images/v3_focus_gated_ood_overlays_left.png`

### 6.2 후속 과제
1. **우측 탐색 직후 조기 하강 보완:** `Ep #4, #5, #14`에서 관측된 큰 `dJ1(+7.9°~+11.7°)` 직후 진입 문제를 줄이기 위해 스윕 안정화 데이터 보강 또는 실물 `--vis-gate` 후 감속 구간 검증.
2. **원거리(`>33cm`) 및 낯선 실물 배경 확장:** 정렬 유지 배경 랜덤화(Aligned Background DR) 및 동일 `v3_focus_gated` 구조에서의 `DINOv2 (dinov2_vits14_reg)` 백본 교차 검증.
3. **다중 물체 / 복잡한 조작 과제 확장:** 무라벨 `K=4 + Sink + 분리 Confidence Gate` 구조를 다단계·비강체 조작 과제로 전이.
