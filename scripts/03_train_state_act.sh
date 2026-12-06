#!/usr/bin/env bash
# =============================================================================
# [Step 03] SO-101 14차원 State-ACT 2단계 학습 통합 실행기
# (Stage 3 히트맵 헤드 학습/8-D 상태 추출 -> Stage 4 State-ACT 정책 학습)
#
# [실행 방법]
#   1) 전체 3단계(heatmap -> extract -> act) 일괄 학습 (기본 환경 real_wall_twin_aligned):
#      bash scripts/03_train_state_act.sh
#
#   2) 특정 단계만 단독 실행:
#      bash scripts/03_train_state_act.sh --stage heatmap --heatmap_epochs 20
#      bash scripts/03_train_state_act.sh --stage extract
#      bash scripts/03_train_state_act.sh --stage act --act_epochs 350
#
#   3) 다른 환경 / 경로 지정 실행:
#      bash scripts/03_train_state_act.sh --env domain_rand --act_epochs 300
#
# [CLI 주요 옵션]
#   --stage <all|heatmap|extract|act> : 실행 단계 선택 (기본값: all)
#   --env <name>                      : 데이터셋/체크포인트 환경 프리셋 (기본값: real_wall_twin_aligned)
#   --data_dir <path>                 : HDF5 데이터셋 디렉토리 override
#   --ckpt_dir <path>                 : 체크포인트 저장 디렉토리 override
#   --cache_path <path>               : 8-D 큐브 상태 캐시(.pkl) 경로 override
#   --backbone <name>                 : 히트맵 비전 백본 이름 (기본값: dinov2_vits14_reg)
#   --heatmap_epochs <int>            : Stage 3 히트맵 헤드 학습 에포크 (기본값: 20)
#   --act_epochs <int>                : Stage 4 State-ACT 학습 에포크 (기본값: 350)
#   -h, --help                        : 도움말 출력 후 종료
# =============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_DIR="$(dirname "$SCRIPT_DIR")"
PROJECT_ROOT="${WORKSPACE_DIR}/Robot_Arm_Project"

ISAACSIM_ROOT="${ISAACSIM_ROOT:-$HOME/isaacsim}"
NV_DIR="${ISAACSIM_ROOT}/exts/isaacsim.pip.nv/pip_prebundle/nvidia"
ML_DIR="${ISAACSIM_ROOT}/extsDeprecated/omni.isaac.ml_archive/pip_prebundle"

export PYTHONPATH="${PROJECT_ROOT}:${PROJECT_ROOT}/models:${ML_DIR}:${ISAACSIM_ROOT}/exts/isaacsim.pip.nv/pip_prebundle:${PYTHONPATH}"
export LD_LIBRARY_PATH="${NV_DIR}/cuda_runtime/lib:${NV_DIR}/cublas/lib:${NV_DIR}/cudnn/lib:${NV_DIR}/cufft/lib:${NV_DIR}/curand/lib:${NV_DIR}/cusolver/lib:${NV_DIR}/cusparse/lib:${NV_DIR}/nccl/lib:${NV_DIR}/nvtx/lib:${LD_LIBRARY_PATH}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

STAGE="all"
ENV_NAME="real_wall_twin_aligned"
DATA_DIR=""
CKPT_DIR=""
CACHE_PATH=""
BACKBONE="dinov2_vits14_reg"
HEATMAP_EPOCHS="20"
ACT_EPOCHS="350"

print_usage() {
  cat <<EOF
Usage: bash scripts/03_train_state_act.sh [OPTIONS]

Options:
  --stage <all|heatmap|extract|act>  Pipeline stage to run (default: all)
  --env <name>                       Dataset/checkpoint preset name (default: real_wall_twin_aligned)
  --data_dir <path>                  HDF5 dataset directory (default: Robot_Arm_Project/data/so101_active_search/<env>)
  --ckpt_dir <path>                  Checkpoint output directory (default: Robot_Arm_Project/ckpt/so101_active_search/<env>)
  --cache_path <path>                8-D cube state cache pkl path (default: <data_dir>/cube_states_cache.pkl)
  --backbone <name>                  Vision backbone name (default: dinov2_vits14_reg)
  --heatmap_epochs <int>             Epochs for Stage 3 heatmap training (default: 20)
  --act_epochs <int>                 Epochs for Stage 4 State-ACT training (default: 350)
  -h, --help                         Show this help message and exit
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --stage)
      [[ $# -lt 2 ]] && { echo "[ERROR] Missing value for --stage" >&2; exit 1; }
      STAGE="$2"
      shift 2
      ;;
    --env)
      [[ $# -lt 2 ]] && { echo "[ERROR] Missing value for --env" >&2; exit 1; }
      ENV_NAME="$2"
      shift 2
      ;;
    --data_dir)
      [[ $# -lt 2 ]] && { echo "[ERROR] Missing value for --data_dir" >&2; exit 1; }
      DATA_DIR="$2"
      shift 2
      ;;
    --ckpt_dir)
      [[ $# -lt 2 ]] && { echo "[ERROR] Missing value for --ckpt_dir" >&2; exit 1; }
      CKPT_DIR="$2"
      shift 2
      ;;
    --cache_path)
      [[ $# -lt 2 ]] && { echo "[ERROR] Missing value for --cache_path" >&2; exit 1; }
      CACHE_PATH="$2"
      shift 2
      ;;
    --backbone)
      [[ $# -lt 2 ]] && { echo "[ERROR] Missing value for --backbone" >&2; exit 1; }
      BACKBONE="$2"
      shift 2
      ;;
    --heatmap_epochs)
      [[ $# -lt 2 ]] && { echo "[ERROR] Missing value for --heatmap_epochs" >&2; exit 1; }
      HEATMAP_EPOCHS="$2"
      shift 2
      ;;
    --act_epochs)
      [[ $# -lt 2 ]] && { echo "[ERROR] Missing value for --act_epochs" >&2; exit 1; }
      ACT_EPOCHS="$2"
      shift 2
      ;;
    -h|--help)
      print_usage
      exit 0
      ;;
    *)
      echo "[ERROR] Unknown argument: $1" >&2
      print_usage >&2
      exit 1
      ;;
  esac
done

case "${STAGE}" in
  all|heatmap|extract|act) ;;
  *)
    echo "[ERROR] Invalid --stage '${STAGE}'. Expected one of: all, heatmap, extract, act" >&2
    exit 1
    ;;
esac

: "${DATA_DIR:=${PROJECT_ROOT}/data/so101_active_search/${ENV_NAME}}"
: "${CKPT_DIR:=${PROJECT_ROOT}/ckpt/so101_active_search/${ENV_NAME}}"
: "${CACHE_PATH:=${DATA_DIR}/cube_states_cache.pkl}"

TRAIN_HEATMAP_PY="${PROJECT_ROOT}/models/so101_dual_dinov2_act/train_heatmap.py"
TRAIN_STATE_ACT_PY="${PROJECT_ROOT}/models/so101_dual_dinov2_act/train_state_act.py"

echo "============================================================================="
echo ">>> [Step 03] SO-101 14-D State-ACT Training Pipeline (stage=${STAGE})"
echo "  • Env Preset:  ${ENV_NAME}"
echo "  • Data Dir:    ${DATA_DIR}"
echo "  • Ckpt Dir:    ${CKPT_DIR}"
echo "  • Cache Path:  ${CACHE_PATH}"
echo "  • Backbone:    ${BACKBONE}"
echo "============================================================================="

if [[ "${STAGE}" == "all" || "${STAGE}" == "heatmap" ]]; then
  echo ">>> [3-1] Training Stage 3 Heatmap Head (epochs=${HEATMAP_EPOCHS})..."
  "${ISAACSIM_ROOT}/python.sh" "${TRAIN_HEATMAP_PY}" \
    --mode train \
    --data_dir "${DATA_DIR}" \
    --ckpt_dir "${CKPT_DIR}" \
    --backbone "${BACKBONE}" \
    --num_epochs "${HEATMAP_EPOCHS}"
fi

if [[ "${STAGE}" == "all" || "${STAGE}" == "extract" ]]; then
  echo ">>> [3-2] Extracting 8-D Cube States Cache -> ${CACHE_PATH}..."
  "${ISAACSIM_ROOT}/python.sh" "${TRAIN_HEATMAP_PY}" \
    --mode extract \
    --data_dir "${DATA_DIR}" \
    --ckpt_dir "${CKPT_DIR}" \
    --backbone "${BACKBONE}" \
    --cache_out "${CACHE_PATH}"
fi

if [[ "${STAGE}" == "all" || "${STAGE}" == "act" ]]; then
  echo ">>> [3-3] Training Stage 4 14-D State-ACT Policy (epochs=${ACT_EPOCHS})..."
  "${ISAACSIM_ROOT}/python.sh" "${TRAIN_STATE_ACT_PY}" \
    --cache_path "${CACHE_PATH}" \
    --ckpt_dir "${CKPT_DIR}" \
    --num_epochs "${ACT_EPOCHS}"
fi
