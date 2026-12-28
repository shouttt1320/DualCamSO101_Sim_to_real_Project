#!/usr/bin/env bash
# ==============================================================================
# [Step 05] SO-101 14차원 State-ACT / SSM-ACT 실물 로봇 자율 배포 실행기
#
# [실행 방법]
#   bash scripts/05_deploy_real.sh --left-cam 1 --right-cam 0 --log-telemetry logs/safety_telemetry.csv
#   bash scripts/05_deploy_real.sh --ssm-act --ckpt-dir Robot_Arm_Project/ckpt/... --left-cam 2 --right-cam 0
#   (--ckpt-dir, --config는 호출 위치 기준 경로와 Robot_Arm_Project 기준 상대 경로 모두 지원)
# ==============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_DIR="$(dirname "$SCRIPT_DIR")"
PROJECT_ROOT="${WORKSPACE_DIR}/Robot_Arm_Project"

resolve_if_exists() {
  local val="$1"
  if [[ -d "${val}" ]]; then
    (cd "${val}" && pwd)
  elif [[ -e "${val}" ]]; then
    echo "$(cd "$(dirname "${val}")" && pwd)/$(basename "${val}")"
  else
    echo "${val}"
  fi
}

ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --ckpt-dir|--config)
      ARGS+=("$1")
      shift
      if [[ $# -gt 0 ]]; then
        ARGS+=("$(resolve_if_exists "$1")")
        shift
      fi
      ;;
    --ckpt-dir=*)
      val="${1#--ckpt-dir=}"
      ARGS+=("--ckpt-dir=$(resolve_if_exists "${val}")")
      shift
      ;;
    --config=*)
      val="${1#--config=}"
      ARGS+=("--config=$(resolve_if_exists "${val}")")
      shift
      ;;
    *)
      ARGS+=("$1")
      shift
      ;;
  esac
done

cd "${PROJECT_ROOT}"

ISAACSIM_ROOT="${ISAACSIM_ROOT:-$HOME/isaacsim}"
NV_DIR="${ISAACSIM_ROOT}/exts/isaacsim.pip.nv/pip_prebundle/nvidia"
ML_DIR="${ISAACSIM_ROOT}/extsDeprecated/omni.isaac.ml_archive/pip_prebundle"

export PYTHONPATH=".:${PROJECT_ROOT}:${PROJECT_ROOT}/models:${ML_DIR}:${ISAACSIM_ROOT}/exts/isaacsim.pip.nv/pip_prebundle:/usr/lib/python3/dist-packages:${PYTHONPATH}"
export LD_LIBRARY_PATH="${NV_DIR}/cuda_runtime/lib:${NV_DIR}/cublas/lib:${NV_DIR}/cudnn/lib:${NV_DIR}/cusolver/lib:${LD_LIBRARY_PATH}"

"${ISAACSIM_ROOT}/python.sh" models/so101_dual_dinov2_act/deploy_real_robot.py \
  --state-act \
  --ckpt-dir ckpt/so101_active_search/real_wall_twin_aligned \
  --fps 50 \
  --inference-interval 2 \
  --start-obs \
  --vis-gate \
  --vis-gate-thr 0.45 \
  --max-steps 24000 \
  "${ARGS[@]}"
