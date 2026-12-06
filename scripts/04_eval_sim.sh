#!/usr/bin/env bash
# ==============================================================================
# [Step 04-a] 14차원 State-ACT 시뮬레이션 벤치마크 실행기 (Stage 4, --gui 지원)
#
# [실행 방법]
#   bash scripts/04_eval_sim.sh --headless
#   bash scripts/04_eval_sim.sh --gui
# ==============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_DIR="$(dirname "$SCRIPT_DIR")"
PROJECT_ROOT="${WORKSPACE_DIR}/Robot_Arm_Project"
CORE_DIR="${SCRIPT_DIR}/core"

cd "${WORKSPACE_DIR}"

ISAACSIM_ROOT="${ISAACSIM_ROOT:-$HOME/isaacsim}"
NV_DIR="${ISAACSIM_ROOT}/exts/isaacsim.pip.nv/pip_prebundle/nvidia"
ML_DIR="${ISAACSIM_ROOT}/extsDeprecated/omni.isaac.ml_archive/pip_prebundle"

export PYTHONPATH="${CORE_DIR}:${SCRIPT_DIR}:${PROJECT_ROOT}:${PROJECT_ROOT}/models:${ML_DIR}:${ISAACSIM_ROOT}/exts/isaacsim.pip.nv/pip_prebundle:${PYTHONPATH}"
export LD_LIBRARY_PATH="${NV_DIR}/cuda_runtime/lib:${NV_DIR}/cublas/lib:${NV_DIR}/cudnn/lib:${NV_DIR}/cusolver/lib:${LD_LIBRARY_PATH}"

"${ISAACSIM_ROOT}/python.sh" -u "${SCRIPT_DIR}/04_eval_sim.py" \
  --env real_wall_twin_aligned \
  --ckpt_dir "${PROJECT_ROOT}/ckpt/so101_active_search/real_wall_twin_aligned" \
  --r_list 0.23 0.29 0.35 \
  --theta_list -45 -30 -15 0 15 30 \
  "$@"
