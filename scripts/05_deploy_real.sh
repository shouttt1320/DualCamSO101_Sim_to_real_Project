#!/usr/bin/env bash
# ==============================================================================
# [Step 05] SO-101 14차원 State-ACT 실물 로봇 자율 배포 실행기
#
# [실행 방법]
#   bash scripts/05_deploy_real.sh --left-cam 1 --right-cam 0 --log-telemetry logs/safety_telemetry.csv
# ==============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_DIR="$(dirname "$SCRIPT_DIR")"
PROJECT_ROOT="${WORKSPACE_DIR}/Robot_Arm_Project"

cd "${PROJECT_ROOT}"

ISAACSIM_ROOT="${ISAACSIM_ROOT:-$HOME/isaacsim}"
NV_DIR="${ISAACSIM_ROOT}/exts/isaacsim.pip.nv/pip_prebundle/nvidia"
ML_DIR="${ISAACSIM_ROOT}/extsDeprecated/omni.isaac.ml_archive/pip_prebundle"

export PYTHONPATH=".:${PROJECT_ROOT}:${PROJECT_ROOT}/models:${ML_DIR}:${ISAACSIM_ROOT}/exts/isaacsim.pip.nv/pip_prebundle:/usr/lib/python3/dist-packages:${PYTHONPATH}"
export LD_LIBRARY_PATH="${NV_DIR}/cuda_runtime/lib:${NV_DIR}/cublas/lib:${NV_DIR}/cudnn/lib:${NV_DIR}/cusolver/lib:${LD_LIBRARY_PATH}"

"${ISAACSIM_ROOT}/python.sh" models/so101_dual_dinov2_act/deploy_real_robot.py \
  --state-act \
  --ckpt-dir ckpt/so101_active_search/real_wall_twin_aligned \
  --start-obs \
  --vis-gate \
  --vis-gate-thr 0.45 \
  --max-steps 24000 \
  "$@"
