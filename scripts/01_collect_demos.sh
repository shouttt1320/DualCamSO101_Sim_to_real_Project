#!/usr/bin/env bash
# =============================================================================
# [Step 01] SO-101 능동 시각 탐색 멀티 환경 데이터 수집기 실행 스크립트
#
# [실행 방법]
#   1) 권장 환경(real_wall_twin_aligned) 100개 에피소드 고속 수집 (무화면 권장):
#      bash scripts/01_collect_demos.sh --headless --env real_wall_twin_aligned --num_episodes 100
#
#   2) 샘플 5개 테스트 수집:
#      bash scripts/01_collect_demos.sh --headless --env domain_rand --num_episodes 5
#
#   3) 기본 환경(default_clean) 실행:
#      bash scripts/01_collect_demos.sh --headless --env default_clean --num_episodes 50
# =============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_DIR="$(dirname "$SCRIPT_DIR")"
PROJECT_ROOT="${WORKSPACE_DIR}/Robot_Arm_Project"
CORE_DIR="${SCRIPT_DIR}/core"

ISAACSIM_ROOT="${ISAACSIM_ROOT:-$HOME/isaacsim}"
NV_DIR="${ISAACSIM_ROOT}/exts/isaacsim.pip.nv/pip_prebundle/nvidia"
ML_DIR="${ISAACSIM_ROOT}/extsDeprecated/omni.isaac.ml_archive/pip_prebundle"

export PYTHONPATH="${CORE_DIR}:${SCRIPT_DIR}:${PROJECT_ROOT}:${PROJECT_ROOT}/models:${ML_DIR}:${ISAACSIM_ROOT}/exts/isaacsim.pip.nv/pip_prebundle:${PYTHONPATH}"
export LD_LIBRARY_PATH="${NV_DIR}/cuda_runtime/lib:${NV_DIR}/cublas/lib:${NV_DIR}/cudnn/lib:${NV_DIR}/cufft/lib:${NV_DIR}/curand/lib:${NV_DIR}/cusolver/lib:${NV_DIR}/cusparse/lib:${NV_DIR}/nccl/lib:${NV_DIR}/nvtx/lib:${LD_LIBRARY_PATH}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "============================================================================="
echo ">>> [Step 01] Starting Modular Active-Search Dataset Collection..."
echo "  • Main Script:     ${SCRIPT_DIR}/01_collect_demos.py"
echo "  • Core Modules:    ${CORE_DIR}/ (env_manager, search_and_pick_policy, dataset_recorder)"
echo "============================================================================="

"${ISAACSIM_ROOT}/python.sh" "${SCRIPT_DIR}/01_collect_demos.py" "$@"

