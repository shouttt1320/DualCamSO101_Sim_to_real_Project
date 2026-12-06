#!/usr/bin/env bash
# ==============================================================================
# [Tool / Stage 1] Real-to-Sim 기준 프레임 (qpos + 양안 640x480 원본) 캡처 실행기
#
# [실행 방법]
#   bash scripts/tools/capture_real_ref_frames.sh
# ==============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_DIR="$(dirname "$(dirname "$SCRIPT_DIR")")"
PROJECT_ROOT="${WORKSPACE_DIR}/Robot_Arm_Project"

cd "${PROJECT_ROOT}"

ISAACSIM_ROOT="${ISAACSIM_ROOT:-$HOME/isaacsim}"
ML_DIR="${ISAACSIM_ROOT}/extsDeprecated/omni.isaac.ml_archive/pip_prebundle"
NV_PRE="${ISAACSIM_ROOT}/exts/isaacsim.pip.nv/pip_prebundle"

export PYTHONPATH="${PROJECT_ROOT}:${PROJECT_ROOT}/models:${ML_DIR}:${NV_PRE}:/usr/lib/python3/dist-packages:${PYTHONPATH}"

"${ISAACSIM_ROOT}/python.sh" "${SCRIPT_DIR}/capture_real_ref_frames.py" "$@"

