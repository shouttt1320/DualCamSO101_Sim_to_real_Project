#!/usr/bin/env bash
# =============================================================================
# [Step 02] SO-101 수집 데이터셋 무결성·분포·도메인 랜덤화 검수 실행기
#
# [실행 방법]
#   1) 기본 권장 환경(real_wall_twin_aligned) 데이터셋 검수:
#      bash scripts/02_inspect_dataset.sh --env real_wall_twin_aligned
#
#   2) 도메인 랜덤화 환경 데이터셋 검수:
#      bash scripts/02_inspect_dataset.sh --env domain_rand
#
#   3) 특정 데이터셋 폴더 직접 지정:
#      bash scripts/02_inspect_dataset.sh --dir Robot_Arm_Project/data/so101_active_search/real_wall_twin_aligned
# =============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ISAACSIM_ROOT="${ISAACSIM_ROOT:-$HOME/isaacsim}"

echo "============================================================================="
echo ">>> [Step 02] Inspecting Collected Active-Search HDF5 Dataset..."
echo "  • Script: ${SCRIPT_DIR}/02_inspect_dataset.py"
echo "============================================================================="

"${ISAACSIM_ROOT}/python.sh" "${SCRIPT_DIR}/02_inspect_dataset.py" "$@"
