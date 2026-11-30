#!/usr/bin/env bash
set -euo pipefail
exec python3 "$(dirname "$0")/controller.py" --run-dir "${FIGURE6_RUN_DIR:?Set FIGURE6_RUN_DIR}" ssh loadgen "$@"
