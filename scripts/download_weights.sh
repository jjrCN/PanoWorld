#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/env.sh"
exec "${PANOWORLD_PYTHON}" "${SCRIPT_DIR}/download_weights.py" "$@"
