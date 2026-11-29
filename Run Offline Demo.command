#!/bin/bash
set -euo pipefail

cd -- "$(dirname -- "$0")"

default_python="$HOME/Desktop/BIMBOT/NEW-BIMBOT-UI/.venv-1/bin/python"
if [[ -n "${BIMBOT_PYTHON:-}" ]]; then
    demo_python="$BIMBOT_PYTHON"
elif [[ -x .venv/bin/python ]]; then
    demo_python="$PWD/.venv/bin/python"
elif [[ -x "$default_python" ]]; then
    demo_python="$default_python"
else
    printf '%s\n' 'Set up the offline Python environment in START HERE.txt, then run this file again.' >&2
    exit 1
fi

output="$PWD/offline-run"
settings=$(mktemp -d "${TMPDIR:-/tmp}/bimbot-offline.XXXXXX")
trap 'rm -rf -- "$settings"' EXIT
YOLO_CONFIG_DIR="$settings" MPLCONFIGDIR="$settings" \
    "$demo_python" -B demo_person_integration.py --sar-repo BIM-Bot-for-SAR --output "$output"
printf '\nOutputs saved in %s\n' "$output"
if [[ "${1:-}" != --no-open ]]; then
    open "$output"
fi
