#!/bin/sh
set -eu

project_root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$project_root"
case "${1-}" in
    prepare|preflight|verify|target)
        exec "${MODELADAPTER_PYTHON:-python3}" -B -m task "$@"
        ;;
    *)
        echo "Usage: scripts/run.sh {prepare|preflight} --task task.yaml --output RUN_DIR [--allow-fixture]" >&2
        echo "       scripts/run.sh verify --frozen RUN_DIR" >&2
        echo "       scripts/run.sh target --frozen RUN_DIR --binding target-binding.json --output EVIDENCE_DIR" >&2
        echo "start/status/resume belong to PR-03 and are not implemented by PR-01." >&2
        exit 2
        ;;
esac
