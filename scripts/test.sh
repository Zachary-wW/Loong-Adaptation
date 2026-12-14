#!/bin/sh
set -eu

repo=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$repo"

mode=${1:-all}
case "$mode" in
  core|all) ;;
  *) echo "usage: $0 [core|all]" >&2; exit 2 ;;
esac

python=${PYTHON:-python3}
export PYTHONDONTWRITEBYTECODE=1

for skill in model-adaptation precision-alignment vla-model-eval-adapter; do
  test -f "skills/$skill/SKILL.md"
  test -f ".agents/skills/$skill/SKILL.md"
done

# Set WORKFLOW_CLAWO_PACKAGE to run the pinned Clawo HTTP tests.
"$python" -B -m unittest discover -s task/tests -t . -p 'test_*.py' -v
"$python" -B -m unittest discover -s judge/tests -t . -p 'test_*.py' -v
"$python" -B -m unittest discover -s workflow/tests -t . -p 'test_*.py' -v
"$python" -B -m unittest discover -s testing/tests -t . -p 'test_*.py' -v

if [ "$mode" = all ]; then
  "$python" -B -m unittest discover -s recipes/giga-brain07/tests -p 'test_*.py' -v
fi
