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

# Exercise the native Goal executor separately from the CPU integration fixtures.
if [ -n "${WORKFLOW_CLAWO_PACKAGE:-}" ]; then
  node tests/workflow/fixtures/kernel-probe.mjs
fi
"$python" -B -m unittest discover -s tests -t . -p 'test_*.py' -v

if [ "$mode" = all ]; then
  found=0
  for recipe in recipes/*; do
    tests_dir="$recipe/tests"
    [ -d "$tests_dir" ] || continue
    found=1
    "$python" -B -m unittest discover -s "$tests_dir" -p 'test_*.py' -v
  done
  if [ "$found" -eq 0 ]; then
    printf '%s\n' "No recipe test packages found; core tests are the complete suite."
  fi
fi
