#!/usr/bin/env bash
set -euo pipefail

if [[ -n "$(git status --porcelain)" ]]; then
  echo "ERROR: Working tree must be clean before freezing." >&2
  exit 1
fi

PYTHON_BIN=".venv/Scripts/python.exe"
if [[ ! -x "${PYTHON_BIN}" ]]; then
  PYTHON_BIN="python3"
fi

echo "Running verification checks..."
"${PYTHON_BIN}" -m pytest -m "not slow"
"${PYTHON_BIN}" scripts/check_submission.py --allow-placeholders

C1=$(git rev-parse HEAD)
echo "Code commit (C1): ${C1}"

sed -i.bak -E "s|^Target Commit Hash:.*$|Target Commit Hash: ${C1}|" SUBMISSION.md
rm -f SUBMISSION.md.bak

if grep -q '\[Full Name\]\|\[College Name' SUBMISSION.md; then
  echo "WARNING: Identity fields in SUBMISSION.md still contain placeholders. Fill them before running freeze.sh for final submission." >&2
fi

git add SUBMISSION.md
git commit -m "freeze: record target commit hash ${C1}"
C2=$(git rev-parse HEAD)

echo "Frozen submission commit (C2): ${C2}"
git diff --stat "${C1}" "${C2}"
