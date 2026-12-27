#!/usr/bin/env bash
# Cleanly merge ONLY `.agents/skills`, `ci_workflow_template.yml`, and `tests/test_manuscripts_v3_3.py`
# from `origin/sefer-issur-ve-heter` into `main`, EXCLUDING `issur_veheter_edition/` (~72MB PDFs).
set -euo pipefail

SOURCE_BRANCH="${1:-sefer-issur-ve-heter}"
TARGET_BRANCH="${2:-main}"

echo "=== Clean Skills Merge (v3.4): ${SOURCE_BRANCH} -> ${TARGET_BRANCH} (excluding issur_veheter_edition/) ==="

if [[ -n "$(git status --porcelain)" ]]; then
  echo "ERROR: Working tree is not clean. Commit or stash your changes first." >&2
  exit 1
fi

git fetch origin "${SOURCE_BRANCH}" "${TARGET_BRANCH}" || true

# Resolve source ref safely on fresh clones (prefer origin/<branch>, fallback to local branch)
if git rev-parse --verify "origin/${SOURCE_BRANCH}" >/dev/null 2>&1; then
  SOURCE_REF="origin/${SOURCE_BRANCH}"
elif git rev-parse --verify "${SOURCE_BRANCH}" >/dev/null 2>&1; then
  SOURCE_REF="${SOURCE_BRANCH}"
else
  echo "ERROR: Neither origin/${SOURCE_BRANCH} nor local ${SOURCE_BRANCH} exists." >&2
  exit 1
fi

git checkout "${TARGET_BRANCH}"

# Pull ONLY skill upgrades, CI workflow, and skill unit tests
git checkout "${SOURCE_REF}" -- .agents/skills ci_workflow_template.yml
if git ls-tree -r --name-only "${SOURCE_REF}" | grep -q '^tests/test_manuscripts_v3_3\.py$'; then
  git checkout "${SOURCE_REF}" -- tests/test_manuscripts_v3_3.py
fi

# Hard safety guard: verify zero files from issur_veheter_edition/ or large PDFs are staged
if git diff --cached --name-only | grep -qE '^issur_veheter_edition/|\.pdf$'; then
  echo "FATAL: Refusing to merge issur_veheter_edition/ or PDF artifacts into ${TARGET_BRANCH}!" >&2
  git reset --hard HEAD
  exit 2
fi

# Guard check: alert if any other skill still has hardcoded Windows/macOS local paths before CI fails
if grep -rnE 'C:\\Users\\|/Users/[a-zA-Z0-9_-]+/' .agents/skills; then
  echo "WARNING: Hardcoded local paths detected in .agents/skills (listed above). Replace them with <SKILL_DIR> before committing so CI passes!" >&2
fi

echo "=== Staged files ready for review (source: ${SOURCE_REF}) ==="
git diff --cached --stat
echo ""
echo "Next steps:"
echo "  1. Run: python3 -m py_compile \$(find .agents/skills -name '*.py')"
echo "  2. Run: python3 -m unittest discover -s tests -p 'test_manuscripts_v3_3.py' -v"
echo "  3. Commit: git commit -m 'v3.4: merge manuscript-reading upgrades & CI from ${SOURCE_REF} (skills only)'"
