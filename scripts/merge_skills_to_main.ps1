<#
.SYNOPSIS
Cleanly merges ONLY `.agents/skills`, `ci_workflow_template.yml`, and `tests/test_manuscripts_v3_3.py`
from `origin/sefer-issur-ve-heter` into `main`, explicitly excluding `issur_veheter_edition/` (~72MB PDFs).
#>
param(
    [string]$SourceBranch = "sefer-issur-ve-heter",
    [string]$TargetBranch = "main"
)

$ErrorActionPreference = "Stop"

if (git status --porcelain) {
    Write-Error "Working tree is not clean. Commit or stash changes first."
    exit 1
}

git fetch origin $SourceBranch $TargetBranch 2>$null

# Resolve source ref safely on fresh clones (prefer origin/<branch>, fallback to local)
$SourceRef = "origin/$SourceBranch"
git rev-parse --verify $SourceRef *> $null
if ($LASTEXITCODE -ne 0) {
    git rev-parse --verify $SourceBranch *> $null
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Neither origin/$SourceBranch nor local $SourceBranch exists."
        exit 1
    }
    $SourceRef = $SourceBranch
}

git checkout $TargetBranch
git checkout $SourceRef -- .agents/skills ci_workflow_template.yml
if (git ls-tree -r --name-only $SourceRef | Select-String -Pattern '^tests/test_manuscripts_v3_3\.py$') {
    git checkout $SourceRef -- tests/test_manuscripts_v3_3.py
}

$staged = git diff --cached --name-only
$blocked = $staged | Where-Object { $_ -match '^issur_veheter_edition/|\.pdf$' }
if ($blocked) {
    Write-Error "FATAL: Blocked issur_veheter_edition/ or PDF artifacts detected in staging! Aborting."
    git reset --hard HEAD
    exit 2
}

$hardcoded = Select-String -Path ".agents/skills/**/*.md" -Pattern 'C:\\Users\\|/Users/[a-zA-Z0-9_-]+/' -ErrorAction SilentlyContinue
if ($hardcoded) {
    Write-Warning "Hardcoded local paths found in .agents/skills — replace with <SKILL_DIR> before committing so CI passes:"
    $hardcoded | ForEach-Object { Write-Warning "  $($_.Path):$($_.LineNumber)" }
}

Write-Host "=== Staged files ready for commit on $TargetBranch (source: $SourceRef) ===" -ForegroundColor Green
git diff --cached --stat
Write-Host ""
Write-Host "Verify & commit with:"
Write-Host "  python -m unittest discover -s tests -p 'test_manuscripts_v3_3.py' -v"
Write-Host "  git commit -m 'v3.4: merge manuscript-reading upgrades & CI from $SourceRef (skills only)'"
