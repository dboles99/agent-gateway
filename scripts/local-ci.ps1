<#
.SYNOPSIS
  Local CI for agent-gateway: run the test suite in clean containers and publish the result as a README badge.

.DESCRIPTION
  Used while hosted GitHub Actions is unavailable. Steps:
    1. Refuse to run on a dirty working tree, so the result describes a real commit.
    2. Export exactly HEAD with `git archive` (no untracked or ignored files).
    3. Run `pytest` in fresh python:<version>-slim containers (default 3.12 and 3.13).
       Gradio is installed too, so the demo/space tests run instead of being skipped.
    4. On success, write .github/badges/tests.json (a shields.io endpoint) and
       .github/badges/tests-run.json (tested commit, date, per-version counts, image digests).
    5. With -Commit, commit those two files ("ci(local): ..."); with -Push, push as well.
  The badge says "local CI" and names the tested commit, so it never claims a hosted run.

.EXAMPLE
  pwsh scripts/local-ci.ps1 -Commit -Push
#>
[CmdletBinding()]
param(
    [string[]] $PythonVersions = @('3.12', '3.13'),
    [switch] $Commit,
    [switch] $Push
)
$ErrorActionPreference = 'Stop'
$repo = (git rev-parse --show-toplevel).Trim()
Set-Location $repo

if (git status --porcelain) { throw 'Working tree is not clean; commit or stash first so the result describes a real commit.' }
$sha = (git rev-parse HEAD).Trim()
$short = $sha.Substring(0, 7)

$work = Join-Path ([IO.Path]::GetTempPath()) "agent-gateway-ci-$short"
if (Test-Path $work) { Remove-Item -Recurse -Force $work }
New-Item -ItemType Directory -Path $work | Out-Null
git archive --format=tar -o (Join-Path $work 'src.tar') HEAD
tar -xf (Join-Path $work 'src.tar') -C $work
Remove-Item (Join-Path $work 'src.tar')

$results = @()
foreach ($v in $PythonVersions) {
    $image = "python:$v-slim"
    docker pull -q $image | Out-Null
    $digest = (docker image inspect $image --format '{{index .RepoDigests 0}}').Trim()
    Write-Host "== Python $v ($digest)"
    $out = docker run --rm -v "${work}:/src:ro" $image sh -c 'cp -r /src /tmp/ag && cd /tmp/ag && pip install -q --disable-pip-version-check --root-user-action=ignore -e ".[dev]" gradio >/dev/null && python -m pytest -q -p no:cacheprovider' 2>&1
    $code = $LASTEXITCODE
    $summary = ($out | Select-String -Pattern '\d+ (passed|failed|error)' | Select-Object -Last 1).Line
    Write-Host $summary
    $count = { param($w) if ($summary -match "(\d+) $w") { [int]$Matches[1] } else { 0 } }
    $results += [pscustomobject][ordered]@{
        python = $v; image = $digest; exit_code = $code; summary = $summary
        passed = & $count 'passed'; failed = & $count 'failed'; skipped = & $count 'skipped'; errors = & $count 'error'
    }
}
Remove-Item -Recurse -Force $work

$ok = -not ($results | Where-Object { $_.exit_code -ne 0 -or $_.failed -gt 0 -or $_.errors -gt 0 })
$passed = ($results | Measure-Object -Property passed -Minimum).Minimum
$versions = ($PythonVersions -join ', ')

$badgeDir = Join-Path $repo '.github/badges'
New-Item -ItemType Directory -Force -Path $badgeDir | Out-Null
$badge = [ordered]@{
    schemaVersion = 1
    label         = 'tests (local CI)'
    message       = if ($ok) { "$passed passed · py $versions · $short" } else { "failing · $short" }
    color         = if ($ok) { 'brightgreen' } else { 'red' }
}
$run = [ordered]@{
    tested_commit = $sha
    tested_at_utc = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
    runner        = 'scripts/local-ci.ps1 (docker, clean git archive of HEAD)'
    ok            = $ok
    results       = $results
}
$utf8 = [Text.UTF8Encoding]::new($false)
[IO.File]::WriteAllText((Join-Path $badgeDir 'tests.json'), ($badge | ConvertTo-Json) + "`n", $utf8)
[IO.File]::WriteAllText((Join-Path $badgeDir 'tests-run.json'), ($run | ConvertTo-Json -Depth 4) + "`n", $utf8)
Write-Host "Badge: $($badge.message)"

if ($Commit) {
    git add .github/badges/tests.json .github/badges/tests-run.json
    git commit -q -m "ci(local): $($badge.message)" -m "Local CI result for $sha (scripts/local-ci.ps1)."
    if ($Push) { git push -q origin HEAD }
}
if (-not $ok) { exit 1 }
