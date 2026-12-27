$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$NodeDir = Join-Path $Root '.toolchains\node'
$env:PATH = "$NodeDir;$env:PATH"
$env:NPM_CONFIG_CACHE = Join-Path $Root '.toolchains\npm-cache'
Push-Location (Join-Path $Root 'frontend')
try {
    & (Join-Path $NodeDir 'npm.cmd') install --no-audit --no-fund
    if ($LASTEXITCODE -ne 0) { throw "npm install failed with exit code $LASTEXITCODE" }
} finally {
    Pop-Location
}
