$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$Dest = Join-Path $Root 'packaging\runtime\ffmpeg'
if (Test-Path (Join-Path $Dest 'bin\ffmpeg.exe')) {
    Write-Host "[ok] Bundled FFmpeg already staged at $Dest"
    exit 0
}
New-Item -ItemType Directory -Force -Path $Dest | Out-Null
$ProgressPreference = 'SilentlyContinue'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$rel = Invoke-RestMethod -Uri 'https://api.github.com/repos/BtbN/FFmpeg-Builds/releases/latest' -UseBasicParsing -Headers @{ 'User-Agent' = 'FramekeepBuild' }
$asset = $rel.assets | Where-Object { $_.name -like 'ffmpeg-n7.1-*-win64-gpl-shared-7.1.zip' } | Select-Object -First 1
if (-not $asset) {
    $asset = $rel.assets | Where-Object { $_.name -like 'ffmpeg-master-*-win64-gpl-shared.zip' } | Select-Object -First 1
}
if (-not $asset) {
    throw "Could not find win64-gpl-shared FFmpeg asset"
}

$zipPath = Join-Path $Root ".toolchains\$($asset.name)"
Write-Host "[download] $($asset.browser_download_url) -> $zipPath"
Invoke-WebRequest -Uri $asset.browser_download_url -OutFile $zipPath -UseBasicParsing

$tmpDir = Join-Path $Root '.toolchains\ffmpeg-tmp'
if (Test-Path $tmpDir) { Remove-Item $tmpDir -Recurse -Force }
Expand-Archive -Path $zipPath -DestinationPath $tmpDir -Force
$inner = Get-ChildItem -Path $tmpDir -Directory | Select-Object -First 1
New-Item -ItemType Directory -Force -Path (Join-Path $Dest 'bin') | Out-Null

# Keep ffmpeg.exe, ffprobe.exe, shared DLLs, and LICENSE.txt (skip ffplay.exe & headers to keep installer lean)
Get-ChildItem -Path (Join-Path $inner.FullName 'bin') | Where-Object { $_.Name -ne 'ffplay.exe' } | ForEach-Object {
    Copy-Item $_.FullName (Join-Path $Dest 'bin') -Force
}
$lic = Join-Path $inner.FullName 'LICENSE.txt'
if (Test-Path $lic) {
    Copy-Item $lic (Join-Path $Dest 'LICENSE.txt') -Force
    Copy-Item $lic (Join-Path $Root 'licenses\FFMPEG-LICENSE.txt') -Force
}
Remove-Item $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
Remove-Item $zipPath -Force -ErrorAction SilentlyContinue
Write-Host "[ok] Staged bundled FFmpeg runtime into $Dest"
