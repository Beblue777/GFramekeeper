$ErrorActionPreference = 'Stop'

$Root = Split-Path -Parent $PSScriptRoot
$Tools = Join-Path $Root '.toolchains'
New-Item -ItemType Directory -Force -Path $Tools | Out-Null

$ProgressPreference = 'SilentlyContinue'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

function Download-File {
    param([string]$Url, [string]$OutFile)
    if (Test-Path $OutFile) {
        Write-Host "[skip] Already downloaded: $OutFile"
        return
    }
    Write-Host "[download] $Url -> $OutFile"
    Invoke-WebRequest -Uri $Url -OutFile $OutFile -UseBasicParsing
}

# 1. Portable uv (manages standalone CPython 3.12 + fast pip/venv)
$UvDir = Join-Path $Tools 'uv'
$UvExe = Join-Path $UvDir 'uv.exe'
if (-not (Test-Path $UvExe)) {
    New-Item -ItemType Directory -Force -Path $UvDir | Out-Null
    $UvZip = Join-Path $Tools 'uv-x86_64-pc-windows-msvc.zip'
    Download-File 'https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip' $UvZip
    Expand-Archive -Path $UvZip -DestinationPath $UvDir -Force
    $nested = Get-ChildItem -Path $UvDir -Recurse -Filter 'uv.exe' | Select-Object -First 1
    if ($nested -and $nested.FullName -ne $UvExe) {
        Copy-Item $nested.FullName $UvExe -Force
        $uvx = Join-Path $nested.DirectoryName 'uvx.exe'
        if (Test-Path $uvx) { Copy-Item $uvx (Join-Path $UvDir 'uvx.exe') -Force }
    }
    Remove-Item $UvZip -Force -ErrorAction SilentlyContinue
}
Write-Host "[ok] uv: $(& $UvExe --version)"

# 2. Standalone CPython 3.12 via uv (relocatable; also reusable for clean-PC bundling!)
$PyInstallDir = Join-Path $Tools 'python-installs'
$env:UV_PYTHON_INSTALL_DIR = $PyInstallDir
$env:UV_CACHE_DIR = Join-Path $Tools 'uv-cache'
& $UvExe python install 3.12 --install-dir $PyInstallDir
$PyExe = (& $UvExe python find 3.12 --no-project).Trim()
Write-Host "[ok] Python 3.12: $PyExe ($(& $PyExe --version))"

# 3. Portable Node.js v22 LTS
$NodeDir = Join-Path $Tools 'node'
$NodeExe = Join-Path $NodeDir 'node.exe'
if (-not (Test-Path $NodeExe)) {
    $nodeIndex = Invoke-RestMethod -Uri 'https://nodejs.org/dist/index.json' -UseBasicParsing
    $lts = $nodeIndex | Where-Object { $_.version -like 'v22.*' -and $_.lts } | Select-Object -First 1
    $ver = if ($lts) { $lts.version } else { 'v22.14.0' }
    $NodeZip = Join-Path $Tools "node-$ver-win-x64.zip"
    Download-File "https://nodejs.org/dist/$ver/node-$ver-win-x64.zip" $NodeZip
    $tmpNode = Join-Path $Tools 'node-tmp'
    if (Test-Path $tmpNode) { Remove-Item $tmpNode -Recurse -Force }
    Expand-Archive -Path $NodeZip -DestinationPath $tmpNode -Force
    $inner = Get-ChildItem -Path $tmpNode -Directory | Select-Object -First 1
    Move-Item -Path $inner.FullName -Destination $NodeDir -Force
    Remove-Item $tmpNode -Recurse -Force -ErrorAction SilentlyContinue
    Remove-Item $NodeZip -Force -ErrorAction SilentlyContinue
}
Write-Host "[ok] Node: $(& $NodeExe --version)"

# 4. Rustup + stable-x86_64-pc-windows-msvc + llvm-tools inside .toolchains
$RustupHome = Join-Path $Tools 'rustup'
$CargoHome = Join-Path $Tools 'cargo'
$env:RUSTUP_HOME = $RustupHome
$env:CARGO_HOME = $CargoHome
$CargoExe = Join-Path $CargoHome 'bin\cargo.exe'
if (-not (Test-Path $CargoExe)) {
    $RustupInit = Join-Path $Tools 'rustup-init.exe'
    Download-File 'https://win.rustup.rs/x86_64' $RustupInit
    & $RustupInit -y --no-modify-path --default-toolchain stable --profile minimal --component llvm-tools-preview
    Remove-Item $RustupInit -Force -ErrorAction SilentlyContinue
}
$RustcExe = Join-Path $CargoHome 'bin\rustc.exe'
Write-Host "[ok] Rustc: $(& $RustcExe --version)"

# 5. xwin (Microsoft CRT & Windows SDK headers/libs for native MSVC linking without VS installer)
$XwinDir = Join-Path $Tools 'xwin'
$XwinMarker = Join-Path $XwinDir 'sdk\lib\um\x86_64\kernel32.lib'
if (-not (Test-Path $XwinMarker)) {
    $XwinBinDir = Join-Path $Tools 'xwin-bin'
    New-Item -ItemType Directory -Force -Path $XwinBinDir | Out-Null
    $XwinExe = Join-Path $XwinBinDir 'xwin.exe'
    if (-not (Test-Path $XwinExe)) {
        $rel = Invoke-RestMethod -Uri 'https://api.github.com/repos/Jake-Shadle/xwin/releases/latest' -UseBasicParsing -Headers @{ 'User-Agent' = 'FramekeepBuild' }
        $asset = $rel.assets | Where-Object { $_.name -like '*x86_64-pc-windows-msvc*' -and ($_.name -like '*.zip' -or $_.name -like '*.tar.gz') } | Select-Object -First 1
        if (-not $asset) {
            throw "Could not find Windows xwin asset in release $($rel.tag_name): $(($rel.assets | Select-Object -ExpandProperty name) -join ', ')"
        }
        $XwinPkg = Join-Path $Tools $asset.name
        Download-File $asset.browser_download_url $XwinPkg
        if ($asset.name -like '*.zip') {
            Expand-Archive -Path $XwinPkg -DestinationPath $XwinBinDir -Force
        } else {
            & tar.exe -xzf $XwinPkg -C $XwinBinDir
        }
        $nested = Get-ChildItem -Path $XwinBinDir -Recurse -Filter 'xwin.exe' | Select-Object -First 1
        if ($nested -and $nested.FullName -ne $XwinExe) { Copy-Item $nested.FullName $XwinExe -Force }
        Remove-Item $XwinPkg -Force -ErrorAction SilentlyContinue
    }
    Write-Host "[xwin] Splatting MSVC CRT + Windows SDK to $XwinDir ..."
    & $XwinExe --accept-license --arch x86_64 --cache-dir (Join-Path $Tools 'xwin-cache') splat --output $XwinDir
    if ($LASTEXITCODE -ne 0) { throw "xwin splat failed with exit code $LASTEXITCODE" }
    Remove-Item (Join-Path $Tools 'xwin-cache') -Recurse -Force -ErrorAction SilentlyContinue
}
Write-Host "[ok] xwin CRT+SDK ready at $XwinDir"

# 6. Portable LLVM tools (lld-link, llvm-rc, clang-cl, llvm-lib) via llvm-mingw ucrt x86_64
$LlvmDir = Join-Path $Tools 'llvm'
$LldLinkExe = Join-Path $LlvmDir 'bin\lld-link.exe'
if (-not (Test-Path $LldLinkExe)) {
    $rel = Invoke-RestMethod -Uri 'https://api.github.com/repos/mstorsjo/llvm-mingw/releases/latest' -UseBasicParsing -Headers @{ 'User-Agent' = 'FramekeepBuild' }
    $asset = $rel.assets | Where-Object { $_.name -like '*ucrt-x86_64.zip' } | Select-Object -First 1
    if ($asset) {
        $LlvmZip = Join-Path $Tools $asset.name
        Download-File $asset.browser_download_url $LlvmZip
        $tmpLlvm = Join-Path $Tools 'llvm-tmp'
        if (Test-Path $tmpLlvm) { Remove-Item $tmpLlvm -Recurse -Force }
        Expand-Archive -Path $LlvmZip -DestinationPath $tmpLlvm -Force
        $inner = Get-ChildItem -Path $tmpLlvm -Directory | Select-Object -First 1
        Move-Item -Path $inner.FullName -Destination $LlvmDir -Force
        Remove-Item $tmpLlvm -Recurse -Force -ErrorAction SilentlyContinue
        Remove-Item $LlvmZip -Force -ErrorAction SilentlyContinue
    }
}
if (Test-Path $LldLinkExe) {
    Write-Host "[ok] LLVM tools ready at $LlvmDir"
}

# 7. Portable NSIS for Windows x64 installer packaging (GitHub mirror from tauri-apps/binary-releases)
$NsisDir = Join-Path $Tools 'nsis'
$MakensisExe = Join-Path $NsisDir 'makensis.exe'
if (-not (Test-Path $MakensisExe)) {
    $NsisZip = Join-Path $Tools 'nsis-portable.zip'
    Remove-Item (Join-Path $Tools 'nsis-3.10.zip') -Force -ErrorAction SilentlyContinue
    Remove-Item $NsisZip -Force -ErrorAction SilentlyContinue
    $rel = Invoke-RestMethod -Uri 'https://api.github.com/repos/tauri-apps/binary-releases/releases' -UseBasicParsing -Headers @{ 'User-Agent' = 'FramekeepBuild' }
    $nsisRel = $rel | Where-Object { $_.tag_name -like 'nsis-3*' } | Select-Object -First 1
    $asset = $nsisRel.assets | Where-Object { $_.name -like 'nsis-*.zip' } | Select-Object -First 1
    if (-not $asset) {
        throw "Could not locate NSIS zip on tauri-apps/binary-releases"
    }
    Download-File $asset.browser_download_url $NsisZip
    $tmpNsis = Join-Path $Tools 'nsis-tmp'
    if (Test-Path $tmpNsis) { Remove-Item $tmpNsis -Recurse -Force }
    Expand-Archive -Path $NsisZip -DestinationPath $tmpNsis -Force
    $makensisFound = Get-ChildItem -Path $tmpNsis -Recurse -Filter 'makensis.exe' | Select-Object -First 1
    if (-not $makensisFound) { throw "makensis.exe not found inside $($asset.name)" }
    Move-Item -Path $makensisFound.DirectoryName -Destination $NsisDir -Force
    Remove-Item $tmpNsis -Recurse -Force -ErrorAction SilentlyContinue
    Remove-Item $NsisZip -Force -ErrorAction SilentlyContinue
}
Write-Host "[ok] NSIS: $(& $MakensisExe /VERSION)"

Write-Host "`nAll base toolchains installed cleanly inside $Tools!"
