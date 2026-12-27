param(
    [switch]$Release,
    [switch]$RunTests
)
$ErrorActionPreference = 'Stop'

$Root = Split-Path -Parent $PSScriptRoot
$Tools = Join-Path $Root '.toolchains'
$env:RUSTUP_HOME = Join-Path $Tools 'rustup'
$env:CARGO_HOME = Join-Path $Tools 'cargo'

$Xwin = Join-Path $Tools 'xwin'
$LlvmBin = Join-Path $Tools 'llvm\bin'
$RustLldDir = Get-ChildItem -Path (Join-Path $Tools 'rustup\toolchains') -Recurse -Filter 'rust-lld.exe' | Select-Object -First 1 -ExpandProperty DirectoryName
$RustLld = Join-Path $RustLldDir 'rust-lld.exe'
$Cargo = Join-Path $Tools 'cargo\bin\cargo.exe'

# Provide rc.exe (from llvm-rc.exe) and clang-cl.exe (from real clang-23.exe driver) shims in local shim folder
$ShimDir = Join-Path $Tools 'rc-shim'
New-Item -ItemType Directory -Force -Path $ShimDir | Out-Null
$LlvmRc = Join-Path $LlvmBin 'llvm-rc.exe'
$ClangReal = Get-ChildItem -Path $LlvmBin -Filter 'clang-*.exe' | Where-Object { $_.Name -match '^clang-\d+\.exe$' } | Select-Object -First 1 -ExpandProperty FullName
if (-not $ClangReal) { $ClangReal = Join-Path $LlvmBin 'clang.exe' }
if ((Test-Path $LlvmRc) -and -not (Test-Path (Join-Path $ShimDir 'rc.exe'))) {
    Copy-Item $LlvmRc (Join-Path $ShimDir 'rc.exe') -Force
    foreach ($dll in (Get-ChildItem -Path $LlvmBin -Filter '*.dll')) {
        Copy-Item $dll.FullName (Join-Path $ShimDir $dll.Name) -Force
    }
}
if ($ClangReal -and -not (Test-Path (Join-Path $ShimDir 'clang-cl.exe'))) {
    Copy-Item $ClangReal (Join-Path $ShimDir 'clang-cl.exe') -Force
}

$env:PATH = "$ShimDir;$LlvmBin;$RustLldDir;$(Join-Path $Tools 'cargo\bin');$(Join-Path $Tools 'node');$env:PATH"
$CrtLib = Join-Path $Xwin 'crt\lib\x86_64'
$UcrtLib = Join-Path $Xwin 'sdk\lib\ucrt\x86_64'
$UmLib = Join-Path $Xwin 'sdk\lib\um\x86_64'

$CrtInc = Join-Path $Xwin 'crt\include'
$UcrtInc = Join-Path $Xwin 'sdk\include\ucrt'
$UmInc = Join-Path $Xwin 'sdk\include\um'
$SharedInc = Join-Path $Xwin 'sdk\include\shared'

$env:LIB = "$CrtLib;$UcrtLib;$UmLib"
$env:INCLUDE = "$CrtInc;$UcrtInc;$UmInc;$SharedInc"
$env:RC = Join-Path $ShimDir 'rc.exe'
$env:CC_PREFER_CLANG_CL_OVER_MSVC = '1'
$env:CC_x86_64_pc_windows_msvc = Join-Path $ShimDir 'clang-cl.exe'
$env:CXX_x86_64_pc_windows_msvc = Join-Path $ShimDir 'clang-cl.exe'
$env:AR_x86_64_pc_windows_msvc = Join-Path $LlvmBin 'llvm-lib.exe'
$env:CFLAGS_x86_64_pc_windows_msvc = "--target=x86_64-pc-windows-msvc /imsvc$CrtInc /imsvc$UcrtInc /imsvc$UmInc /imsvc$SharedInc"
$env:CXXFLAGS_x86_64_pc_windows_msvc = "--target=x86_64-pc-windows-msvc /imsvc$CrtInc /imsvc$UcrtInc /imsvc$UmInc /imsvc$SharedInc"
$env:CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_LINKER = $RustLld
$env:CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_RUSTFLAGS = "-C linker=$RustLld -C linker-flavor=lld-link -L native=$CrtLib -L native=$UcrtLib -L native=$UmLib"

Push-Location (Join-Path $Root 'src-tauri')
try {
    if ($RunTests) {
        Write-Host "[cargo] Running Rust unit tests (offline)..."
        & $Cargo test --offline
        if ($LASTEXITCODE -ne 0) { throw "cargo test failed" }
    }
    if ($Release) {
        Write-Host "[cargo] Building GFramekeep Tauri release binary with embedded frontendDist (custom-protocol, offline)..."
        & $Cargo build --release --offline --features custom-protocol
        if ($LASTEXITCODE -ne 0) { throw "cargo build --release failed" }
        $exe = Join-Path $Root 'src-tauri\target\release\GFramekeep.exe'
        Write-Host "[ok] Built native Windows executable: $exe ($([math]::Round((Get-Item $exe).Length / 1MB, 2)) MB)"
    }
} finally {
    Pop-Location
}
