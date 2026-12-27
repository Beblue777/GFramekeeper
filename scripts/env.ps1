# Dot-source this script to activate workspace-local toolchains:
#   . .\scripts\env.ps1
$Root = Split-Path -Parent $PSScriptRoot
$Tools = Join-Path $Root '.toolchains'

$env:RUSTUP_HOME = Join-Path $Tools 'rustup'
$env:CARGO_HOME = Join-Path $Tools 'cargo'
$env:UV_PYTHON_INSTALL_DIR = Join-Path $Tools 'python-installs'
$env:UV_CACHE_DIR = Join-Path $Tools 'uv-cache'
$env:NPM_CONFIG_CACHE = Join-Path $Tools 'npm-cache'

$paths = @(
    (Join-Path $Root '.venv\Scripts'),
    (Join-Path $Tools 'uv'),
    (Join-Path $Tools 'node'),
    (Join-Path $Tools 'cargo\bin'),
    (Join-Path $Tools 'nsis'),
    (Join-Path $Tools 'llvm\bin'),
    'C:\ffmpeg\bin'
)

$rustLldDir = Get-ChildItem -Path (Join-Path $Tools 'rustup\toolchains') -Recurse -Filter 'rust-lld.exe' -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty DirectoryName
if ($rustLldDir) {
    $paths += $rustLldDir
}

$existing = $paths | Where-Object { Test-Path $_ }
$env:PATH = ($existing -join ';') + ';' + $env:PATH

# Configure xwin MSVC CRT + Windows SDK + lld-link for Rust/Tauri builds without Visual Studio
$XwinDir = Join-Path $Tools 'xwin'
if (Test-Path (Join-Path $XwinDir 'sdk\lib\um\x86_64\kernel32.lib')) {
    $env:LIB = @(
        (Join-Path $XwinDir 'crt\lib\x86_64'),
        (Join-Path $XwinDir 'sdk\lib\ucrt\x86_64'),
        (Join-Path $XwinDir 'sdk\lib\um\x86_64')
    ) -join ';'
    $env:INCLUDE = @(
        (Join-Path $XwinDir 'crt\include'),
        (Join-Path $XwinDir 'sdk\include\ucrt'),
        (Join-Path $XwinDir 'sdk\include\um'),
        (Join-Path $XwinDir 'sdk\include\shared')
    ) -join ';'
    $lld = if (Test-Path (Join-Path $Tools 'llvm\bin\lld-link.exe')) {
        Join-Path $Tools 'llvm\bin\lld-link.exe'
    } elseif ($rustLldDir) {
        Join-Path $rustLldDir 'rust-lld.exe'
    } else { $null }

    if ($lld) {
        $env:CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_LINKER = $lld
        if ($lld -like '*rust-lld.exe') {
            $env:CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_RUSTFLAGS = "-C linker=$lld -C linker-flavor=lld-link -L native=$(Join-Path $XwinDir 'crt\lib\x86_64') -L native=$(Join-Path $XwinDir 'sdk\lib\ucrt\x86_64') -L native=$(Join-Path $XwinDir 'sdk\lib\um\x86_64')"
        } else {
            $env:CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_RUSTFLAGS = "-L native=$(Join-Path $XwinDir 'crt\lib\x86_64') -L native=$(Join-Path $XwinDir 'sdk\lib\ucrt\x86_64') -L native=$(Join-Path $XwinDir 'sdk\lib\um\x86_64')"
        }
    }
}
