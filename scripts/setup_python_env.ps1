$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$Tools = Join-Path $Root '.toolchains'
$Uv = Join-Path $Tools 'uv\uv.exe'
$env:UV_PYTHON_INSTALL_DIR = Join-Path $Tools 'python-installs'
$env:UV_CACHE_DIR = Join-Path $Tools 'uv-cache'

Push-Location $Root
try {
    & $Uv venv --python 3.12 .venv
    # Avoid mixed CPU/DirectML DLLs in site-packages\onnxruntime on Windows
    $ErrorActionPreference = 'Continue'
    & $Uv pip uninstall --python .venv\Scripts\python.exe onnxruntime | Out-Null
    $ErrorActionPreference = 'Stop'
    & $Uv pip install --python .venv\Scripts\python.exe -e "backend[dev]"

    Write-Host "--- Checking SQLCipher Python bindings for Windows cp312 ---"
    $candidates = @('sqlcipher3-wheels', 'sqlcipher3-binary', 'pysqlcipher3-wheels', 'sqlcipher3', 'apsw')
    foreach ($pkg in $candidates) {
        Write-Host "Trying $pkg ..."
        $ErrorActionPreference = 'Continue'
        & $Uv pip install --python .venv\Scripts\python.exe --only-binary :all: $pkg
        $rc = $LASTEXITCODE
        $ErrorActionPreference = 'Stop'
        if ($rc -eq 0) {
            Write-Host "[ok] Installed binary wheel: $pkg"
            break
        }
    }

    Write-Host "--- Verifying Python imports ---"
    & .venv\Scripts\python.exe -c "import fastapi, uvicorn, cv2, onnxruntime, argon2, cryptography, zeroconf, qrcode, psutil, scipy, numpy, PIL; print('Core imports OK, OpenCV:', cv2.__version__, 'ONNXRuntime:', onnxruntime.__version__, 'Providers:', onnxruntime.get_available_providers())"
} finally {
    Pop-Location
}
