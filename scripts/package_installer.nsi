; vHotpot 1.0.9 Clean-PC Windows x64 NSIS Installer Script
; Automatically migrates legacy Framekeep and GFramekeep folders, WebView2 cache, shortcuts, and registry entries on upgrade.
Unicode True
!include "MUI2.nsh"

Name "vHotpot 1.0.9"
OutFile "${OUT_FILE}"
InstallDir "$LOCALAPPDATA\Programs\vHotpot"
InstallDirRegKey HKCU "Software\vHotpot" "InstallDir"
RequestExecutionLevel user
SetCompressor /SOLID lzma
SetCompressorDictSize 32

!define MUI_ABORTWARNING
!define MUI_ICON "${ICON_FILE}"
!define MUI_UNICON "${ICON_FILE}"

!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_LICENSE "${LICENSE_FILE}"
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_INSTFILES
!define MUI_FINISHPAGE_RUN "$INSTDIR\vHotpot.exe"
!insertmacro MUI_PAGE_FINISH

!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES

!insertmacro MUI_LANGUAGE "English"

Section "vHotpot Desktop & Runtime" SecMain
  ; Stop any running legacy Framekeep, GFramekeep, or vHotpot processes cleanly before migrating folders/files
  nsExec::ExecToLog `powershell.exe -NoProfile -WindowStyle Hidden -Command "foreach ($$name in @('vHotpot','GFramekeep','Framekeep')) { try { $$cfg = Join-Path $$env:LOCALAPPDATA ($$name + '\runtime_ipc.json'); $$port = 18421; $$hdrs = @{}; if (Test-Path $$cfg) { $$j = Get-Content -Raw $$cfg | ConvertFrom-Json; if ($$j.port) { $$port = $$j.port }; if ($$j.secret) { $$hdrs['X-VHotpot-IPC-Token'] = [string]$$j.secret; $$hdrs['X-Framekeep-IPC-Token'] = [string]$$j.secret } }; Invoke-RestMethod -Method Post -Uri ('http://127.0.0.1:' + $$port + '/api/system/shutdown') -Headers $$hdrs -Body '{}' -ContentType 'application/json' -TimeoutSec 2 } catch {} }"`
  nsExec::ExecToLog 'taskkill /F /T /IM framekeep.exe'
  nsExec::ExecToLog 'taskkill /F /T /IM GFramekeep.exe'
  nsExec::ExecToLog 'taskkill /F /T /IM vHotpot.exe'
  nsExec::ExecToLog 'taskkill /F /T /IM llama-server.exe'
  nsExec::ExecToLog `powershell.exe -NoProfile -WindowStyle Hidden -Command "$$targets = @('$INSTDIR\runtime\python\python.exe', (Join-Path $$env:LOCALAPPDATA 'Programs\GFramekeep\runtime\python\python.exe'), (Join-Path $$env:LOCALAPPDATA 'Programs\Framekeep\runtime\python\python.exe')); Get-CimInstance Win32_Process -Filter \"Name = 'python.exe'\" | Where-Object { $$_.ExecutablePath -and ($$targets | ForEach-Object { [System.IO.Path]::GetFullPath($$_) }) -contains [System.IO.Path]::GetFullPath($$_.ExecutablePath) } | ForEach-Object { Stop-Process -Id $$_.ProcessId -Force -ErrorAction SilentlyContinue }"`
  Sleep 800

  ; Migrate user data folder to %LOCALAPPDATA%\vHotpot. Prefer GFramekeep over leftover Framekeep.
  IfFileExists "$LOCALAPPDATA\vHotpot\*.*" skip_data_migrate
    IfFileExists "$LOCALAPPDATA\GFramekeep\*.*" 0 try_framekeep_data
      Rename "$LOCALAPPDATA\GFramekeep" "$LOCALAPPDATA\vHotpot"
      Goto skip_data_migrate
    try_framekeep_data:
    IfFileExists "$LOCALAPPDATA\Framekeep\*.*" 0 skip_data_migrate
      Rename "$LOCALAPPDATA\Framekeep" "$LOCALAPPDATA\vHotpot"
  skip_data_migrate:

  ; Migrate WebView2 cache to the vHotpot desktop identifier.
  IfFileExists "$LOCALAPPDATA\com.vhotpot.desktop\*.*" skip_wv_migrate
    IfFileExists "$LOCALAPPDATA\com.gframekeep.desktop\*.*" 0 try_framekeep_wv
      Rename "$LOCALAPPDATA\com.gframekeep.desktop" "$LOCALAPPDATA\com.vhotpot.desktop"
      Goto skip_wv_migrate
    try_framekeep_wv:
    IfFileExists "$LOCALAPPDATA\com.framekeep.desktop\*.*" 0 skip_wv_migrate
      Rename "$LOCALAPPDATA\com.framekeep.desktop" "$LOCALAPPDATA\com.vhotpot.desktop"
  skip_wv_migrate:

  ; Remove legacy GFramekeep program folder (only if distinct from $INSTDIR and verified to contain GFramekeep.exe)
  ReadRegStr $0 HKCU "Software\GFramekeep" "InstallDir"
  StrCmp $0 "" check_default_gfk_prog
  StrCmp $0 "$INSTDIR" check_default_gfk_prog
  IfFileExists "$0\GFramekeep.exe" 0 check_default_gfk_prog
    RMDir /r "$0"
  check_default_gfk_prog:
  StrCmp "$LOCALAPPDATA\Programs\GFramekeep" "$INSTDIR" skip_default_gfk_prog
  IfFileExists "$LOCALAPPDATA\Programs\GFramekeep\GFramekeep.exe" 0 skip_default_gfk_prog
    RMDir /r "$LOCALAPPDATA\Programs\GFramekeep"
  skip_default_gfk_prog:

  ; Remove legacy Framekeep program folder (only if distinct from $INSTDIR and verified to contain framekeep.exe)
  ReadRegStr $0 HKCU "Software\Framekeep" "InstallDir"
  StrCmp $0 "" check_default_old_prog
  StrCmp $0 "$INSTDIR" check_default_old_prog
  IfFileExists "$0\framekeep.exe" 0 check_default_old_prog
    RMDir /r "$0"
  check_default_old_prog:
  StrCmp "$LOCALAPPDATA\Programs\Framekeep" "$INSTDIR" skip_default_old_prog
  IfFileExists "$LOCALAPPDATA\Programs\Framekeep\framekeep.exe" 0 skip_default_old_prog
    RMDir /r "$LOCALAPPDATA\Programs\Framekeep"
  skip_default_old_prog:

  ; Remove legacy shortcuts and registry entries
  Delete "$DESKTOP\GFramekeep.lnk"
  Delete "$DESKTOP\Framekeep.lnk"
  RMDir /r "$SMPROGRAMS\GFramekeep"
  RMDir /r "$SMPROGRAMS\Framekeep"
  DeleteRegKey HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\GFramekeep"
  DeleteRegKey HKCU "Software\GFramekeep"
  DeleteRegKey HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\Framekeep"
  DeleteRegKey HKCU "Software\Framekeep"

  SetOutPath "$INSTDIR"
  File /r "${STAGE_DIR}\*.*"
  IfFileExists "$INSTDIR\backend\vhotpot\__init__.py" 0 skip_legacy_pkg
    RMDir /r "$INSTDIR\backend\framekeep"
  skip_legacy_pkg:

  WriteRegStr HKCU "Software\vHotpot" "InstallDir" "$INSTDIR"
  WriteRegStr HKCU "Software\vHotpot" "Version" "1.0.9"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\vHotpot" "DisplayName" "vHotpot 1.0.9"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\vHotpot" "DisplayVersion" "1.0.9"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\vHotpot" "Publisher" "vHotpot"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\vHotpot" "InstallLocation" "$INSTDIR"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\vHotpot" "UninstallString" '"$INSTDIR\Uninstall.exe"'
  WriteUninstaller "$INSTDIR\Uninstall.exe"

  CreateDirectory "$SMPROGRAMS\vHotpot"
  CreateShortcut "$SMPROGRAMS\vHotpot\vHotpot.lnk" "$INSTDIR\vHotpot.exe" "" "$INSTDIR\vHotpot.exe" 0
  CreateShortcut "$SMPROGRAMS\vHotpot\Uninstall vHotpot.lnk" "$INSTDIR\Uninstall.exe"
  CreateShortcut "$DESKTOP\vHotpot.lnk" "$INSTDIR\vHotpot.exe" "" "$INSTDIR\vHotpot.exe" 0
SectionEnd

Section "Uninstall"
  nsExec::ExecToLog `powershell.exe -NoProfile -WindowStyle Hidden -Command "foreach ($$name in @('vHotpot','GFramekeep','Framekeep')) { try { $$cfg = Join-Path $$env:LOCALAPPDATA ($$name + '\runtime_ipc.json'); $$port = 18421; $$hdrs = @{}; if (Test-Path $$cfg) { $$j = Get-Content -Raw $$cfg | ConvertFrom-Json; if ($$j.port) { $$port = $$j.port }; if ($$j.secret) { $$hdrs['X-VHotpot-IPC-Token'] = [string]$$j.secret; $$hdrs['X-Framekeep-IPC-Token'] = [string]$$j.secret } }; Invoke-RestMethod -Method Post -Uri ('http://127.0.0.1:' + $$port + '/api/system/shutdown') -Headers $$hdrs -Body '{}' -ContentType 'application/json' -TimeoutSec 2 } catch {} }"`
  nsExec::ExecToLog 'taskkill /F /T /IM vHotpot.exe'
  nsExec::ExecToLog 'taskkill /F /T /IM GFramekeep.exe'
  nsExec::ExecToLog 'taskkill /F /T /IM framekeep.exe'
  nsExec::ExecToLog 'taskkill /F /T /IM llama-server.exe'
  nsExec::ExecToLog `powershell.exe -NoProfile -WindowStyle Hidden -Command "try { $$pyTarget = [System.IO.Path]::GetFullPath('$INSTDIR\runtime\python\python.exe'); Get-CimInstance Win32_Process -Filter \"Name = 'python.exe'\" | Where-Object { $$_.ExecutablePath -and ([System.IO.Path]::GetFullPath($$_.ExecutablePath) -ieq $$pyTarget) } | ForEach-Object { Stop-Process -Id $$_.ProcessId -Force -ErrorAction SilentlyContinue } } catch {}"`
  Sleep 800
  Delete "$DESKTOP\vHotpot.lnk"
  Delete "$DESKTOP\GFramekeep.lnk"
  RMDir /r "$SMPROGRAMS\vHotpot"
  RMDir /r "$SMPROGRAMS\GFramekeep"
  RMDir /r "$INSTDIR"
  DeleteRegKey HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\vHotpot"
  DeleteRegKey HKCU "Software\vHotpot"
SectionEnd
