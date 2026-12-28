; GFramekeep 1.0.6 Clean-PC Windows x64 NSIS Installer Script
; Automatically migrates legacy Framekeep folders, WebView2 cache, shortcuts, and registry entries on upgrade.
Unicode True
!include "MUI2.nsh"

Name "GFramekeep 1.0.6"
OutFile "${OUT_FILE}"
InstallDir "$LOCALAPPDATA\Programs\GFramekeep"
InstallDirRegKey HKCU "Software\GFramekeep" "InstallDir"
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
!define MUI_FINISHPAGE_RUN "$INSTDIR\GFramekeep.exe"
!insertmacro MUI_PAGE_FINISH

!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES

!insertmacro MUI_LANGUAGE "English"

Section "GFramekeep Desktop & Runtime" SecMain
  ; Stop any running legacy Framekeep or GFramekeep processes cleanly before migrating folders/files
  nsExec::ExecToLog `powershell.exe -NoProfile -WindowStyle Hidden -Command "try { $$cfg = Join-Path $$env:LOCALAPPDATA 'GFramekeep\runtime_ipc.json'; $$port = 18421; $$hdrs = @{}; if (Test-Path $$cfg) { $$j = Get-Content -Raw $$cfg | ConvertFrom-Json; if ($$j.port) { $$port = $$j.port }; if ($$j.secret) { $$hdrs['X-Framekeep-IPC-Token'] = [string]$$j.secret } }; Invoke-RestMethod -Method Post -Uri ('http://127.0.0.1:' + $$port + '/api/system/shutdown') -Headers $$hdrs -Body '{}' -ContentType 'application/json' -TimeoutSec 2 } catch {}"`
  nsExec::ExecToLog 'taskkill /F /T /IM framekeep.exe'
  nsExec::ExecToLog 'taskkill /F /T /IM GFramekeep.exe'
  nsExec::ExecToLog 'taskkill /F /T /IM llama-server.exe'
  nsExec::ExecToLog `powershell.exe -NoProfile -WindowStyle Hidden -Command "try { $$pyTarget = [System.IO.Path]::GetFullPath('$INSTDIR\runtime\python\python.exe'); Get-CimInstance Win32_Process -Filter \"Name = 'python.exe'\" | Where-Object { $$_.ExecutablePath -and ([System.IO.Path]::GetFullPath($$_.ExecutablePath) -ieq $$pyTarget) } | ForEach-Object { Stop-Process -Id $$_.ProcessId -Force -ErrorAction SilentlyContinue } } catch {}"`
  Sleep 800

  ; Migrate user data folder (%LOCALAPPDATA%\Framekeep -> %LOCALAPPDATA%\GFramekeep) when upgrading
  IfFileExists "$LOCALAPPDATA\GFramekeep\*.*" skip_data_migrate
    IfFileExists "$LOCALAPPDATA\Framekeep\*.*" 0 skip_data_migrate
      Rename "$LOCALAPPDATA\Framekeep" "$LOCALAPPDATA\GFramekeep"
  skip_data_migrate:

  ; Migrate WebView2 cache (%LOCALAPPDATA%\com.framekeep.desktop -> %LOCALAPPDATA%\com.gframekeep.desktop)
  IfFileExists "$LOCALAPPDATA\com.gframekeep.desktop\*.*" skip_wv_migrate
    IfFileExists "$LOCALAPPDATA\com.framekeep.desktop\*.*" 0 skip_wv_migrate
      Rename "$LOCALAPPDATA\com.framekeep.desktop" "$LOCALAPPDATA\com.gframekeep.desktop"
  skip_wv_migrate:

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

  ; Remove legacy Framekeep shortcuts and registry entries
  Delete "$DESKTOP\Framekeep.lnk"
  RMDir /r "$SMPROGRAMS\Framekeep"
  DeleteRegKey HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\Framekeep"
  DeleteRegKey HKCU "Software\Framekeep"

  SetOutPath "$INSTDIR"
  File /r "${STAGE_DIR}\*.*"

  WriteRegStr HKCU "Software\GFramekeep" "InstallDir" "$INSTDIR"
  WriteRegStr HKCU "Software\GFramekeep" "Version" "1.0.6"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\GFramekeep" "DisplayName" "GFramekeep 1.0.6"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\GFramekeep" "DisplayVersion" "1.0.6"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\GFramekeep" "Publisher" "GFramekeep"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\GFramekeep" "InstallLocation" "$INSTDIR"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\GFramekeep" "UninstallString" '"$INSTDIR\Uninstall.exe"'
  WriteUninstaller "$INSTDIR\Uninstall.exe"

  CreateDirectory "$SMPROGRAMS\GFramekeep"
  CreateShortcut "$SMPROGRAMS\GFramekeep\GFramekeep.lnk" "$INSTDIR\GFramekeep.exe" "" "$INSTDIR\GFramekeep.exe" 0
  CreateShortcut "$SMPROGRAMS\GFramekeep\Uninstall GFramekeep.lnk" "$INSTDIR\Uninstall.exe"
  CreateShortcut "$DESKTOP\GFramekeep.lnk" "$INSTDIR\GFramekeep.exe" "" "$INSTDIR\GFramekeep.exe" 0
SectionEnd

Section "Uninstall"
  nsExec::ExecToLog `powershell.exe -NoProfile -WindowStyle Hidden -Command "try { $$cfg = Join-Path $$env:LOCALAPPDATA 'GFramekeep\runtime_ipc.json'; $$port = 18421; $$hdrs = @{}; if (Test-Path $$cfg) { $$j = Get-Content -Raw $$cfg | ConvertFrom-Json; if ($$j.port) { $$port = $$j.port }; if ($$j.secret) { $$hdrs['X-Framekeep-IPC-Token'] = [string]$$j.secret } }; Invoke-RestMethod -Method Post -Uri ('http://127.0.0.1:' + $$port + '/api/system/shutdown') -Headers $$hdrs -Body '{}' -ContentType 'application/json' -TimeoutSec 2 } catch {}"`
  nsExec::ExecToLog 'taskkill /F /T /IM GFramekeep.exe'
  nsExec::ExecToLog 'taskkill /F /T /IM framekeep.exe'
  nsExec::ExecToLog 'taskkill /F /T /IM llama-server.exe'
  nsExec::ExecToLog `powershell.exe -NoProfile -WindowStyle Hidden -Command "try { $$pyTarget = [System.IO.Path]::GetFullPath('$INSTDIR\runtime\python\python.exe'); Get-CimInstance Win32_Process -Filter \"Name = 'python.exe'\" | Where-Object { $$_.ExecutablePath -and ([System.IO.Path]::GetFullPath($$_.ExecutablePath) -ieq $$pyTarget) } | ForEach-Object { Stop-Process -Id $$_.ProcessId -Force -ErrorAction SilentlyContinue } } catch {}"`
  Sleep 800
  Delete "$DESKTOP\GFramekeep.lnk"
  RMDir /r "$SMPROGRAMS\GFramekeep"
  RMDir /r "$INSTDIR"
  DeleteRegKey HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\GFramekeep"
  DeleteRegKey HKCU "Software\GFramekeep"
SectionEnd
