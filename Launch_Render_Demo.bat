@echo off
setlocal EnableExtensions
chcp 65001 >nul
title Music_CoTMix - Render Cloud Demo Launcher

rem ============================================================================
rem Portable Render Cloud Demo Launcher (Zero Dependencies on any Windows PC)
rem Copy this single file to another Windows machine and double-click to launch!
rem Usage:
rem   Launch_Render_Demo.bat                      (uses default Render URL)
rem   Launch_Render_Demo.bat https://custom.url   (uses a custom URL)
rem   Launch_Render_Demo.bat --check              (health check only, no browser)
rem ============================================================================

set "DEFAULT_URL=https://music-cotmix-ai.onrender.com"
set "CHECK_ONLY=0"
set "DEMO_URL=%RENDER_DEMO_URL%"

if "%~1"=="--check" (
    set "CHECK_ONLY=1"
    if not "%~2"=="" set "DEMO_URL=%~2"
) else (
    if not "%~1"=="" set "DEMO_URL=%~1"
)
if "%DEMO_URL%"=="" set "DEMO_URL=%DEFAULT_URL%"

rem Strip trailing slash if present
if "%DEMO_URL:~-1%"=="/" set "DEMO_URL=%DEMO_URL:~0,-1%"

echo.
echo ============================================================================
echo   Music DOMAIN AI (Music_CoTMix) - Khoi chay Demo tren Render Cloud
echo ============================================================================
echo   URL : %DEMO_URL%
echo   Che do: Tu dong danh thuc may chu Render Free truoc khi mo trinh duyet
echo ============================================================================
echo.

powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$url = '%DEMO_URL%';" ^
  "$healthUrl = $url + '/health';" ^
  "$maxAttempts = 18;" ^
  "$awake = $false;" ^
  "for ($i = 1; $i -le $maxAttempts; $i++) {" ^
  "  try {" ^
  "    Write-Host ('  [' + $i + '/' + $maxAttempts + '] Dang ket noi / danh thuc may chu Render (/health)...') -ForegroundColor Cyan;" ^
  "    $sw = [System.Diagnostics.Stopwatch]::StartNew();" ^
  "    $resp = Invoke-RestMethod -Uri $healthUrl -Method Get -TimeoutSec 12;" ^
  "    $sw.Stop();" ^
  "    if ($resp.status -eq 'ok') {" ^
  "      Write-Host '';" ^
  "      Write-Host ('  [OK] May chu da san sang! (' + $sw.ElapsedMilliseconds + ' ms)') -ForegroundColor Green;" ^
  "      Write-Host ('       Model   : ' + $resp.model_version);" ^
  "      Write-Host ('       Backbone: ' + $resp.backbone + ' (' + $resp.device + ')');" ^
  "      Write-Host ('       RAM RSS : ' + $resp.ram_usage_mb + ' MB / 512 MB');" ^
  "      $awake = $true;" ^
  "      break;" ^
  "    }" ^
  "  } catch {" ^
  "    if ($i -lt $maxAttempts) {" ^
  "      Write-Host '       May chu Render Free dang khoi dong (cold start)... cho 5 giay.' -ForegroundColor Yellow;" ^
  "      Start-Sleep -Seconds 5;" ^
  "    }" ^
  "  }" ^
  "}" ^
  "if (-not $awake) { exit 2 }"

set "WAKE_CODE=%ERRORLEVEL%"

if "%CHECK_ONLY%"=="1" (
    if "%WAKE_CODE%"=="0" (
        echo.
        echo [PASS] Render Demo health check thanh cong.
        exit /b 0
    ) else (
        echo.
        echo [FAIL] Khong the ket noi toi %DEMO_URL%/health.
        exit /b 1
    )
)

echo.
if "%WAKE_CODE%"=="0" (
    echo Dang mo trinh duyet tai %DEMO_URL%/ ...
    start "" "%DEMO_URL%/"
    echo.
    echo Ban co the dong cua so nay. Chuc buoi trinh dien thanh cong!
    timeout /t 4 /nobreak >nul
    exit /b 0
) else (
    echo [CANH BAO] May chu Render phan hoi cham hon du kien (co the van dang khoi dong).
    echo He thong van se mo trinh duyet de ban theo doi truc tiep...
    start "" "%DEMO_URL%/"
    echo.
    pause
    exit /b 0
)
