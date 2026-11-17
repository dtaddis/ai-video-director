@echo off
rem AI Video Director: install what is needed, then start the app. Safe to run every time.
setlocal
cd /d "%~dp0"
title AI Video Director

where uv >nul 2>nul
if errorlevel 1 (
  echo AI Video Director uses "uv", a small tool that fetches Python and the app's parts.
  echo It is not installed yet. Installing it from https://astral.sh/uv ...
  powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
  set "PATH=%USERPROFILE%\.local\bin;%PATH%"
)
where uv >nul 2>nul
if errorlevel 1 (
  echo.
  echo uv could not be installed automatically. Install it from https://docs.astral.sh/uv/ and run this again.
  pause
  exit /b 1
)

where ollama >nul 2>nul
if errorlevel 1 (
  echo.
  echo Ollama is not installed. The app will still open, but "Direct the film" needs it.
  echo Get it from https://ollama.com/download, then run this again.
  echo.
) else (
  ollama list 2>nul | findstr /C:"qwen3-vl:8b-instruct" >nul
  if errorlevel 1 (
    echo.
    echo The app uses one model to watch your clips and plan the film: about 6 GB, downloaded once.
    choice /C YN /M "Download it now"
    if not errorlevel 2 ollama pull qwen3-vl:8b-instruct
  )
)

echo.
echo Getting ready. The first run downloads what the app needs; after that it starts at once.
uv sync --quiet
if errorlevel 1 (
  echo.
  echo Setup did not finish. The messages above say why.
  pause
  exit /b 1
)
echo Starting. Your browser will open; close this window to stop the app.
uv run avd app
if errorlevel 1 pause
