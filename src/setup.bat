@echo off
title Instalador Fake News Detector
echo ============================================================
echo   INSTALACAO E AMBIENTE VIRTUAL - FAKE NEWS DETECTOR
echo ============================================================
echo.

cd /d "%~dp0"

python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERRO] Python nao foi encontrado no PATH do sistema.
    echo Por favor, instale o Python 3.9+ e tente novamente.
    pause
    exit /b 1
)

python install_dependencies.py

echo.
pause

