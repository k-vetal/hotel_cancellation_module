@echo off
rem Единый запуск проекта двойным кликом: ML-сервис + панель оператора.
rem Все аргументы пробрасываются в run.py (например: run.bat --check).
chcp 65001 >nul
title Панель оператора «Ника»
cd /d "%~dp0"

where py >nul 2>nul
if errorlevel 1 (
    echo Не найден запускатор Python "py". Установите Python 3.11 с python.org
    echo и включите галочку "Add python.exe to PATH".
    pause
    exit /b 1
)

py run.py %*
if errorlevel 1 pause
