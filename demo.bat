@echo off
rem Демо-режим: разворачивает снимок data\snapshots\demo_start.db (если БД ещё нет)
rem и запускает ML-сервис + панель. В портативной сборке берёт встроенный python\python.exe.
chcp 65001 >nul
title Панель оператора «Ника» — демо-режим
cd /d "%~dp0"

set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "STREAMLIT_BROWSER_GATHER_USAGE_STATS=false"

if exist "python\python.exe" goto :bundled
where py >nul 2>nul
if errorlevel 1 goto :nopython
py run.py --demo %*
goto :done
:bundled
"python\python.exe" run.py --demo %*
goto :done
:nopython
echo Не найден ни встроенный Python ^(python\python.exe^), ни запускатор "py".
echo Соберите портативную версию: py scripts\build_portable.py
echo или установите Python 3.11 с python.org.
pause
exit /b 1
:done
if errorlevel 1 pause
