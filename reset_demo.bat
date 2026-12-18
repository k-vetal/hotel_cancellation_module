@echo off
rem Сброс демо-состояния: перезаливает data\app.db из снимка data\snapshots\demo_start.db
rem (старая БД сохраняется в data\app.db.bak-*).
chcp 65001 >nul
title Сброс демо-состояния «Ника»
cd /d "%~dp0"

if not exist "data\snapshots\demo_start.db" (
    echo Демо-снимок не найден: data\snapshots\demo_start.db
    echo Соберите его: py scripts\make_demo_snapshot.py
    pause
    exit /b 1
)

if exist "python\python.exe" goto :bundled
where py >nul 2>nul
if errorlevel 1 goto :nopython
py run.py --fresh --check %*
goto :done
:bundled
"python\python.exe" run.py --fresh --check %*
goto :done
:nopython
echo Не найден ни встроенный Python ^(python\python.exe^), ни запускатор "py".
pause
exit /b 1
:done
echo.
echo Демо-состояние восстановлено. Запустите demo.bat
pause
