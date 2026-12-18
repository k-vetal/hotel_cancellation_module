#!/usr/bin/env python
"""Единая точка запуска проекта: ML-сервис (FastAPI) + панель оператора (Streamlit).

Запуск:
    py run.py                 # поднять API и панель, открыть браузер
    py run.py --check         # только диагностика окружения, данных и портов
    py run.py --no-panel      # только ML-сервис (для отладки API)
    py run.py --no-api        # только панель (если API уже запущен отдельно)
    py run.py --demo          # демо-режим: при отсутствии БД развернуть демо-снимок
    py run.py --fresh         # перезалить БД из демо-снимка (старая — в app.db.bak-*)

Остановка — Ctrl+C: оба процесса завершаются вместе.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOGS = ROOT / "logs"
REQUIRED_PACKAGES = {
    "pandas": "pandas", "numpy": "numpy", "sklearn": "scikit-learn",
    "xgboost": "xgboost", "joblib": "joblib", "fastapi": "fastapi",
    "uvicorn": "uvicorn[standard]", "streamlit": "streamlit",
    "requests": "requests", "bcrypt": "bcrypt", "apscheduler": "apscheduler",
}
OPTIONAL_PACKAGES = {"shap": "shap"}  # нужен для локальных SHAP-факторов
MODEL_FILES = ("xgb_model.pkl", "label_encoders.pkl", "feature_columns.pkl")
SNAPSHOT = ROOT / "data" / "snapshots" / "demo_start.db"  # чистый демо-снимок (scripts/make_demo_snapshot.py)


# ----------------------------- вспомогательное -----------------------------
def _console() -> None:
    """UTF-8 в консоли Windows: русские сообщения не превращаются в «кракозябры»."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
        except (AttributeError, ValueError):
            pass


def _hr(char: str = "─", width: int = 68) -> None:
    print(char * width)


def _heading(text: str) -> None:
    print()
    _hr()
    print(f"  {text}")
    _hr()


def _ensure_layout() -> None:
    LOGS.mkdir(exist_ok=True)
    (ROOT / "data").mkdir(exist_ok=True)
    (ROOT / "models").mkdir(exist_ok=True)


def _port_open(port: int) -> bool:
    """True, если на localhost:port кто-то слушает."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.4)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def _http_json(url: str, timeout: float = 1.5) -> dict | None:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, OSError, ValueError):
        return None


def _http_text(url: str, timeout: float = 1.5) -> str | None:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return resp.read().decode("utf-8", errors="replace")
    except (urllib.error.URLError, OSError):
        return None


def _wait_for(predicate, timeout: float, interval: float = 0.5) -> bool:
    """Ждёт выполнения условия не дольше timeout секунд."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return predicate()


def _missing_modules() -> list[str]:
    import importlib.util

    return [mod for mod in REQUIRED_PACKAGES if importlib.util.find_spec(mod) is None]


def _tail(path: Path, lines: int = 15) -> str:
    """Последние строки лог-файла — для сообщения об ошибке запуска."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return "(лог недоступен)"
    return "\n".join(text[-lines:])



# ----------------------------- зависимости и БД -----------------------------
def _install_requirements() -> bool:
    """Ставит зависимости из requirements.txt (флаг --install)."""
    print("Устанавливаю зависимости: pip install -r requirements.txt …")
    env = os.environ | {"PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    result = subprocess.run([sys.executable, "-m", "pip", "install", "-r",
                             str(ROOT / "requirements.txt")], cwd=ROOT, env=env)
    return result.returncode == 0


def _ensure_dependencies(auto_install: bool) -> bool:
    missing = _missing_modules()
    if not missing:
        return True
    names = ", ".join(REQUIRED_PACKAGES[m] for m in missing)
    print(f"✗ Не хватает пакетов: {names}")
    if auto_install:
        if _install_requirements() and not _missing_modules():
            return True
        print("✗ Установка не удалась — проверьте интернет и права на Python.")
        return False
    print("  Установите их одной командой:  py -m pip install -r requirements.txt")
    print("  Либо запустите с автоустановкой:  py run.py --install")
    return False


def _restore_snapshot(snapshot: Path | None = None, db_path: Path | None = None,
                      backup: bool = True) -> bool:
    """Разворачивает демо-снимок БД; текущую БД (если есть) сохраняет в app.db.bak-*."""
    snapshot = SNAPSHOT if snapshot is None else Path(snapshot)
    if db_path is None:
        sys.path.insert(0, str(ROOT))
        from src.database import DB_PATH
        db_path = DB_PATH
    db_path = Path(db_path)
    if not snapshot.exists():
        print(f"✗ Демо-снимок не найден: {snapshot}")
        print("  Создайте его: py scripts/make_demo_snapshot.py")
        return False
    if backup and db_path.exists():
        saved = db_path.with_name(f"{db_path.name}.bak-{datetime.now():%Y%m%d-%H%M%S}")
        shutil.move(str(db_path), str(saved))
        print(f"• Старая база сохранена: {saved.name}")
    db_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(snapshot, db_path)
    print(f"• База развёрнута из демо-снимка: {db_path.name} "
          "(логины admin/admin123, reception/reception123)")
    return True


def _ensure_db(reinit: bool, demo: bool = False) -> bool:
    """Инициализирует SQLite-базу; при --reinit делает резервную копию старой.

    В демо-режиме (demo=True) при отсутствии БД разворачивается снимок
    data/snapshots/demo_start.db (если он собран), иначе создаётся пустая база.
    """
    sys.path.insert(0, str(ROOT))
    from src.database import DB_PATH, init_db

    if reinit and DB_PATH.exists():
        backup = DB_PATH.with_name(f"app.db.bak-{datetime.now():%Y%m%d-%H%M%S}")
        shutil.move(str(DB_PATH), str(backup))
        print(f"• Старая база сохранена: {backup.name}")
    if DB_PATH.exists():
        return True
    if demo and SNAPSHOT.exists():
        return _restore_snapshot(SNAPSHOT, DB_PATH, backup=False)
    if demo:
        print("! Демо-снимок не найден — создаю пустую БД "
              "(снимок собирается: py scripts/make_demo_snapshot.py)")
    init_db()
    print(f"• База создана: {DB_PATH.relative_to(ROOT)} "
          "(логины admin/admin123, reception/reception123)")
    return True


# ----------------------------- процессы -----------------------------
def _start_api(port: int) -> tuple[subprocess.Popen, Path]:
    """Поднимает uvicorn в отдельном процессе, лог — logs/api.log."""
    log_path = LOGS / "api.log"
    log = open(log_path, "a", encoding="utf-8")
    log.write(f"\n=== {datetime.now():%Y-%m-%d %H:%M:%S} запуск API на :{port} ===\n")
    log.flush()
    cmd = [sys.executable, "-m", "uvicorn", "app.main:app",
           "--host", "127.0.0.1", "--port", str(port), "--log-level", "info"]
    env = os.environ | {"PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=env)
    proc._log_file = log  # type: ignore[attr-defined]  # файл держим открытым до остановки
    return proc, log_path


def _panel_env(api_url: str) -> dict[str, str]:
    """Окружение панели: UTF-8, без телеметрии, адрес ML-сервиса из --api-port."""
    return os.environ | {"PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1",
                         "STREAMLIT_BROWSER_GATHER_USAGE_STATS": "false",
                         "NIKA_API_URL": api_url}


def _start_panel(port: int, api_url: str) -> tuple[subprocess.Popen, Path]:
    """Поднимает streamlit в отдельном процессе, лог — logs/panel.log."""
    log_path = LOGS / "panel.log"
    log = open(log_path, "a", encoding="utf-8")
    log.write(f"\n=== {datetime.now():%Y-%m-%d %H:%M:%S} запуск панели на :{port} ===\n")
    log.flush()
    cmd = [sys.executable, "-m", "streamlit", "run", str(ROOT / "panel" / "app.py"),
           "--server.address", "127.0.0.1", "--server.port", str(port),
           "--server.headless", "true", "--browser.gatherUsageStats", "false"]
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                            env=_panel_env(api_url))
    proc._log_file = log  # type: ignore[attr-defined]
    return proc, log_path


def _stop(proc: subprocess.Popen | None, name: str) -> None:
    """Аккуратная остановка дочернего процесса: terminate → kill."""
    if proc is None:
        return
    if proc.poll() is None:
        print(f"• Останавливаю {name}…")
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
    log = getattr(proc, "_log_file", None)
    if log is not None:
        log.close()


def _banner(api_url: str, api_version: str | None, panel_url: str | None) -> None:
    _heading("Всё готово")
    print(f"  Панель оператора : {panel_url or '—'}")
    print(f"  ML-сервис (API)  : {api_url}   (Swagger: {api_url}/docs)")
    if api_version:
        print(f"  Активная модель  : {api_version}")
    print("  Логин / пароль   : admin / admin123")
    print("  Остановка        : Ctrl+C в этом окне")
    _hr()



# ----------------------------- диагностика -----------------------------
def _db_stats() -> list[tuple[str, int]]:
    """Счётчики по таблицам для режима --check."""
    sys.path.insert(0, str(ROOT))
    from src.database import DB_PATH, connect

    if not DB_PATH.exists():
        return []
    with connect() as conn:
        queries = {
            "заявок": "SELECT COUNT(*) FROM bookings",
            "размеченных исходов": "SELECT COUNT(*) FROM bookings "
                                   "WHERE status IN ('canceled','checked_in','no_show')",
            "задач": "SELECT COUNT(*) FROM tasks",
            "версий модели": "SELECT COUNT(*) FROM model_versions",
        }
        return [(name, int(conn.execute(sql).fetchone()[0])) for name, sql in queries.items()]


def run_check(api_port: int, panel_port: int) -> int:
    """Диагностика окружения: пакеты, артефакты модели, БД, порты. 0 — всё в порядке."""
    import importlib

    problems: list[str] = []
    _heading("Диагностика окружения")
    print(f"  Python        : {sys.version.split()[0]}  ({sys.executable})")
    print(f"  Рабочая папка : {ROOT}")

    print("\n  Пакеты:")
    for mod, pip_name in REQUIRED_PACKAGES.items():
        try:
            module = importlib.import_module(mod)
            print(f"    ✓ {pip_name:20s} {getattr(module, '__version__', '?')}")
        except Exception as exc:  # noqa: BLE001 — показываем любую причину
            print(f"    ✗ {pip_name:20s} {type(exc).__name__}: {exc}")
            problems.append(f"нет пакета {pip_name}")
    for mod, pip_name in OPTIONAL_PACKAGES.items():
        try:
            module = importlib.import_module(mod)
            print(f"    ✓ {pip_name:20s} {getattr(module, '__version__', '?')} (опционально)")
        except Exception:  # noqa: BLE001
            print(f"    – {pip_name:20s} не установлен (локальные SHAP-факторы недоступны)")

    print("\n  Артефакты модели (models/):")
    for name in MODEL_FILES:
        exists = (ROOT / "models" / name).exists()
        print(f"    {'✓' if exists else '✗'} {name}")
        if not exists:
            problems.append(f"нет models/{name}")

    print("\n  База данных:")
    try:
        stats = _db_stats()
        if stats:
            print("    ✓ data/app.db: " + ", ".join(f"{name} {value}" for name, value in stats))
        else:
            print("    – data/app.db ещё нет (создастся при запуске)")
    except Exception as exc:  # noqa: BLE001
        print(f"    ✗ не удалось прочитать БД: {type(exc).__name__}: {exc}")
        problems.append("БД не читается")

    print("\n  Порты:")
    api_health = _http_json(f"http://127.0.0.1:{api_port}/health")
    api_state = (f"запущен, модель {api_health.get('model_version')}"
                 if api_health else
                 ("порт занят другим приложением" if _port_open(api_port) else "свободен"))
    print(f"    ML-сервис :{api_port} — {api_state}")
    panel_state = ("запущена" if _http_text(f"http://127.0.0.1:{panel_port}/_stcore/health")
                   else ("порт занят другим приложением" if _port_open(panel_port) else "свободна"))
    print(f"    Панель    :{panel_port} — {panel_state}")

    print()
    if problems:
        print("Итог: есть проблемы → " + "; ".join(sorted(set(problems))))
        print("Подсказка: py -m pip install -r requirements.txt")
        return 1
    print("Итог: окружение в порядке, можно запускать: py run.py")
    return 0



# ----------------------------- запуск -----------------------------
def _parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Запуск ML-сервиса и панели оператора одной командой.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--api-port", type=int, default=8001, help="порт ML-сервиса")
    parser.add_argument("--panel-port", type=int, default=8501, help="порт панели оператора")
    parser.add_argument("--no-api", action="store_true", help="не запускать ML-сервис")
    parser.add_argument("--no-panel", action="store_true", help="не запускать панель")
    parser.add_argument("--no-browser", action="store_true", help="не открывать браузер")
    parser.add_argument("--check", action="store_true", help="только диагностика, без запуска")
    parser.add_argument("--install", action="store_true",
                        help="установить зависимости из requirements.txt")
    parser.add_argument("--reinit", action="store_true",
                        help="пересоздать БД (старая сохраняется в data/app.db.bak-*)")
    parser.add_argument("--demo", action="store_true",
                        help="демо-режим: при отсутствии БД развернуть снимок "
                             "data/snapshots/demo_start.db")
    parser.add_argument("--fresh", action="store_true",
                        help="перезалить БД из демо-снимка (старая сохраняется в data/app.db.bak-*)")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    """Поднимает API и панель, ждёт готовности, держит процессы до Ctrl+C."""
    _console()
    args = _parse_args(argv)
    _ensure_layout()
    _heading("Модуль прогнозирования отмены бронирований · гостиница «Ника»")

    if not _ensure_dependencies(args.install):
        return 1
    if args.fresh:
        if not _restore_snapshot():
            return 1
    if args.check:
        return run_check(args.api_port, args.panel_port)
    if args.no_api and args.no_panel:
        print("✗ Отключены и ML-сервис, и панель — запускать нечего.")
        print("  Примеры: py run.py --no-panel (только API), "
              "py run.py --no-api (только панель)")
        return 1
    _ensure_db(args.reinit and not args.fresh, demo=args.demo)

    api_url = f"http://127.0.0.1:{args.api_port}"
    panel_url = f"http://127.0.0.1:{args.panel_port}"
    api_version: str | None = None
    started: list[tuple[str, subprocess.Popen]] = []

    try:
        # --- ML-сервис (FastAPI) ---
        if args.no_api:
            print("• ML-сервис не запускаю (--no-api): панель будет работать, "
                  "только если API уже поднят отдельно")
        else:
            health = _http_json(f"{api_url}/health")
            if health:
                api_version = health.get("model_version")
                print(f"• ML-сервис уже запущен на :{args.api_port} "
                      f"(модель {api_version}) — использую его")
            elif _port_open(args.api_port):
                print(f"✗ Порт {args.api_port} занят другим приложением.")
                print("  Освободите порт или укажите другой: py run.py --api-port 8011")
                return 1
            else:
                print(f"• Запускаю ML-сервис на :{args.api_port} …")
                api_proc, api_log = _start_api(args.api_port)
                started.append(("ML-сервис", api_proc))
                ready = _wait_for(lambda: _http_json(f"{api_url}/health") is not None, timeout=45)
                if not ready:
                    print("✗ ML-сервис не поднялся за 45 с. Последние строки logs/api.log:")
                    _hr()
                    print(_tail(api_log))
                    return 1
                api_version = (_http_json(f"{api_url}/health") or {}).get("model_version")
                print(f"  ✓ ML-сервис готов (модель {api_version})")

        # --- панель оператора (Streamlit) ---
        if args.no_panel:
            print("• Панель не запускаю (--no-panel)")
        elif _http_text(f"{panel_url}/_stcore/health"):
            print(f"• Панель уже запущена на :{args.panel_port} — открываю её")
        elif _port_open(args.panel_port):
            print(f"✗ Порт {args.panel_port} занят другим приложением.")
            print("  Укажите другой порт: py run.py --panel-port 8511")
            return 1
        else:
            print(f"• Запускаю панель на :{args.panel_port} …")
            panel_proc, panel_log = _start_panel(args.panel_port, api_url)
            started.append(("панель", panel_proc))
            ready = _wait_for(lambda: _http_text(f"{panel_url}/_stcore/health") is not None,
                              timeout=90)
            if not ready:
                print("✗ Панель не поднялась за 90 с. Последние строки logs/panel.log:")
                _hr()
                print(_tail(panel_log))
                return 1
            print("  ✓ Панель готова")

        _banner(api_url, api_version, None if args.no_panel else panel_url)

        if not args.no_browser:
            target = panel_url if not args.no_panel else f"{api_url}/docs"
            try:
                webbrowser.open(target)
            except Exception:  # noqa: BLE001 — браузер может отсутствовать
                pass

        print("Процессы работают. Для остановки нажмите Ctrl+C.")
        while True:
            for name, proc in started:
                code = proc.poll()
                if code is not None:
                    log_path = LOGS / ("api.log" if name == "ML-сервис" else "panel.log")
                    print(f"✗ {name} завершился (код {code}). "
                          f"Последние строки {log_path.name}:")
                    _hr()
                    print(_tail(log_path))
                    _hr()
                    return 1
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\nПолучен Ctrl+C — завершаю работу.")
        return 0
    finally:
        for name, proc in reversed(started):
            _stop(proc, name)
        print("Готово. До встречи!")


if __name__ == "__main__":
    raise SystemExit(main())
