"""Тесты единой точки запуска (run.py): аргументы, порты, состояние БД.

Модуль загружается по пути, поэтому тесты не зависят от cwd и не запускают сервисы.
"""
import importlib.util
import socket
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
_SPEC = importlib.util.spec_from_file_location("launcher", ROOT / "run.py")
launcher = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(launcher)


def test_default_ports_and_flags():
    args = launcher._parse_args([])
    assert args.api_port == 8001
    assert args.panel_port == 8501
    assert not args.no_api and not args.no_panel and not args.check


def test_custom_ports_and_disable_flags():
    args = launcher._parse_args(["--api-port", "8011", "--panel-port", "8511",
                                 "--no-panel", "--no-browser"])
    assert args.api_port == 8011
    assert args.panel_port == 8511
    assert args.no_panel is True
    assert args.no_browser is True


def test_port_open_detects_free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        free_port = sock.getsockname()[1]
    assert launcher._port_open(free_port) is False


def test_http_helpers_return_none_on_closed_port():
    assert launcher._http_json("http://127.0.0.1:9/health", timeout=0.3) is None
    assert launcher._http_text("http://127.0.0.1:9/health", timeout=0.3) is None


def test_db_stats_labelled():
    stats = launcher._db_stats()
    if not stats:
        pytest.skip("data/app.db ещё не создана")
    names = dict(stats)
    assert names.get("заявок", 0) >= 0
    assert "размеченных исходов" in names


def test_nothing_to_run_is_error():
    """Оба флага отключения сразу — запускать нечего, код возврата 1."""
    assert launcher.main(["--no-api", "--no-panel", "--no-browser"]) == 1
