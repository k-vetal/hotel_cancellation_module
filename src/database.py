"""Работа с SQLite: схема, подключения, миграции, настройки, аутентификация.

Содержит:
 - схему БД (bookings, tasks, model_versions, model_metrics, predictions, settings);
 - миграцию старых БД (добавление недостающих колонок признаков модели);
 - настройки (пороги, тарифы, каналы, параметры генератора, симулируемое время);
 - bcrypt-аутентификацию операторов панели.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "app.db"

# Колонки признаков модели, добавленные для скоринга заявок прямо из БД
FEATURE_COLUMNS_TO_MIGRATE = {
    "hotel": "TEXT DEFAULT 'City Hotel'",
    "stays_in_weekend_nights": "INTEGER DEFAULT 0",
    "stays_in_week_nights": "INTEGER DEFAULT 1",
    "customer_type": "TEXT DEFAULT 'Transient'",
    "agent": "TEXT DEFAULT '0'",
}

# Тарифы «Ники» в рублях (слой отображения, CONTEXT.md п.2.5)
DEFAULT_TARIFFS = {
    "Стандарт 1-местный": 2100,
    "Стандарт с двуспальной кроватью": 2400,
    "Стандарт с 2 кроватями": 2400,
    "Полулюкс": 2800,
    "Люкс": 3100,
}

DEFAULT_CHANNELS = [
    "Сайт отеля", "Телефон", "Email", "101hotels", "Островок",
    "Суточно.ру", "Корпоративный клиент",
]

DEFAULT_USERS = {"admin": "admin123", "reception": "reception123"}

DEFAULTS = {
    "high_risk": "0.70",
    "medium_risk": "0.30",
    "ruble_rate": "60",            # курс-маппинг ADR(усл.ед.) -> ₽ для отображения
    "gen_interval_sec": "20",      # период фонового тика, сек
    "gen_batch": "1",              # заявок за один тик
    "gen_enabled": "1",            # фоновый генератор включен
    "sim_speed": "1800",           # 1 реальная секунда = 0.5 симулированного часа
    "sim_offset_hours": "0",       # накопленное симулированное время
    "tariffs_json": json.dumps(DEFAULT_TARIFFS, ensure_ascii=False),
    "channels_json": json.dumps(DEFAULT_CHANNELS, ensure_ascii=False),
}

SCHEMA = """
CREATE TABLE IF NOT EXISTS bookings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    booking_code TEXT UNIQUE,
    channel TEXT,
    guest_name TEXT,
    room_category TEXT,
    room_no TEXT,
    arrival_date TEXT,
    departure_date TEXT,
    nights INTEGER,
    adults INTEGER, children INTEGER, babies INTEGER,
    adr REAL, deposit_type TEXT,
    market_segment TEXT, distribution_channel TEXT,
    country TEXT, reserved_room_type TEXT,
    special_requests INTEGER, is_repeated_guest INTEGER,
    previous_cancellations INTEGER, booking_changes INTEGER,
    parking_spaces INTEGER, lead_time INTEGER,
    status TEXT CHECK(status IN ('new','confirmed','canceled','checked_in','no_show')),
    p_cancel REAL, risk_level TEXT, model_version TEXT, risk_factors TEXT,
    recommendation TEXT, admin_action TEXT, admin_followed INTEGER,
    cancel_after_hours REAL,
    created_at TEXT, updated_at TEXT, outcome_at TEXT
);
CREATE TABLE IF NOT EXISTS tasks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    booking_id INTEGER REFERENCES bookings(id),
    task_type TEXT,
    due_at TEXT, status TEXT DEFAULT 'open',
    result TEXT,
    created_at TEXT, done_at TEXT
);
CREATE TABLE IF NOT EXISTS model_versions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    version TEXT, trained_at TEXT, n_train INTEGER, n_new INTEGER,
    metrics_json TEXT, is_current INTEGER DEFAULT 0, path TEXT
);
CREATE TABLE IF NOT EXISTS model_metrics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    week TEXT,
    version TEXT,
    trained_at TEXT,
    accuracy REAL, precision REAL, recall REAL, f1 REAL, roc_auc REAL,
    n_examples INTEGER,
    is_promoted INTEGER,
    created_at TEXT
);
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    booking_id INTEGER REFERENCES bookings(id),
    p_cancel REAL, risk_level TEXT, model_version TEXT,
    risk_factors TEXT,
    created_at TEXT
);
CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY, value TEXT
);
"""


def connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _migrate(conn: sqlite3.Connection) -> None:
    """Добавляет недостающие колонки признаков в старые БД (SQLite ADD COLUMN)."""
    existing = {r["name"] for r in conn.execute("PRAGMA table_info(bookings)")}
    for column, ddl in FEATURE_COLUMNS_TO_MIGRATE.items():
        if column not in existing:
            conn.execute(f"ALTER TABLE bookings ADD COLUMN {column} {ddl}")


def _seed_settings(conn: sqlite3.Connection) -> None:
    for key, value in DEFAULTS.items():
        conn.execute("INSERT OR IGNORE INTO settings(key, value) VALUES (?, ?)", (key, value))


def _seed_users(conn: sqlite3.Connection) -> None:
    """Пароли операторов хранятся в БД только в виде bcrypt-хеша."""
    import bcrypt

    for login, password in DEFAULT_USERS.items():
        key = f"user_{login}"
        row = conn.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
        if row is None:
            hashed = bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")
            conn.execute("INSERT INTO settings(key, value) VALUES (?, ?)", (key, hashed))


def _seed_initial_metrics(conn: sqlite3.Connection) -> None:
    """Первая точка графика качества по неделям — метрики текущей модели."""
    if conn.execute("SELECT COUNT(*) c FROM model_metrics").fetchone()["c"]:
        return
    meta_path = ROOT / "models" / "model_meta.json"
    if not meta_path.exists():
        return
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return
    metrics = meta.get("metrics", {})
    trained_at = meta.get("trained_at", now_iso())
    conn.execute(
        "INSERT INTO model_metrics (week, version, trained_at, accuracy, precision, "
        "recall, f1, roc_auc, n_examples, is_promoted, created_at) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        (iso_week(trained_at), meta.get("version", "v1.0"), trained_at,
         metrics.get("accuracy"), metrics.get("precision"), metrics.get("recall"),
         metrics.get("f1"), metrics.get("roc_auc"),
         meta.get("n_train"), 1, now_iso()))


def init_db() -> None:
    with connect() as conn:
        conn.executescript(SCHEMA)
        _migrate(conn)
        _seed_settings(conn)
        _seed_users(conn)
        _seed_initial_metrics(conn)


def get_setting(conn, key: str, default: str = "") -> str:
    row = conn.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
    return row["value"] if row else default


def set_setting(conn, key: str, value: str) -> None:
    conn.execute("INSERT INTO settings(key, value) VALUES (?, ?) "
                 "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (key, str(value)))


def get_json_setting(conn, key: str, default):
    raw = get_setting(conn, key, "")
    if not raw:
        return default
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return default


def set_json_setting(conn, key: str, value) -> None:
    set_setting(conn, key, json.dumps(value, ensure_ascii=False))


def check_password(conn, login: str, password: str) -> bool:
    """Проверка пароля оператора по bcrypt-хешу из таблицы settings."""
    import bcrypt

    row = conn.execute("SELECT value FROM settings WHERE key=?", (f"user_{login}",)).fetchone()
    if row is None:
        return False
    try:
        return bcrypt.checkpw(password.encode("utf-8"), row["value"].encode("utf-8"))
    except ValueError:
        return False


# ---------- симулируемое время («проживание» заявок) ----------
def simulated_now(conn) -> datetime:
    """Текущее симулированное время = реальное UTC + накопленный сдвиг."""
    offset = float(get_setting(conn, "sim_offset_hours", "0") or 0)
    return datetime.now(timezone.utc) + timedelta(hours=offset)


def advance_sim(conn, hours: float) -> float:
    """Сдвигает симулированные часы вперёд, возвращает новый сдвиг."""
    offset = float(get_setting(conn, "sim_offset_hours", "0") or 0) + float(hours)
    set_setting(conn, "sim_offset_hours", str(round(offset, 3)))
    return offset


def iso_week(value: str | datetime) -> str:
    """ISO-неделя вида 2026-W50 (для графика качества по неделям)."""
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            value = datetime.now(timezone.utc)
    year, week, _ = value.isocalendar()
    return f"{year}-W{week:02d}"

