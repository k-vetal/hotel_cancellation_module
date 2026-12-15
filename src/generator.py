"""Генератор синтетических заявок, калиброванный под датасет Hotel Booking Demand.

Важно: признаки генерируются В ШКАЛЕ ДАТАСЕТА (ADR 0–540 усл. ед., country=PRT),
не в рублях «Ники». Рублевые тарифы — только слой отображения: базовый ADR категории
рассчитывается как тариф(₽) / settings.ruble_rate (CONTEXT.md, п.2.5).
"""
from __future__ import annotations

import math
import random
from datetime import datetime, timedelta, timezone

from src.database import (DEFAULT_CHANNELS, DEFAULT_TARIFFS, advance_sim, connect,
                          get_json_setting, get_setting, now_iso, simulated_now)


CHANNELS = [
    # (channel, market_segment, distribution_channel, deposit_type, вес)
    ("Сайт отеля",  "Direct",        "Direct",    "Non Refund", 0.12),
    ("Телефон",     "Direct",        "Direct",    "No Deposit", 0.08),
    ("Email",       "Direct",        "Direct",    "No Deposit", 0.06),
    ("101hotels",   "Online TA",     "TA/TO",     "No Deposit", 0.18),
    ("Островок",    "Online TA",     "TA/TO",     "No Deposit", 0.30),
    ("Суточно.ру",  "Online TA",     "TA/TO",     "Non Refund", 0.14),
    ("Корпоративный клиент", "Corporate", "Corporate", "No Deposit", 0.12),
]

ROOM_CATEGORIES = {  # категория «Ники» -> (reserved_room_type, кол-во номеров, базовый тариф усл.ед.)
    "Стандарт 1-местный":               ("A", 12, 35),
    "Стандарт с двуспальной кроватью":  ("B", 10, 40),
    "Стандарт с 2 кроватями":           ("C", 12, 40),
    "Полулюкс":                         ("D", 8, 48),
    "Люкс":                             ("E", 8, 52),
}

NAMES = ["Иванов И. И.", "Петров П. П.", "Смирнова А. С.", "Кузнецов Д. В.",
         "Волкова Е. А.", "Соколов Н. Н.", "Попова М. И.", "Лебедев А. А."]


def _base_rates(conn) -> dict[str, float]:
    """Базовый ADR категории в шкале датасета: тариф(₽) / ruble_rate."""
    ruble_rate = float(get_setting(conn, "ruble_rate", "60") or 60)
    tariffs = get_json_setting(conn, "tariffs_json", DEFAULT_TARIFFS)
    return {cat: float(tariffs.get(cat, DEFAULT_TARIFFS.get(cat, 2400))) / max(1.0, ruble_rate)
            for cat in ROOM_CATEGORIES}


def _enabled_channels(conn) -> list:
    """Каналы, включённые администратором в настройках (по умолчанию — все)."""
    names = set(get_json_setting(conn, "channels_json", DEFAULT_CHANNELS))
    active = [c for c in CHANNELS if c[0] in names]
    return active or CHANNELS


def _pick(rng: random.Random, pairs):
    r, acc = rng.random(), 0.0
    total = sum(p[4] for p in pairs)
    for item in pairs:
        acc += item[4] / total
        if r <= acc:
            return item
    return pairs[-1]


def true_cancel_probability(b: dict) -> float:
    """«Истинная» вероятность отмены, согласована с закономерностями датасета."""
    if b["deposit_type"] == "Non Refund":
        return 0.90  # групповые/корпоративные брони в датасете отменяются ~99%
    z = (-1.6
         + 2.2 * min(b["lead_time"], 300) / 300
         - 0.9 * b["total_of_special_requests"]
         + 1.1 * int(b["previous_cancellations"] > 0)
         - 0.8 * b["is_repeated_guest"])
    return 1 / (1 + math.exp(-z))


def gen_booking(rng: random.Random, corporate: bool = False,
                base_rates: dict[str, float] | None = None,
                channels: list | None = None) -> tuple[dict, int]:
    """Генерирует одну заявку + «истинную» метку отмены (0/1)."""
    if base_rates is None:
        with connect() as conn:
            base_rates = _base_rates(conn)
    channel, seg, dist, dep, _ = _pick(rng, channels or CHANNELS)
    if corporate:
        seg, dist, dep, channel = "Corporate", "Corporate", "No Deposit", "Корпоративный клиент"
        lead_time = rng.randint(1, 3)
    else:
        lead_time = int(min(400, max(0, rng.lognormvariate(3.4, 1.2))))

    room_cat = rng.choice(list(ROOM_CATEGORIES))
    rtype, _, fallback_rate = ROOM_CATEGORIES[room_cat]
    base_rate = base_rates.get(room_cat, fallback_rate)
    nights_wknd = rng.randint(0, 2)
    nights_wk = max(1, rng.randint(1, 6)) if lead_time < 30 else rng.randint(2, 9)
    adr = max(0.0, min(540.0, rng.lognormvariate(math.log(base_rate), 0.25)))

    adults = 1 if room_cat == "Стандарт 1-местный" else rng.choice([1, 2, 2])
    children = 1 if rng.random() < 0.12 else 0
    babies = 1 if rng.random() < 0.03 else 0
    special = sum(1 for _ in range(5) if rng.random() < 0.12)
    repeated = int(rng.random() < 0.03)
    prev_cancel = 0
    if repeated and rng.random() < 0.4:
        prev_cancel = rng.randint(1, 5)
    elif rng.random() < 0.06:
        prev_cancel = rng.randint(1, 3)
    changes = 0 if rng.random() < 0.75 else rng.randint(1, 5)
    parking = int(rng.random() < 0.05)

    b = {
        "hotel": "Resort Hotel",
        "lead_time": lead_time,
        "stays_in_weekend_nights": nights_wknd,
        "stays_in_week_nights": nights_wk,
        "adults": adults, "children": children, "babies": babies,
        "country": "PRT",
        "market_segment": seg, "distribution_channel": dist,
        "deposit_type": dep, "adr": round(adr, 2),
        "reserved_room_type": rtype,
        "total_of_special_requests": special,
        "is_repeated_guest": repeated,
        "previous_cancellations": prev_cancel,
        "booking_changes": changes,
        "required_car_parking_spaces": parking,
        "agent": rng.choice(["9.0", "240.0", "250.0", "0"]),
        "customer_type": "Transient-Party" if children else "Transient",
        # служебные поля панели (НЕ признаки модели):
        "channel": channel,
        "room_category": room_cat,
        "guest_name": rng.choice(NAMES),
    }
    p = true_cancel_probability(b)
    label = int(rng.random() < p)
    # «проживание»: отмена запланирована за 2–7 суток до заезда (в симулированных часах)
    b["_cancel_after_hours"] = None
    if label == 1:
        b["_cancel_after_hours"] = max(0.5, (b["lead_time"] - rng.uniform(2, 7)) * 24)
    return b, label


def insert_booking(conn, b: dict, true_label: int) -> str:
    """Сохраняет заявку со статусом new; для будущей отмены планирует срок."""
    arrival = datetime.now() + timedelta(days=max(0, b["lead_time"]))
    departure = arrival + timedelta(days=b["stays_in_weekend_nights"] + b["stays_in_week_nights"])
    code = f"SYN-{conn.execute('SELECT COUNT(*) FROM bookings').fetchone()[0] + 1:05d}"
    conn.execute(
        """INSERT INTO bookings (booking_code, hotel, channel, guest_name, room_category,
             arrival_date, departure_date, nights,
             stays_in_weekend_nights, stays_in_week_nights,
             adults, children, babies,
             adr, deposit_type, market_segment, distribution_channel, country,
             reserved_room_type, special_requests, is_repeated_guest,
             previous_cancellations, booking_changes, parking_spaces, lead_time,
             customer_type, agent,
             status, cancel_after_hours, created_at, updated_at)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (code, b["hotel"], b["channel"], b["guest_name"], b["room_category"],
         arrival.strftime("%Y-%m-%d"), departure.strftime("%Y-%m-%d"),
         b["stays_in_weekend_nights"] + b["stays_in_week_nights"],
         b["stays_in_weekend_nights"], b["stays_in_week_nights"],
         b["adults"], b["children"], b["babies"],
         b["adr"], b["deposit_type"], b["market_segment"], b["distribution_channel"],
         b["country"], b["reserved_room_type"], b["total_of_special_requests"],
         b["is_repeated_guest"], b["previous_cancellations"], b["booking_changes"],
         b["required_car_parking_spaces"], b["lead_time"],
         b["customer_type"], b["agent"],
         "new", b.get("_cancel_after_hours"), now_iso(), now_iso()))
    conn.commit()
    return code


def generate_background(n: int = 1) -> int:
    """Фоновый поток: n новых заявок за вызов. Возвращает число созданных."""
    rng = random.Random()
    with connect() as conn:
        rates = _base_rates(conn)
        channels = _enabled_channels(conn)
        for _ in range(n):
            b, label = gen_booking(rng, base_rates=rates, channels=channels)
            insert_booking(conn, b, label)
    return n


def run_demo_scenario(n: int = 12) -> int:
    """Кнопка «Демо-сценарий»: волна высокорисковых OTA-заявок + пара корпоративных."""
    rng = random.Random()
    with connect() as conn:
        rates = _base_rates(conn)
        channels = _enabled_channels(conn)
        ota = [c for c in channels if c[1] in ("Online TA", "Offline TA/TO")] or channels
        for i in range(n):
            corporate = i >= n - 2  # последние 2 — «зеленые» корпоративные на завтра
            if corporate:
                b, label = gen_booking(rng, corporate=True, base_rates=rates, channels=channels)
                b["lead_time"] = 1
                b["_cancel_after_hours"] = None
            else:
                # драматургия: OTA, длинный lead_time, без предоплаты -> «красные»
                b, _ = gen_booking(rng, base_rates=rates, channels=ota)
                b["lead_time"] = rng.randint(90, 240)
                if b["deposit_type"] != "Non Refund":
                    b["deposit_type"] = "No Deposit"
                b["total_of_special_requests"] = 0
                # драматургия сценария: большинство «красных» OTA-заявок действительно отменяется
                label = int(rng.random() < max(0.65, true_cancel_probability(b)))
                # для наглядности демо отмена «созревает» в первые 1–10 симулированных суток
                b["_cancel_after_hours"] = (rng.uniform(24, 240) if label == 1 else None)
            insert_booking(conn, b, label)
    return n


def advance_bookings(hours: float | None = None) -> int:
    """«Проживание» времени: двигает симулированные часы и исполняет отмены.

    hours задан  — сдвинуть симулированные часы на указанное число часов (кнопка
                   «прожить сутки» / фоновый тик планировщика);
    hours=None   — только исполнить уже наступившие отмены.
    Возвращает число отменённых заявок.
    """
    with connect() as conn:
        if hours:
            advance_sim(conn, hours)
        now_sim = simulated_now(conn)
        rows = conn.execute(
            "SELECT id, cancel_after_hours, created_at FROM bookings "
            "WHERE status IN ('new','confirmed') AND cancel_after_hours IS NOT NULL"
        ).fetchall()
        cancelled = 0
        for r in rows:
            created = datetime.fromisoformat(r["created_at"])
            if created.tzinfo is None:
                created = created.replace(tzinfo=timezone.utc)
            elapsed = (now_sim - created).total_seconds() / 3600
            if elapsed >= float(r["cancel_after_hours"] or 0):
                conn.execute("UPDATE bookings SET status='canceled', outcome_at=?, updated_at=? "
                             "WHERE id=?", (now_iso(), now_iso(), r["id"]))
                # гость отменил сам — открытые задачи по заявке больше не актуальны
                conn.execute("UPDATE tasks SET status='done', result='canceled', done_at=? "
                             "WHERE booking_id=? AND status='open'", (now_iso(), r["id"]))
                cancelled += 1
        conn.commit()
        return cancelled

