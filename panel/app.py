"""Демонстрационная панель оператора интеллектуального модуля (Streamlit).

НЕ полноценный PMS — «оболочка» апробации модуля (CONTEXT.md, п.1).
Панель общается с ML-сервисом по HTTP (FastAPI, порт 8001), а не через импорт модели.

Запуск: py run.py                        (поднимает ML-сервис и панель, открывает браузер)
        py -m streamlit run panel/app.py (если ML-сервис уже запущен отдельно)
Логин: admin / admin123.
Инструкция оператора: docs/operator_guide.md.
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests
import streamlit as st
from apscheduler.schedulers.background import BackgroundScheduler

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.database import (DEFAULTS, DEFAULT_CHANNELS, DEFAULT_TARIFFS, check_password, connect,
                          get_json_setting, get_setting, now_iso, set_json_setting,
                          set_setting, simulated_now)
from src.generator import (ROOM_CATEGORIES, advance_bookings, generate_background,
                           run_demo_scenario)
from src.scoring import prediction_history, rescore_booking, score_pending
from src.tasks import (TASK_RESULT_TITLES, TASK_RESULTS, TASK_TITLES, close_task,
                       ensure_tasks)

API = os.environ.get("NIKA_API_URL", "http://127.0.0.1:8001")  # адрес задаёт run.py (--api-port)
RISK_BADGE = {"Низкий": "🟢", "Средний": "🟡", "Высокий": "🔴"}
ROOM_CAPACITY = 50  # номерной фонд «Ники»
PAGES = ["Обзор", "Журнал заявок", "Очередь задач", "Ожидаемая загрузка",
         "Аналитика модели", "Генератор данных", "Настройки"]
ACTIVE_STATUSES = ("new", "confirmed")
LABELED_STATUSES = ("canceled", "checked_in", "no_show")
STATUS_TITLES = {  # подписи статусов для оператора (в БД — коды)
    "new": "Новая",
    "confirmed": "Подтверждена",
    "canceled": "Отменена",
    "checked_in": "Заехал",
    "no_show": "Не заехал (no-show)",
}
OUTCOME_CHOICES = ("checked_in", "canceled", "no_show")  # варианты фиксации исхода

st.set_page_config(page_title="Панель оператора · Ника", page_icon="🏨",
                   layout="wide", initial_sidebar_state="expanded")


def show_table(df: pd.DataFrame, **kwargs) -> None:
    """Таблица с нормализацией numpy-скаляров (иначе Arrow ругается на object-колонки)."""
    clean = df.copy()
    for col in clean.columns:
        if clean[col].dtype == object:
            values = [v.item() if hasattr(v, "item") else v for v in clean[col]]
            kinds = {type(v) for v in values if v is not None}
            # смешанные типы (int + str) Arrow не умеет — приводим к строке
            clean[col] = ([None if v is None else str(v) for v in values]
                          if len(kinds) > 1 else values)
    st.dataframe(clean, hide_index=True, width="stretch", **kwargs)


def api_call(path: str, method: str = "GET", payload=None, timeout: float = 10):
    """Запрос к ML-сервису; None означает «сервис недоступен или ответил не JSON»."""
    try:
        if method == "GET":
            return requests.get(f"{API}{path}", timeout=timeout).json()
        return requests.post(f"{API}{path}", json=payload or {}, timeout=timeout).json()
    except (requests.RequestException, ValueError):
        return None


def sql_count(conn, sql: str, params: tuple = ()) -> int:
    """COUNT-запрос одной строкой — для KPI-плиток."""
    row = conn.execute(sql, params).fetchone()
    return int(row[0]) if row else 0


def api_status_text(health: dict | None) -> str:
    """Единый текст статуса ML-сервиса для сайдбара и экрана входа."""
    return (f"🟢 ML-сервис доступен · модель {health.get('model_version')}"
            if health else "🔴 ML-сервис недоступен")


def fmt_due(value) -> str:
    """Срок задачи в человекочитаемом виде: ISO -> «дд.мм ЧЧ:ММ»."""
    if not value or str(value) in ("None", "nan"):
        return "—"
    try:
        return datetime.fromisoformat(str(value)).strftime("%d.%m %H:%M")
    except ValueError:
        return str(value)



# ---------- APScheduler: фоновая генерация, скоринг и «проживание» времени ----------
def _background_tick() -> None:
    """Фоновый тик планировщика: генерация заявок → скоринг → отмены по расписанию."""
    try:
        conn = connect()
        try:
            enabled = int(get_setting(conn, "gen_enabled", "1") or 1)
            interval = float(get_setting(conn, "gen_interval_sec", "20") or 20)
            batch = int(get_setting(conn, "gen_batch", "1") or 1)
            speed = float(get_setting(conn, "sim_speed", "1800") or 1800)
            if enabled and interval > 0:
                generate_background(max(1, batch))
            try:
                score_pending(conn, API, limit=20)
            except RuntimeError:
                pass  # ML-сервис недоступен — заявки доскорятся позже
            # 1 реальная секунда = speed/3600 симулированного часа
            advance_bookings(hours=interval * speed / 3600.0)
        finally:
            conn.close()
    except Exception:  # noqa: BLE001 — фоновый тик не должен ронять панель
        pass


@st.cache_resource
def _start_scheduler() -> BackgroundScheduler:
    """Процесс-глобальный планировщик (кэш ресурсов Streamlit, один на процесс)."""
    scheduler = BackgroundScheduler(daemon=True)
    scheduler.add_job(_background_tick, "interval", seconds=20, id="background_tick")
    scheduler.start()
    return scheduler


_start_scheduler()


# ---------- аутентификация (bcrypt-хеши в таблице settings) ----------
if "user" not in st.session_state:
    _, card, _ = st.columns([1, 1.3, 1])
    with card:
        st.title("🏨 Панель оператора")
        st.caption("Модуль прогнозирования отмены бронирований · гостиница «Ника», Таганрог")
        with st.form("login_form"):
            login = st.text_input("Логин", value="admin")
            pwd = st.text_input("Пароль", type="password", placeholder="admin123")
            submitted = st.form_submit_button("Войти", type="primary")
        if submitted:
            with connect() as auth_conn:
                if check_password(auth_conn, login, pwd):
                    st.session_state.user = login
                    st.rerun()
            st.error("Неверный логин или пароль")
        login_health = api_call("/health", timeout=2)
        st.caption(api_status_text(login_health))
        if not login_health:
            st.caption("Запустите `py run.py` в корне проекта — он поднимет ML-сервис "
                       "и панель одной командой.")
        st.caption("Демо-доступ: **admin / admin123** · также reception / reception123")
    st.stop()

user = st.session_state.user
health = api_call("/health", timeout=2)
with st.sidebar:
    st.markdown("### 🏨 Гостиница «Ника»")
    st.caption("Панель оператора модуля прогнозирования отмены бронирований")
    if health:
        st.success(f"ML-сервис доступен · модель {health.get('model_version')}")
    else:
        st.error("ML-сервис недоступен")
        st.caption("Запустите `py run.py` — он поднимет API и панель.")
    page = st.radio("Разделы", PAGES, key="nav_page")
    with st.expander("📖 Сценарий работы"):
        st.markdown(
            "1. **Обзор** → «🎬 Демо-сценарий» — создать заявки.\n"
            "2. «🎯 Рассчитать прогноз» — модель проставит риск отмены.\n"
            "3. «📋 Сформировать задачи» — звонки и напоминания.\n"
            "4. **Журнал заявок** — разобрать 🔴 заявки: решение и исход.\n"
            "5. **Очередь задач** — закрыть задачу результатом звонка.\n"
            "6. **Аналитика модели** → «🚀 Запустить дообучение».\n\n"
            "Подробно — `docs/operator_guide.md`.")
    st.divider()
    st.caption(f"👤 {user}")
    if st.button("Выйти", width="stretch"):
        del st.session_state.user
        st.rerun()

conn = connect()

# ---------- Обзор: сводка и быстрые действия ----------
if page == "Обзор":
    st.header("Обзор")
    st.caption("Сводка по работе модуля и быстрые действия. Показатели обновляются "
               "после каждого действия и фонового тика генератора.")

    total = sql_count(conn, "SELECT COUNT(*) FROM bookings")
    active = sql_count(conn, "SELECT COUNT(*) FROM bookings WHERE status IN (?,?)",
                       ACTIVE_STATUSES)
    high_thr = float(get_setting(conn, "high_risk", "0.70") or 0.70)
    high = sql_count(conn, "SELECT COUNT(*) FROM bookings WHERE status IN (?,?) "
                           "AND p_cancel > ?", (*ACTIVE_STATUSES, high_thr))
    open_tasks = sql_count(conn, "SELECT COUNT(*) FROM tasks WHERE status='open'")
    labeled = sql_count(conn, "SELECT COUNT(*) FROM bookings WHERE status IN (?,?,?)",
                        LABELED_STATUSES)
    risk_sum = conn.execute("SELECT COALESCE(SUM(p_cancel), 0) FROM bookings "
                            "WHERE status IN (?,?)", ACTIVE_STATUSES).fetchone()[0] or 0.0

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Активных заявок", active, help="Заявки в статусах new и confirmed")
    k2.metric("Высокий риск", high, help=f"Вероятность отмены выше порога {high_thr:.2f}")
    k3.metric("Ожидаем отмен", f"{float(risk_sum):.1f}",
              help="Сумма вероятностей отмены по активным заявкам")
    k4.metric("Открытых задач", open_tasks, help="Звонки и напоминания в очереди")
    k5.metric("Размеченных исходов", labeled, help="Заявки с исходом — обучающие примеры")

    if total == 0:
        st.info("База пуста. Начните с кнопки «Демо-сценарий» ниже — она создаст "
                "12 заявок с готовой драматургией риска.")
    elif not health:
        st.warning("ML-сервис недоступен: прогнозы, дообучение и SHAP-факторы работать "
                   "не будут. Запустите `py run.py` и обновите страницу.")

    st.divider()
    st.subheader("Быстрые действия")
    b1, b2, b3, b4 = st.columns(4)
    flash: list[str] = []

    if b1.button("🎬 Демо-сценарий (12)", width="stretch",
                 help="Волна «рисковых» OTA-заявок и пара спокойных корпоративных"):
        created = run_demo_scenario(12)
        flash.append(f"создано заявок: {created}")
    if b2.button("🎯 Рассчитать прогноз", width="stretch",
                 help="POST /predict для заявок без прогноза"):
        try:
            flash.append(f"оценено заявок: {score_pending(conn, API)}")
        except RuntimeError as exc:
            flash.append(f"ошибка скоринга: {exc}")
    if b3.button("📋 Сформировать задачи", width="stretch",
                 help="Звонки и напоминания по порогам риска"):
        flash.append(f"новых задач: {ensure_tasks(conn)}")
    if b4.button("🚀 Дообучение", width="stretch",
                 help="POST /retrain: обучение на размеченных исходах в фоне"):
        resp = api_call("/retrain", "POST", timeout=15)
        if resp and resp.get("task_id"):
            st.session_state.retrain_task = resp["task_id"]
            flash.append(f"дообучение запущено (задача {resp['task_id'][:8]}…; "
                         "статус — «Аналитика модели» → «Дообучение»)")
        else:
            flash.append("дообучение не запущено: ML-сервис недоступен")

    if flash:
        st.success("; ".join(flash))

    # Подсказка «что делать дальше» — по фактическому состоянию данных
    st.subheader("Что делать дальше")
    unscored_active = sql_count(conn, "SELECT COUNT(*) FROM bookings WHERE p_cancel IS NULL "
                                      "AND status IN (?,?)", ACTIVE_STATUSES)
    scored_active = sql_count(conn, "SELECT COUNT(*) FROM bookings WHERE p_cancel IS NOT NULL "
                                    "AND status IN (?,?)", ACTIVE_STATUSES)
    todo: list[str] = []
    if total == 0:
        todo.append("Нажмите «🎬 Демо-сценарий» — появятся заявки.")
    if unscored_active > 0:
        todo.append("Нажмите «🎯 Рассчитать прогноз» — модель проставит риск отмены "
                    f"для новых заявок (сейчас без прогноза: {unscored_active}).")
    if open_tasks == 0 and scored_active > 0:
        todo.append("Нажмите «📋 Сформировать задачи» — модуль разложит звонки "
                    "и напоминания по порогам риска.")
    if labeled < 100:
        todo.append(f"Зафиксируйте исходы в карточке заявки (**Журнал заявок** → "
                    f"«Фиксация исхода»; сейчас {labeled}; для дообучения без baseline "
                    "нужно ≥100, с baseline — ≥20).")
    if todo:
        steps = [f"**{i}.** {text}" for i, text in enumerate(todo, 1)]
    else:
        steps = ["Всё готово: заявки оценены, задачи сформированы, история исходов "
                 "накоплена — можно запускать дообучение."]
    steps.append("Подробный порядок действий — в `docs/operator_guide.md`; "
                 "краткое описание разделов — в `README.md`.")
    st.markdown("\n\n".join(steps))

    # Мини-график: сколько высокорисковых заявок приходит по каждому каналу
    chart = pd.DataFrame([dict(r) for r in conn.execute(
        "SELECT channel, p_cancel FROM bookings WHERE status IN (?,?)",
        ACTIVE_STATUSES).fetchall()])
    if not chart.empty:
        chart["Высокий риск"] = (chart["p_cancel"].fillna(0) > high_thr).astype(int)
        by_channel = (chart.groupby("channel")["Высокий риск"].sum()
                      .sort_values(ascending=False).rename("Высокий риск"))
        st.subheader("Высокорисковые заявки по каналам")
        st.bar_chart(by_channel)

# ---------- Журнал заявок ----------
elif page == "Журнал заявок":
    st.header("Журнал заявок на бронирование")
    rate = float(get_setting(conn, "ruble_rate", "60") or 60)

    top1, top2 = st.columns([2, 1])
    if top1.button("🎯 Рассчитать прогноз для новых заявок"):
        try:
            scored = score_pending(conn, API)
            top1.success(f"Скоринг выполнен: {scored} заявок")
        except RuntimeError as e:
            top1.error(str(e))
    top2.caption("Модуль вызывается по HTTP (POST /predict)")

    df = pd.DataFrame([dict(r) for r in
                       conn.execute("SELECT * FROM bookings ORDER BY id DESC").fetchall()])
    if df.empty:
        st.info("Заявок нет. Создайте их на экране «Обзор» (кнопка «Демо-сценарий») "
                "или в разделе «Генератор данных».")
        st.stop()

    # KPI по всему журналу — считаются до фильтров
    kpi_thr = float(get_setting(conn, "high_risk", "0.70") or 0.70)
    active_mask = df["status"].isin(ACTIVE_STATUSES)
    active_sum = float((df.loc[active_mask, "adr"].fillna(0)
                        * df.loc[active_mask, "nights"].fillna(0) * rate).sum())
    j1, j2, j3, j4 = st.columns(4)
    j1.metric("Всего заявок", len(df), help="Вся история заявок в базе")
    j2.metric("С прогнозом", int(df["p_cancel"].notna().sum()),
              help="Заявки, для которых модель рассчитала риск")
    j3.metric("Высокий риск", int((df.loc[active_mask, "p_cancel"].fillna(0) > kpi_thr).sum()),
              help=f"Активные заявки (new/confirmed) с вероятностью отмены выше "
                   f"{kpi_thr:.2f} — те же цифры, что на «Обзоре»")
    j4.metric("Сумма активных, ₽", f"{active_sum:.0f}",
              help="ADR × ночей × курс по заявкам в статусах new и confirmed")

    st.subheader("Фильтры")
    f1, f2, f3 = st.columns(3)
    ch = f1.multiselect("Канал", sorted(df["channel"].dropna().unique().tolist()),
                        key="f_channel", placeholder="все каналы")
    stt = f2.multiselect("Статус", sorted(df["status"].dropna().unique().tolist()),
                         default=[s for s in ACTIVE_STATUSES if s in set(df["status"])],
                         format_func=lambda s: STATUS_TITLES.get(s, s),
                         key="f_status", help="По умолчанию выбраны активные заявки")
    cats = f3.multiselect("Категория номера",
                          sorted(df["room_category"].dropna().unique().tolist()),
                          key="f_cat", placeholder="все категории")
    f4, f5, f6 = st.columns([2, 2, 1])
    risk_filter = f4.slider("Минимальный риск отмены", 0.0, 1.0, 0.0, 0.05, key="f_risk")
    query = f5.text_input("Поиск (гость или код заявки)", key="f_query")
    if f6.button("Сбросить фильтры", width="stretch", help="Вернуть выбор по умолчанию"):
        for key in ("f_channel", "f_status", "f_cat", "f_risk", "f_query"):
            st.session_state.pop(key, None)
        st.rerun()

    view = df.copy()
    if ch:
        view = view[view["channel"].isin(ch)]
    if stt:
        view = view[view["status"].isin(stt)]
    if cats:
        view = view[view["room_category"].isin(cats)]
    view = view[view["p_cancel"].fillna(0) >= risk_filter]
    if query:
        mask = (view["guest_name"].fillna("").str.contains(query, case=False)
                | view["booking_code"].fillna("").str.contains(query, case=False))
        view = view[mask]

    high_thr = float(get_setting(conn, "high_risk", "0.70") or 0.70)
    table = pd.DataFrame({
        "Код": view["booking_code"],
        "Канал": view["channel"],
        "Гость": view["guest_name"],
        "Категория": view["room_category"],
        "Заезд": view["arrival_date"],
        "Ночей": view["nights"],
        "Статус": view["status"].map(lambda s: STATUS_TITLES.get(s, s)),
        "Сумма, ₽": (view["adr"].fillna(0) * view["nights"].fillna(0) * rate).round(0),
        "Риск": [f"{RISK_BADGE.get(r, '⚪')} {p:.2f}" if pd.notna(p) else "—"
                 for r, p in zip(view["risk_level"], view["p_cancel"])],
    })
    show_table(table)
    st.download_button("⬇ Скачать выборку (CSV)", table.to_csv(index=False).encode("utf-8-sig"),
                       file_name="bookings_selection.csv", mime="text/csv",
                       help="Экспорт текущей фильтрованной выборки для отчёта")
    st.caption(f"Показано {len(table)} из {len(df)} · высокий риск в выборке: "
               f"{int((view['p_cancel'].fillna(0) > high_thr).sum())} · "
               f"курс отображения {rate:.0f} ₽ за усл. ед. ADR")

    if table.empty:
        st.stop()

    # ---------- Карточка заявки ----------
    st.divider()
    st.subheader("Карточка заявки")
    if st.session_state.get("card_flash"):
        st.success(st.session_state.pop("card_flash"))
    sel = st.selectbox("Заявка", table["Код"].tolist())
    row = df[df["booking_code"] == sel].iloc[0]
    p_val = row["p_cancel"]
    guests = int(row["adults"] or 0) + int(row["children"] or 0) + int(row["babies"] or 0)
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Вероятность отмены", f"{p_val:.2f}" if pd.notna(p_val) else "—")
    k2.metric("Уровень риска",
              f"{RISK_BADGE.get(row['risk_level'], '⚪')} {row['risk_level'] or '—'}")
    k3.metric("Сумма", f"{(row['adr'] or 0) * (row['nights'] or 0) * rate:.0f} ₽")
    k4.metric("Статус", STATUS_TITLES.get(row["status"], row["status"]))
    st.caption(f"{row['channel']} · {row['room_category']} · заезд {row['arrival_date']} — "
               f"выезд {row['departure_date']} · гостей: {guests} · "
               f"модель: {row['model_version'] or '—'}")
    if row["recommendation"]:
        st.info(f"Рекомендация модуля: {row['recommendation']}")

    act1, act2 = st.columns(2)
    if act1.button("🎯 Пересчитать риск"):
        try:
            rescore_booking(conn, API, sel)
            act1.success("Прогноз обновлён и записан в историю")
        except RuntimeError as e:
            act1.error(str(e))
    if act2.button("📋 Обновить очередь задач"):
        created = ensure_tasks(conn)
        act2.success(f"Создано задач: {created}")

    tab_local, tab_global, tab_hist = st.tabs(
        ["SHAP-вклад заявки", "Глобальная важность", "История пересчётов"])

    try:
        factors = json.loads(row["risk_factors"] or "[]")
    except json.JSONDecodeError:
        factors = []

    with tab_local:
        local = [f for f in factors if "shap_value" in f]
        if local:
            st.caption("Положительный вклад увеличивает вероятность отмены, "
                       "отрицательный — снижает.")
            show_table(pd.DataFrame(local).rename(columns={
                "feature": "признак", "shap_value": "вклад", "impact": "направление"}))
            st.bar_chart(pd.DataFrame(local).set_index("feature")["shap_value"])
        else:
            st.caption("Локальные SHAP-факторы появятся после пересчёта риска "
                       "(нужен запущенный ML-сервис).")

    with tab_global:
        info = api_call("/model/info")
        if info:
            show_table(pd.DataFrame(info.get("top_factors") or []))
        else:
            st.error("ML-сервис недоступен")

    with tab_hist:
        hist = prediction_history(conn, sel)
        if hist:
            show_table(pd.DataFrame(hist))
        else:
            st.caption("Пересчётов ещё не было.")

    with st.expander("Действия администратора (замкнутый контур)"):
        followed_mark = {1: "да", 0: "нет"}.get(row["admin_followed"], "—")
        st.caption(f"Уже зафиксировано: решение — **{row['admin_action'] or 'нет'}** · "
                   f"следовал рекомендации — **{followed_mark}**")
        action = st.selectbox("Решение", ["Подтвердить", "Запросить предоплату",
                                          "Предложить невозвратный тариф", "Отклонить"])
        followed = st.checkbox("Следовал рекомендации модуля")
        if st.button("Зафиксировать решение"):
            new_status = {"Подтвердить": "confirmed", "Отклонить": "canceled"}.get(
                action, row["status"])
            outcome_at = (now_iso() if action == "Отклонить"
                          else row["outcome_at"])  # отказ оператора = исход «отменена»
            conn.execute("UPDATE bookings SET admin_action=?, admin_followed=?, status=?, "
                         "outcome_at=?, updated_at=? WHERE booking_code=?",
                         (action, int(followed), new_status, outcome_at, now_iso(), sel))
            conn.commit()
            st.session_state.card_flash = (
                f"Решение «{action}» зафиксировано · статус заявки: "
                f"{STATUS_TITLES.get(new_status, new_status)}")
            st.rerun()

    with st.expander("Фиксация исхода (обучающий пример)"):
        outcome = st.selectbox("Исход", list(OUTCOME_CHOICES),
                               format_func=lambda s: STATUS_TITLES.get(s, s))
        if st.button("Сохранить исход"):
            conn.execute("UPDATE bookings SET status=?, outcome_at=?, updated_at=? "
                         "WHERE booking_code=?", (outcome, now_iso(), now_iso(), sel))
            conn.commit()
            st.session_state.card_flash = (
                f"Исход зафиксирован: {STATUS_TITLES.get(outcome, outcome)} — "
                "заявка стала обучающим примером.")
            st.rerun()

    with st.expander("Поля брони (признаки модели)"):
        fields = ["hotel", "lead_time", "stays_in_weekend_nights", "stays_in_week_nights",
                  "adults", "children", "babies", "country", "market_segment",
                  "distribution_channel", "deposit_type", "adr", "reserved_room_type",
                  "special_requests", "is_repeated_guest", "previous_cancellations",
                  "booking_changes", "parking_spaces", "agent", "customer_type"]
        show_table(pd.DataFrame({"признак": fields,
                                 "значение": [row.get(f) for f in fields]}))
elif page == "Очередь задач":
    st.header("Очередь задач администратора")
    st.caption("Модуль сам раскладывает активные заявки по порогам риска: высокий риск — "
               "звонок гостю, средний — письмо-напоминание за 7 дней до заезда. "
               "Результат задачи обновляет и заявку (гость подтвердил / отменил).")
    c1, c2 = st.columns([1, 2])
    if c1.button("🔁 Сформировать задачи по рискам", width="stretch",
                 help="Создаёт недостающие задачи для активных заявок с прогнозом"):
        created = ensure_tasks(conn)
        c1.success(f"Создано новых задач: {created}")
    c2.caption(f"Порог высокого риска: {get_setting(conn, 'high_risk', '0.70')} · "
               f"среднего: {get_setting(conn, 'medium_risk', '0.30')} · "
               "пороги меняются в разделе «Настройки»")

    tasks = pd.DataFrame([dict(r) for r in conn.execute(
        "SELECT t.id, b.booking_code, b.guest_name, b.channel, b.arrival_date, "
        "b.room_category, b.p_cancel, t.task_type, t.due_at, t.status, t.result "
        "FROM tasks t JOIN bookings b ON b.id = t.booking_id "
        "ORDER BY (t.status='open') DESC, t.id DESC LIMIT 300").fetchall()])
    if tasks.empty:
        st.info("Задач пока нет. Нажмите «Сформировать задачи по рискам» — очередь "
                "появится, как только у активных заявок будет прогноз.")
        st.stop()

    sim_now = simulated_now(conn)
    open_tasks = tasks[tasks["status"] == "open"].copy()
    open_tasks["overdue"] = open_tasks["due_at"].fillna("") < sim_now.isoformat(timespec="seconds")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Открытых задач", len(open_tasks))
    m2.metric("Звонков", int((open_tasks["task_type"] == "call").sum()))
    m3.metric("Напоминаний", int((open_tasks["task_type"] == "reminder").sum()))
    m4.metric("Просрочено", int(open_tasks["overdue"].sum()),
              help=f"Срок наступил до {sim_now:%d.%m.%Y %H:%M} (симулированное время)")
    sim_speed = float(get_setting(conn, "sim_speed", "1800") or 1800)
    st.caption(f"Симулированные часы стенда: **{sim_now:%d.%m.%Y %H:%M}** "
               f"(1 реальная секунда ≈ {sim_speed / 3600:.2f} симулированного часа; "
               "скорость меняется в «Настройках»). Задача считается просроченной, "
               "если её срок наступил раньше этого времени.")

    if open_tasks.empty:
        st.success("Все задачи закрыты — очередь пуста.")
    else:
        fl1, fl2 = st.columns([2, 1])
        types = fl1.multiselect("Тип задачи", sorted(open_tasks["task_type"].unique()),
                                format_func=lambda t: TASK_TITLES.get(t, t),
                                key="t_types", placeholder="все типы")
        only_overdue = fl2.toggle("Только просроченные", key="t_overdue")
        view_tasks = open_tasks
        if types:
            view_tasks = view_tasks[view_tasks["task_type"].isin(types)]
        if only_overdue:
            view_tasks = view_tasks[view_tasks["overdue"]]
        if view_tasks.empty:
            st.info("Под выбранные фильтры задач нет.")
        else:
            show = pd.DataFrame({
                "№": view_tasks["id"],
                "Заявка": view_tasks["booking_code"],
                "Гость": view_tasks["guest_name"],
                "Канал": view_tasks["channel"],
                "Заезд": view_tasks["arrival_date"],
                "Тип": view_tasks["task_type"].map(TASK_TITLES),
                "Риск": view_tasks["p_cancel"].map(
                    lambda v: f"{v:.2f}" if pd.notna(v) else "—"),
                "Срок": view_tasks["due_at"].map(fmt_due),
                "Статус срока": view_tasks["overdue"].map({True: "⚠ просрочено", False: ""}),
            })
            show_table(show)

        st.subheader("Закрыть задачу")
        choices = [f"#{int(r['id'])} · {r['booking_code']} · {r['guest_name']} · "
                   f"{TASK_TITLES.get(r['task_type'], r['task_type'])}"
                   for _, r in open_tasks.iterrows()]
        choice = st.selectbox("Задача", choices)
        task_id = int(choice.split("·")[0].strip().lstrip("#"))
        result = st.radio("Результат", list(TASK_RESULTS), horizontal=True,
                          format_func=lambda r: TASK_RESULT_TITLES.get(r, r),
                          help="«Гость отменил бронь» переведёт заявку в статус "
                               "«Отменена» и закроет её остальные задачи; «Гость подтвердил "
                               "бронь» подтвердит новую заявку.")
        if st.button("Закрыть задачу"):
            close_task(conn, task_id, result)
            st.rerun()

    with st.expander("История закрытых задач"):
        closed = tasks[tasks["status"] == "done"]
        if closed.empty:
            st.caption("Пока пусто")
        else:
            show_table(pd.DataFrame({
                "№": closed["id"],
                "Заявка": closed["booking_code"],
                "Гость": closed["guest_name"],
                "Тип": closed["task_type"].map(lambda t: TASK_TITLES.get(t, t)),
                "Результат": closed["result"].map(
                    lambda r: TASK_RESULT_TITLES.get(r, r)),
                "Срок": closed["due_at"].map(fmt_due),
            }))

elif page == "Ожидаемая загрузка":
    st.header("Ожидаемая загрузка и решение о сверхпродаже")
    st.caption("Ожидаемая загрузка = подтверждённые заявки + заявки в статусе new, "
               "взвешенные по вероятности заезда (1 − p_cancel). "
               f"Номерной фонд «Ники»: {ROOM_CAPACITY} номеров.")
    with st.expander("Как читать таблицу"):
        st.markdown(
            "- **Подтверждено** — заявки, которые администратор уже подтвердил.\n"
            "- **Ожидается** — сумма вероятностей заезда: подтверждённые + new × (1 − риск).\n"
            "- **Свободно** — остаток номерного фонда на дату; отрицательное значение "
            "означает вероятный дефицит и повод продавать больше (сверхпродажа).\n"
            "- **Заявки без прогноза** считаются с вероятностью заезда 50 % — "
            "нажмите «Рассчитать прогноз», чтобы уточнить расчёт.")
    rows = conn.execute(
        "SELECT arrival_date, p_cancel, status FROM bookings "
        "WHERE status IN ('new','confirmed') ORDER BY arrival_date").fetchall()
    data = pd.DataFrame([dict(r) for r in rows])
    if data.empty:
        st.info("Нет активных заявок для расчёта.")
        st.stop()

    unscored = int(data["p_cancel"].isna().sum())
    if unscored:
        st.warning(f"Без прогноза: {unscored} активных заявок — для них принято "
                   "нейтральное значение риска 0.5. Нажмите «Рассчитать прогноз» "
                   "(«Обзор» или «Журнал заявок»), чтобы уточнить расчёт.")
    data["p"] = data["p_cancel"].fillna(0.5).clip(0, 1)
    data["confirmed"] = (data["status"] == "confirmed").astype(float)
    data["expected"] = data["confirmed"] + (1 - data["confirmed"]) * (1 - data["p"])
    pivot = (data.groupby("arrival_date")
             .agg(Заявок=("expected", "size"), Подтверждено=("confirmed", "sum"),
                  Ожидается=("expected", "sum"))
             .reset_index())
    pivot["Ожидается"] = pivot["Ожидается"].round(1)
    pivot["Свободно"] = (ROOM_CAPACITY - pivot["Ожидается"]).round(1)
    pivot["Рекомендация"] = [
        f"можно продать ещё {int(-s)}" if s < 0 else "сверхпродажа не нужна"
        for s in pivot["Свободно"]]
    pivot = pivot.rename(columns={"arrival_date": "Дата заезда"})
    peak = float(pivot["Ожидается"].max())
    deficit_days = int((pivot["Свободно"] < 0).sum())
    o1, o2, o3 = st.columns(3)
    o1.metric("Дат в прогнозе", len(pivot))
    o2.metric("Пик ожидаемой загрузки", f"{peak:.0f} / {ROOM_CAPACITY}",
              help="Максимум по датам — сравните с номерным фондом")
    o3.metric("Дат с дефицитом", deficit_days,
              help="Ожидаемая загрузка выше номерного фонда — кандидаты на сверхпродажу")
    show_table(pivot)
    st.bar_chart(pivot.set_index("Дата заезда")[["Подтверждено", "Ожидается"]])

    over = pivot[pivot["Свободно"] < 0]
    if not over.empty:
        st.warning("Дефицит номеров на даты: " + ", ".join(over["Дата заезда"]))
    else:
        st.success("Дефицита номеров не ожидается — сверхпродажа не требуется.")
elif page == "Аналитика модели":
    st.header("Аналитика качества модели")
    st.caption("Метрики активной версии, петля обратной связи и дообучение на накопленных "
               "исходах. Новая версия принимается только при росте ROC-AUC.")

    info = api_call("/model/info")
    meta = (info or {}).get("meta") or {}
    metrics = meta.get("metrics") or {}

    tab_quality, tab_retrain, tab_versions = st.tabs(
        ["Метрики и качество", "Дообучение", "Версии модели"])

    with tab_quality:
        if info:
            a1, a2, a3, a4 = st.columns(4)
            a1.metric("Активная версия", meta.get("version", "—"))
            a2.metric("ROC-AUC", f"{metrics.get('roc_auc') or 0:.3f}",
                      help="Площадь под ROC-кривой: 0.5 — угадывание, 1.0 — идеал")
            a3.metric("F1", f"{metrics.get('f1') or 0:.3f}",
                      help="Баланс точности и полноты")
            a4.metric("Recall", f"{metrics.get('recall') or 0:.3f}",
                      help="Доля найденных отмен — приоритетная бизнес-метрика")
            st.caption(f"Обучена: {meta.get('trained_at', '—')} · "
                       f"артефакты: {meta.get('artifacts_dir', '—')}")
            top = info.get("top_factors") or []
            if top:
                st.subheader("Топ-факторы (глобальная важность)")
                show_table(pd.DataFrame(top))
        else:
            st.warning("ML-сервис недоступен — метрики активной версии из API недоступны. "
                       "Запустите `py run.py` и обновите страницу.")

        st.subheader("Петля обратной связи")
        st.caption("Счётчики показывают, как решения администратора превращаются "
                   "в обучающие примеры и бизнес-эффект.")
        labeled = sql_count(conn, "SELECT COUNT(*) FROM bookings WHERE status IN (?,?,?)",
                            LABELED_STATUSES)
        total = sql_count(conn, "SELECT COUNT(*) FROM bookings")
        fb_thr = float(get_setting(conn, "high_risk", "0.70") or 0.70)
        followed = sql_count(conn, "SELECT COUNT(*) FROM bookings WHERE admin_followed=1")
        saved = sql_count(conn, "SELECT COUNT(*) FROM bookings WHERE admin_followed=1 "
                                "AND status='checked_in' AND p_cancel > ?", (fb_thr,))
        b1, b2, b3, b4 = st.columns(4)
        b1.metric("Всего заявок", total)
        b2.metric("Размеченных исходов", labeled,
                  help="Заявки с исходом canceled / checked_in / no_show — "
                       "обучающие примеры для дообучения")
        b3.metric("Решений по рекомендации", followed,
                  help="Сколько раз оператор отметил «Следовал рекомендации модуля»")
        b4.metric("Сохранено высокорисковых", saved,
                  help=f"Заявки с риском выше {fb_thr:.2f}, где оператор следовал "
                       "рекомендации и гость заехал (бизнес-эффект модуля)")

        st.subheader("Качество по неделям дообучения")
        mdf = pd.DataFrame([dict(r) for r in conn.execute(
            "SELECT week, version, trained_at, accuracy, precision, recall, f1, roc_auc, "
            "n_examples, is_promoted FROM model_metrics ORDER BY trained_at").fetchall()])
        if mdf.empty:
            st.caption("Точек ещё нет — запустите дообучение: метрики пишутся при каждом прогоне.")
        else:
            st.line_chart(mdf.set_index("week")[["roc_auc", "f1", "recall"]])
            show_table(mdf)

    with tab_retrain:
        st.caption("Дообучение идёт в фоне ML-сервиса: модель учится на размеченных исходах "
                   "в смеси с baseline и принимается только при росте ROC-AUC.")
        labeled_now = sql_count(conn, "SELECT COUNT(*) FROM bookings WHERE status IN (?,?,?)",
                                LABELED_STATUSES)
        st.info(f"Размеченных исходов: **{labeled_now}**. Требования: ≥20 примеров при "
                "наличии baseline-датасета, ≥100 без него; минимум 3 примера каждого класса.")
        c1, c2 = st.columns(2)
        if c1.button("🚀 Запустить дообучение", width="stretch",
                     help="POST /retrain — обучение в фоне, прогресс в статусе задачи"):
            resp = api_call("/retrain", "POST", timeout=15)
            if resp and resp.get("task_id"):
                st.session_state.retrain_task = resp["task_id"]
                st.info(f"Задача {resp['task_id'][:8]}… запущена в фоне")
            else:
                st.error("Не удалось запустить: ML-сервис недоступен")
        if c2.button("♻ Перечитать активную модель", width="stretch",
                     help="POST /model/reload — подхватить актуальные артефакты из models/"):
            resp = api_call("/model/reload", "POST", timeout=15)
            if resp:
                st.success(f"Активная версия: {resp.get('model_version')}")
            else:
                st.error("ML-сервис недоступен")

        task_id = st.session_state.get("retrain_task")
        if task_id:
            status = api_call(f"/retrain/{task_id}") or {}
            state = status.get("status")
            if state == "running":
                st.info("Дообучение выполняется…")
            elif state in ("promoted", "rejected"):
                new_auc = (status.get("metrics") or {}).get("roc_auc")
                old_auc = status.get("previous_roc_auc")
                if state == "promoted":
                    st.success(f"Версия {status.get('version')} принята "
                               f"(новых примеров: {status.get('n_new')})")
                else:
                    st.warning(f"Версия {status.get('version')} сохранена, но не принята: "
                               "ROC-AUC не выросла относительно активной версии")
                if new_auc is not None:
                    delta = None if old_auc is None else round(new_auc - float(old_auc), 4)
                    st.metric("ROC-AUC после дообучения", f"{new_auc:.4f}", delta=delta)
            elif state == "skipped":
                st.info(f"Дообучение не требуется: {status.get('reason')}")
            elif state == "error":
                st.error(f"Ошибка дообучения: {status.get('error')}")
            if st.button("Проверить статус", width="stretch"):
                st.rerun()

    with tab_versions:
        st.caption("История дообучений: принятая версия становится активной, отклонённая "
                   "остаётся в архиве вместе со своими метриками.")
        vdf = pd.DataFrame([dict(r) for r in conn.execute(
            "SELECT version, trained_at, n_train, n_new, is_current, path "
            "FROM model_versions ORDER BY id DESC").fetchall()])
        if vdf.empty:
            st.caption("Дообучений ещё не было (активная версия — базовая v1.0 в models/).")
        else:
            mv = pd.DataFrame([dict(r) for r in conn.execute(
                "SELECT version, is_promoted, roc_auc FROM model_metrics "
                "ORDER BY id").fetchall()])
            if not mv.empty:
                latest = mv.drop_duplicates("version", keep="last").set_index("version")
                vdf["ROC-AUC"] = vdf["version"].map(latest["roc_auc"]).round(3)
                vdf["Принята"] = vdf["version"].map(latest["is_promoted"]).map(
                    {1: "да", 0: "нет (архив)"})
            vdf["Активна"] = vdf["is_current"].map({1: "да", 0: ""})
            show_table(vdf.drop(columns=["is_current"]))
elif page == "Генератор данных":
    st.header("Генератор синтетических заявок")
    sim_speed = float(get_setting(conn, "sim_speed", "1800") or 1800)
    st.caption("Признаки генерируются в шкале датасета Hotel Booking Demand; "
               "рублёвый слой — только отображение (ADR × курс). Демо-стенд живёт "
               "в ускоренном времени: 1 реальная секунда ≈ "
               f"{sim_speed / 3600:.2f} симулированного часа "
               "(скорость меняется в «Настройках»).")
    offset = float(get_setting(conn, "sim_offset_hours", "0") or 0)
    g1, g2, g3 = st.columns(3)
    g1.metric("Симулированные дата/время", f"{simulated_now(conn):%d.%m.%Y %H:%M}")
    g2.metric("Сдвиг от реального времени", f"{offset:.0f} ч")
    g3.metric("Заявок в базе", sql_count(conn, "SELECT COUNT(*) FROM bookings"))

    st.subheader("Ручные действия")
    col1, col2, col3 = st.columns(3)
    actions: list[str] = []
    if col1.button("＋ 1 заявка", width="stretch",
                   help="Одна случайная заявка по распределениям датасета"):
        created = generate_background(1)
        actions.append(f"создано заявок: {created}")
    if col2.button("🎬 Демо-сценарий (12)", width="stretch",
                   help="Волна «красных» OTA-заявок и пара спокойных корпоративных"):
        created = run_demo_scenario(12)
        actions.append(f"создано заявок демо-сценария: {created}")
    if col3.button("⏭ Прожить 1 сутки", width="stretch",
                   help="Сдвигает симулированные часы и исполняет запланированные отмены"):
        cancelled = advance_bookings(24)
        actions.append(f"время сдвинуто на 24 ч, отмен: {cancelled}")
    if st.button("⏭⏭ Прожить неделю (168 ч)", width="stretch",
                 help="Ускоренная прокрутка недели: копятся и отмены, и заселения"):
        cancelled = advance_bookings(168)
        actions.append(f"время сдвинуто на 168 ч, отмен: {cancelled}")

    if actions:
        try:
            actions.append(f"оценено заявок: {score_pending(conn, API)}")
        except RuntimeError:
            actions.append("ML-сервис недоступен — риск не рассчитан")
        st.success("; ".join(actions))

    st.divider()
    st.subheader("Фоновая генерация")
    st.caption(f"Поток добавляет заявки каждые "
               f"{get_setting(conn, 'gen_interval_sec', '20')} с и сразу оценивает их "
               "моделью — журнал наполняется сам.")
    gen_enabled = bool(int(get_setting(conn, "gen_enabled", "1") or 1))
    enabled = st.toggle("Фоновый поток включён", value=gen_enabled,
                        help="Отключите, если нужен полностью ручной сценарий демонстрации")
    if enabled != gen_enabled:
        set_setting(conn, "gen_enabled", "1" if enabled else "0")
        conn.commit()  # без commit переключатель не сохранится
        st.success("Режим фоновой генерации обновлён")

elif page == "Настройки":
    st.header("Параметры модуля")
    st.caption("Пороги риска управляют бейджами в журнале и очередью задач; курс нужен "
               "только для отображения сумм в рублях (в модель идут условные единицы ADR).")

    def _clamp(value: float, lo: float, hi: float) -> float:
        """Значение в границах виджета (защита от рассинхрона настроек и формы)."""
        return max(lo, min(hi, value))

    with st.form("settings_form"):
        st.subheader("Пороги риска и деньги")
        s1, s2, s3 = st.columns(3)
        high = s1.slider("Порог высокого риска", 0.50, 0.95,
                         _clamp(float(get_setting(conn, "high_risk", "0.70")), 0.50, 0.95),
                         0.01, help="выше порога — 🔴 высокий риск и звонок гостю")
        med = s2.slider("Порог среднего риска", 0.10, 0.60,
                        _clamp(float(get_setting(conn, "medium_risk", "0.30")), 0.10, 0.60),
                        0.01, help="между порогами — 🟡 средний риск и напоминание")
        rate = s3.number_input(
            "Курс отображения, ₽ за 1 усл. ед. ADR", min_value=1.0,
            value=float(get_setting(conn, "ruble_rate", "60")), step=1.0,
            help="Сумма в журнале = ADR × ночей × курс; в модель курс не попадает")

        st.subheader("Тарифы, ₽ за ночь")
        saved_tariffs = get_json_setting(conn, "tariffs_json", DEFAULT_TARIFFS)
        tariff_cols = st.columns(len(ROOM_CATEGORIES))
        tariffs = {}
        for i, cat in enumerate(ROOM_CATEGORIES):
            tariffs[cat] = tariff_cols[i].number_input(
                cat, min_value=500,
                value=int(float(saved_tariffs.get(cat, DEFAULT_TARIFFS.get(cat, 2400)))),
                step=100)

        channels = st.multiselect(
            "Активные каналы продаж", DEFAULT_CHANNELS,
            default=get_json_setting(conn, "channels_json", DEFAULT_CHANNELS),
            help="Список каналов, из которых генератор берёт новые заявки")

        st.subheader("Генератор и время")
        g1, g2, g3 = st.columns(3)
        interval = g1.number_input(
            "Интервал генерации, с", 5, 300,
            int(_clamp(float(get_setting(conn, "gen_interval_sec", "20")), 5, 300)),
            help="Как часто фоновый поток добавляет заявки")
        batch = g2.number_input(
            "Заявок за тик", 1, 10,
            int(_clamp(float(get_setting(conn, "gen_batch", "1")), 1, 10)),
            help="Сколько заявок создаётся за один тик планировщика")
        speed = g3.number_input(
            "Скорость времени, ×реального", 60, 86400,
            int(_clamp(float(get_setting(conn, "sim_speed", "1800")), 60, 86400)), step=60,
            help="1800 = один simulated-час за 2 реальные секунды")

        save = st.form_submit_button("Сохранить настройки", type="primary")
        reset = st.form_submit_button("Сбросить к значениям по умолчанию")
        if reset:
            defaults = {k: v for k, v in DEFAULTS.items()
                        if k not in ("sim_offset_hours", "gen_enabled")}
            for key, value in defaults.items():
                set_setting(conn, key, value)
            conn.commit()
            st.warning("Пороги, курс, тарифы, каналы и параметры генератора возвращены "
                       "к значениям по умолчанию.")
            st.rerun()
        if save:
            if med >= high:
                st.error("Порог среднего риска должен быть строго меньше порога высокого "
                         "риска — настройки не сохранены. Разведите пороги и повторите.")
            else:
                set_setting(conn, "high_risk", f"{high:.2f}")
                set_setting(conn, "medium_risk", f"{med:.2f}")
                set_setting(conn, "ruble_rate", f"{rate:.1f}")
                set_setting(conn, "gen_interval_sec", str(int(interval)))
                set_setting(conn, "gen_batch", str(int(batch)))
                set_setting(conn, "sim_speed", str(int(speed)))
                set_json_setting(conn, "tariffs_json", tariffs)
                set_json_setting(conn, "channels_json", channels or DEFAULT_CHANNELS)
                conn.commit()  # без commit изменения откатятся при conn.close()
                st.success("Настройки сохранены: применяются к новым заявкам, задачам "
                           "и отображению сумм.")

conn.close()





