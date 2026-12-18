# Техническое описание программного комплекса

**Тема ВКР:** «Разработка интеллектуального модуля прогнозирования отмены бронирований
в гостиничном бизнесе» (ЮФУ, 09.03.01 «Информатика и вычислительная техника»,
профиль «Технологии искусственного интеллекта»).

Документ описывает структуру, проектирование, реализацию и тестирование программного
комплекса: интеллектуального модуля прогнозирования (XGBoost), REST-сервиса (FastAPI),
демонстрационной панели оператора (Streamlit), генератора синтетических заявок и
контура дообучения на накопленных исходах. Диаграммы выполнены в едином стиле
(см. [`diagrams/STYLE.md`](diagrams/STYLE.md)), исходники — в `docs/diagrams/*.mmd`,
отрендеренные копии — в `docs/diagrams/rendered/*.svg`.

Краткое описание проекта и быстрый старт — в [`README.md`](../README.md), реестр
зафиксированных решений — в [`CONTEXT.md`](../CONTEXT.md), инструкция пользователя —
в [`operator_guide.md`](operator_guide.md), сценарий защиты — в
[`defense_5min.md`](defense_5min.md).

---

## 1. Назначение и цели

**Объект:** процесс работы службы бронирования гостиницы «Ника» (Таганрог; 50 номеров,
5 категорий, тарифы 2100–3100 ₽/ночь).

**Предмет:** методы машинного обучения для прогнозирования вероятности отмены
бронирования и организация замкнутой обратной связи «прогноз → действие → исход →
дообучение».

**Цель комплекса** — снизить потери от отмен бронирований за счёт раннего выявления
рисковых заявок, обоснованных рекомендаций администратору и адаптации модели к
фактическим исходам конкретного отеля.

**Решаемые задачи:**

1. Прогноз вероятности отмены (`p_cancel`, 0…1) и уровня риска («Низкий» / «Средний» /
   «Высокий») для новых заявок и при пересчёте по запросу.
2. Объяснение прогноза: локальные SHAP-факторы для одной заявки и глобальная важность
   признаков модели.
3. Формирование рекомендаций администратору и очереди задач (звонок гостю,
   письмо-напоминание) по порогам риска.
4. Оценка ожидаемой загрузки с учётом вероятности заезда (`1 − p_cancel`) и поддержка
   решения о сверхпродаже.
5. Замкнутая петля: фиксация решения и исхода заявки → дообучение на размеченных
   исходах отеля в смеси с baseline-датасетом → автоматическая приёмка новой версии
   только при росте ROC-AUC.
6. Демонстрационный стенд: генератор синтетических заявок в шкале датасета и
   ускоренное симулированное время.

**Границы:** панель оператора — демонстрационная оболочка апробации модуля, а не
полноценная PMS. Модуль отделён от панели и готов к интеграции в произвольную PMS
через HTTP.

---

## 2. Общая архитектура

### 2.1. Компоненты и связи

Комплекс состоит из трёх взаимодействующих частей, разворачиваемых на одной рабочей
станции (для стенда достаточно одной машины):

- **Панель оператора** (`panel/app.py`, Streamlit, порт 8501) — интерфейс оператора,
  работает с БД через `src/database.py` и вызывает ML-сервис только по HTTP;
- **ML-сервис** (`app/main.py`, FastAPI/Uvicorn, порт 8001) — REST-обёртка над
  `CancellationPredictor` (`src/predictor.py`) и задачей дообучения `src/retrain.py`;
- **Хранилища:** база SQLite `data/app.db`, артефакты моделей `models/`
  (`v1.0`, `v{n}/`, `current/`, `model_meta.json`), опциональный baseline-датасет
  `data/raw/hotel_bookings.csv`.

![Рисунок 1 — Диаграмма компонентов](diagrams/rendered/02_component.svg)

*Рисунок 1 — диаграмма компонентов (`diagrams/02_component.mmd`).*

Ключевой архитектурный принцип (решение № 1 в `CONTEXT.md`): панель **не импортирует**
модель и не обращается к `.pkl` напрямую. Единственный путь получения прогноза —
`POST /predict`; это обеспечивает заменяемость панели на любую PMS и делает модуль
самостоятельным компонентом.

Внутри панели работает процесс-глобальный планировщик APScheduler (`_background_tick`):
он периодически создаёт заявки (`src/generator.py`), отправляет новые заявки на скоринг
(`src/scoring.py` → `POST /predict`) и «проживает» симулированное время
(`advance_bookings`), исполняя запланированные отмены.

### 2.2. Развёртывание

![Рисунок 2 — Диаграмма развёртывания](diagrams/rendered/03_deployment.svg)

*Рисунок 2 — диаграмма развёртывания (`diagrams/03_deployment.mmd`).*

Единая точка запуска — `run.py`: проверяет зависимости и артефакты, при необходимости
создаёт БД, запускает два дочерних процесса (`uvicorn app.main:app --port 8001` и
`streamlit run panel/app.py`), ждёт готовности `/health` и `/_stcore/health`, пишет
логи в `logs/api.log` и `logs/panel.log`, открывает браузер и по `Ctrl+C` аккуратно
останавливает оба процесса. API не хранит состояние, кроме загруженной в память модели
и словаря задач дообучения `_JOBS`.

### 2.3. Интеграция с PMS

Модуль принимает батч заявок в формате
`[{"booking_id": str, "features": {…}}]` (20 «сырых» признаков в шкале датасета) и
возвращает для каждой заявки `probability`, `risk_level`, `model_version` и
`top_factors`. Неизвестные категории не приводят к ошибке (fallback на `classes_[0]`),
отсутствующие поля заполняются нулями (`reindex(..., fill_value=0)`), ответ
детерминирован для одинаковых входов.

---

## 3. Структура проекта и назначение файлов

```text
hotel_cancellation_module/
├── run.py, run.bat, run.sh        единая точка запуска (API + панель)
├── demo.bat, reset_demo.bat       демо-режим (снимок БД) и сброс демо-состояния
├── requirements.txt, requirements-dev.txt, .gitignore   зависимости (пины) и исключения VCS
├── README.md, CONTEXT.md          описание проекта и реестр решений
├── app/                           ML-сервис (FastAPI, порт 8001)
│   └── main.py
├── src/                           библиотека модуля и бизнес-логики
│   ├── database.py  generator.py  predictor.py  retrain.py
│   └── scoring.py   tasks.py      train.py
├── panel/                         панель оператора (Streamlit, порт 8501)
│   └── app.py
├── scripts/                       инициализация БД, демо-история, снимок, сборка, smoke-проверки
├── tests/                         автотесты pytest (27 тестов)
├── notebooks/train_v1.ipynb       ноутбук обучения v1.0 (тот же конвейер)
├── models/                        артефакты активной модели (4 файла), архив v{n}
├── data/                          app.db (runtime), raw/hotel_bookings.csv
│   └── snapshots/                 demo_start.db — чистый снимок для --demo/--fresh
├── docs/                          operator_guide, defense_5min, portable_demo, это описание
│   └── diagrams/                  исходники .mmd, STYLE.md, rendered/*.svg
├── logs/                          api.log, panel.log (runtime)
└── portable/, dist/               кэш сборки и портативная поставка (в git не коммитятся)
```

### 3.1. Корень репозитория

| Файл | Назначение |
|---|---|
| `run.py` | Лаунчер: разбор аргументов (`_parse_args`), проверка пакетов (`_missing_modules`, `--install`), диагностика (`run_check` для `--check`), инициализация БД с бэкапом (`_ensure_db`, `--reinit`), демо-снимок (`_restore_snapshot`, `--demo`/`--fresh`), запуск uvicorn и streamlit (`_start_api`, `_start_panel`; панели передаётся `NIKA_API_URL` через `_panel_env`), ожидание `/health` и `/_stcore/health`, логи `logs/*.log`, открытие браузера, остановка процессов (`_stop`) по `Ctrl+C`. |
| `run.bat` | Обёртка Windows для обычного запуска: `chcp 65001`, проверка наличия `py`, запуск `py run.py %*`. |
| `demo.bat` | Обёртка демо-режима: выбирает встроенный `python\python.exe` (портативная сборка) или `py`, выставляет `PYTHONUTF8=1` и запускает `run.py --demo %*`. |
| `reset_demo.bat` | Сброс демо-состояния: `run.py --fresh --check` (перезаливка `data/app.db` из снимка + диагностика). |
| `run.sh` | Обёртка Linux/macOS: `exec python3 run.py "$@"`. |
| `requirements.txt` | Runtime-зависимости с точными версиями (пины для воспроизводимости модели и портативной сборки): `pandas==3.1.2`, `numpy==2.4.6`, `scikit-learn==1.9.1`, `xgboost==3.2.0`, `joblib==1.6.0`, `fastapi==0.168.0`, `uvicorn[standard]==0.56.0`, `streamlit==1.68.0`, `requests==2.34.2`, `bcrypt==5.1.0`, `apscheduler==3.11.3`, `shap==0.51.0`. |
| `requirements-dev.txt` | Инструменты разработки и проверки: `-r requirements.txt` + `pytest==9.2.0`. |
| `pytest.ini` | Конфигурация pytest: `testpaths = tests` и `pythonpath = .` (в портативной сборке pytest иначе собирал бы тесты из `python/Lib/site-packages`, а встроенный Python с `._pth` не добавляет корень в `sys.path`). |
| `.gitignore` | Исключения: `data/app.db`, `data/snapshots/`, `models/*.pkl`, `models/v*/`, `models/current/`, `data/raw/`, `logs/`, `*.log`, `models_repro/`, `portable/`, `dist/`, `__pycache__/`, `.venv/`, бэкапы БД. |
| `CONTEXT.md` | Единый источник правды: зафиксированные решения, контракт признаков, схема БД, API, статусы, правила разработки. |
| `README.md` | Обзор, быстрый старт, таблица флагов `run.py`, портативная демонстрация, эндпоинты, описание разделов панели, контур дообучения, воспроизводимое обучение. |

### 3.2. `app/` — ML-сервис

| Файл | Назначение |
|---|---|
| `app/__init__.py` | Маркер пакета. |
| `app/main.py` | FastAPI-приложение: Pydantic-модель `BookingIn(booking_id, features)`; `POST /predict` (батч; для одной заявки — локальные SHAP-факторы, для батча — глобальная важность); `POST /retrain` (фоновая задача, возвращает `task_id`); `GET /retrain/{task_id}` (статус; при `promoted` вызывает `predictor.reload()`); `POST /model/reload`; `GET /model/info`; `GET /health`. Предиктор загружается один раз при старте модуля. |

### 3.3. `src/` — библиотека модуля

| Файл | Назначение |
|---|---|
| `src/__init__.py` | Маркер пакета. |
| `src/database.py` | Схема SQLite (`bookings`, `tasks`, `model_versions`, `model_metrics`, `predictions`, `settings`), миграция недостающих колонок (`ALTER TABLE ... ADD COLUMN`), настройки по умолчанию (`DEFAULTS`, тарифы, каналы), bcrypt-пользователи (`admin`, `reception`), `connect`, `get_setting`/`set_setting`, `init_db`, симулированное время `simulated_now`/`advance_sim`, `iso_week`. |
| `src/train.py` | Воспроизводимое обучение v1.0: `FEATURE_ORDER` (22 признака), `CATEGORICAL_COLUMNS` (8), `clean_raw` (удаление утечек и `company`, заполнение пропусков, инженерные признаки), `build_features`, `fit_encoders` (LabelEncoder только на train, fallback `classes_[0]`), `train_xgb`, `evaluate` (метрики из `y_test`, матрица ошибок), `build_meta`, `save_artifacts` (4 файла, бэкап старой модели), `load_and_prepare`, `train_model`, CLI (`--csv`, `--out`, `--resort-only`, `--test-size`, `--seed`, `--backup`, `--no-save`). |
| `src/predictor.py` | `CancellationPredictor`: `reload()` (joblib-артефакты, `feature_order` из `feature_columns.pkl`, метаданные), `_to_frame()` (`engineer_features` → `reindex(feature_order, fill_value=0)` → LabelEncoder с заменой неизвестных категорий на `classes_[0]` и WARNING в лог), `predict()` (батч/одиночная заявка; пороги `HIGH_RISK=0.70`, `MED_RISK=0.30`), `top_factors_global()`, `top_factors_local()` (SHAP TreeExplainer, ленивая инициализация), `resolve_models_dir()` (`models/current`, иначе `models/`), публичная `engineer_features(booking)`. |
| `src/retrain.py` | Контур дообучения: `collect_labeled()` (`canceled`/`no_show` → 1, `checked_in` → 0), `load_baseline()` (CSV Kaggle → колонка `label`, очистка `clean_raw`, `None` при отсутствии файла, `ValueError` без колонки-метки), `prepare_xy()`, `_next_version()`, `_rel_path()` (относительный `models/v{n}` для БД), `_active_roc_auc()`, `start_retrain_async()` (поток daemon, `_JOBS[task_id]`), `retrain_status()`, `_retrain_job()`: проверки объёма выборки → смесь с baseline и веса → стратифицированный сплит → XGBoost → метрики → публикация `models/v{n}/` → сравнение ROC-AUC → продвижение в `models/current` → записи в `model_versions` и `model_metrics`. |
| `src/scoring.py` | HTTP-адаптер скоринга: `features_from_row()` (маппинг колонок БД в имена датасета: `special_requests` → `total_of_special_requests`, `parking_spaces` → `required_car_parking_spaces`, `agent` → строка вида `240.0`), `_predict_batch()` (`POST /predict`, `RuntimeError` при недоступности сервиса), `risk_level_for()` (пороги из `settings`), `recommendation_for()`, `score_rows()`, `score_pending()` (заявки без прогноза, `write_history=False`), `rescore_booking()` (пересчёт с записью в `predictions`), `prediction_history()`. |

| `src/tasks.py` | Очередь задач администратора: `TASK_TITLES`, `TASK_RESULTS`, `ensure_tasks()` (высокий риск → `call`, средний → `reminder`, дедупликация открытых задач; срок в симулированном времени: звонок через 24 ч, напоминание за 7 дней до заезда), `close_task()` (результат `canceled` переводит заявку в `canceled` с `outcome_at` и закрывает остальные её задачи; `confirmed` подтверждает заявку в статусе `new`). |
| `src/generator.py` | Синтетические заявки в шкале датасета: каналы продаж и их веса, категории номеров «Ники» → `reserved_room_type`, `true_cancel_probability()`, `gen_booking()` (lead_time lognormal, ADR lognormal с clip 0–540, special_requests, previous_cancellations и др.), `insert_booking()` (код `SYN-XXXXX`, `cancel_after_hours`), `generate_background(n)`, `run_demo_scenario(n)` (волна OTA-заявок + корпоративные «зелёные»), `advance_bookings(hours)` (сдвиг симулированных часов, исполнение отмен, закрытие открытых задач по отменённой заявке). |

### 3.4. `panel/`, `scripts/`, `tests/`, `notebooks/`

| Файл | Назначение |
|---|---|
| `panel/app.py` | Демонстрационная панель оператора (Streamlit): bcrypt-авторизация и сессия; 7 разделов («Обзор», «Журнал заявок», «Очередь задач», «Ожидаемая загрузка», «Аналитика модели», «Генератор данных», «Настройки»); фоновый планировщик APScheduler; вызовы ML-сервиса через `api_call()` (адрес — из `NIKA_API_URL`, по умолчанию `http://127.0.0.1:8001`); отображение сумм в рублях через `settings.ruble_rate`. |
| `scripts/init_db.py` | Инициализация БД и настроек по умолчанию (`data/app.db`). |
| `scripts/seed_history.py` | Наполнение истории закрытыми заявками (`checked_in`/`canceled` с датами в прошлых неделях) для демонстрации дообучения без baseline: `py scripts/seed_history.py 120`. |
| `scripts/make_demo_snapshot.py` | Сборка чистого демо-снимка `data/snapshots/demo_start.db`: пустая БД (`init_db`) + `seed_history.py 120` (на время сборки переключается `database.DB_PATH`), проверка состава (120 заявок: 43 отмены, 77 заездов; задач/версий/прогнозов — 0). |
| `scripts/build_portable.py` | Сборка портативной демо-версии (Windows x64): проверки и pytest, embeddable Python 3.11.9 (кэш `portable/cache`) + правка `python311._pth`, офлайн-колёса из `requirements-dev.txt` в `python/Lib/site-packages`, копирование проекта по белому списку, `ПРОЧТИ_МЕНЯ.txt`, zip + SHA256; флаги `--out`, `--embed-zip`, `--embed-sha256`, `--no-install`, `--no-zip`, `--skip-tests`, `--refresh-snapshot`, `--dry-run`. |
| `scripts/export_from_notebook.py` | Устаревшая заготовка ячейки ноутбука для экспорта 4 артефактов; оставлена для совместимости (актуальный конвейер — `src/train.py`). |
| `scripts/_check_env.py` | Диагностика окружения: версии пакетов и файлов → `env_report.txt`. |
| `scripts/_db_state.py` | Снимок состояния БД: наличие baseline, число заявок, размеченных исходов, задач, версий модели, истории прогнозов. |
| `scripts/_enc_dbg.py` | Отладочный вывод классов энкодеров и списка `feature_columns`. |
| `scripts/_shap_dbg.py` | Отладочная проверка SHAP TreeExplainer и локальных факторов. |
| `scripts/_api_check.py` | Проверка ML-сервиса по HTTP: `/health`, одиночный и батч-прогноз, SHAP, fallback категорий, дообучение. |
| `scripts/_smoke_loop.py` | Смоук-тест контура: генерация → HTTP-скоринг → задачи → «время» → дообучение. |
| `scripts/_run_integration.py` | Интеграционный прогон: поднимает uvicorn при необходимости, проходит весь контур, пишет `integration.log`. |
| `scripts/_panel_smoke.py` | Смоук-тест панели без браузера через `streamlit.testing.AppTest`: вход, обход всех разделов, проверка исключений. |

| `tests/test_launcher.py` | 10 тестов `run.py`: порты и флаги по умолчанию/кастомные, определение свободного порта, HTTP-хелперы, статистика БД, ошибка «нечего запускать»; флаги `--demo`/`--fresh`; `NIKA_API_URL` в окружении панели (`_panel_env`); `_restore_snapshot` копирует снимок с бэкапом старой БД и не срабатывает без снимка. |
| `tests/test_predictor.py` | 4 теста боевой модели: детерминизм, неизвестная категория, отсутствующие поля, согласованность шкалы риска 0.70/0.30. |
| `tests/test_train.py` | 6 тестов конвейера обучения: очистка и заполнение пропусков, фильтр `resort_only`, совпадение `FEATURE_ORDER` с артефактом, fit энкодеров только на train и fallback, расчёт метрик из `y_test`, сквозной прогон на синтетическом CSV. |
| `tests/test_retrain.py` | 4 теста `src/retrain.py`: `load_baseline` (маппинг `is_canceled` → `label` и очистка, отсутствие файла → `None`, отсутствие колонки-метки → `ValueError`); `_rel_path` пишет `models/v{n}` относительно корня проекта (POSIX). |
| `tests/test_portable.py` | 2 теста сборщика: `python311._pth` включает `Lib\site-packages` и `import site`; фильтр `_is_version_dir` пропускает `v1`/`v12` и отсекает `v1.0-backup_*` и `current`. |
| `notebooks/train_v1.ipynb` | Jupyter-ноутбук с тем же конвейером обучения v1.0 (при отсутствии CSV скачивает публичное зеркало TidyTuesday и проверяет md5). |

### 3.5. Данные и артефакты

| Путь | Назначение |
|---|---|
| `models/xgb_model.pkl` | Обученная модель XGBClassifier (v1.0). |
| `models/label_encoders.pkl` | Словарь LabelEncoder по 8 категориальным колонкам. |
| `models/feature_columns.pkl` | Единственный источник истины о составе и порядке 22 признаков. |
| `models/model_meta.json` | Метаданные: версия, дата, датасет и md5, сплит, параметры, метрики, матрица ошибок, топ-5 признаков, версии библиотек. |
| `models/v{n}/`, `models/current/` | Версии дообучения и продвинутая версия; создаются `src/retrain.py` (в git не коммитятся). |
| `models/v1.0-backup_*` | Локальный бэкап прежних артефактов при `py -m src.train --out models --backup` (в портативную сборку не попадает). |
| `data/app.db` | SQLite-база стенда (создаётся автоматически; в git не коммитится). |
| `data/snapshots/demo_start.db` | Чистый демо-снимок БД (120 закрытых заявок прошлых недель, ~76 КБ); собирается `scripts/make_demo_snapshot.py`, разворачивается `--demo`/`--fresh`/`reset_demo.bat`; в git не коммитится. |
| `data/raw/hotel_bookings.csv` | Baseline-датасет Kaggle «Hotel Booking Demand» (119 390 × 32, md5 `5bf588c5a949443e021fb7c847d31b27`); в репозиторий не коммитится. |
| `docs/diagrams/*.mmd` | Исходники 14 диаграмм Mermaid + `STYLE.md`; `docs/diagrams/rendered/*.svg` — отрендеренные копии, встроенные в этот документ. |
| `logs/api.log`, `logs/panel.log` | Логи процессов (создаются лаунчером). |

---

## 4. Проектирование

### 4.1. Роли и прецеденты

Внешние акторы: **Администратор** (оператор панели — основной пользователь),
**Планировщик** (системный актор: фоновый тик APScheduler) и **ML-сервис** (FastAPI —
поставщик прогнозов и дообучения). Тринадцать прецедентов покрывают весь жизненный
цикл работы с заявкой: вход и обзор, генерацию и скоринг, рекомендации и задачи,
фиксацию решения/исхода, ожидаемую загрузку, аналитику и дообучение, настройки.

![Рисунок 3 — Диаграмма прецедентов](diagrams/rendered/01_use_case.svg)

*Рисунок 3 — диаграмма прецедентов (`diagrams/01_use_case.mmd`).*

### 4.2. Модель данных

Физическая модель — SQLite `data/app.db`, 6 таблиц. Таблица `bookings` объединяет
паспорт заявки, её признаки модели (в шкале датасета), прогноз, след решений
администратора и исход; итого 41 колонка (36 в начальной схеме + 5 добавлены
миграцией). Связи: `bookings` 1→N `tasks`, `bookings` 1→N `predictions`,
`model_versions` 1→N `model_metrics` (по `version`); `settings` — хранилище
«ключ–значение» без связей.

![Рисунок 4 — ER-диаграмма физической модели данных](diagrams/rendered/12_er_model.svg)

*Рисунок 4 — ER-диаграмма (`diagrams/12_er_model.mmd`).*

Доменные сущности, перечисления и их связи представлены также на диаграмме классов:

![Рисунок 5 — Диаграмма классов предметной области](diagrams/rendered/04_class_domain.svg)

*Рисунок 5 — классы предметной области (`diagrams/04_class_domain.mmd`).*

Ключевые соглашения по данным:

| Аспект | Решение |
|---|---|
| Статусы заявки (`bookings.status`) | `new`, `confirmed`, `canceled`, `checked_in`, `no_show` (ограничение `CHECK` в схеме). |
| Размеченные исходы | `canceled`, `no_show` → метка 1; `checked_in` → 0. `outcome_at` фиксирует момент исхода. |
| Уровни риска (`risk_level`) | «Низкий» (`p ≤ medium_risk`), «Средний» (`medium_risk < p ≤ high_risk`), «Высокий» (`p > high_risk`). |
| Пороги (`settings`) | `high_risk = 0.70`, `medium_risk = 0.30`; меняются в «Настройках», применяются в `src/scoring.risk_level_for`. |
| Задачи (`tasks`) | `task_type`: `call`, `reminder`, `offer_nonrefund`; `status`: `open`/`done`; `result`: `confirmed`, `canceled`, `no_answer`; `due_at` — в симулированном времени. |
| Деньги | `adr` — в условных единицах датасета; рубли отображаются как `adr × nights × settings.ruble_rate` (курс по умолчанию 60). |
| Симулированное время | `simulated_now = UTC + settings.sim_offset_hours`; `advance_sim` сдвигает часы; `sim_speed` (по умолчанию 1800) задаёт, сколько симулированных часов приходится на 1 реальную секунду (0.5 ч/с). |
| Прочие настройки (`DEFAULTS`) | `gen_interval_sec = 20`, `gen_batch = 1`, `gen_enabled = 1`, `tariffs_json` (тарифы 2100–3100 ₽), `channels_json` (7 каналов продаж). |

### 4.3. Классы ML-слоя и сервисов

Модули `src/train.py`, `src/retrain.py`, `src/predictor.py` и пакет артефактов
`models/` образуют три уровня: конвейер обучения (`TrainingPipeline`), задачу
дообучения (`RetrainJob`) и инференс (`CancellationPredictor`). Направление
зависимостей — сверху вниз (иерархия без циклов), внешние библиотеки (XGBClassifier,
LabelEncoder, SHAP TreeExplainer) вынесены в примечания.

![Рисунок 6 — Диаграмма классов ML-слоя](diagrams/rendered/05_class_ml_services.svg)

*Рисунок 6 — классы ML-слоя и сервисов (`diagrams/05_class_ml_services.mmd`).*

### 4.4. Базовая модель v1.0: воспроизводимый конвейер

Конвейер обучения реализован дважды с идентичной логикой: `src/train.py` (CLI) и
`notebooks/train_v1.ipynb` (Jupyter). Вход — открытый датасет Kaggle «Hotel Booking
Demand» (`data/raw/hotel_bookings.csv`, 119 390 × 32; зеркало TidyTuesday 2020-02-11,
md5 `5bf588c5a949443e021fb7c847d31b27`), доля отмен 0.3704.

![Рисунок 7 — Диаграмма деятельности обучения v1.0](diagrams/rendered/13_activity_train_pipeline.svg)

*Рисунок 7 — конвейер обучения (`diagrams/13_activity_train_pipeline.mmd`).*

Шаги конвейера: `clean_raw` (удаление утечек `reservation_status`,
`reservation_status_date` и колонки `company` с >94 % пропусков; `children` → 0,
`country` → `'PRT'`, `agent` → строка `'240.0'`/`'0'`; инженерные `total_guests`,
`total_nights`) → `build_features` (22 признака в порядке `FEATURE_ORDER`, цель
`is_canceled`) → стратифицированный сплит 80/20 (`random_state=42`) →
`fit_encoders` (LabelEncoder обучаются только на train; незнакомые категории теста
заменяются на `classes_[0]`) → `train_xgb` (`n_estimators=100`, `max_depth=5`,
`scale_pos_weight = n_neg/n_pos`, `eval_metric='logloss'`, `random_state=42`) →
`evaluate` (метрики из `y_test`, порог 0.5) → `build_meta` → `save_artifacts`
(4 артефакта; по умолчанию в `models_repro/`, замена активной модели — только с
`--out models --backup`).

Контрольный прогон активной модели v1.0 (train 95 512 / test 23 878,
`scale_pos_weight = 1.6997`):

| Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| 0.8599 | 0.7861 | 0.8540 | 0.8187 | 0.9421 |

Матрица ошибок (порог 0.5): TN 12 978, FP 2 055, FN 1 291, TP 7 554. Топ-5 признаков
по важности: `deposit_type` 0.576, `required_car_parking_spaces` 0.119,
`market_segment` 0.054, `previous_cancellations` 0.048, `total_of_special_requests`
0.039. Приоритетная бизнес-метрика — **Recall** (пропуск реальной отмены дороже
ложного срабатывания).

Состав 22 признаков (`models/feature_columns.pkl`): `hotel`, `lead_time`,
`stays_in_weekend_nights`, `stays_in_week_nights`, `adults`, `children`, `babies`,
`country`, `market_segment`, `distribution_channel`, `deposit_type`, `adr`,
`reserved_room_type`, `total_of_special_requests`, `is_repeated_guest`,
`previous_cancellations`, `booking_changes`, `required_car_parking_spaces`, `agent`,
`customer_type`, `total_guests`, `total_nights`. Восемь категориальных колонок
кодируются LabelEncoder: `hotel` (2 класса: City / Resort Hotel),
`reserved_room_type` (10, включая `B`), `country` (172), `agent` (328),
`market_segment`, `distribution_channel`, `deposit_type`, `customer_type`.
`engineer_features()` в предикторе дополнительно считает
`has_previous_cancellations` и `has_special_requests`, но в контракт
`feature_columns.pkl` они не входят и отбрасываются при `reindex`.

### 4.5. Контур дообучения и версионирование модели

Дообучение запускается кнопкой «Запустить дообучение» (панель → `POST /retrain`) и
выполняется в фоновом потоке ML-сервиса; панель опрашивает `GET /retrain/{task_id}`.
Алгоритм и правила приёмки:

![Рисунок 8 — Диаграмма деятельности дообучения](diagrams/rendered/09_activity_retrain.svg)

*Рисунок 8 — алгоритм дообучения (`diagrams/09_activity_retrain.mmd`).*

![Рисунок 9 — Диаграмма последовательностей дообучения](diagrams/rendered/08_sequence_retrain.svg)

*Рисунок 9 — последовательность асинхронного дообучения (`diagrams/08_sequence_retrain.mmd`).*

Правила и пороги:

- **Выборка:** `collect_labeled()` берёт заявки со статусами `canceled`, `checked_in`,
  `no_show`; метка 1 для `canceled`/`no_show`, 0 для `checked_in`.
- **Минимум данных:** при наличии baseline-файла — не менее 20 размеченных исходов,
  без него — не менее 100; после смеси в каждом классе должно быть ≥ 3 примеров.
  Иначе задача завершается `skipped` с понятной причиной (текст возвращается в панель).
- **Смесь с baseline:** baseline (`data/raw/hotel_bookings.csv`) проходит ту же очистку
  `clean_raw`, что и при обучении v1.0; веса: baseline — 1.0, исходы отеля —
  `min(5.0, n_hotel / 200)` (вес данных отеля растёт с накоплением).
- **Обучение:** `train_test_split(test_size=0.2, stratify=y, random_state=42)`;
  `XGBClassifier(n_estimators=100, max_depth=5, scale_pos_weight=n_neg/n_pos,
  random_state=42).fit(..., sample_weight=w_train)`; метрики accuracy, precision,
  recall, f1, roc_auc считаются на тесте (порог 0.5).
- **Публикация и приёмка:** каталог `models/v{n}/` с 4 артефактами создаётся всегда
  (аудит-след). Версия продвигается в `models/current/` только если
  `ROC-AUC_new > ROC-AUC_active` (`_active_roc_auc()` читает
  `models/current/model_meta.json`, иначе `models/model_meta.json`); иначе статус
  `rejected`, активная модель не меняется. При `promoted` сервис сам вызывает
  `predictor.reload()` при очередном опросе статуса, а панель показывает
  «было → стало» по ROC-AUC.
- **Учёт:** каждая попытка пишется в `model_versions` (`is_current`) и
  `model_metrics` (точка графика качества по ISO-неделям: metrics, `n_examples`,
  `is_promoted`).
- **Статусы задачи:** `running` → `promoted` | `rejected` | `skipped` | `error`
  (исключение перехватывается и возвращается текстом в поле `error`).

Жизненный цикл версии модели:

![Рисунок 10 — Диаграмма состояний версии модели](diagrams/rendered/11_state_model_version.svg)

*Рисунок 10 — состояния версии модели (`diagrams/11_state_model_version.mmd`).*

Защита от деградации проверена на стенде: после наполнения истории 120 закрытыми
заявками (`py scripts/seed_history.py 120`) дообучение дало ROC-AUC 0.9406 < 0.9421
активной v1.0 — версия сохранена в архиве со статусом `rejected`.

### 4.6. Замкнутый контур «прогноз → действие → исход → дообучение»

Главный сюжет работы: администратор — активный оператор контура, а не наблюдатель.
Прогноз превращается в рекомендацию и задачу, результат действия фиксируется как
исход, исход становится обучающим примером для следующей версии модели.

![Рисунок 11 — Замкнутый контур](diagrams/rendered/14_closed_loop.svg)

*Рисунок 11 — замкнутый контур (`diagrams/14_closed_loop.mmd`).*

Жизненный цикл заявки и переходы статусов:

![Рисунок 12 — Диаграмма состояний заявки](diagrams/rendered/10_state_booking.svg)

*Рисунок 12 — состояния заявки (`diagrams/10_state_booking.mmd`).*

Переходы обеспечиваются: `insert_booking()` (генератор/демо-сценарий),
«Зафиксировать решение» в карточке (Подтвердить → `confirmed`; Отклонить → `canceled`
с `outcome_at`), закрытие задачи (`close_task`), «Сохранить исход» (`checked_in` /
`canceled` / `no_show`), плановые отмены `advance_bookings()` по `cancel_after_hours`.

---

## 5. Реализация

### 5.1. ML-сервис: REST API

Сервис — `app/main.py` (FastAPI + Uvicorn). Эндпоинты:

| Метод | Путь | Назначение | Ответ |
|---|---|---|---|
| `POST` | `/predict` | Батч прогнозов для 1…N заявок | список объектов `{booking_id, probability, risk_level, model_version, top_factors}` |
| `POST` | `/retrain` | Запуск дообучения в фоне | `{task_id, status: "started"}` |
| `GET` | `/retrain/{task_id}` | Статус задачи дообучения | `{task_id, status: running｜promoted｜rejected｜skipped｜error, …}` (неизвестный id → `status: "unknown"`) |
| `POST` | `/model/reload` | Перечитать артефакты активной версии без рестарта | `{status: "ok", model_version, artifacts_dir}` |
| `GET` | `/model/info` | Метаданные активной версии и глобальная важность признаков | `{meta: {...}, top_factors: [{feature, importance}]}` |
| `GET` | `/health` | Живость и версия модели | `{status: "ok", model_version}` |

Запрос `/predict` (пример формата; значения условные):

```json
[
  {
    "booking_id": "SYN-00042",
    "features": {
      "hotel": "Resort Hotel", "lead_time": 180,
      "stays_in_weekend_nights": 1, "stays_in_week_nights": 4,
      "adults": 2, "children": 0, "babies": 0, "country": "PRT",
      "market_segment": "Online TA", "distribution_channel": "TA/TO",
      "deposit_type": "No Deposit", "adr": 95.0, "reserved_room_type": "A",
      "total_of_special_requests": 0, "is_repeated_guest": 0,
      "previous_cancellations": 2, "booking_changes": 0,
      "required_car_parking_spaces": 0, "agent": "240.0",
      "customer_type": "Transient"
    }
  }
]
```

Ответ `/predict` (для одной заявки `top_factors` — локальные SHAP-факторы вида
`{"feature", "shap_value", "impact"}`; для батча — глобальные
`{"feature", "importance"}`):

```json
[
  {
    "booking_id": "SYN-00042",
    "probability": 0.83,
    "risk_level": "Высокий",
    "model_version": "v1.0",
    "top_factors": [
      {"feature": "lead_time", "shap_value": 0.61, "impact": "увеличивает риск"}
    ]
  }
]
```

Статусы `/retrain/{task_id}`: `running` (поля `started_at`); `skipped` (`reason`);
`promoted`/`rejected` (`version`, `metrics`, `previous_roc_auc`, `n_new`, `path`,
`finished_at`); `error` (`error`). Бизнес-логика (скоринг, задачи, дообучение) в
`app/main.py` не дублируется — эндпоинты тонкие, вся логика в `src/`.

### 5.2. Скоринг, рекомендации и объяснимость

Скоринг инициируется из панели тремя путями: кнопка «Рассчитать прогноз»
(`score_pending` — заявки со статусами `new`/`confirmed` и `p_cancel IS NULL`, до 200
за вызов), фоновый тик (тот же `score_pending`, `limit=20`), «Пересчитать риск» в
карточке (`rescore_booking` — одна заявка с записью истории в `predictions`).

![Рисунок 13 — Последовательность расчёта прогноза](diagrams/rendered/06_sequence_predict.svg)

*Рисунок 13 — расчёт прогноза и SHAP (`diagrams/06_sequence_predict.mmd`).*

Порядок обработки: `features_from_row()` переводит строку `bookings` в 20 признаков с
именами датасета (добавляя `hotel` по умолчанию `Resort Hotel`, `country` → `PRT` и
т. п.) → `POST /predict` → `CancellationPredictor._to_frame()` добавляет инженерные
`total_guests`/`total_nights`, выравнивает вектор по `feature_order` (заполняя
пропуски нулями) и кодирует категории (неизвестные значения → `classes_[0]` +
WARNING в лог) → `model.predict_proba()` → вероятность, уровень риска и версия
модели; для одиночной заявки вычисляются локальные SHAP-факторы. Панель сохраняет
`p_cancel`, `risk_level`, `model_version`, `risk_factors` (JSON), `recommendation`,
пересчитывая уровень риска и рекомендацию по **актуальным** порогам из `settings`
(функции `risk_level_for` и `recommendation_for`), чтобы бейджи, рекомендации и задачи
не рассогласовывались после изменения порогов. Ошибки сети/сервиса превращаются в
`RuntimeError` и показываются оператору сообщением «ML-сервис недоступен».

Тексты рекомендаций: «Низкий» — «Стандартный процесс бронирования»; «Средний» —
«Письмо-напоминание за 7 дней до заезда»; «Высокий» — «Звонок гостю + запросить
предоплату / предложить невозвратный тариф».

### 5.3. Очередь задач и действия оператора

`ensure_tasks()` проходит активные заявки с прогнозом: `p > high_risk` → задача
`call` («Звонок гостю + запросить предоплату»), `medium_risk < p ≤ high_risk` →
`reminder` («Письмо-напоминание за 7 дней до заезда»); для пары «заявка + тип» не
создаются дубли, пока есть открытая задача. Срок (`due_at`) рассчитывается в
симулированном времени: звонок — следующие 24 ч, напоминание — `max(сейчас,
заезд − 7 дней)`. Просроченные задачи панель подсвечивает сравнением `due_at` с
`simulated_now`.

![Рисунок 14 — Последовательность работы оператора](diagrams/rendered/07_sequence_operator_loop.svg)

*Рисунок 14 — фоновый тик, очередь задач и фиксация результатов (`diagrams/07_sequence_operator_loop.mmd`).*

Закрытие задачи (`close_task`) фиксирует `result`: `canceled` переводит заявку в
`canceled` с `outcome_at` и закрывает остальные открытые задачи заявки; `confirmed`
подтверждает новую заявку; `no_answer` только закрывает задачу. Дополнительно в
карточке заявки доступны:

- **«Действия администратора»** — решение (`Подтвердить`, `Запросить предоплату`,
  `Предложить невозвратный тариф`, `Отклонить`) и флаг «Следовал рекомендации
  модуля» (`admin_action`, `admin_followed`); «Отклонить» переводит заявку в
  `canceled` с `outcome_at`. По этим полям считается бизнес-эффект: «Решений по
  рекомендации» и «Сохранено высокорисковых» (флаг + `checked_in` + `p_cancel > high`).
- **«Фиксация исхода»** — `checked_in` / `canceled` / `no_show` с `outcome_at`;
  именно этот шаг превращает заявку в обучающий пример (без него петля дообучения
  не наполняется — важный тезис работы).

### 5.4. Генератор данных и симулированное время

`src/generator.py` создаёт заявки **в шкале датасета** (ADR 0–540 усл. ед.,
`country = PRT`, `hotel = Resort Hotel`), а не в рублях: тарифы «Ники» — слой
отображения, базовый ADR категории = `тариф(₽) / settings.ruble_rate`. Каналы
панели («Сайт отеля», «Телефон», «Email», «101hotels», «Островок», «Суточно.ру»,
«Корпоративный клиент») отображаются в `market_segment` / `distribution_channel` /
`deposit_type`; включённые каналы задаются настройкой `channels_json`. «Честная»
метка генерируется функцией `true_cancel_probability()`: `Non Refund` → p ≈ 0.9,
иначе логистическая функция от `lead_time`, `total_of_special_requests`,
`previous_cancellations`, `is_repeated_guest`; доля отмен ≈ 35–40 %. Для отменённых
заявок планируется срок отмены `cancel_after_hours` (2–7 суток до заезда, в
симулированных часах).

Три режима: **фоновый поток** (планировщик панели), **демо-сценарий** (12 заявок:
10 «рисковых» OTA с длинным `lead_time` без предоплаты, большинство отменяется в
первые 1–10 симулированных суток, + 2 «зелёные» корпоративные на завтра), **ручное
управление** («+1 заявка», «Прожить 1 сутки», «Прожить неделю (168 ч)»).
`advance_bookings(hours)` сдвигает `sim_offset_hours` и исполняет наступившие отмены,
закрывая открытые задачи отменённых заявок.

**Фоновый тик** (`_background_tick`, APScheduler, период 20 с, один планировщик на
процесс панели через `@st.cache_resource`): при включённом `gen_enabled` создаёт
`gen_batch` заявок (`generate_background`), вызывает `score_pending(conn, API,
limit=20)` (ошибка `RuntimeError` игнорируется — заявки доскорится позже) и двигает
время на `gen_interval_sec × sim_speed / 3600` симулированных часов. Любое исключение
тика подавляется, чтобы фоновый поток не ронял панель.

### 5.5. Панель оператора

`panel/app.py` — одностраничное Streamlit-приложение (layout `wide`, сайдбар с
индикатором доступности ML-сервиса и версией модели). **Аутентификация:**
форма входа, проверка `check_password()` по bcrypt-хешу из `settings` (`user_admin`,
`user_reception`; демо-учётки admin/admin123 и reception/reception123), сессия в
`st.session_state.user`, кнопка «Выйти». **Общие помощники:** `api_call()` (GET/POST к
ML-сервису, `None` при недоступности), `show_table()` (нормализация numpy-скаляров
под Arrow), `fmt_due()` (срок задачи), русские подписи статусов `STATUS_TITLES` и
бейджи `RISK_BADGE` (🟢/🟡/🔴).

| Раздел | Содержимое |
|---|---|
| **Обзор** | 5 KPI: активных заявок, высокий риск (только активные, `p_cancel > high_risk`), ожидаем отмен (сумма `p_cancel`), открытых задач, размеченных исходов. Быстрые действия: «Демо-сценарий (12)», «Рассчитать прогноз», «Сформировать задачи», «Дообучение». Подсказка «Что делать дальше» по фактическому состоянию данных; график высокорисковых заявок по каналам. |
| **Журнал заявок** | KPI по всей базе (всего, с прогнозом, высокий риск, сумма активных ₽ = `adr × nights × ruble_rate`); фильтры: канал, статус (по умолчанию активные), категория, минимальный риск (слайдер), поиск по гостю/коду, сброс; таблица с бейджем риска; экспорт выборки в CSV; кнопка «Рассчитать прогноз для новых заявок». Карточка заявки: метрики (вероятность, риск, сумма, статус), рекомендация, «Пересчитать риск» и «Обновить очередь задач», вкладки «SHAP-вклад заявки» / «Глобальная важность» / «История пересчётов», раскрывающиеся блоки «Действия администратора», «Фиксация исхода», «Поля брони (признаки модели)». |
| **Очередь задач** | «Сформировать задачи по рискам», KPI открытых / звонков / напоминаний / просрочено, отображение симулированного времени и скорости хода времени, фильтры по типу и «только просроченные», закрытие задачи с результатом (`confirmed` / `canceled` / `no_answer`), история закрытых задач. |
| **Ожидаемая загрузка** | Расчёт по датам заезда: «Подтверждено» = число `confirmed`; «Ожидается» = `confirmed + new × (1 − p_cancel)` (для заявок без прогноза принимается `p = 0.5` с предупреждением); номерной фонд `ROOM_CAPACITY = 50`; «Свободно» = 50 − ожидается; при отрицательном значении — «можно продать ещё N» (кандидат на сверхпродажу). KPI: дат в прогнозе, пик ожидаемой загрузки, дат с дефицитом; столбчатая диаграмма; блок «Как читать таблицу». |
| **Аналитика модели** | Вкладка «Метрики и качество»: версия, ROC-AUC, F1, Recall, дата обучения и путь артефактов из `/model/info`, топ-факторы, счётчики петли обратной связи (всего заявок, размеченных исходов, решений по рекомендации, сохранено высокорисковых), линейный график и таблица `model_metrics` по ISO-неделям. Вкладка «Дообучение»: счётчик размеченных исходов и требования (≥20 с baseline / ≥100 без; ≥3 на класс), кнопки «Запустить дообучение» и «Перечитать активную модель», статус задачи (`running`, `promoted`/`rejected` с delta ROC-AUC, `skipped` с причиной, `error`), кнопка «Проверить статус». Вкладка «Версии модели»: таблица `model_versions` с ROC-AUC и признаком «Принята». |
| **Генератор данных** | Симулированные дата/время, сдвиг от реального времени, число заявок; кнопки «+1 заявка», «Демо-сценарий (12)», «Прожить 1 сутки», «Прожить неделю (168 ч)» (после действий — автоматический `score_pending`); переключатель фонового потока (`gen_enabled`). |
| **Настройки** | Форма: порог высокого риска (0.50–0.95), порог среднего (0.10–0.60), курс отображения ₽ за 1 усл. ед. ADR, тарифы по 5 категориям (от 500 ₽), мультиселект активных каналов, интервал генерации (5–300 с), заявок за тик (1–10), скорость времени (60–86400). Валидация: средний порог строго меньше высокого; «Сохранить настройки» и «Сбросить к значениям по умолчанию» (кроме `sim_offset_hours` и `gen_enabled`). |

Особенности реализации: `conn.commit()` вызывается явно после записей настроек
(иначе изменения теряются при `conn.close()`); значения слайдеров/полей
«поджимаются» функцией `_clamp` под границы виджетов; все обращения к ML-сервису
идут через HTTP с короткими таймаутами, а при недоступности сервиса панель
продолжает работать с БД (прогнозы и дообучение просто не выполняются).

### 5.6. Лаунчер и конфигурация запуска

`run.py` — единая точка запуска (обёртки `run.bat` для Windows с `chcp 65001` и
`run.sh` для Linux/macOS). Флаги:

| Флаг | Действие |
|---|---|
| `py run.py` | API + панель, ожидание готовности, открытие браузера |
| `--check` | Только диагностика: пакеты (обязательные и опциональный `shap`), артефакты `models/`, счётчики БД, занятость портов; код возврата 1 при проблемах |
| `--install` | Доустановка зависимостей из `requirements.txt` при нехватке пакетов |
| `--no-api` / `--no-panel` | Запуск только панели или только ML-сервиса |
| `--no-browser` | Не открывать браузер |
| `--reinit` | Пересоздать БД; старая сохраняется как `data/app.db.bak-ГГГГММДД-ЧЧММСС` |
| `--demo` | Демо-режим: при отсутствии БД развернуть снимок `data/snapshots/demo_start.db` (если снимка нет — обычная пустая БД с подсказкой) |
| `--fresh` | Перезалить БД из демо-снимка с бэкапом старой; выполняется до `--check`, поэтому `--fresh --check` = сброс + диагностика (так работает `reset_demo.bat`) |
| `--api-port N`, `--panel-port N` | Порты (по умолчанию 8001 и 8501); панель получает фактический адрес API через `NIKA_API_URL` |

Лаунчер сам определяет, что сервис уже запущен (проверка `/health` и
`/_stcore/health`), сообщает о занятом чужим приложением порте, при неудачном старте
показывает последние строки `logs/api.log` / `logs/panel.log`, а по `Ctrl+C`
останавливает дочерние процессы (terminate → kill). Если одновременно указаны
`--no-api` и `--no-panel`, возвращается код 1 («запускать нечего»).
Панель берёт адрес ML-сервиса из переменной окружения `NIKA_API_URL`
(`panel/app.py`), которую `_panel_env` выставляет по фактическому `--api-port` —
поэтому запуск на нестандартных портах не требует правки кода. В демо-режиме
`--demo` (обёртка `demo.bat`) и сбросе `--fresh` (обёртка `reset_demo.bat`) используется
заранее собранный снимок `data/snapshots/demo_start.db`.

### 5.7. Ключевые технические решения и устранённые дефекты

| Решение / дефект | Суть | Подтверждение |
|---|---|---|
| Порядок признаков | Вектор строится только через `reindex(columns=feature_order, fill_value=0)`; `feature_columns.pkl` — единственный источник истины. Ранее `list(dict.values())` приводил к рассогласованию признаков и модели. | `test_feature_order_matches_active_artifact`, `test_predictor.py` |
| Единая шкала риска | Пороги 0.70 / 0.30 (ранее в коде оставался порог 0.40). Уровень риска при сохранении прогноза пересчитывается по актуальным `settings` (`risk_level_for`), чтобы панель, рекомендации и задачи не расходились. | `test_risk_scale_consistency` |
| Устойчивость инференса | Неизвестные категории заменяются на `classes_[0]` с WARNING в лог; отсутствующие поля заполняются нулями; батч-режим; одинаковые входы дают одинаковый ответ. | `test_unknown_category_no_crash`, `test_missing_fields_no_crash`, `test_determinism` |
| Воспроизводимость v1.0 | Метрики считаются из `y_test` (не константы), LabelEncoder обучаются только на train, в `model_meta.json` сохраняются md5 датасета, сплит, параметры, матрица ошибок и версии библиотек. | `tests/test_train.py`, `models/model_meta.json` |
| Замена активной модели | Старая невоспроизводимая v1.0 не содержала в энкодерах `reserved_room_type="B"` и `City Hotel` (~20 % синтетики скорилось как `A` с WARNING). Активная модель переобучена конвейером `py -m src.train --out models --backup`; прежние файлы — в локальном бэкапе `models/v1.0-backup_*`. | `model_meta.json`, `CONTEXT.md` |
| `load_baseline()` | Дообучение с baseline-CSV падало: в CSV метка `is_canceled`, а не `label`. Добавлены маппинг в `label`, очистка `clean_raw`, `None` при отсутствии файла, `ValueError` без колонки-метки. | `tests/test_retrain.py` (4 теста) |
| Автоприятие версии | Новая версия публикуется в `models/current` только при росте ROC-AUC; отклонённая остаётся в архиве с метриками (аудит-след). | `src/retrain.py`, прогон v3: 0.9406 < 0.9421 → `rejected` |
| Шкала данных | Признаки генератора и модели — в условных единицах датасета (ADR 0–540); рубли — только отображение (`adr × nights × ruble_rate`), в модель курс не попадает. | `src/generator.py`, `panel/app.py`, `CONTEXT.md` |
| Изоляция модуля | Панель не импортирует модель: только HTTP-вызовы; при недоступности ML-сервиса панель продолжает работать с БД и показывает предупреждения. | `src/scoring.py`, `panel/app.py` |
| UI-согласованность | Русские подписи статусов/результатов/исходов, валидация порогов (средний < высокий), явные подтверждения сохранения, предупреждение о заявках без прогноза, сроки задач в симулированном времени, `commit()` после записи настроек. | `panel/app.py` |
| Портативность путей и адресов | `model_versions.path` пишется относительно корня (`models/v{n}`, POSIX) — в таблице «Версии модели» нет абсолютных путей машины сборки; панель читает адрес API из `NIKA_API_URL`, который лаунчер заполняет по `--api-port`. | `tests/test_retrain.py`, `tests/test_launcher.py` |
| Демо-снимок | Чистое воспроизводимое состояние стенда (`data/snapshots/demo_start.db`: 120 закрытых заявок, без задач/версий/прогнозов) разворачивается `--demo`/`--fresh`/`reset_demo.bat` и исключает дрейф состояния между репетицией и защитой. | `scripts/make_demo_snapshot.py`, `tests/test_launcher.py` |
| Сборка на русской Windows | `requirements*.txt` — только ASCII, дочерний pip получает `PYTHONUTF8=1` (в локали cp1251 pip падал на UTF-8 комментариях); `pytest.ini` (`testpaths = tests`, `pythonpath = .`) — иначе pytest в портативной папке собирал бы `site-packages`, а встроенный Python с `._pth` не видит корень в `sys.path`. | `tests/test_portable.py`, сборка `dist/nika_demo` |

---

## 6. Тестирование

### 6.1. Стратегия

Применяется трёхуровневая проверка:

1. **Модульные автотесты (pytest, 27 тестов)** — детерминированные, без запуска
   сервисов: `run.py` импортируется по пути; предиктор тестируется на боевых
   артефактах `models/`; конвейер обучения — на синтетическом CSV в `tmp_path`;
   `load_baseline` — на временных CSV; сборщик портативной версии — на чистых
   хелперах (`._pth`, фильтр каталогов версий).
2. **Смоук- и интеграционные скрипты** (`scripts/_*.py`) — проверки API по HTTP,
   панели через `streamlit.testing.AppTest` (без браузера), полного контура
   (генерация → скоринг → задачи → время → дообучение) и диагностики окружения/БД.
3. **Ручная проверка по сценарию оператора** (раздел «Обзор» → демо-сценарий →
   скоринг → задачи → журнал → очередь → аналитика → дообучение; см.
   `docs/operator_guide.md`).

### 6.2. Автотесты

| Файл | Кол-во | Проверяемые свойства |
|---|---|---|
| `tests/test_launcher.py` | 10 | порты 8001/8501 и флаги по умолчанию; кастомные порты и `--no-panel`/`--no-browser`; `_port_open` различает свободный/закрытый порт; `_http_json`/`_http_text` возвращают `None` на закрытом порту; `_db_stats` помечает счётчики (пропуск, если БД ещё нет); `main(["--no-api","--no-panel"])` возвращает 1; флаги `--demo`/`--fresh`; `_panel_env` передаёт `NIKA_API_URL`; `_restore_snapshot` копирует снимок, сохраняя старую БД в `app.db.bak-*`, и возвращает `False` без снимка. |
| `tests/test_predictor.py` | 4 | детерминизм (`predict` дважды даёт одинаковую вероятность); неизвестная категория (`deposit_type="UnknownDeposit"`) не ломает прогноз; отсутствие большинства полей не ломает прогноз; согласованность `risk_level` с `HIGH_RISK`/`MED_RISK`. |
| `tests/test_retrain.py` | 4 | `load_baseline` преобразует `is_canceled` → `label`, удаляет утечки и `company`, заполняет пропуски (`children` → 0, `country` → PRT, `agent` → `'0'`/`'240.0'`) и считает `total_guests`/`total_nights`; отсутствующий файл → `None`; CSV без колонки-метки → `ValueError`; `_rel_path` даёт `models/v3` для пути в проекте и абсолютный путь вне корня. |
| `tests/test_train.py` | 6 | `clean_raw` удаляет утечки и `company`, заполняет пропуски, считает инженерные признаки; `resort_only` фильтрует отели; `FEATURE_ORDER == list(feature_columns.pkl)` боевых артефактов; `fit_encoders` обучается только на train и кодирует незнакомую категорию теста как `classes_[0]`; `evaluate` считает метрики из `y_test` (на заглушке: accuracy/precision/recall/f1 = 0.5, ROC-AUC = 0.75, матрица 1-1-1-1); сквозной `train_model` на синтетическом CSV (60 строк): md5, сплит 48/12, параметры, диапазон метрик, наличие 4 артефактов и сохранённый `FEATURE_ORDER`. |
| `tests/test_portable.py` | 3 | `_pth_lines` включает `python311.zip`, `.`, `Lib\site-packages`, `import site`; `_is_version_dir` принимает `v1`/`v12` и отсекает `v1.0-backup_*` и `current`; `requirements.txt`/`requirements-dev.txt` — только ASCII (pip читает их в локали ОС, на русской Windows это cp1251). |

Итого: **27 тестов** (10 + 4 + 4 + 6 + 3). Запуск из корня проекта:

```powershell
py -m pytest -q
```

### 6.3. Проверочные скрипты

| Скрипт | Что проверяет | Условия запуска |
|---|---|---|
| `scripts/_check_env.py` | Версии пакетов и наличие файлов → `env_report.txt` | без сервисов |
| `scripts/_db_state.py` | Счётчики БД и наличие baseline | после инициализации БД |
| `scripts/_enc_dbg.py` | Классы энкодеров и `feature_columns` | артефакты в `models/` |
| `scripts/_shap_dbg.py` | Работу SHAP TreeExplainer | установлен `shap` |
| `scripts/_api_check.py` | `/health`, одиночный/батч `/predict`, SHAP, fallback категорий, `/retrain` | ML-сервис запущен на :8001 |
| `scripts/_smoke_loop.py` | Контур: генерация → скоринг → задачи → время → дообучение | ML-сервис запущен |
| `scripts/_run_integration.py` | Сквозной интеграционный прогон с записью `integration.log` | поднимает API сам при необходимости |
| `scripts/_panel_smoke.py` | Панель без браузера (`AppTest`): вход, обход всех разделов, отсутствие исключений | зависимости установлены |

### 6.4. Результаты проверок

- `py -m pytest -q` — **27 passed** (все автотесты, включая тесты на боевых
  артефактах, синтетическом CSV и хелперах портативной сборки).
- Проверочные прогоны стенда: наполнение истории 120 закрытыми заявками
  (`scripts/seed_history.py 120`) → дообучение ≈ 16 с, версия v3 получила ROC-AUC
  0.9406 < 0.9421 активной v1.0 → статус `rejected`, активная модель не изменилась
  (защита от деградации работает).
- Диаграммы: все 14 исходников `docs/diagrams/*.mmd` отрендерены
  `@mermaid-js/mermaid-cli` без ошибок парсинга (exit code 0), SVG-копии лежат в
  `docs/diagrams/rendered/`; визуально проверено отсутствие пересечений линий и
  обрезанных подписей.

---

## 7. Развёртывание и эксплуатация

**Требования:** Python 3.11 (проверено на 3.11.9), пакеты из `requirements.txt`
(точные версии: pandas 3.1.2, scikit-learn 1.9.1, xgboost 3.2.0, fastapi 0.168.0,
streamlit 1.68.0, shap 0.51.0 и др.; `shap` нужен для локальных SHAP-факторов,
без него сервис работает с глобальной важностью); `requirements-dev.txt` добавляет
`pytest 9.2.0`. Пины версий обязательны для переносимой сборки: joblib-артефакты
XGBoost/sklearn чувствительны к версиям библиотек. ОС: Windows / Linux / macOS.
Для обучения базовой модели нужен `data/raw/hotel_bookings.csv` (или доступ в
Интернет для зеркала TidyTuesday в ноутбуке).

**Первый запуск:**

```powershell
py -m pip install -r requirements.txt   # или: py run.py --install
py run.py --check                       # диагностика: пакеты, артефакты, БД, порты
py run.py                               # API :8001 + панель :8501 + браузер
```

При первом запуске `run.py` сам создаёт `data/app.db` (схема, настройки, bcrypt-
пользователи, первая точка графика качества из `model_meta.json`) и каталоги
`logs/`. Логин: `admin / admin123` (второй оператор `reception / reception123`).
Остановка — `Ctrl+C` в окне лаунчера. Логи процессов: `logs/api.log`,
`logs/panel.log`. На Windows доступен двойной клик по `run.bat`, на Linux/macOS —
`./run.sh`.

**Ручной запуск в отдельных терминалах** (если нужен отладочный режим):

```powershell
python scripts/init_db.py
uvicorn app.main:app --port 8001     # терминал 1
streamlit run panel/app.py           # терминал 2
```

**Обновление модели:** штатно — через контур дообучения (панель → «Аналитика модели»
→ «Дообучение») либо переобучением базовой модели
`py -m src.train --out models --backup`; сервис подхватывает новые артефакты по
`POST /model/reload` (или автоматически при `promoted`). Прежние файлы при
`--backup` сохраняются в `models/v1.0-backup_ГГГГММДД_ЧЧММСС/`.

**Демонстрация контура без baseline-датасета:** `py scripts/seed_history.py 120`
(создаёт историю закрытых заявок за прошлые недели) → «Запустить дообучение».
**Сброс стенда:** `py run.py --reinit` (пустая БД; старая — в `data/app.db.bak-*`)
или `py run.py --fresh` (вернуть чистый демо-снимок: 120 закрытых заявок).

**Портативная демонстрационная сборка (защита на чужом ПК).** Для показа на ПК
без Python и интернета собирается автономная папка `dist/nika_demo`
(Windows embeddable Python 3.11.9 + пакеты из `requirements-dev.txt` в
`python/Lib/site-packages` + проект + модели + демо-снимок + baseline CSV;
проверенная сборка — 734 МБ, пакеты 695 МБ, zip-архив ≈ 287 МБ):

```powershell
py scripts/make_demo_snapshot.py   # снимок БД: 120 закрытых заявок (43 отмены, 77 заездов), ~76 КБ
py scripts/build_portable.py       # состав, embeddable Python, пакеты, zip + SHA256
```

На целевом ПК: скопировать `nika_demo` на локальный диск (`C:\nika_demo`),
запустить `demo.bat` (демо-режим: разворачивает снимок, поднимает сервис и панель,
открывает браузер) или `reset_demo.bat` (сброс к снимку). Полный состав поставки,
проверка на чистой ВМ, ограничения и чек-лист дня защиты — в `docs/portable_demo.md`.

**Эксплуатационные замечания:** процессы слушают только `127.0.0.1`; ML-сервис не
имеет собственной аутентификации (рассчитан на локальный контур с панелью);
пароли панели хранятся в БД только в виде bcrypt-хешей; артефакты `models/*.pkl` и
`data/app.db` в git не коммитятся — переносятся копированием или переобучаются.

---

## 8. Ограничения и направления развития

**Ограничения текущей реализации:**

1. **Один узел, SQLite.** Комплекс рассчитан на одну рабочую станцию; при
   параллельной записи из нескольких экземпляров панели возможны блокировки SQLite.
2. **Планировщик в процессе панели.** APScheduler живёт внутри процесса Streamlit
   (один на процесс через `@st.cache_resource`); при запуске нескольких реплик
   панели фоновая генерация и «проживание» времени будут дублироваться.
3. **Состояние задач дообучения в памяти.** Словарь `_JOBS` не сохраняется между
   перезапусками ML-сервиса; параллельный запуск нескольких дообучений не
   блокируется.
4. **Зависимость от baseline и синтетики.** Качество дообучения определяется
   объёмом и репрезентативностью накопленных исходов; генератор воспроизводит
   распределения датасета приближённо и предназначен для демонстрационного стенда.
5. **Пороги и приёмка.** Пороги риска (0.70/0.30) задаются экспертно; приёмка
   версии — только по ROC-AUC, без проверки калибровки, стабильности по сегментам
   и дрейфа входных данных.
6. **Безопасность.** ML-сервис без аутентификации и TLS, процессы слушают
   `127.0.0.1`; учётные записи панели — демонстрационные (без ролей и аудита
   действий пользователей).
7. **Инфраструктура.** Docker и MLflow сознательно не используются: версионирование
   выполнено каталогами `models/v{n}/` и `models/current/` с метаданными JSON.
8. **Портативная сборка.** Автономная поставка для показа (`dist/nika_demo`) ориентирована
   на Windows x64 (официальный embeddable Python 3.11.9, ~0.73 ГБ); для Linux/macOS нужна
   отдельная сборка. Сама поставка в git не коммитится и пересобирается
   `scripts/build_portable.py` (см. `docs/portable_demo.md`).

**Направления развития:** контейнеризация (Docker Compose: API + панель + БД),
вынос фоновых задач и дообучения в очередь (Celery/RQ) с сохранением статусов,
мониторинг дрейфа (PSI/KS по признакам) и качества по сегментам, cost-sensitive
подбор порогов по стоимости ошибок, активный отбор заявок для разметки,
аутентификация и роли в REST API, коннекторы к реальным PMS (экспорт/импорт заявок),
расширение признаков (сезонность, история гостя, погода/события).

---

## 9. Перечень диаграмм

Все диаграммы выполнены в едином стиле (описание — `docs/diagrams/STYLE.md`),
исходники — `docs/diagrams/*.mmd`, отрендеренные SVG — `docs/diagrams/rendered/`.

| № | Файл | Тип UML/Mermaid | Содержание | Рисунок |
|---|---|---|---|---|
| 1 | `01_use_case.mmd` | Use case | Акторы (администратор, планировщик, ML-сервис) и 13 прецедентов | 3 |
| 2 | `02_component.mmd` | Component | Панель, ML-сервис, хранилища и связи между ними | 1 |
| 3 | `03_deployment.mmd` | Deployment | Процессы на рабочей станции, артефакты, файловая система | 2 |
| 4 | `04_class_domain.mmd` | Class | Сущности БД, перечисления, связи | 5 |
| 5 | `05_class_ml_services.mmd` | Class | `RetrainJob`, `TrainingPipeline`, `CancellationPredictor`, артефакты | 6 |
| 6 | `06_sequence_predict.mmd` | Sequence | Расчёт прогноза, SHAP, запись в БД | 13 |
| 7 | `07_sequence_operator_loop.mmd` | Sequence | Фоновый тик, задачи, действия и фиксация исхода | 14 |
| 8 | `08_sequence_retrain.mmd` | Sequence | Асинхронное дообучение и приёмка версии | 9 |
| 9 | `09_activity_retrain.mmd` | Activity | Алгоритм дообучения с развилками (`skipped`, `promoted`, `rejected`) | 8 |
| 10 | `10_state_booking.mmd` | State machine | Жизненный цикл заявки | 12 |
| 11 | `11_state_model_version.mmd` | State machine | Жизненный цикл версии модели | 10 |
| 12 | `12_er_model.mmd` | ER | Физическая модель данных SQLite (6 таблиц) | 4 |
| 13 | `13_activity_train_pipeline.mmd` | Activity | Воспроизводимое обучение v1.0 | 7 |
| 14 | `14_closed_loop.mmd` | Flow | Замкнутый контур «прогноз → действие → исход → дообучение» | 11 |

Команды проверки/перегенерации:

```powershell
py -m pytest -q                                  # 27 passed
py run.py --check                                # диагностика окружения
mmdc -i docs/diagrams/02_component.mmd -o docs/diagrams/rendered/02_component.svg -b white
```

---

## 10. Сокращения и глоссарий

| Термин | Значение |
|---|---|
| ВКР | Выпускная квалификационная работа |
| PMS | Property Management System — система управления гостиницей |
| ML-модуль / ML-сервис | Компонент прогнозирования (`src/predictor.py`) и его REST-обёртка (`app/main.py`) |
| `p_cancel` | Прогнозируемая вероятность отмены заявки, 0…1 |
| Уровень риска | «Низкий» / «Средний» / «Высокий» по порогам `medium_risk` / `high_risk` |
| Baseline | Открытый датасет Kaggle «Hotel Booking Demand» (`data/raw/hotel_bookings.csv`) |
| v1.0 | Базовая модель, обученная на baseline воспроизводимым конвейером |
| v{n} / `current` | Версия, полученная дообучением / активный каталог артефактов |
| Размеченный исход | Заявка в статусе `canceled`, `checked_in` или `no_show` с `outcome_at` |
| Замкнутый контур | Цикл «прогноз → рекомендация → действие → исход → дообучение» |
| ADR | Average Daily Rate — средняя стоимость ночи в условных единицах датасета |
| SHAP | SHapley Additive exPlanations — метод объяснения вклада признаков |
| ROC-AUC | Площадь под ROC-кривой — метрика качества ранжирования (критерий приёмки версии) |
| Recall | Полнота — доля найденных отмен (приоритетная бизнес-метрика) |
| Симулированное время | Условные часы стенда: UTC + `sim_offset_hours`, ускоряемые `sim_speed` |
| APScheduler | Библиотека фонового планировщика (тик панели каждые 20 с) |

---

*Документ подготовлен по состоянию репозитория на декабрь 2026 г.; синхронизация с
кодом подтверждена прогоном автотестов и рендером диаграмм.*

