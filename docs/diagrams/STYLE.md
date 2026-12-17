# Единый стиль диаграмм проекта

Все диаграммы в этом каталоге — исходники Mermaid (`.mmd`) с одинаковым
оформлением. Правила ниже обязательны для новых и изменяемых диаграмм:
благодаря им набор выглядит как единая серия и не содержит пересечений линий.

## 1. Подключение и шрифты

Каждый файл начинается с комментария-заголовка (название диаграммы, тип UML,
ссылка на этот файл), затем — строка `%%{init: ...}%%` с темой `base`:

- шрифт `Segoe UI, Arial, sans-serif`, размер `14px` (`13px` для классов и ER);
- заливка узлов `#eef4fb`, обводка `#2f5d8a`, текст `#1b2a3a`;
- линии `#54657a`, подписи рёбер на белом фоне (`edgeLabelBackground: #ffffff`);
- фон и рамка групп (`subgraph`): `#f7fafc` / `#9db4c8`;
- `flowchart.curve: linear` — только прямые/ортогональные линии, без «пружин».

Для `classDiagram`, `erDiagram` и `stateDiagram-v2` шрифт задаётся ещё и
top-level параметром `"fontFamily":"Segoe UI, Arial, sans-serif"` в том же
`init`-блоке: иначе эти рендереры берут шрифт по умолчанию (с засечками).

Для `flowchart`-диаграмм: `nodeSpacing` 38–42, `rankSpacing` 46–70, `padding: 10`,
`useMaxWidth: true`; для плотных схем деятельности допускается
`wrappingWidth: 360` вместо стандартных 200 px. Для `sequenceDiagram`:
`mirrorActors: false`, `wrap: true`, `width` 165–175. Для `erDiagram`:
`entityPadding: 12`, `fontSize: 12`, `useMaxWidth: true`.

## 2. Палитра классов (`classDef`)

| Роль | Класс | Заливка | Обводка | Текст | Где применяется |
|---|---|---|---|---|---|
| Внешний актор / артефакт | `external` | `#f4f5f7` | `#7a8794`, `stroke-dasharray:5 4` | `#333333` | пользователь, браузер, внешние библиотеки |
| Прецедент / сущность | `usecase`, `entity` | `#eef4fb` | `#3b6ea5` / `#2f5d8a` | `#1b2a3a` | варианты использования, таблицы-сущности |
| Компонент / модуль | `component` | `#e8f1fb` | `#2f5d8a` | `#12263a` | `panel/app.py`, `app/main.py`, версия модели |
| Сервис / процесс | `service` | `#eaf5ea` | `#3f7d3f` | `#1d3b1d` | скоринг, задачи, дообучение, лаунчер |
| Хранилище / артефакт | `storage`, `artifact` | `#fdf3e2` | `#b5762a` | `#4a3210` | SQLite, `models/`, CSV, перечисления |
| Развилка / решение | `decision` | `#fff8e1` | `#b58900` | `#3b2f00` | ромбы на диаграммах деятельности |
| Начало / конец | `terminal` | `#eceff1` | `#54657a` | `#1b2a3a` | `((●))`, `((◉))`, терминаторы `([...])` |
| Служебная сущность | `support` | `#f7fafc` | `#7a8794` | `#333333` | `settings`, вспомогательные классы |

Для `classDiagram` принято: `entity` (`#eef4fb`/`#2f5d8a`), `service`
(`#eaf5ea`/`#3f7d3f`), `artifact` (`#fdf3e2`/`#b5762a`), `external`
(`#f4f5f7`/`#7a8794`, пунктир), `enum` (`#fdf3e2`/`#b5762a`), `support`
(`#f7fafc`/`#7a8794`).

Для `stateDiagram-v2`: `activeState` (`#e8f1fb`/`#2f5d8a`), `candidateState`
(`#eaf5ea`/`#3f7d3f`), `outcomeState`, `rejectedState` (`#fdf3e2`/`#b5762a`).

## 3. Компоновка без пересечений

1. **Группы вместо длинных связей.** Компоненты и участники объединяются в
   `subgraph` по слоям (панель, ML-сервис, данные); связи идут между группами,
   а не «через» чужие узлы.
2. **Направление потока.** Иерархии и конвейеры — `flowchart TB`; поток
   «вход → обработка → хранение» — `flowchart LR`; цикл обратной связи —
   вертикальная цепочка с одним возвратным ребром (`-.->`).
3. **Подписи рёбер обязательны.** На каждом ребре указывается метод, эндпоинт
   или условие (`-->|"POST /predict"|`), чтобы не было двусмысленных линий.
4. **Один уровень вложенности.** Внутри `subgraph` — не более одного вложенного
   уровня; вершины не пересекают границы чужих групп.
5. **Ромбы — только на диаграммах деятельности.** Ветвление `alt/opt/loop` в
   последовательностях, состояния — в `stateDiagram-v2`.
6. **Точность по коду.** Имена функций, эндпоинтов, таблиц и значений
   (`status`, `task_type`, `result`) берутся из исходников: `app/main.py`,
   `src/scoring.py`, `src/tasks.py`, `src/retrain.py`, `src/generator.py`,
   `src/database.py`, `panel/app.py`.

## 4. Опись диаграмм

| Файл | Тип | Содержание |
|---|---|---|
| `01_use_case.mmd` | Use case | Акторы и 13 прецедентов модуля |
| `02_component.mmd` | Component | Панель, ML-сервис, данные и связи между ними |
| `03_deployment.mmd` | Deployment | Размещение процессов на рабочей станции |
| `04_class_domain.mmd` | Class | Сущности БД, перечисления, связи |
| `05_class_ml_services.mmd` | Class | Классы и модули ML-слоя и дообучения |
| `06_sequence_predict.mmd` | Sequence | Расчёт прогноза, SHAP, запись в БД |
| `07_sequence_operator_loop.mmd` | Sequence | Фоновый тик, задачи, действия оператора |
| `08_sequence_retrain.mmd` | Sequence | Асинхронное дообучение и приёмка версии |
| `09_activity_retrain.mmd` | Activity | Алгоритм дообучения с развилками |
| `10_state_booking.mmd` | State | Жизненный цикл заявки |
| `11_state_model_version.mmd` | State | Жизненный цикл версии модели |
| `12_er_model.mmd` | ER | Физическая модель данных SQLite |
| `13_activity_train_pipeline.mmd` | Activity | Воспроизводимое обучение v1.0 |
| `14_closed_loop.mmd` | Flow | Замкнутый контур «прогноз → действие → исход → обучение» |

## 5. Рендер и проверка

Готовые SVG-копии всех диаграмм лежат в `docs/diagrams/rendered/` и встроены в
`docs/technical_description.md`. Они перегенерируются из `.mmd` командой:

```powershell
mmdc -i docs/diagrams/01_use_case.mmd -o docs/diagrams/rendered/01_use_case.svg -b white
```

(для локального запуска без Chromium: `-p puppeteer-config.json` с
`executablePath` на Edge/Chrome).

Любой из способов:

- VS Code: расширение *Markdown Preview Mermaid Support* — предпросмотр `.md`
  или вставка блока ```` ```mermaid ```` в `docs/technical_description.md`;
- CLI: `mmdc -i docs/diagrams/<файл>.mmd -o out/<файл>.svg` (пакет
  `@mermaid-js/mermaid-cli`);
- онлайн: https://mermaid.live (вставить содержимое `.mmd`).

Перед коммитом проверяется: диаграмма парсится без ошибок, подписи не
обрываются, линии не пересекают вершины и рамки групп.
