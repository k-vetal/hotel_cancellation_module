"""Смоук-тест панели через streamlit.testing.AppTest (без браузера)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))
from streamlit.testing.v1 import AppTest

at = AppTest.from_file(str(ROOT / "panel" / "app.py"), default_timeout=180)
at.run()
print("старт: исключения:", [e.value for e in at.exception])
print("старт: заголовки:", [t.value for t in at.title])

at.text_input[0].set_value("admin")
at.text_input[1].set_value("admin123")
at.button[0].click()
at.run()
print("после входа: исключения:", [e.value for e in at.exception])

nav = at.radio(key="nav_page")
print("разделы:", nav.options)

for page in nav.options:
    at.radio(key="nav_page").set_value(page)
    at.run()
    print(f"[{page}] исключения: {[e.value for e in at.exception]} "
          f"| dataframe: {len(at.dataframe)} | кнопок: {len(at.button)}")

at.radio(key="nav_page").set_value("Журнал заявок")
at.run()
if at.selectbox:
    options = at.selectbox[0].options
    print("карточка: вариантов заявок:", len(options))
    if options:
        at.selectbox[0].set_value(options[0])
        at.run()
        print("карточка выбрана:", options[0], "| исключения:",
              [e.value for e in at.exception], "| tabs:", len(at.tabs))

# --- настройки должны реально сохраняться в БД (commit, не только st.success) ---
from src.database import connect, get_setting, set_setting  # noqa: E402

conn = connect()
before = get_setting(conn, "high_risk", "0.70")
conn.close()

at.radio(key="nav_page").set_value("Настройки")
at.run()
at.slider[0].set_value(0.75)
for btn in at.button:
    if "Сохранить настройки" in btn.label:
        btn.click()
        break
at.run()
conn = connect()
after = get_setting(conn, "high_risk", "")
set_setting(conn, "high_risk", before)  # возвращаем исходное значение
conn.commit()
conn.close()
print(f"настройки: high_risk {before} -> {after} (восстановлено {before}) | исключения:",
      [e.value for e in at.exception])
assert after == "0.75", "настройки не сохранились в БД"

print("PANEL SMOKE OK")
