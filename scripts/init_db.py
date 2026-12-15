"""Инициализация БД и настроек по умолчанию."""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.database import init_db

if __name__ == "__main__":
    init_db()
    print("БД инициализирована: data/app.db")
