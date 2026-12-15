#!/usr/bin/env sh
# Запуск проекта на Linux/macOS: ML-сервис + панель оператора.
# Аргументы пробрасываются в run.py (например: ./run.sh --check).
cd "$(dirname "$0")" || exit 1
exec python3 run.py "$@"
