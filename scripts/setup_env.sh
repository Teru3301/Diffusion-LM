#!/usr/bin/env bash
# Diffusion-LM: установка окружения (Arch Linux / любой Linux с NVIDIA CUDA).
# Использование: bash scripts/setup_env.sh
set -euo pipefail
cd "$(dirname "$0")/.."

VENV_DIR=".venv"
PY_BIN="${PY_BIN:-python3.12}"

echo "==> [1/5] Проверка драйвера NVIDIA"
if command -v nvidia-smi >/dev/null 2>&1; then
    if ! nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader; then
        echo "ВНИМАНИЕ: nvidia-smi завершился с ошибкой."
        echo "Если это 'Driver/library version mismatch' (частое на Arch после обновления):"
        echo "  sudo pacman -Syu && reboot  — после перезагрузки модуль ядра совпадёт с библиотеками."
        echo "Установка продолжается; CUDA-проверка в конце покажет False до перезагрузки."
    fi
else
    echo "ВНИМАНИЕ: nvidia-smi не найден. Установите драйвер: sudo pacman -S nvidia nvidia-utils"
    echo "Продолжаю установку (torch можно использовать и на CPU)."
fi

echo "==> [2/5] Поиск Python"
if ! command -v "$PY_BIN" >/dev/null 2>&1; then
    echo "python3.12 не найден, пробую python3..."
    PY_BIN=python3
fi
"$PY_BIN" --version
# На Arch системный Python может быть 3.13 — torch его поддерживает,
# но 3.12 предпочтительнее для совместимости экосистемы.

echo "==> [3/5] Создание venv: $VENV_DIR"
if [ ! -d "$VENV_DIR" ]; then
    "$PY_BIN" -m venv "$VENV_DIR"
fi
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"
python -m pip install --upgrade pip wheel

echo "==> [4/5] Установка PyTorch с CUDA 12.8"
# Индекс cu128 покрывает RTX 40xx (Ada, sm_89). Если у вас CUDA-драйвер старше 570,
# замените на cu126: https://download.pytorch.org/whl/cu126
pip install torch --index-url https://download.pytorch.org/whl/cu128

echo "==> [5/5] Установка остальных зависимостей"
pip install -r requirements.txt

echo ""
echo "==> Проверка окружения"
python scripts/check_env.py

echo ""
echo "Готово. Активация окружения: source $VENV_DIR/bin/activate"
