# Настройка окружения (локальная машина)

Целевая конфигурация: Arch Linux, NVIDIA RTX 4070 Laptop (8 ГБ VRAM), 16 ГБ RAM.

## 1. Драйвер NVIDIA

```bash
sudo pacman -S nvidia nvidia-utils   # для стандартного ядра linux
# для linux-zen/lts: nvidia-dkms + соответствующие headers
nvidia-smi                            # должен показать GPU и версию драйвера
```

CUDA Toolkit из pacman **не нужен** — CUDA-рантайм поставляется внутри wheel'ов PyTorch.
Для RTX 4070 (Ada, sm_89) используем сборку cu128 (драйвер ≥ 570). Если драйвер старше —
в `scripts/setup_env.sh` замените индекс на `cu126`.

## 2. Python

Рекомендуется Python 3.12. На Arch системный python может быть 3.13 — он тоже
поддерживается torch, но 3.12 надёжнее для экосистемы. Варианты:

```bash
# вариант A: системный (что есть)
python3 --version

# вариант B: 3.12 через uv (быстро, без AUR)
sudo pacman -S uv
uv python install 3.12
PY_BIN="$(uv python find 3.12)" bash scripts/setup_env.sh
```

## 3. Установка

```bash
git clone https://github.com/Teru3301/Diffusion-LM.git
cd Diffusion-LM
git checkout dev/env-setup        # или ветку, которую я указал в задаче
bash scripts/setup_env.sh
```

Скрипт создаст `.venv`, поставит torch (cu128) и зависимости из `requirements.txt`,
затем запустит `scripts/check_env.py`.

## 4. Проверка

```bash
source .venv/bin/activate
python scripts/check_env.py
```

Ожидаемый вывод (примерно):

```
Python: 3.12.x
PyTorch: 2.x.x+cu128
CUDA доступна: True
GPU: NVIDIA GeForce RTX 4070 Laptop GPU (8.0 GiB, sm_89)
bfloat16: OK
Смоук-тест bf16 matmul на GPU: OK
Все зависимости импортируются: OK
```

Пришлите мне этот вывод (или текст ошибки) — по нему я подтвержу, что окружение готово.

## Частые проблемы

| Симптом | Причина / решение |
|---|---|
| `Failed to initialize NVML: Driver/library version mismatch` | драйвер обновился, а в ядре загружен старый модуль: `sudo pacman -Syu` и **перезагрузка** |
| `CUDA доступна: False` | драйвер не загружен (`nvidia-smi`), либо torch поставился CPU-версией — переустановите с CUDA-индексом |
| `nvidia-smi` не найден | `sudo pacman -S nvidia nvidia-utils`, перезагрузка |
| OOM при обучении | уменьшаем batch size / включаем gradient checkpointing — сообщите мне, подстрою конфиг |
| мало места на `/` | venv и кэш HF можно перенести: `export HF_HOME=~/D/hf-cache`, venv создавайте на `/home` |

Место на диске: torch+зависимости ≈ 6–8 ГБ. Кэш датасетов HF по умолчанию в `~/.cache/huggingface`.
