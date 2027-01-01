# CDLM — журнал экспериментов

> **Архив экспериментальной истории проекта.** Этот файл хранит подробные протоколы, конфигурации, команды, диагностические наблюдения, validation-метрики, отрицательные результаты и исследовательские выводы. Нумерация исходных разделов сохранена для удобства ссылок.
>
> Канонический контекст проекта, актуальные архитектурные решения и рабочие правила: [docs/PROJECT_CONTEXT.md](PROJECT_CONTEXT.md). Оба документа ведутся в ветке `dev/docs-source-of-truth`.

## Как пользоваться журналом

- Разделы ниже перенесены из прежнего монолитного `PROJECT_CONTEXT.md`; основное содержание сохранено без переписывания, вместе с датами, ссылками, командами и историческими статусами.
- §3.2.7 содержит ранний протокол NCM Balanced Prefix Training.
- §§11–13 содержат историю реализации и экспериментов: encoder/tokenizer, NCM training, Gaussian shaping, L1 diagnostics, Wavelet и Fourier ablations.
- Исторические результаты не следует считать текущим архитектурным решением без проверки статуса. Текущие решения и краткий актуальный статус находятся в `PROJECT_CONTEXT.md`.
- Новые подробные экспериментальные записи добавлять сюда. В `PROJECT_CONTEXT.md` обновлять только краткое резюме, если результаты меняют текущее состояние проекта или влияют на решение.

---

## 3.2.7. Эксперимент NCM Balanced Prefix Training (исторический протокол)

### 3.2.7. Эксперимент NCM Balanced Prefix Training (2026-12-30)

**Решение пользователя:** согласован отдельный контролируемый эксперимент по равномерному обучению реконструкции на всех префиксах иерархии. Кодовая ветка: `dev/ncm-balanced-prefix-training`, базовая точка — `dev/ncm-tokenizer-eval-hardening` на commit `6286b8d873bd784e14992ef7691ac44caca3be0d`.

#### Мотивация и исходные наблюдения

Для checkpoint `runs/ncm-russian-tokenizer-kmeans-85000/checkpoints/latest.pt` (step 85,000) полная validation-оценка на 3,654 sequences дала следующий corpus WER:

| Уровень | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| WER | 105.694% | 99.620% | 96.458% | 94.350% | 91.851% | 90.988% | 89.111% | 83.030% | 78.657% | 72.137% | 63.830% | 15.245% |

Checkpoint config подтверждён локально: `fine_drop_prob=0.5`, `fine_drop_min_keep=1`, 12 уровней. Существующая реализация в 50% microbatches выбирает полный префикс, а в оставшихся 50% равномерно выбирает один из префиксов 1–11. Поэтому вероятность выбора каждого из первых 11 префиксов составляет примерно 4.545%, а полного префикса — 50%.

Диагностика на 32 batches / 64 samples не выявила полного схлопывания Encoder или codebooks: feature RMS 1.1112; effective rank residual-векторов на поздних уровнях около 200–213 из 256; на Level 12 использовалось 332/512 кодов, perplexity 185.43. Эти локальные диагностические оценки не являются полной статистикой датасета и сами по себе не доказывают причину плохой реконструкции ранних префиксов.

Восьмисэмпловые реконструкции показали постепенное улучшение Level 8 → 11, затем существенный прирост на Level 12; при этом в финальном префиксе остаются лексические ошибки, повторы и повреждения имён/редких терминов. Уровень 12 содержит 256 позиций — равную исходной длине последовательности, что является отдельным фактором интерпретации скачка качества.

#### Гипотеза эксперимента

Дисбаланс прямого текстового reconstruction CE между префиксами может быть одной из причин слабого качества ранних уровней. Проверяем это отдельным экспериментом, не утверждая заранее, что именно этот фактор является единственной или главной причиной.

#### Единственное планируемое изменение

Добавить training-only параметр `--prefix-sampling-strategy`:

- `legacy_nested_dropout` — значение по умолчанию; полностью сохраняет прежнее поведение и обратную совместимость.
- `uniform` — на каждом training microbatch равномерно выбирает одно целое число уровней из `1..num_levels`, то есть каждый из 12 префиксов имеет вероятность 1/12.

Выбранный префикс используется для прямого token-level reconstruction CE. Существующий commitment/quantization loss продолжает рассчитываться по всем уровням; EMA codebooks также продолжают обновляться на всех уровнях. Архитектура, веса, число уровней, длины уровней, размеры codebooks, датасет и tokenizer не меняются. Стратегия не включается в `NCMTokenizerConfig`, поэтому её переключение не меняет state-dict/model config и позволяет загрузить исходный checkpoint без изменения архитектурных параметров. Выбранная стратегия сохраняется в новых checkpoint и train-log records.

#### Протокол сравнения

1. Сохранить исходные `latest.pt` (85k) и `best.pt` (69k) как неизменяемые baseline-кандидаты.
2. Обучать новый запуск в отдельном run directory, возобновив модель и optimizer state из 85k checkpoint; не перезаписывать исходный run directory.
3. До обучения проверить CLI, unit tests, backward compatibility старого checkpoint/config и фактическую частоту выбора каждого префикса.
4. После запуска оценить все 12 уровней на тех же 3,654 validation sequences и тем же tokenizer/нормализацией; сравнивать corpus CER/WER, exact sequence accuracy, per-level CE/token accuracy и качественные реконструкции.
5. Считать эксперимент успешным не только при сохранении приемлемого Level 12, но и при заметном улучшении уровней 1–11 и более постепенной coarse-to-fine кривой. Не менять одновременно архитектуру или codebook-параметры.

**Статус реализации (2026-12-30):** код реализован в `dev/ncm-balanced-prefix-training`, HEAD `dc57c2114527d5de0f11a08202bea92f2b2e7a59`; открыт [PR #2](https://github.com/Teru3301/Diffusion-LM/pull/2) в `dev/ncm-tokenizer-eval-hardening`. GitHub Actions run [52782982748](https://github.com/Teru3301/Diffusion-LM/actions/runs/52782982748) завершился успешно: `compileall` прошёл, `pytest -q` — **36 passed**. Обучение и GPU-эксперимент ещё не запускались. Исходный checkpoint 85k и исходный run directory не изменялись.

---

## История реализации и экспериментов (исходная нумерация §§11–13)

## 11. Реализация обучающего контура Encoder Stage 1 (2026-12-29)

### 11.1. Выбранный корпус

Для первого воспроизводимого эксперимента выбран датасет [`wikimedia/wikipedia`](https://huggingface.co/datasets/wikimedia/wikipedia), конфигурация `20231101.ru`. Используется очищенный текст статей русской Википедии. Версия репозитория датасета закреплена commit SHA `90f4255398cf28a623e5843079bd99bce484e8ba`, чтобы подготовка корпуса не зависела от будущих обновлений датасета. Источник указывает лицензии CC BY-SA 3.0 и GFDL; при дальнейшей публикации производных данных следует сохранять требования этих лицензий.

Корпус загружается в streaming-режиме. По умолчанию подготовка ограничена 20 000 статьями, BPE-токенизатор обучается на потоке до 20 000 статей, а для validation выделяется 5% статей. Streaming-поток предварительно перемешивается с фиксированными `shuffle_seed=42` и `shuffle_buffer_size=10000`. Разделение train/validation выполняется по стабильному хешу ID статьи до нарезки на чанки: фрагменты одной статьи не могут одновременно оказаться в обеих выборках.

Параметры подготовки по умолчанию: byte-level BPE, vocabulary size 32 000, специальные токены `[PAD]`, `[UNK]`, `[BOS]`, `[EOS]`, длина чанка 256 токенов. Это экспериментальная конфигурация, а не утверждённые финальные параметры CDLM. Сырые бинарные данные и tokenizer сохраняются в `data/encoder-wikipedia-ru/`; этот каталог исключён из Git через `.gitignore`.

### 11.2. Реализованные компоненты

Код находится в ветке `dev/encoder-training` (на момент записи: commit `c73656e0ea99965285d7893697b6510cf6543d8b`):

- `cdlm/encoder/data.py` — streaming-загрузка, детерминированное перемешивание, обучение BPE и запись фиксированных бинарных чанков.
- `scripts/prepare_encoder_data.py` — отдельный этап подготовки корпуса и сохранения `metadata.json` + `tokenizer.json`.
- `scripts/train_encoder.py` — обучение текущего `ResidualNCMEncoder` с диагностическим reconstruction objective по всем префиксам.
- `scripts/evaluate_encoder.py` — печать validation-примеров рядом с реконструкцией каждого префикса, CE и token accuracy.
- `tests/test_encoder_data.py` — тесты стабильного разбиения, создания чанков и special tokens.

Training loop использует AdamW, warmup + cosine decay, gradient accumulation, clipping градиентов, BF16 autocast на CUDA (на CPU autocast отключается), JSONL-логирование и checkpoint/resume. Стартовые настройки CLI: micro-batch 2, gradient accumulation 4, 3 эпохи, лимит 2 000 optimizer steps. Эти настройки — практичная отправная точка для GPU с 8 ГБ VRAM, не гарантированная оценка скорости или потребления памяти. На каждом validation прогоне записываются CE и token accuracy отдельно для каждого prefix-level. Создаются `latest.pt` и `best.pt` в `runs/encoder-wikipedia-ru/checkpoints/`.

**Граница эксперимента:** обучается только текущий энкодер с временной диагностической token reconstruction head. Это не обучение финального NCM Decoder, не обучение continuous intermediate H и не обучение diffusion decoder. Успешное снижение diagnostic CE само по себе не доказывает семантическую ёмкость S, целевую ёмкость 50–100 русских слов или пригодность представления для merge. К этим выводам можно переходить только после анализа per-level метрик, реконструкций и обобщения на длины, не использованные в обучении.

### 11.3. Команды первого запуска

Во всех новых терминалах сначала активировать виртуальное окружение:

```bash
git fetch origin
git switch dev/encoder-training
source .venv/bin/activate
python -m pytest -q
python scripts/prepare_encoder_data.py \
  --max-articles 20000 \
  --tokenizer-articles 20000 \
  --sequence-length 256
python scripts/train_encoder.py \
  --device auto \
  --batch-size 2 \
  --grad-accum-steps 4 \
  --epochs 3 \
  --max-steps 2000
```

После обучения можно просмотреть исходные validation-фрагменты и реконструкции каждого префикса (в новом терминале снова активировать окружение):

```bash
source .venv/bin/activate
python scripts/evaluate_encoder.py \
  --checkpoint runs/encoder-wikipedia-ru/checkpoints/best.pt \
  --split validation \
  --num-examples 4
```

Данные скачиваются с Hugging Face при подготовке корпуса; для этого шага требуется сетевой доступ. Если обучение прервано, после активации окружения его можно продолжить из последнего checkpoint:

```bash
source .venv/bin/activate
python scripts/train_encoder.py \
  --resume runs/encoder-wikipedia-ru/checkpoints/latest.pt \
  --max-steps 4000
```

Подготовленный корпус сохраняется локально и повторно используется без скачивания и токенизации, если каталог не удалять. Для принудительной пересборки датасета использовать `--overwrite`.

### 11.4. Статус проверки

Код и тесты добавлены в ветку, но в среде ассистента не удалось клонировать GitHub-репозиторий из-за отсутствия сетевого DNS-доступа; поэтому локальный `pytest`, подготовка Wikipedia subset и GPU training **не запускались**. До получения пользовательских логов нельзя утверждать, что pipeline прошёл проверку в целевом окружении. Первый обязательный шаг — выполнить `python -m pytest -q`; затем подготовить корпус и провести короткий тренировочный запуск.

### 11.5. Исправление совместимости tokenizers (2026-12-29)

Первый пользовательский запуск показал, что установленная версия `tokenizers 1.0.1` несовместима с используемым кодом обучения BPE: в ней отсутствуют `tokenizers.trainers` и `BpeTrainer`. Поэтому предыдущая попытка исправить импорт через `from tokenizers.trainers import BpeTrainer` не решила проблему.

Уточнение по API: ветка `tokenizers 1.x` содержит breaking changes относительно прежнего Python API; документация Hugging Face для trainers указывает, что этот API относится к прежней поверхности и требует отдельной миграции. Версия `0.23.1` поддерживает Python 3.14 и сохраняет ожидаемый `tokenizers.trainers.BpeTrainer` API. Источники: [release notes 0.23.1](https://github.com/huggingface/tokenizers/releases/tag/v0.23.1), [Python trainers API](https://huggingface.co/docs/tokenizers/python/master/quicktour.html).

Исправление теперь делается на уровне зависимости, а не новым угадыванием пути импорта:
- В `requirements.txt` ветки `dev/encoder-training` закреплён диапазон `tokenizers>=0.23.1,<1.0`.
- Импорт `BpeTrainer` в `cdlm/encoder/data.py` остаётся `from tokenizers.trainers import BpeTrainer`, как ожидает API 0.x.
- Commit ограничения зависимости: `0960bce1a7be0a63ed1a09f450c42eab34e1dcfd`.

Диагностика пользователя: Python `3.14.10`, `tokenizers 1.0.1`, `pip check` не обнаружил конфликтов. Повторный запуск тестов после commit `decebe16f25bb9b0f7fc5bacc36cd6e911db6061` всё ещё завершился с одним падением и девятью успешными тестами; причина установлена как несовместимая major-версия библиотеки, а не повреждённое окружение.

Для применения ограничения в существующем окружении выполнить `python -m pip install --upgrade "tokenizers>=0.23.1,<1.0"`, затем проверить фактическую версию, наличие `BpeTrainer` и тесты. До получения нового пользовательского вывода совместимость и подготовка корпуса не считаются подтверждёнными.


## 11.6 Диагностика схлопывания residual encoder и исправление query attention (2026-12-29)

### Наблюдения на исходном checkpoint

Пользовательские измерения для исходной реализации в `dev/encoder-training` (checkpoint после 2 000 optimizer steps, validation CE около 9.07) показали:

- Латентные коды зависят от входных примеров: отношение межпримерного RMS-различия к общему RMS составляло примерно 0.91–1.23. Поэтому энкодер не игнорировал вход полностью.
- Позиционная вариативность исходных признаков была около 0.880, но у `delta` составляла только 0.006–0.010. Внутри одного примера вклады почти не различались по позиции.
- Для write cross-attention позиционная вариативность attention weights была 0.00064–0.00490, а attention output — примерно 0.000001–0.000093. Несмотря на различающиеся позиционные `write_queries` (вариативность около 0.98), веса внимания были почти одинаковыми для всех позиций.
- Вклады не уменьшали остаток: cosine между `delta` и текущим остатком на уровнях 1–4 был 0.093, -0.812, -0.947, -0.974; RMS остатка после/до уровня — 1.72, 1.80, 1.52, 1.10.
- Накопленное представление не приближалось к исходным признакам. Это согласуется с тем, что диагностическая цель учила восстанавливать токены из cumulative, но не обеспечивала остаточную аппроксимацию. Отрицательный cosine сам по себе не доказывает ошибку знака residual-обновления.

Наиболее сильная локальная проблема — почти равномерный cross-attention при чтении остатка/записи латентов. Обучаемые `latent_queries` и `write_queries` инициализировались с `std=0.02` и подавались в Q-проекции без отдельной нормализации, тогда как контекстные key/value имели масштаб порядка единицы. Слабый масштаб query — рабочая гипотеза причины почти равномерных attention scores; она ещё должна быть проверена новым экспериментом.

### Экспериментальное исправление

Создана отдельная кодовая ветка `dev/encoder-query-attention-fix` от `dev/encoder-training`, HEAD на момент записи: `93d29adb3d8ecda2eda34a7723e3af6e611025b5`.

Изменения:
- В `ResidualLatentLevel` добавлены `read_query_norm` и `write_query_norm` (LayerNorm).
- Нормализация применяется к обучаемым query-векторам только на входе соответствующих MultiheadAttention Q-проекций. Сырые `queries` по-прежнему участвуют в residual connection; формула `residual -= delta`, фиксированный бюджет S и диагностическая функция потерь не менялись.
- Добавлен тест, проверяющий единичный feature-wise std нормализованных learned queries.
- В `scripts/train_encoder.py` добавлен `--init-from`: он загружает модельные веса из старого checkpoint, допускает отсутствие только новых параметров query LayerNorm и начинает с новым optimizer/scheduler. `--init-from` несовместим с `--resume`. Старый checkpoint нельзя передавать через обычный `--resume`, поскольку его state_dict не содержит новых параметров.

Коммиты ветки:
- `48cb30986327cb2f610a9523efbfd8a77b61faa8` — нормализация queries перед cross-attention.
- `99596ac405db8a842f005610b73cc767ce61038e` — тест нормализации learned queries.
- `a7a4d7cf75e7af7ed84b8d9653ded397a0434ac2` — warm-start через `--init-from`.
- `5146e7e43c2ab90dc7eb134b83de356c80a8a8e0` — допуск epsilon LayerNorm в тесте нормализованных queries.
- `93d29adb3d8ecda2eda34a7723e3af6e611025b5` — более устойчивый допуск в тесте с учётом разброса дисперсии на коротких query-векторах.

Это диагностическое исправление, а не утверждение, что архитектура уже исправлена. Тесты после изменения, warm-start и GPU обучение пока не запускались ассистентом; пользовательская проверка обязательна.

### Первый контролируемый warm-start

Не перезаписывать старые checkpoints. После переключения на новую ветку и активации окружения:

```bash
git fetch origin
git switch dev/encoder-query-attention-fix
git pull --ff-only origin dev/encoder-query-attention-fix
source .venv/bin/activate
python -m pytest -q
python scripts/train_encoder.py \
  --init-from runs/encoder-wikipedia-ru/checkpoints/best.pt \
  --run-dir runs/encoder-wikipedia-ru-queryfix-pilot \
  --device auto \
  --batch-size 2 \
  --grad-accum-steps 4 \
  --epochs 3 \
  --max-steps 1000 \
  --learning-rate 1e-4
```

Это короткий pilot для проверки динамики attention и per-prefix reconstruction, а не финальное обучение. После него проверить validation-реконструкции:

```bash
source .venv/bin/activate
python scripts/evaluate_encoder.py \
  --checkpoint runs/encoder-wikipedia-ru-queryfix-pilot/checkpoints/best.pt \
  --data-dir data/encoder-wikipedia-ru \
  --split validation \
  --num-examples 8 \
  --seed 42 \
  --device auto
```

Критерии продолжения: attention weights должны перестать быть практически одинаковыми по позициям; `delta` должна содержать заметную позиционную вариативность; validation CE и реконструкции должны улучшаться относительно исходного checkpoint. До проверки этих критериев не увеличивать длительность обучения и не переходить к NCM Decoder, diffusion decoder, merge или cyclic части.

## 12. Отдельный NCM multiscale residual VQ-VAE tokenizer для русского текста (2026-12-30)

### Цель и граница реализации

По отдельному запросу пользователя создана новая кодовая ветка dev/ncm-russian-tokenizer от dev/encoder-query-attention-fix (base SHA 28749dd50e81c926e6aabb3670f8af3676102568). Цель — реализовать и экспериментально проверить **первую стадию оригинального NCM: multiscale residual VQ-VAE tokenizer**, адаптированную для русского текста.

Это отдельный tokenizer и не продолжение/замена ResidualNCMEncoder из предыдущих экспериментов. Он не реализует NCM next-concept generator, не реализует CDLM NCM Decoder → H → Diffusion Decoder, merge или cyclic part. Текстовый decoder внутри VQ-VAE — вспомогательная часть именно tokenizer-а, обучаемая восстанавливать исходные BPE token IDs из дискретных residual codes.

Архитектурный первоисточник: Kumbong et al., *Next-Concept Modeling: Fast, Parallel Coarse-to-Fine Text Generation* (2026), https://arxiv.org/abs/2610.14162; официальная реализация: https://github.com/HazyResearch/ncm. Реализуется основной алгоритм оригинального multiscale residual VQ-VAE, а не весь NCM generation stack.

### Реализованные компоненты

- cdlm/ncm_tokenizer/config.py — конфигурация модели и проверка coarse-to-fine расписания уровней.
- cdlm/ncm_tokenizer/quantizer.py — независимый EMA codebook на каждом уровне, residual vector quantization, area downsampling остатка, linear upsampling вкладов, level-specific residual Phi, накопление cumulative representation и вычитание каждого вклада из остатка.
- cdlm/ncm_tokenizer/model.py — token/position embedding encoder, pre-quant GroupNorm, Transformer decoder для восстановления исходных token logits, методы encode, decode и decode_multiscales.
- scripts/prepare_ncm_data.py — обучение byte-level BPE на русском Wikimedia Wikipedia и подготовка фиксированных token chunks.
- scripts/train_ncm_tokenizer.py — AdamW, warmup/cosine schedule, gradient accumulation, clipping, BF16 autocast при наличии CUDA/BF16, checkpoints/resume, per-level validation CE/token accuracy, codebook utilization/perplexity.
- scripts/evaluate_ncm_tokenizer.py — печать исходных validation-текстов и реконструкций каждого coarse-to-fine префикса.
- tests/test_ncm_tokenizer.py — проверки конфигурации, форм тензоров и packed codes, encode/decode consistency, prefix snapshots, backward/gradients, fine-level dropout, EMA, dead-code restart, padding masks и русского BPE round-trip.
- .github/workflows/ncm-tokenizer-checks.yml — CPU CI для compileall и pytest на Python 3.12.

### Текущая стартовая конфигурация

Значения являются экспериментальной конфигурацией для первого обучения на GPU с 8 GB VRAM, не утверждёнными универсальными параметрами NCM:

- byte-level BPE vocab: 16 000;
- context length: 256 BPE tokens;
- latent embed dimension: 256;
- 12 residual levels: (1, 16, 32, 48, 64, 80, 104, 128, 152, 184, 216, 256);
- 512 codewords в каждом level-specific codebook;
- pre-quant GroupNorm: 8 groups;
- один Transformer decoder block;
- EMA decay: 0.99; commitment cost: 0.25; residual Phi ratio: 0.5;
- fine-level dropout probability: 0.5, minimum retained prefix: 1 level;
- training defaults: batch size 2, gradient accumulation 4, 3 epochs, cap 2 000 optimizer steps, LR 3e-4.

Расписание уровней основано на 12-level TinyStories schedule официального NCM: уровни после самого грубого one-code global level увеличены примерно вдвое при переходе от context 128 к 256. Первый глобальный уровень оставлен длиной 1. Меньший codebook и embed dimension выбраны как стартовая адаптация под доступную VRAM; это не точная копия опубликованного checkpoint/config и должно проверяться экспериментально.

Паддинг последних чанков учитывается отдельно: padded positions исключаются из EMA статистик и feature commitment objective; вклад уровня маскируется после upsampling, чтобы он не протекал в padded позиции следующих residual уровней.

### Данные

Используется уже принятый в проекте источник wikimedia/wikipedia, конфигурация 20231101.ru, pinned dataset revision 90f4255398cf28a623e5843079bd99bce484e8ba. BPE обучается на русском тексте; разбиение train/validation выполняется по статье до нарезки на чанки. Данные и tokenizer сохраняются локально в data/ncm-wikipedia-ru/ и не коммитятся.

### Команды первого запуска

В каждом новом терминале перед командами Python активировать .venv:

~~~bash
git fetch origin
git switch dev/ncm-russian-tokenizer
git pull --ff-only origin dev/ncm-russian-tokenizer
source .venv/bin/activate
python -m pytest -q
python scripts/prepare_ncm_data.py \
  --max-articles 20000 \
  --tokenizer-articles 20000 \
  --vocab-size 16000 \
  --sequence-length 256
~~~

В новом терминале снова активировать окружение и обучить:

~~~bash
source .venv/bin/activate
python scripts/train_ncm_tokenizer.py \
  --device auto \
  --batch-size 2 \
  --grad-accum-steps 4 \
  --epochs 3 \
  --max-steps 2000
~~~

Затем (в новом терминале также активировать окружение) оценить реальные реконструкции:

~~~bash
source .venv/bin/activate
python scripts/evaluate_ncm_tokenizer.py \
  --checkpoint runs/ncm-russian-tokenizer/checkpoints/best.pt \
  --data-dir data/ncm-wikipedia-ru \
  --split validation \
  --num-examples 8 \
  --seed 42 \
  --device auto
~~~

### Статус проверки на момент записи

Кодовая ветка создана и содержит реализацию и тесты. Последний commit на момент записи: ed8e9573a0d7ce9a7ee0c9546168ff264a62998a (Make EMA dead-code restart test deterministic).

**CPU unit tests подтверждены GitHub Actions; обучение ещё не запускалось.** На commit ed8e9573a0d7ce9a7ee0c9546168ff264a62998a GitHub Actions run 52629011078 завершился общим conclusion=success: Python compileall, pytest и post-job cleanup прошли успешно (https://github.com/Teru3301/Diffusion-LM/actions/runs/52629011078). Предыдущие три CI-запуска падали только на некорректном ожидании теста dead-code restart; после уточнения проверки новый test step прошёл. В среде ассистента локальное клонирование GitHub остаётся недоступным из-за DNS, поэтому локальный pytest и smoke test здесь не выполнялись. GPU training, качество реконструкций и codebook utilization на русском корпусе пока не проверены и требуют пользовательского запуска.

Первый критерий оценки — не только снижение итогового CE: проверять, что CE улучшается coarse-to-fine, промежуточные уровни действительно дают полезную частичную реконструкцию, codebook utilization/perplexity не схлопываются, русский текст восстанавливается читаемо, а результат сохраняется на независимом validation split. До анализа этих результатов не утверждать, что tokenizer работает или что целевая информационная ёмкость доказана.

После получения пользовательских логов и реконструкций нужно диагностировать обнаруженную проблему и вносить контролируемые исправления в dev/ncm-russian-tokenizer, не переписывая реализацию наугад и не меняя main. Документация по-прежнему обновляется только в этой канонической ветке.


### Диагностика codebook collapse и эксперимент с k-means (2026-12-30)

Пользовательские GPU smoke tests (20 optimizer steps, batch size 2 × grad accumulation 2) показали снижение validation CE примерно с 9.13 до 8.96, однако codebook perplexity почти на всех уровнях оставалась 1.0; это означает фактическое использование одного кода из 512 и не является приемлемым результатом токенизатора.

Для checkpoint с обычной N(0,1) инициализацией выполнена диагностика на 128 batch / 256 последовательностях:
- эффективный ранг входных латентов растёт примерно от 74/256 на самом грубом уровне до 205/256 на fine level; доля главного собственного значения на fine level около 0.029;
- случайный независимый N(0,1) codebook на тех же входных латентах использовал до 473/512 кодов на L12 (perplexity около 130), в то время как обученный codebook использовал 2/512;
- эффективный ранг самих обученных словарей оставался около 199/256, то есть это не выглядит как полное схлопывание самих embedding vectors.

Рабочая гипотеза: проблема возникает в динамике согласования codebook с фактическим распределением residual vectors во время EMA training, а не из-за низкорангового/однонаправленного выхода encoder. Это всё ещё гипотеза; качество после data-dependent initialization должно быть проверено новым smoke run.

В `EMAVectorQuantizer` добавлен `initialize_from_kmeans(vectors, iterations)`: центры кластеров и EMA-состояния (`embedding`, `ema_count`, `ema_sum`) инициализируются согласованно. В `scripts/train_ncm_tokenizer.py` добавлены необязательные аргументы:
- `--kmeans-init-batches` (по умолчанию 0, то есть обычная random init сохраняется);
- `--kmeans-iters` (по умолчанию 10);
- `--kmeans-max-vectors` (по умолчанию 8192).

При включении k-means калибровочные encoder features кэшируются; уровни инициализируются последовательно coarse-to-fine, и вклад каждого только что обученного k-means codebook вычитается перед сбором residual vectors следующего уровня. Это data-dependent инициализация до optimizer training. Она несовместима с `--resume`, чтобы не перезаписывать восстановленные обученные словари. Для каждого уровня требуется минимум векторов, равный размеру его codebook; при конфигурации batch size 2 и 256 calibration batches это даёт до 512 примеров для самого грубого уровня.

Для следующего GPU smoke test использовать отдельный run directory и явно передать `--kmeans-init-batches 256`; не продолжать обучение со старого random-init checkpoint. Проверить сначала, что все уровни имеют больше одного активного кода, затем следить за codebook perplexity/utilization и validation CE. GitHub Actions для соответствующих commits с методом k-means, тестами и train CLI ожидают завершения; CI подтверждает только синтаксис/unit tests, не качество GPU обучения.


Обновление после первого пользовательского запуска k-means smoke tests (2026-12-30): локальный pytest выявил нестабильность теста начальной кластеризации — случайная выборка начальных центров иногда выбирала несколько точек из одного плотного кластера, а empty-cluster recovery не всегда восстанавливал пропущенную группу. Вместо ослабления assertion метод `initialize_from_kmeans` изменён на k-means++ seeding с выбором центров пропорционально квадрату расстояния до ближайшего выбранного центра. Исправление находится в коммите `750db8e848094ea4d300a36578e3a95c41dec050`; GitHub Actions для него поставлен в очередь. Не запускать повторный GPU smoke run до прохождения CI и локального `python -m pytest -q`.


Пользовательский k-means smoke run (commit `750db8e848094ea4d300a36578e3a95c41dec050`) завершился на 20 optimizer steps. Локально подтверждено `28 passed`; GitHub Actions для этого commit завершился `success` (run 52637769526).

Существенный результат: прежний codebook collapse практически устранён. Диагностика последнего checkpoint на 128 batch / 256 последовательностях показала:
- L01: 132/512 использованных кодов, perplexity 98.12 (на этом уровне только один вектор на последовательность, поэтому статистика ограничена количеством примеров);
- L02–L11: 294–387 использованных кодов из 512, perplexity 137–219;
- L12: 436/512 использованных кодов, perplexity 228.58.
До k-means на сопоставимом диагностическом наборе L12 использовал только 2/512 кодов при perplexity 1.01. Это подтверждает, что data-dependent initialization устраняет основной наблюдавшийся коллапс assignment distribution.

На validation, 16 batch / 6,726 tokens, итоговая token accuracy выросла до 10.7%; CE по уровням: минимум около L03 (9.048), затем постепенно растёт и составляет 9.233 на L12. То есть дополнительные уровни повышают долю точных argmax токенов, но ухудшают average cross-entropy на данном коротком pilot. Это требует отдельного анализа, не следует считать итоговую реконструкцию хорошей только из-за исправленного utilization.

Следующие обязательные проверки перед длительным обучением:
1. Сравнить random-init checkpoint `runs/ncm-russian-tokenizer-smoke/checkpoints/latest.pt` и k-means checkpoint `runs/ncm-russian-tokenizer-smoke-kmeans/checkpoints/latest.pt` на одном и том же validation loader (16 batch, batch size 2) — старый random-init training run был валидирован только на 2 batch, поэтому его исходные CE напрямую несопоставимы.
2. Запустить `scripts/evaluate_ncm_tokenizer.py` на k-means checkpoint для нескольких одних и тех же validation examples; вручную оценить читабельность coarse/fine реконструкций и появление деградации на последних уровнях.
3. Только после этого решать, стоит ли продолжать тренировку и нужно ли менять fine-level dropout, quant_resi или веса prefix reconstruction loss.

K-means инициализация остаётся необязательной; random initialization не меняется по умолчанию. Не утверждать, что tokenizer завершён, пока качество текста на validation не подтверждено.


Качественная проверка k-means smoke checkpoint на двух validation examples (`scripts/evaluate_ncm_tokenizer.py`, step 20) показала, что реконструкции пока нечитаемы: от L01 до L07 преобладают запятые/точки/пустые позиции; в L08–L12 появляются отдельные русские и латинские фрагменты, но целостного текста нет. Это ожидаемо после всего 20 optimizer steps и не подтверждает качество токенизатора.

Сравнение двух checkpoint на одинаковом validation loader (16 batch, 6,726 tokens):
- random-init: final CE 9.10325, token accuracy 0.03360; большинство уровней использует 1 код;
- k-means-init: final CE 9.23290, token accuracy 0.10734; активно используются сотни кодов на большинстве уровней.
Так что k-means существенно повышает argmax token accuracy и исправляет codebook collapse, но текущая cross-entropy немного хуже и обе реконструкции остаются неудовлетворительными. CE и argmax accuracy могут расходиться из-за калибровки/уверенности распределения logits; не выбирать вариант только по одному показателю.

Следующий шаг — controlled longer pilot с k-means init, новым run directory, периодической validation и визуальным контролем reconstructions. Не resume-ить smoke checkpoint: из-за остановки по max_steps после короткого запуска финальный checkpoint маркируется epoch=args.epochs; безопаснее сделать свежий run с k-means init. Предлагаемый pilot: 500 optimizer steps, batch size 2, grad accumulation 2, eval/save каждые 100 steps, validation 32 batch, k-means init на 256 batches. До этого не менять архитектуру или уровневые веса.


### Зафиксированная контрольная точка: NCM Russian tokenizer / k-means smoke (2026-12-30)

Пользователь попросил сохранить текущий результат как точку возврата перед следующим длительным экспериментом.

**Архивная кодовая ветка:** `archive/ncm-russian-tokenizer-kmeans-smoke-2026-12-30`  
**Зафиксированный commit:** `750db8e848094ea4d300a36578e3a95c41dec050`  
**Исходная рабочая ветка:** `dev/ncm-russian-tokenizer`  
Архивная ветка создана непосредственно от указанного SHA, не от будущих обновлений рабочей ветки. Рабочую ветку не откатывать и не переписывать.

**Подтверждённая проверка кода:** `python -m pytest -q` → `28 passed in 1.18s` на машине пользователя; GitHub Actions run 52637769526 для commit 750db8e завершился `success`.

**Замороженный локальный эксперимент:**
- run directory: `runs/ncm-russian-tokenizer-smoke-kmeans/`;
- latest checkpoint: `runs/ncm-russian-tokenizer-smoke-kmeans/checkpoints/latest.pt`;
- best checkpoint: `runs/ncm-russian-tokenizer-smoke-kmeans/checkpoints/best.pt`;
- metrics: `runs/ncm-russian-tokenizer-smoke-kmeans/metrics.jsonl`;
- config: `runs/ncm-russian-tokenizer-smoke-kmeans/config.json`;
- dataset/tokenizer: `data/ncm-wikipedia-ru/` (включая `train.bin`, `validation.bin`, `tokenizer.json`, `metadata.json`).

Обучение: 20 optimizer steps, batch size 2, gradient accumulation 2 (effective batch 4), BF16 на CUDA, k-means++ initialization из 256 training batches, 10 итераций. Validation для итогового checkpoint: 16 batches / 6,726 tokens.

Результат контрольной точки:
- final validation CE = 9.23290;
- final token accuracy = 0.10734;
- codebook usage на L12 = 345/512 на validation и 436/512 при отдельной train-set диагностике;
- codebook perplexity L12 = 121.39 (validation), 228.58 (train diagnostic);
- визуальные реконструкции двух validation примеров всё ещё нечитаемы как целостный русский текст; это короткий smoke checkpoint, не готовый tokenizer.

Сопоставимый random-init checkpoint для baseline находится в `runs/ncm-russian-tokenizer-smoke/`; на том же validation loader (16 batches / 6,726 tokens) он дал final CE 9.10325, token accuracy 0.03360 и использовал 2 кода из 512 на L12. K-means устранил коллапс codebook и повысил argmax accuracy, но не улучшил CE; результат зафиксирован как экспериментальная контрольная точка, не как победившая финальная модель.

**Важно о файлах:** checkpoint и dataset являются локальными артефактами пользователя и не входят в GitHub ветку/commit. Для их сохранения следует создать локальный архив, например:
```bash
mkdir -p archives
tar -czf archives/ncm-russian-tokenizer-kmeans-smoke-2026-12-30.tar.gz \
  runs/ncm-russian-tokenizer-smoke-kmeans \
  runs/ncm-russian-tokenizer-smoke \
  data/ncm-wikipedia-ru
sha256sum archives/ncm-russian-tokenizer-kmeans-smoke-2026-12-30.tar.gz \
  > archives/ncm-russian-tokenizer-kmeans-smoke-2026-12-30.tar.gz.sha256
```

Чтобы вернуться к коду этой точки:
```bash
git fetch origin
git switch --detach 750db8e848094ea4d300a36578e3a95c41dec050
```
или создать рабочую ветку от архива:
```bash
git switch -c experiment/ncm-return-to-kmeans-smoke \
  archive/ncm-russian-tokenizer-kmeans-smoke-2026-12-30
```
Для продолжения разработки после проверки архива вернуться на `dev/ncm-russian-tokenizer`. Не перезаписывать две исходные папки smoke runs.


### NCM K-means training continuation: 500-step pilot (2026-12-30)

Пользователь запустил новый training run с k-means++ initialization:
`runs/ncm-russian-tokenizer-kmeans-500/`, 500 optimizer steps, batch 2 × grad accumulation 2 (effective batch 4), 256 k-means calibration batches, 10 k-means iterations, BF16 CUDA. Охвачено около 2 000 training chunks из 68 767 (~2.9%); run всё ещё находится в пределах первой эпохи, поэтому `epoch=1` в логах ожидаемо.

Validation (32 batches, 14,410 tokens) последовательно улучшалась:
- step 100: CE 7.4828, token accuracy 17.49%;
- step 200: CE 7.1250, token accuracy 20.44%;
- step 300: CE 6.9407, token accuracy 23.35%;
- step 400: CE 6.8600, token accuracy 24.48%;
- step 500: CE 6.8511, token accuracy 24.61%.

На step 500 L12 codebook использовал 400/512 кодов, perplexity 178.18. На большинстве средних/fine уровней сохранялось использование примерно 137–400 кодов. Самый грубый L01 использовал 11/512 и имеет низкую информативность; это единственный глобальный код на последовательность.

Четыре validation реконструкции (step 500) лучше 20-step пилота: появились повторяющиеся частотные русские слова/фрагменты («в», «на», «года», «по») и punctuation/wordpiece-like структуры, однако целостный русский текст ещё не восстанавливается. Токенизатор пока не готов. Validation CE улучшается, но прогресс замедляется между 400 и 500; последний LR планово упал до 0 из-за cosine schedule с max_steps=500.

Старый random-init и k-means 20-step checkpoints сохранены отдельно. Не перезаписывать `runs/ncm-russian-tokenizer-smoke-kmeans/` и `runs/ncm-russian-tokenizer-kmeans-500/`.

#### Продолжение обучения

В 500-step run checkpoint `best.pt` сохраняется внутри validation event со следующей позицией epoch/batch (около epoch index 0 / batch 1000), и его следует использовать для resume. До исправления training script финальная запись перезаписывала metadata позиции в `latest.pt`; поэтому для этого конкретного run использовать:
`runs/ncm-russian-tokenizer-kmeans-500/checkpoints/best.pt`,
а не `latest.pt`.

В рабочей ветке добавлено исправление resume: `LambdaLR` не сериализует саму lambda-функцию, поэтому при resume с увеличенным `--max-steps` optimizer LR необходимо пересчитать по новому schedule и текущему global step. Также финальное сохранение теперь должно сохранять реальную позицию epoch/batch, а не безусловно писать `epoch=args.epochs`. Проверить это локально/CI перед продолжением.

Рекомендуемое продолжение после прохождения тестов: resume от step-500 `best.pt`, без повторной k-means инициализации, с `--max-steps 5000`, `--epochs 3`, новым run directory, чтобы старый 500-step run остался неизменным. Не добавлять `--kmeans-init-batches` вместе с `--resume`.


Обновление resume fix (2026-12-30): в `dev/ncm-russian-tokenizer` изменения реализованы в commits `9fbee758ef0594de5c7e446c46f280c90ab9f98b` (сохранение epoch/batch position и восстановление LR для расширенного schedule) и `09c0c464c49b885fac676c62f716d1d328e148fc` (unit test schedule rebasing). GitHub Actions для обоих commits был в состоянии in_progress на момент записи; требуется дождаться результата/выполнить локальный pytest. Для продолжения 500-step модели использовать checkpoint `best.pt` и сначала проверить metadata: ожидаются global_step=500, epoch=0, batch_in_epoch=1000. После обновления кода и успешных тестов команда resume должна задать `--max-steps 5000 --epochs 3`, сохранить результат в новом run directory и не передавать `--kmeans-init-batches`.


## 13. План повышения reconstruction accuracy NCM Russian tokenizer (2026-12-30)

> **Статус:** согласованный технический план экспериментов. На момент этой записи пункты ниже не реализованы, если явно не указано обратное. Этот раздел фиксирует последовательность работ и критерии принятия решений; он не означает, что 99% accuracy уже достигнуты или гарантированы.

### 13.1. Текущая контрольная точка

Рабочая кодовая ветка: `dev/ncm-russian-tokenizer`. На момент записи её HEAD — `36b94d3746b610a640cda1a85b168a48f57d0d66` (`Fix scheduler LR test helper import`). GitHub Actions workflow `NCM tokenizer checks` для актуального HEAD завершился успешно. Resume logic сохраняет позицию внутри epoch и пересчитывает LR при продолжении с новым общим `max_steps`; lambda-функция scheduler сама по себе в optimizer checkpoint не сериализуется.

Последний пользовательский запуск обучался в `runs/ncm-russian-tokenizer-kmeans-5000/`:
- стартовал с checkpoint 500-step run; использовались batch size 2, gradient accumulation 2, effective batch 4, BF16/CUDA;
- завершился на global step 5000; `--max-steps 5000` ограничил run раньше лимита `--epochs 3`;
- train split содержит 68 767 chunks, следовательно 5 000 optimizer steps при effective batch 4 соответствуют примерно 20 000 предъявлений chunks, то есть около 29% одного прохода по train split;
- лучший checkpoint: `runs/ncm-russian-tokenizer-kmeans-5000/checkpoints/best.pt`, validation best на step 4250: CE = 4.35059, token accuracy = 0.523595 (52.36%);
- `latest.pt` — финальное состояние step 5000; его быстрый validation результат: CE = 4.36462, token accuracy = 0.521513 (52.15%).

**Ограничение сравнения:** оба приведённых результата получены с `--eval-batches 32` (batch size 2, максимум 64 validation chunks), а validation split содержит 3 654 chunks. Это ранний индикатор динамики, а не полная оценка качества. Пока нет надёжной aggregate-оценки на всём validation split и нет основания считать 52.36% итоговой/generalization accuracy модели.

Для продолжения использовать именно лучший checkpoint step 4250, а не финальный `latest.pt`, и не выполнять повторную k-means-инициализацию при resume. Предыдущие run directories и архивная ветка `archive/ncm-russian-tokenizer-kmeans-smoke-2026-12-30` должны оставаться неизменными.

### 13.2. Целевой критерий и определение accuracy

Целевой ориентир следующего цикла — приблизиться к **99% exact token reconstruction accuracy** на полном независимом validation split. Это исследовательская цель, а не обещание достижимости на текущей конфигурации.

В работе NCM Appendix G reconstruction accuracy определяется как точность точного восстановления отдельных токенов на held-out text. Следовательно:
- основной показатель для сравнения с paper — token-level argmax accuracy по всем валидным (не PAD) токенам;
- дополнительно обязательно считать exact sequence accuracy: долю последовательностей, в которых совпали все валидные токены;
- sequence accuracy не подменяет token accuracy и не должна напрямую сравниваться с опубликованными token-level числами;
- вместе с accuracy сохранять CE, per-level CE/accuracy, количество использованных кодов, codebook perplexity и effective utilization (perplexity / codebook size).

Первоисточник: Kumbong et al., *Next-Concept Modeling: Fast, Parallel Coarse-to-Fine Text Generation*, https://arxiv.org/abs/2610.14162; официальная реализация: https://github.com/HazyResearch/ncm. Опубликованные высокие reconstruction numbers относятся к конкретным корпусам, размерам модели, бюджетам обучения и процедуре оценки paper; их нельзя переносить как гарантию для русского Wikipedia, текущего словаря и effective batch 4.

### 13.3. Этап 0 — сделать оценку надёжной до следующего большого запуска

Перед длительным экспериментом исправить/добавить диагностические инструменты в `dev/ncm-russian-tokenizer`:

1. **PAD mask для codebook usage.** В validation codebook counts в `scripts/train_ncm_tokenizer.py:evaluate()` сейчас агрегируются по `level_ids.reshape(-1)` без соответствующей resized valid mask. PAD positions могут искусственно увеличивать число assignments. Применять valid mask на каждом уровне до подсчёта used codes и perplexity.
2. **Корректные train log aggregates.** `train_loss` усредняется по pending microbatches, но `commitment_loss`, `selected_levels` и `prefix_perplexity` отражают только последний microbatch окна. Либо агрегировать их согласованно за log window, либо явно подписывать как last-microbatch metrics; не выдавать их за средние.
3. **Полный aggregate evaluator.** Добавить отдельный `scripts/evaluate_ncm_reconstruction.py`, который проходит весь validation split и выдаёт token-level exact accuracy, exact sequence accuracy, CE, per-level метрики и masked codebook stats. Результат должен включать число фактически обработанных sequences/tokens и checkpoint/global step.
4. **Контроль реконструкций.** Сохранить фиксированный набор исходных validation examples и их coarse-to-fine реконструкции для сравнения checkpoints. Не выбирать checkpoint только по одной scalar metric.

Текущая быстрая validation на 32 batches может оставаться частым training signal; полноценный evaluator запускать на контрольных точках и обязательно в конце каждого существенного эксперимента.

### 13.4. Этап 1 — продолжить ту же модель без изменения архитектуры

Сначала изолировать эффект дополнительного обучения: не менять размеры модели, уровни, codebook, loss weights, dropout или k-means initialization.

Стартовый checkpoint:
`runs/ncm-russian-tokenizer-kmeans-5000/checkpoints/best.pt` (global step 4250).

Целевой training schedule:
- общий `max_steps = 85000` (это total/global step limit с учётом уже сохранённого global step, **не 85 000 дополнительных шагов**);
- `epochs = 6` как верхний safety cap для DataLoader;
- batch size 2 × gradient accumulation 2 = effective batch 4;
- peak learning rate 3e-4;
- warmup 1 000 optimizer steps;
- cosine decay с ненулевым floor 3e-5;
- оставить остальные optimizer/model параметры неизменными для чистоты сравнения;
- частый quick validation/logging каждые 1 000 / 100 steps; полный validation evaluator на контрольных точках, после заметных улучшений и в конце.

При 68 767 train chunks и effective batch 4, 85 000 total optimizer steps соответствуют приблизительно 340 000 chunk presentations, или около 4.94 прохода по train split, если считать полные batch exposures. Это ориентировочная оценка; sampler/resume position и неполные batch могут немного менять фактическое число.

**Важно о scheduler CLI:** текущий код восстанавливает LR при rebasing общего schedule, но целевой ненулевой floor и явно задаваемые warmup параметры должны быть поддержаны train CLI до запуска именно этого плана. Не передавать `--warmup-steps` или `--min-learning-rate`, пока эти аргументы не добавлены и не покрыты тестами. После реализации CLI команда должна быть эквивалентна следующей:

~~~bash
source .venv/bin/activate
python scripts/train_ncm_tokenizer.py \
  --device auto \
  --batch-size 2 \
  --grad-accum-steps 2 \
  --epochs 6 \
  --max-steps 85000 \
  --eval-steps 1000 \
  --save-steps 1000 \
  --log-steps 100 \
  --eval-batches 32 \
  --warmup-steps 1000 \
  --min-learning-rate 3e-5 \
  --resume runs/ncm-russian-tokenizer-kmeans-5000/checkpoints/best.pt \
  --run-dir runs/ncm-russian-tokenizer-kmeans-85000
~~~

Создать новый run directory `runs/ncm-russian-tokenizer-kmeans-85000/`; существующие `kmeans-500` и `kmeans-5000` не переиспользовать и не перезаписывать. Перед длительным запуском проверить, что resume восстановил global step 4250, optimizer state, epoch/batch position и корректный LR нового schedule. K-means init при resume не запускать.

### 13.5. Этап 2 — отдельные архитектурные и optimizer ablations

Только после получения полной validation-кривой этапа 1 переходить к отдельным ablations. Менять по одному фактору, использовать новые run directories и фиксировать seed/data/checkpoint.

**A. Learned L1 sampling.** Проверить адаптацию идеи из официального NCM TinyStories config: `learned_l1_sampling`, при необходимости cascade-вариант. Добавить обучаемое downsampling-преобразование на самом грубом уровне с инициализацией, близкой к average pooling, и upsampling-преобразование с инициализацией, близкой к repeat/nearest expansion. Инициализировать новые слои из текущего поведения, чтобы сохранить максимально близкий warm start; существующие encoder/decoder/codebooks/ResidualPhi переносить без переинициализации. Оптимизаторное состояние после добавления новых параметров сбросить или корректно мигрировать; выбор зафиксировать в экспериментальном описании. Сравнить с baseline при одинаковом бюджете обучения.

**B. EMA и optimizer dynamics.**
- отдельно сравнить AdamW `beta2` текущего baseline с 0.99 и 0.95;
- отдельно проверить EMA decay 0.99 против 0.95;
- отдельно исследовать update EMA на каждом microbatch против накопления EMA sufficient statistics до optimizer boundary (с учётом gradient accumulation).
Последний пункт — экспериментальная ablation, а не предположение, что текущий per-microbatch EMA update сам по себе ошибочен: похожий режим используется и в официальной реализации, но reference training работает с существенно большими global batches.

### 13.6. Этап 3 — увеличение ёмкости после диагностики

Проверять capacity changes по лестнице, не менять несколько размеров одновременно:
1. codebook size 512 → 2048 при прежней embedding dimension;
2. затем, если usage и качество обосновывают это, codebook size 4096;
3. отдельный эксперимент с embedding dimension 256 → 384.

Для больших codebook data-dependent k-means init должен получить достаточное число residual vectors на каждом уровне (как минимум не меньше размера codebook; для надёжной кластеризации желательно с запасом). На L1 один глобальный вектор соответствует одному chunk, поэтому для codebook 4096 требуется собрать минимум 4096 валидных L1 vectors. Текущая калибровка кэширует features в памяти GPU; до увеличения calibration scale предусмотреть streaming/reservoir sampling или CPU-backed reservoir, чтобы не создавать OOM риск.

Каждый вариант — отдельный checkpoint lineage и run directory; изменение embedding dimension, не совместимое с формами весов, начинать как новый model initialization либо явно документировать допустимый перенос весов.

### 13.7. Этап 4 — строгая ревизия tokenizer/data split

В текущем `scripts/prepare_ncm_data.py` BPE tokenizer обучается на ограниченной выборке статей до окончательного article-level train/validation split. Из-за этого часть validation articles может повлиять на learned BPE merges. Это unsupervised preprocessing leakage: модель не обучается на validation chunks как targets, но tokenizer vocabulary не является строго train-only.

Для строгого benchmark подготовить отдельную dataset revision:
1. сначала разделить статьи на train/validation/test на уровне документов;
2. обучить BPE только на train articles;
3. преобразовать validation/test уже обученным tokenizer без обновления vocabulary;
4. зафиксировать dataset revision, split seed/hash и tokenizer artifact в metadata.

Не менять текущий `data/ncm-wikipedia-ru/` на месте. Новый BPE меняет token IDs и делает старые checkpoints несовместимыми с новой разметкой; поэтому leakage cleanup — отдельная dataset/model revision после baseline, не незаметное изменение текущего эксперимента.

### 13.8. Критерии принятия результата

Модель можно считать достигшей целевого reconstruction benchmark только после полного независимого validation:
- token-level exact accuracy не ниже 99% по всем валидным токенам;
- отдельно опубликована exact sequence accuracy;
- приведены CE и per-level CE/accuracy;
- приведены masked codebook used-count, perplexity и effective utilization;
- оценка выполнена на зафиксированном held-out split, не на случайной подвыборке из 32 batches;
- сохранены качественные реконструкции нескольких фиксированных validation examples;
- tokenizer/data preprocessing leakage устранён для финального benchmark либо явно раскрыт как ограничение;
- checkpoint, config, tokenizer metadata, dataset revision, seed и training budget однозначно связаны друг с другом.

Если token accuracy растёт, но CE ухудшается, codebook utilization падает или визуальные реконструкции деградируют, не принимать checkpoint только по accuracy: провести per-level/logit calibration и qualitative diagnostics.

### 13.9. Планируемые экспериментальные каталоги и сохранность

Новые эксперименты размещать отдельно, не перезаписывая существующие артефакты:

~~~text
runs/ncm-russian-tokenizer-kmeans-500/
runs/ncm-russian-tokenizer-kmeans-5000/
runs/ncm-russian-tokenizer-kmeans-85000/
runs/ncm-russian-tokenizer-learned-l1/
runs/ncm-russian-tokenizer-2048/
runs/ncm-russian-tokenizer-384d-4096/
~~~

Папки с локальными checkpoint/dataset не коммитить в Git. Архивную ветку `archive/ncm-russian-tokenizer-kmeans-smoke-2026-12-30` считать read-only reference. Любой новый run должен содержать собственные config и metrics; baseline checkpoints и старые smoke runs остаются точками возврата.



### 13.10. Реализация этапа оценки и scheduler controls (2026-12-30)

Первый кодовый этап плана реализован в отдельной ветке `dev/ncm-tokenizer-eval-hardening`, основанной на актуальном `dev/ncm-russian-tokenizer` HEAD `36b94d3746b610a640cda1a85b168a48f57d0d66`. Открыт PR [#1 — Harden NCM tokenizer evaluation and training schedule](https://github.com/Teru3301/Diffusion-LM/pull/1) в `dev/ncm-russian-tokenizer`. PR открыт и не смержен; исходная рабочая ветка пока не изменена.

Кодовые commits:
- `9c80ffe4091d2ef1b8d9ddf0af7788429fde38dc` — основная реализация;
- `5fb78fc0f61e395b12621b1ff4325bb4d2ebca73` — исправление dataset fixture в новом тесте.

Реализовано:
1. В `scripts/train_ncm_tokenizer.py:evaluate()` codebook assignment counts теперь агрегируются только по resized valid mask уровня; PAD-only positions исключены из used codes, perplexity и effective utilization.
2. Добавлены отдельные per-level exact sequence accuracy и итоговая `val_final_sequence_accuracy`. Последовательность засчитывается только при совпадении всех непустых valid token positions; PAD positions игнорируются. Основная `val_final_token_accuracy` сохранена как token-level argmax accuracy.
3. В codebook metrics добавлены число валидных assignments и `codebook_effective_utilization = perplexity / codebook_size`.
4. Добавлен `scripts/evaluate_ncm_reconstruction.py` для агрегатной оценки всего split. `--max-batches 0` (default) означает полный split. Скрипт проверяет совместимость dataset metadata и checkpoint config.
5. Training log window теперь усредняет commitment loss, выбранное число уровней и prefix perplexity по всем microbatches окна; дополнительно пишет min/max selected levels и число microbatches.
6. Добавлены scheduler параметры `--warmup-steps` (абсолютное число, overrides `--warmup-ratio`) и `--min-learning-rate` (абсолютный cosine floor). Старые defaults оставлены совместимыми: по умолчанию применяется старый warmup ratio и нулевой floor.
7. `--eval-batches 0` теперь включает полный split и в training evaluator.
8. Workflow `.github/workflows/ncm-tokenizer-checks.yml` запускается также на feature branch.

**Проверка:** GitHub Actions push run 52757448718 для HEAD `5fb78fc0f61e395b12621b1ff4325bb4d2ebca73` завершился `success`; dependency installation, compileall и pytest завершились успешно. PR-triggered run 52757793862 был поставлен в очередь после открытия PR. Локальный clone в среде ассистента невозможен из-за DNS, поэтому локальный pytest не заявляется. GPU training и full evaluation на пользовательских локальных checkpoint/data здесь не выполнялись.

После получения PR в рабочую ветку выполнить полный validation на текущем лучшем checkpoint step 4250. Для каждого нового терминала сначала активировать виртуальное окружение:

~~~bash
source .venv/bin/activate
python scripts/evaluate_ncm_reconstruction.py \
  --checkpoint runs/ncm-russian-tokenizer-kmeans-5000/checkpoints/best.pt \
  --data-dir data/ncm-wikipedia-ru \
  --split validation \
  --batch-size 2 \
  --max-batches 0 \
  --device auto \
  --amp bf16 \
  --output runs/ncm-russian-tokenizer-kmeans-5000/full-validation.json
~~~

Для текущих 3 654 validation chunks и batch size 2 это 1 827 batches. Сохранить JSON и реконструкции/метрики как baseline; только после разбора полного result переходить к длительному resume run. Для планируемого run используются `--max-steps 85000` как общий total-step limit, `--warmup-steps 1000` и `--min-learning-rate 3e-5`; это не 85 000 дополнительных шагов от checkpoint.



### 13.11. Полная validation-контрольная точка baseline (2026-12-30)

Пользователь запустил новый aggregate evaluator на локальной CUDA/BF16 машине с checkpoint `runs/ncm-russian-tokenizer-kmeans-5000/checkpoints/best.pt` (global step 4250), branch `dev/ncm-tokenizer-eval-hardening`, commit `5fb78fc0f61e395b12621b1ff4325bb4d2ebca73`.

Полный validation split обработан успешно:
- 3 654 sequences;
- 802 310 валидных non-PAD tokens;
- 1 827 batches, batch size 2;
- device CUDA, BF16 autocast включён;
- агрегатный JSON сохранён пользователем: `runs/ncm-russian-tokenizer-kmeans-5000/full-validation.json`.

Итоговый L12:
- CE = 4.2694905;
- token-level exact accuracy = 0.5281537 (52.8154%);
- exact sequence accuracy = 0.00109469 (0.10947%, то есть 4 из 3 654 последовательностей).

Coarse-to-fine динамика:
- L01: CE 7.7817, token accuracy 5.1608%, exact sequence accuracy 1/3 654;
- L06: CE 6.6456, token accuracy 21.9712%, exact sequence accuracy 1/3 654;
- L09: CE 5.3107, token accuracy 38.9062%, exact sequence accuracy 3/3 654;
- L12: CE 4.2695, token accuracy 52.8154%, exact sequence accuracy 4/3 654.

CE снижается на каждом из 12 уровней, token accuracy монотонно растёт. Это подтверждает, что последующие residual levels дают полезный вклад в reconstruction, и на данном baseline нет признака ухудшения CE на fine levels.

Masked codebook diagnostics:
- L01: 32/512 codes used, perplexity 8.4123, effective utilization 1.643%;
- L02: 134/512, perplexity 78.0314;
- L03: 204/512, perplexity 164.6253;
- L04–L07: 357–455 codes used;
- L08–L10: 490–506 codes used;
- L11–L12: 512/512 codes used; L12 perplexity 283.1193, effective utilization 55.297%.

Интерпретация: основные иерархические levels не collapsed; coarse global L01 имеет существенно более низкую разнообразность и остаётся диагностируемым ограничением. Exact sequence accuracy ожидаемо намного ниже token accuracy и должна отслеживаться как отдельная метрика. Результат 52.8154% является full-split baseline для этого checkpoint, не целевым результатом и не основанием менять архитектуру до продолжительного controlled run.

**Следующий эксперимент:** продолжить ту же модель с `runs/ncm-russian-tokenizer-kmeans-5000/checkpoints/best.pt`, без k-means повторно и без изменения архитектуры, используя общий max step 85 000, warmup 1 000, cosine LR floor 3e-5, batch 2 × grad accumulation 2, новый run directory `runs/ncm-russian-tokenizer-kmeans-85000/`. При обучении оставить быстрые validation batches=32 каждые 1 000 optimizer steps; полный evaluator запускать на промежуточных контрольных точках (рекомендуемые интервалы — каждые 10 000 global steps) и обязательно в конце. Не перезаписывать baseline run/checkpoint/JSON.


### 13.12. Промежуточный прогресс продолженного обучения (2026-12-30)

Пользователь продолжил обучение той же Stage 1 NCM tokenizer model в run directory `runs/ncm-russian-tokenizer-kmeans-85000/`, используя кодовую ветку `dev/ncm-tokenizer-eval-hardening` (PR #1; согласно последней известной проверке PR открыт и не смержен). Цель остаётся `global_step=85000` total, то есть 85 000 — общий лимит, а не число дополнительных шагов. Архитектура и конфигурация модели не менялись.

Параметры продолженного run по сообщённым логам:
- resume от baseline checkpoint global step 4 250;
- batch size 2, gradient accumulation 2 (effective batch size 4);
- warmup 1 000 optimizer steps;
- cosine learning-rate floor 3e-5;
- quick validation каждые 1 000 шагов, `eval_batches=32`;
- training log windows агрегируются по 200 microbatches.

**Последняя сообщённая точка обучения:** лог обучения дошёл до global step 47 300. Последняя доступная quick-validation точка в присланных логах — step 47 000; для step 47 300 отдельная validation-метрика не сообщалась.

#### 13.12.1. Quick validation (не полный split)

Все приведённые ниже validation значения получены на первых 64 validation sequences (32 batches × batch size 2), то есть на фиксированной небольшой подвыборке, а не на всём validation split. Для этой подвыборки в отчёте step 38 000 было 14 410 valid tokens. При последовательном использовании `shuffle=False` это те же первые примеры на каждом eval; метрики полезны как временной сигнал, но не как оценку на полном validation split без смещения.

| Global step | Final CE | Token accuracy |
|---:|---:|---:|
| 38 000 | 0.335393 | 92.9285% |
| 39 000 | 0.331433 | 92.9424% |
| 40 000 | 0.330879 | 93.0812% |
| 41 000 | 0.344570 | 92.7967% |
| 42 000 | 0.359437 | 92.3734% |
| 43 000 | 0.305968 | 93.3171% |
| 44 000 | 0.293647 | 93.5461% |
| 45 000 | 0.315802 | 93.4074% |
| 46 000 | 0.311789 | 93.1228% |
| 47 000 | 0.286064 | 93.6225% |

На этой quick-validation подвыборке лучший из присланных результатов — step 47 000: `best_val_final_ce=0.286064258437`, token accuracy 93.6225%. Exact sequence accuracy в сообщённых quick evaluations оставалась 0%; это не противоречит высокой token accuracy, поскольку для exact match должны совпасть все valid positions последовательности.

Для ориентира: quick validation на той же 64-sequence подвыборке около стартового checkpoint step 4 250 составляла приблизительно CE 4.35059 и token accuracy 52.36%. Это показывает сильное улучшение на данном фиксированном фрагменте validation, но сравнение не заменяет полную aggregate validation.

#### 13.12.2. Codebook / training diagnostics

На step 38 000 quick validation:
- L01: 64 assignments, 19/512 used codes, perplexity 10.9069;
- L02: 908 assignments, 31 used codes, perplexity 17.9518;
- L03: 1 809 assignments, 76 used codes, perplexity 52.15;
- L04: 2 708 assignments, 122 used codes, perplexity 86.12;
- L05: 3 608 assignments, 188 used codes, perplexity 127.83;
- L06: 4 511 assignments, 198 used codes, perplexity 115.87;
- L07: 5 862 assignments, 189 used codes, perplexity 114.69;
- L08: 7 209 assignments, 264 used codes, perplexity 142.63;
- L09: 8 564 assignments, 208 used codes, perplexity 93.83;
- L10: 10 364 assignments, 219 used codes, perplexity 104.49;
- L11: 12 167 assignments, 226 used codes, perplexity 110.21;
- L12: 14 410 assignments, 380 used codes, perplexity 214.48.

На step 47 000 quick validation:
- L01: 64 assignments, 28/512 used codes, perplexity 14.95;
- L12: 14 410 assignments, 354/512 used codes, perplexity 202.39;
- для fine levels в предоставленном отчёте доля использованных кодов составляла примерно 35–53%.

Training log summaries в присланном диапазоне показывали train loss примерно 3.1–4.0, commitment loss около 1.3–1.45, среднее число выбранных уровней около 8.5–9.6; prefix perplexity был около 1.9 на L01 и около 120 на L12.

Интерпретационные ограничения:
- L01 имеет только 64 assignments на этой validation подвыборке, поэтому число использованных кодов на L01 ограничено самим числом наблюдений; это нельзя считать достаточным доказательством codebook collapse.
- Prefix perplexity в training log window усреднялся по microbatches (включая микробатчи с двумя примерами), а не рассчитывался как единая глобальная perplexity по всему train split; не сравнивать его напрямую с full-split codebook utilization.
- Быстрая validation на первых 64 sequences может использоваться для отслеживания тренда, но checkpoint selection только по ней подвержен sample-selection bias. Рост метрики на этой подвыборке не доказывает такую же точность на всех 3 654 validation sequences и сам по себе не доказывает отсутствие overfitting.

#### 13.12.3. Вывод и следующий шаг

Промежуточные quick-validation метрики выглядят обнадёживающе: на фиксированной 64-sequence подвыборке token accuracy поднялась примерно с 52.36% около step 4 250 до 93.62% на step 47 000, а CE снизилась до 0.2861. Это **не** full-validation результат и не основание объявлять достигнутой целевую точность. Архитектурных изменений по этим логам не принимать; сначала измерить полный held-out split.

Следующий обязательный шаг — запустить aggregate evaluator на полном validation split отдельно для лучшего и последнего сохранённого checkpoint run:

~~~bash
source .venv/bin/activate
python scripts/evaluate_ncm_reconstruction.py \
  --checkpoint runs/ncm-russian-tokenizer-kmeans-85000/checkpoints/best.pt \
  --data-dir data/ncm-wikipedia-ru --split validation \
  --batch-size 2 --max-batches 0 --device auto --amp bf16 \
  --output runs/ncm-russian-tokenizer-kmeans-85000/full-validation-best.json

python scripts/evaluate_ncm_reconstruction.py \
  --checkpoint runs/ncm-russian-tokenizer-kmeans-85000/checkpoints/latest.pt \
  --data-dir data/ncm-wikipedia-ru --split validation \
  --batch-size 2 --max-batches 0 --device auto --amp bf16 \
  --output runs/ncm-russian-tokenizer-kmeans-85000/full-validation-latest.json
~~~

Ожидаемый объём полного validation по предыдущему baseline: 3 654 sequences, 802 310 valid tokens, 1 827 batches при batch size 2. Сравнить full-split CE, token accuracy, exact sequence accuracy, per-level metrics и masked codebook usage для обоих checkpoint. Если обучение ещё продолжается, запускать evaluator только после того, как соответствующий checkpoint сохранён и доступен для чтения; не прерывать обучение только ради quick-validation результата.

После получения full-validation результатов:
1. Зафиксировать их здесь отдельной контрольной точкой и сравнить с baseline step 4 250.
2. Проверить, насколько быстрое улучшение на первых 64 sequences переносится на весь split; отдельно проверить best против latest.
3. Только затем решить, продолжать ли неизменённое обучение к global step 85 000 или проводить диагностику/корректировать эксперимент.
4. Не менять tokenizer, dataset revision, модельные размеры или loss/optimizer параметры внутри этого run; все ablations — отдельные run directories.
5. Не коммитить локальные datasets, checkpoints, training logs и JSON artifacts в Git; в репозитории сохранять только документированное описание и итоговые агрегаты.

На момент фиксации GitHub подтверждает для PR #1 состояние `open`, `merged=false`, `mergeable=true`; head — `dev/ncm-tokenizer-eval-hardening` на SHA `5fb78fc0f61e395b12621b1ff4325bb4d2ebca73`, base — `dev/ncm-russian-tokenizer`. По последней проверке оба относящихся к PR GitHub Actions runs (#25 push и #26 PR check) завершились успешно. PR остаётся открытым, не смержен. Этот PR и его CI — отдельные от GPU run artifacts; перед следующей кодовой работой всё равно перепроверить PR и актуальные branch HEADs.


### 13.13. Завершение основного training run на global step 85 000 (2026-12-30)

Пользователь подтвердил завершение запланированного training run:
- run directory: `runs/ncm-russian-tokenizer-kmeans-85000/`;
- финальный global step: **85 000** (общий лимит достигнут);
- epoch: 5;
- последняя команда/сессия завершилась сообщением `Training finished at step 85000`;
- latest checkpoint: `runs/ncm-russian-tokenizer-kmeans-85000/checkpoints/latest.pt`;
- best checkpoint по training evaluator: `runs/ncm-russian-tokenizer-kmeans-85000/checkpoints/best.pt`;
- локальный журнал: `runs/ncm-russian-tokenizer-kmeans-85000/metrics.jsonl`;
- пользователь находился на ветке `dev/ncm-tokenizer-eval-hardening`.

Модельная архитектура, dataset/tokenizer и параметры эксперимента в ходе run не менялись. Продолжено обучение от step 4 250 до total step 85 000, batch size 2 × gradient accumulation 2 (effective batch 4), warmup 1 000, cosine schedule с floor 3e-5, quick validation по 32 batches. На последнем шаге LR достиг `2.9999999999999997e-5`, то есть заданного floor.

#### 13.13.1. Quick validation в завершающей части обучения

Validation на всех приведённых ниже точках — это **64 первых validation sequences / 14 410 valid tokens**, а не полный split из 3 654 sequences. Нельзя трактовать эти показатели как full-validation performance.

| Global step | Final CE | Token accuracy |
|---:|---:|---:|
| 77 000 | 0.288908 | 93.7058% |
| 78 000 | 0.277032 | 93.9972% |
| 79 000 | 0.264647 | 94.0458% |
| 80 000 | 0.279151 | 93.9001% |
| 81 000 | 0.255825 | 94.2401% |
| 82 000 | 0.259301 | 94.1499% |
| 83 000 | 0.251700 | 94.4414% |
| 84 000 | 0.253998 | 94.2471% |
| 85 000 | 0.274736 | 94.2262% |

В этом наборе присланных точек наибольшая token accuracy наблюдалась на step 83 000 — 94.4414%; минимальная явно приведённая final CE среди validation events таблицы также на step 83 000 — 0.251700. На step 85 000 метрики составили:
- final CE = 0.27473550496;
- token accuracy = 0.94226231783 (94.2262%);
- exact sequence accuracy = 0 из 64;
- mean prefix CE = 4.41152.

Training evaluator в конце run продолжал сообщать `best_val_final_ce=0.25053883661`. Это running-best значение на quick-validation subset; его точный global step в представленном пользователем фрагменте логов не указан. Поэтому не утверждать, что best checkpoint соответствует step 83 000 или step 85 000: global step best checkpoint следует прочитать из checkpoint metadata локально либо определить по полному `metrics.jsonl`.

Для сравнения с предыдущим quick validation log step 47 000 (CE 0.286064, accuracy 93.6225%) финальная точка step 85 000 на той же фиксированной подвыборке имеет примерно +0.6037 процентного пункта token accuracy и более низкий CE примерно на 0.01133. Это лишь сравнение quick subset; полное качество переноса на validation split пока неизвестно.

На финальном step 85 000 coarse-to-fine метрики оставались строго улучшающимися по уровням:
- L01: CE 7.7422, token accuracy 4.1013%;
- L06: CE 5.0739, token accuracy 19.5697%;
- L09: CE 2.4633, token accuracy 49.5281%;
- L12: CE 0.2747, token accuracy 94.2262%.
Exact sequence accuracy была 0 на всех уровнях в этой подвыборке.

#### 13.13.2. Codebook и training diagnostics на финальном шаге

На step 85 000 (quick validation, 64 sequences):
- L01: 64 assignments, 23/512 used codes, perplexity 13.1014, effective utilization 2.559%;
- L02: 908 assignments, 37 used, perplexity 15.1007;
- L03: 1 809 assignments, 62 used, perplexity 42.6994;
- L04: 2 708 assignments, 96 used, perplexity 64.3355;
- L05: 3 608 assignments, 142 used, perplexity 96.2220;
- L06: 4 511 assignments, 134 used, perplexity 95.9924;
- L07: 5 862 assignments, 178 used, perplexity 105.0115;
- L08: 7 209 assignments, 257 used, perplexity 134.7437;
- L09: 8 564 assignments, 239 used, perplexity 118.7546;
- L10: 10 364 assignments, 237 used, perplexity 125.3620;
- L11: 12 167 assignments, 226 used, perplexity 119.4844;
- L12: 14 410 assignments, 322/512 used codes, perplexity 179.2641, effective utilization 35.013%.

L01 still has only 64 assignments in this quick-validation subset, so its used-code count is strongly sample-count-limited; it is not sufficient by itself to conclude codebook collapse. L12 uses 322 unique codes in these 14 410 assignments; perplexity and used-count remain separate measures and should be reported together.

В финальном отрезке training windows (steps 76 400–85 000) train loss в основном колебался приблизительно в диапазоне 3.1–3.9, commitment loss — около 1.27–1.43, среднее число выбранных levels — около 8.4–9.5 из 12. Prefix perplexity сохранял устойчивую coarse-to-fine структуру: L01 около 1.9, L02 около 9–10, L03 около 24, L08 около 78–81, L12 около 111–117. Резкого обвала fine-level prefix perplexity по этим логам не видно. Как и ранее, microbatch-averaged prefix perplexity не является глобальной codebook perplexity по всему train split.

#### 13.13.3. Состояние эксперимента и следующие действия

Основной controlled run завершён; не требуется продолжать его до более высокого шага в рамках прежнего плана. Однако критерий успеха проекта — не менее 99% token-level exact accuracy на полном независимо отобранном validation split — пока **не подтверждён**, поскольку до сих пор приведены только quick-validation metrics первых 64 sequences.

Следующее действие — после завершения обучения выполнить полный aggregate evaluation двух доступных checkpoints. Команды для локальной машины пользователя:

~~~bash
source .venv/bin/activate
python scripts/evaluate_ncm_reconstruction.py \
  --checkpoint runs/ncm-russian-tokenizer-kmeans-85000/checkpoints/best.pt \
  --data-dir data/ncm-wikipedia-ru --split validation \
  --batch-size 2 --max-batches 0 --device auto --amp bf16 \
  --output runs/ncm-russian-tokenizer-kmeans-85000/full-validation-best.json

python scripts/evaluate_ncm_reconstruction.py \
  --checkpoint runs/ncm-russian-tokenizer-kmeans-85000/checkpoints/latest.pt \
  --data-dir data/ncm-wikipedia-ru --split validation \
  --batch-size 2 --max-batches 0 --device auto --amp bf16 \
  --output runs/ncm-russian-tokenizer-kmeans-85000/full-validation-latest.json
~~~

Ожидаемый объём: 3 654 sequences, 802 310 valid tokens, 1 827 batches при batch size 2. Для обоих checkpoints сохранить и сравнить final CE, token-level accuracy, exact sequence accuracy, per-level CE/accuracy и masked codebook usage/perplexity. Также зафиксировать global step каждого checkpoint из metadata, особенно для `best.pt`, поскольку training log сообщает running-best quick-validation CE 0.25053883661, но не показывает в данном фрагменте step, на котором этот best был достигнут.

До получения полного validation не выбирать победителя только по quick metrics, не объявлять достижение 99% и не менять архитектуру. Если full-split best/latest результаты существенно расходятся с quick validation, исследовать sample-selection bias и отдельно оценить качество реконструкций на фиксированных примерах. Все локальные checkpoints, dataset, `metrics.jsonl` и evaluation JSON остаются локальными; в Git хранить только этот handoff/aggregate summary, не бинарные run artifacts.


### 13.14. Сравнение prefix sampling на контрольных продолжениях до global step 100 000 (2026-12-30)

После полного validation baseline на 85 000 пользователь провёл два отдельных продолжения от одного и того же checkpoint `runs/ncm-russian-tokenizer-kmeans-85000/checkpoints/latest.pt` (step 85 000) до общего `global_step=100000`. Архитектура, tokenizer, dataset, модельная конфигурация, optimizer и scheduler settings были одинаковыми; run directories были раздельными.

Общие параметры обоих продолжений:
- batch size 2, gradient accumulation 2 (effective batch 4);
- seed 42;
- learning rate 3e-4, weight decay 0.01;
- warmup 1 000, cosine schedule, minimum LR 3e-5;
- validation каждые 1 000 optimizer steps на 32 batches;
- checkpoints/logs в отдельных run directories.

Два режима:
- **legacy control:** `runs/ncm-russian-tokenizer-legacy-control-100k/`, strategy `legacy_nested_dropout`;
- **uniform:** `runs/ncm-russian-tokenizer-balanced-prefix-100k/`, strategy `uniform`.

Оба run завершились на step 100 000 без сообщённых ошибок. В control логах среднее `selected_levels` около 9.24 на последнем training window; в uniform run — около 6.74. Это согласуется с ожидаемыми средними уровнями для двух стратегий (~9 и 6.5).

#### 13.14.1. Full validation control run: legacy 100k

Пользователь запустил `scripts/evaluate_ncm_reconstruction.py` с `--max-batches 0` на:
- checkpoint: `runs/ncm-russian-tokenizer-legacy-control-100k/checkpoints/latest.pt`;
- split: validation;
- batches evaluated: 1 827;
- evaluation sequences: 3 654;
- valid tokens: 802 310;
- device: CUDA, BF16 autocast.

Результаты по уровням:

| Level | CE | Token accuracy | Exact sequence accuracy |
|---:|---:|---:|---:|
| L1 | 7.671844 | 4.6961% | 0.0000% |
| L2 | 7.333917 | 6.1863% | 0.0274% |
| L3 | 6.892790 | 8.9556% | 0.0547% |
| L4 | 6.348421 | 11.8124% | 0.0547% |
| L5 | 5.660856 | 16.6149% | 0.0274% |
| L6 | 4.956321 | 19.9170% | 0.0274% |
| L7 | 4.172500 | 26.2618% | 0.0274% |
| L8 | 3.104958 | 41.8948% | 0.0274% |
| L9 | 2.396854 | 50.3394% | 0.0547% |
| L10 | 1.798528 | 59.5675% | 0.0547% |
| L11 | 1.333016 | 68.0819% | 0.0547% |
| L12 | 0.246382 | 94.4986% | 0.1916% |

Дополнительные агрегаты:
- `val_final_ce=0.2463819217`;
- `val_final_token_accuracy=94.4986%`;
- `val_final_sequence_accuracy=0.1916%`, то есть 7 из 3 654 validation sequences реконструированы полностью;
- `val_mean_prefix_ce=4.3263654970`.

Codebook diagnostics на полном split не показывают резкого collapse: использовано 187/512 кодов на L1, 501/512 на L8, 498/512 на L9, 486/512 на L10, 500/512 на L11 и 503/512 на L12. Для L12 perplexity = 184.108.

#### 13.14.2. Сравнение полного validation для 85k, uniform 100k и legacy 100k

Все три full-validation оценки относятся к одному validation split (3 654 sequences / 802 310 valid tokens). Сводные значения, сообщённые в этой экспериментальной серии:

| Checkpoint / strategy | L1 accuracy | L7 accuracy | L8 accuracy | L9 accuracy | L10 accuracy | L11 accuracy | L12 accuracy | L12 CE | Mean prefix CE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline 85k / legacy | 4.698% | 26.527% | 41.868% | 50.206% | 59.317% | 67.768% | 94.313% | 0.2575 | 4.3278 |
| uniform 100k | 4.901% | 26.714% | 42.239% | 50.613% | 59.691% | 67.859% | 93.548% | 0.2909 | 4.3204 |
| legacy control 100k | 4.696% | 26.262% | 41.895% | 50.339% | 59.567% | 68.082% | 94.499% | 0.2464 | 4.3264 |

Интерпретация:
- Uniform показывает небольшое преимущество на ранних и средних уровнях, наиболее заметное примерно на L8–L10.
- Uniform ухудшает full-prefix L12 по сравнению с baseline 85k и legacy 100k.
- Legacy control 100k имеет лучший L12 среди трёх указанных checkpoint: 94.499% accuracy и CE 0.24638.
- Legacy продолжение также немного улучшает L8–L12 относительно исходного 85k; на L1–L7 результат близок к baseline либо немного ниже.
- Mean prefix CE у uniform немного лучше, чем у legacy, но mean CE маскирует противоположные изменения на промежуточных и финальном уровнях. Для Stage 1 необходимо продолжать оценивать каждый уровень отдельно.
- Следовательно, uniform не является общим улучшением: он сдвигает trade-off в сторону промежуточных уровней за счёт финальной реконструкции. Legacy лучше сохраняет L12.

#### 13.14.3. Следующая экспериментальная гипотеза: смешанное распределение

Предлагается проверить промежуточный режим: **80% microbatches используют legacy nested dropout, 20% microbatches используют explicit uniform prefix sampling**. Параметр режима: `--prefix-sampling-strategy legacy_uniform_mix --uniform-mixture-probability 0.2`.

Для 12 уровней при существующем legacy dropout (`fine_drop_prob=0.5), ожидаемая вероятность выбранного уровня:
- L12: 80% × 50% + 20% × 1/12 = 41.67%;
- каждый из L1–L11: 80% × (50% / 11) + 20% × (1/12) ≈ 5.30%;
- ожидаемый средний выбранный уровень: 8.5.

Это находится между legacy (L12 около 50%, mean selected level около 9) и uniform (каждый уровень 8.33%, mean selected level 6.5). Цель — проверить, можно ли частично улучшить промежуточные уровни uniform, сохранив больше качества L12.

Кандидатная реализация добавлена в отдельную ветку:
- branch: `dev/ncm-legacy-uniform-mixture`;
- PR #3: https://github.com/Teru3301/Diffusion-LM/pull/3;
- base: `dev/ncm-balanced-prefix-training`;
- strategy: `legacy_uniform_mix`;
- CLI probability по умолчанию: 0.2;
- код сохраняет probability в checkpoint metadata и training metrics; добавлены sampler distribution, probability-boundary и CLI tests.

**Статус:** PR #3 открыт и не смержен. Он является stacked PR поверх ветки с balanced-prefix sampling; не сливать его отдельно от базовой зависимости. GitHub Actions run для PR #3 пока не подтверждён; локальные compile/pytest проверки новой ветки пользователем ещё не выполнены. GPU training для mixed strategy ещё не запускался. Не считать кандидатную реализацию проверенной до локального запуска тестов.

После локальных тестов, если они проходят, запустить отдельный run до общего global step 100 000 от исходного 85k checkpoint. Run directory должен быть новым, например `runs/ncm-russian-tokenizer-legacy-uniform-mix20-100k/`. Сравнить full validation 85k, legacy 100k, uniform 100k и mixed 100k. Не менять модельную конфигурацию, optimizer или scheduler между этими режимами и не перезаписывать существующие run directories.

Ограничение сравнения: RNG state и DataLoader shuffle state не восстанавливались из исходного checkpoint, поэтому одинаковый seed не обеспечивает побитово одинаковый порядок примеров. Продолжения сопоставимы по стартовым весам, модели, данным и scheduler settings, но не являются детерминированными paired runs.

Архитектурное решение по этому эксперименту пока не принимается. Сначала нужен полный validation mixed run и оценка per-level trade-off.


### 13.15. Завершение mixed legacy-uniform run на global step 100 000 (2026-12-30)

Пользователь прислал полный хвост training log для run directory `runs/ncm-russian-tokenizer-legacy-uniform-mix20-100k/`. Run завершился сообщением `Training finished at step 100000`; созданные файлы:
- `checkpoints/latest.pt`;
- `checkpoints/best.pt`;
- `metrics.jsonl`.

Фактические настройки подтверждаются логами:
- strategy `legacy_uniform_mix`, `uniform_mixture_probability=0.2`;
- batch size 2, gradient accumulation 2 (effective batch 4);
- seed 42;
- общий global step 100 000, epoch 6;
- финальный LR = 3e-5.

Предоставленный лог содержит 90 train windows с шагами 91 100–100 000 (по 200 microbatches каждый) и quick-validation events на шагах 92k, 93k, …, 100k.

#### 13.15.1. Training diagnostics

По 90 train windows:
- средний `selected_levels=8.4922`, стандартное отклонение между окнами 0.2603; диапазон window means 7.715–9.160;
- средний train loss = 3.7576;
- средний commitment loss = 1.3528;
- LR снизился с 3.53484e-5 на step 91 100 до 3e-5 на step 100 000;
- prefix perplexity и loss не показывают резкого скачка или численной нестабильности в предоставленном отрезке.

Значение среднего selected level подтверждает реализацию смеси: наблюдаемое 8.492 близко к ожидаемому 8.5 при 80% legacy dropout и 20% uniform prefix selection.

#### 13.15.2. Quick-validation динамика

Каждая validation-точка ниже рассчитана на 64 первых sequences / 14 410 valid tokens, не на полном validation split. Нельзя напрямую считать её full-validation итогом.

| Step | Final CE | Token accuracy | Mean prefix CE |
|---:|---:|---:|---:|
| 92 000 | 0.276021 | 94.1360% | 4.397887 |
| 93 000 | 0.291738 | 93.7682% | 4.423817 |
| 94 000 | 0.284409 | 93.9972% | 4.420316 |
| 95 000 | 0.274435 | 93.7682% | 4.412464 |
| 96 000 | 0.281322 | 93.7682% | 4.432680 |
| 97 000 | 0.256856 | 94.2054% | 4.442648 |
| 98 000 | 0.260811 | 94.4344% | 4.444940 |
| 99 000 | 0.264739 | 94.0458% | 4.410129 |
| 100 000 | 0.255397 | 94.2679% | 4.415608 |

На final step 100 000:
- L1 accuracy 4.1152%;
- L8 40.5482%;
- L9 48.9591%;
- L10 58.1957%;
- L11 67.4740%;
- L12 94.2679%;
- L12 CE = 0.2553973841;
- exact sequence accuracy = 0/64;
- L12 codebook: 317/512 unique codes, perplexity 173.2913.

На лучшей по token accuracy quick-validation точке step 98 000 L12 accuracy достигла 94.4344%, но final CE была 0.260811. Минимальный final CE в этом диапазоне — step 100 000 (0.255397). Running `best_val_final_ce=0.2505388366` в логах не менялся от исходного resume checkpoint, то есть ни одна из этих quick-validation точек не превзошла прежний best criterion.

Для ограниченного сопоставления с quick-validation исходного 85k checkpoint (64 sequences): L12 accuracy изменилась с 94.2262% до 94.2679% (+0.0417 процентного пункта), CE с 0.274736 до 0.255397 (улучшилась на 0.01934), mean prefix CE с 4.41152 до 4.41561 (незначительно хуже). Это небольшой эффект на одной и той же короткой подвыборке, не доказательство общего улучшения.

#### 13.15.3. Интерпретация и следующий шаг

Mixed schedule выполнил заданную цель по распределению выбранных уровней и завершился без сообщённых ошибок. На quick validation финальный L12 находится близко к legacy контрольному run, но промежуточные уровни остаются ниже uniform контрольного run. Mean prefix CE здесь хуже, чем у обоих 100k control runs по предыдущей полной таблице; это пока несопоставимое сравнение, поскольку текущие значения — quick subset, а control values — full split.

Важно: `best_val_final_ce` унаследован из исходного checkpoint и не улучшился. Новый run directory начинался без собственного `best.pt`; по логике training script fallback при отсутствии файла создаёт `best.pt` из финального состояния. Поэтому не считать `best.pt` автоматически лучшим checkpoint и проверить его `global_step`/metadata перед выбором для evaluation.

Обязательный следующий шаг — full validation на `latest.pt`:
```bash
source .venv/bin/activate

python scripts/evaluate_ncm_reconstruction.py \
  --checkpoint runs/ncm-russian-tokenizer-legacy-uniform-mix20-100k/checkpoints/latest.pt \
  --data-dir data/ncm-wikipedia-ru --split validation \
  --batch-size 2 --max-batches 0 --device auto --amp bf16 \
  --output runs/ncm-russian-tokenizer-legacy-uniform-mix20-100k/full-validation-latest.json
```

Перед отдельной оценкой `best.pt` проверить его metadata (`global_step`, `best_validation_loss`) и сравнить с `latest.pt`; если оба указывают на step 100 000, достаточно одного полного evaluation. Для корректного выбора между legacy, uniform и mixed нужны только сравнимые full-validation метрики на одном и том же split: per-level CE/accuracy, final token accuracy, exact sequence accuracy, mean prefix CE и masked codebook usage/perplexity.

Не менять архитектуру или hyperparameters до получения full validation mixed run. Все checkpoints/logs/evaluation JSON остаются локальными; в Git фиксируется только агрегированное описание эксперимента.


### 13.16. Full validation смешанного legacy-uniform run на global step 100 000 (2026-12-30)

Пользователь завершил полный evaluation checkpoint:
- checkpoint: `runs/ncm-russian-tokenizer-legacy-uniform-mix20-100k/checkpoints/latest.pt`;
- стратегия: `legacy_uniform_mix`, `uniform_mixture_probability=0.2`;
- metadata `latest.pt`: global step 100 000, epoch 5, `best_validation_loss=0.25053883661088805`;
- metadata `best.pt`: те же global step 100 000, epoch 5, значение `best_validation_loss`, strategy и mixture probability;
- validation split: 3 654 sequences, 802 310 valid tokens, 1 827 batches;
- device CUDA, BF16 autocast;
- evaluation завершился без сообщённых ошибок.

Оба checkpoint metadata указывают на один и тот же global step. Это не доказывает побайтовую идентичность файлов или весов, но отдельная полная оценка `best.pt` по различию global step не требуется. Основная полная оценка ниже выполнена для `latest.pt`.

#### 13.16.1. Full-validation metrics по уровням

| Level | CE | Token accuracy | Exact sequence accuracy |
|---:|---:|---:|---:|
| L1 | 7.678454 | 4.8192% | 0.0000% |
| L2 | 7.347022 | 6.3065% | 0.0274% |
| L3 | 6.900106 | 9.0445% | 0.0547% |
| L4 | 6.351530 | 11.8001% | 0.0547% |
| L5 | 5.649196 | 16.7941% | 0.0274% |
| L6 | 4.951191 | 20.1251% | 0.0274% |
| L7 | 4.161381 | 26.5536% | 0.0274% |
| L8 | 3.104287 | 41.7795% | 0.0274% |
| L9 | 2.388424 | 50.3314% | 0.0274% |
| L10 | 1.796767 | 59.4889% | 0.0274% |
| L11 | 1.341545 | 67.9100% | 0.0274% |
| L12 | 0.260589 | 94.2532% | 0.2737% |

Итоговые агрегаты:
- `val_final_ce=0.2605886713`;
- `val_final_token_accuracy=94.2532%`;
- `val_final_sequence_accuracy=0.2737%`, то есть 10 из 3 654 sequences;
- `val_mean_prefix_ce=4.3275410265`.

Codebook diagnostics:
- L1: 207/512 codes used, perplexity 43.67;
- L2: 261/512, perplexity 18.51;
- L3: 335/512, perplexity 45.35;
- L4: 378/512, perplexity 65.90;
- L5: 431/512, perplexity 102.07;
- L6: 447/512, perplexity 98.66;
- L7: 456/512, perplexity 111.24;
- L8: 499/512, perplexity 151.47;
- L9: 493/512, perplexity 129.19;
- L10: 493/512, perplexity 136.13;
- L11: 493/512, perplexity 132.04;
- L12: 503/512, perplexity 182.57, utilization 98.24%, effective utilization 35.66%.

На финальном уровне используется 503 из 512 кодов; резкого collapse по used-code count не видно. Utilization и perplexity — разные характеристики распределения кодов, поэтому один used-code count не подтверждает равномерность назначений.

#### 13.16.2. Сравнение полных validation результатов

Сводная таблица использует одинаковый validation split — 3 654 sequences / 802 310 valid tokens:

| Checkpoint / strategy | L12 accuracy | L12 CE | Mean prefix CE | Exact sequences |
|---|---:|---:|---:|---:|
| legacy control 100k | **94.4986%** | **0.246382** | 4.326365 | 7/3 654 |
| mixed 80/20 100k | 94.2532% | 0.260589 | 4.327541 | 10/3 654 |
| baseline legacy 85k | 94.3130% | 0.257500 | 4.327800 | ранее отдельно не зафиксировано |
| uniform 100k | 93.5480% | 0.290900 | **4.320400** | ранее отдельно не зафиксировано |

Разницы mixed относительно других вариантов:
- против legacy 100k: L12 accuracy ниже на 0.2454 процентного пункта, CE выше на 0.014207, mean prefix CE выше на 0.001176;
- против baseline 85k: L12 accuracy ниже примерно на 0.0598 процентного пункта, CE выше на 0.003089, mean prefix CE ниже примерно на 0.000259;
- против uniform 100k: L12 accuracy выше на 0.7052 процентного пункта, CE ниже на 0.030311, но mean prefix CE выше на 0.007141.

Exact-sequence accuracy mixed составляет 10/3 654 против 7/3 654 у legacy control. Это небольшой абсолютный счётчик; его следует фиксировать как наблюдение, но не считать достаточным доказательством улучшения без повторов или оценки статистической неопределённости.

#### 13.16.3. Интерпретация и решение по эксперименту

Mixed 80/20 не превзошёл legacy control по главным финальным метрикам L12. При этом его L12 результат близок к baseline 85k и заметно лучше uniform 100k. Mean prefix CE смешанного режима почти совпадает с legacy, но немного хуже; преимущество uniform по этой усреднённой метрике сохраняется, несмотря на его худший L12.

На текущих данных:
- **legacy control 100k остаётся лучшим по L12 token accuracy и CE**;
- mixed 80/20 не подтвердил гипотезу, что 20% uniform sampling улучшат итоговый компромисс относительно legacy;
- uniform улучшает mean prefix CE и некоторые промежуточные уровни, но ухудшает финальный L12;
- mixed демонстрирует больше exact-sequence matches, чем legacy, однако 10 против 7 случаев недостаточно для уверенного вывода;
- целевой уровень Stage 1 в 99% L12 token accuracy не достигнут ни одним из перечисленных checkpoint.

Значение `best_validation_loss=0.2505388366` в metadata осталось унаследованным из resume checkpoint и не является результатом этой полной evaluation; не сравнивать его напрямую с full-split CE без проверки области/процедуры исходной validation метрики.

**Практическое решение:** сохранить legacy 100k как текущий лучший контрольный checkpoint по L12. Не объявлять mixed стратегию улучшением и не менять архитектуру на основании этих трёх sampling runs. Для следующего исследования сначала определить, важнее ли отдельно улучшать промежуточные уровни при сохранении L12 или повышать L12 без потери ранней реконструкции; mean prefix CE использовать только вместе с per-level CE/accuracy. Численные результаты и локальные evaluation JSON остаются на машине пользователя; бинарные checkpoints и данные в Git не добавлять.

### 13.17. Отдельная capacity-версия NCM с codebook 4096 (2026-12-30)

**Решение пользователя:** проверить увеличение размера каждого codebook с 512 до 4096, сохранив текущую архитектуру и legacy_nested_dropout. Это отдельный эксперимент с обучением с нуля; checkpoint модели с codebook 512 несовместим по размерности и не должен передаваться через --resume.

Кодовая ветка:
- branch: dev/ncm-codebook-capacity-4096;
- base: dev/ncm-balanced-prefix-training, commit dc57c2114527d5de0f11a08202bea92f2b2e7a59;
- implementation HEAD: 1d824ff69869bd4bfbdcfcf9e67c5439bd2695dd;
- отдельная ветка; main, baseline branch и старые run/checkpoints не изменяются.

Изменения:
- NCMTokenizerConfig.codebook_sizes теперь по умолчанию (4096,) * 12;
- scripts/train_ncm_tokenizer.py --codebook-size по умолчанию 4096; параметр остаётся переопределяемым;
- остальные настройки сохранены для контролируемого capacity-сравнения: BPE 16k, context 256, embed dim 256, уровни (1,16,32,48,64,80,104,128,152,184,216,256), EMA decay 0.99, commitment 0.25, quant-resi ratio 0.5, fine-drop 0.5 и legacy prefix sampling;
- K-means calibration переработана для ограниченного GPU memory: encoder features/residuals хранятся на CPU в FP16, выборка для каждого уровня ограничена и приблизительно сбалансирована по calibration batches, остатки обновляются in-place; это не хранит весь набор residual vectors на GPU;
- CLI проверяет, что при включённой K-means инициализации --kmeans-max-vectors >= --codebook-size и batch_size * kmeans_init_batches >= codebook_size;
- unit tests расширены проверкой нового default и раннего отказа при заведомо недостаточном числе calibration sequences;
- GitHub Actions workflow добавил новую feature-ветку в branch filters.

**Параметры калибровки для рекомендуемого запуска:** при batch size 2 задавать --kmeans-init-batches 4096 и --kmeans-max-vectors 8192. Это предоставляет до 8192 calibration sequences для самого грубого уровня и до 8192 sampled vectors на уровень. CPU FP16 cache для 8192 sequences приблизительно занимает 1 GiB RAM; дополнительный GPU cache всей калибровки не создаётся. Если train split содержит меньше нужного числа непустых chunks, initializer выдаст явную ошибку, а не будет молча инициализировать неполный codebook.

План первого сравнимого scratch run (run directory должен быть новым и отсутствовать до запуска):

~~~bash
source .venv/bin/activate

python scripts/train_ncm_tokenizer.py \
  --device auto --amp bf16 \
  --batch-size 2 --grad-accum-steps 2 \
  --epochs 6 --max-steps 100000 \
  --learning-rate 3e-4 --weight-decay 0.01 \
  --warmup-steps 1000 --min-learning-rate 3e-5 \
  --eval-steps 1000 --save-steps 1000 --log-steps 100 \
  --eval-batches 32 --seed 42 \
  --codebook-size 4096 \
  --kmeans-init-batches 4096 --kmeans-iters 10 \
  --kmeans-max-vectors 8192 \
  --prefix-sampling-strategy legacy_nested_dropout \
  --run-dir runs/ncm-russian-tokenizer-codebook4096-100k
~~~

После обучения обязательна полная validation на том же split (3654 sequences / 802310 valid tokens), не quick eval:

~~~bash
source .venv/bin/activate

python scripts/evaluate_ncm_reconstruction.py \
  --checkpoint runs/ncm-russian-tokenizer-codebook4096-100k/checkpoints/best.pt \
  --data-dir data/ncm-wikipedia-ru --split validation \
  --batch-size 2 --max-batches 0 --device auto --amp bf16 \
  --output runs/ncm-russian-tokenizer-codebook4096-100k/full-validation-best.json
~~~

Сравнивать с legacy 512 baseline по L12 token accuracy/CE, exact sequence accuracy, всем per-level метрикам и masked codebook usage/perplexity. Не объявлять улучшение по quick validation. Checkpoints, локальные данные и evaluation JSON в Git не коммитить.

**Проверки на момент реализации:** исходники и тесты обновлены, но локальные compileall/pytest не были выполнены в рабочей среде ассистента, поскольку репозиторий не удалось клонировать из-за недоступности DNS GitHub; API также не вернул GitHub Actions run для feature-branch commits. Следовательно, CI и локальные тесты считать ожидающими подтверждения, а не пройденными. Перед GPU training пользователь должен выполнить compileall и полный pytest.

#### 13.17.1. Локальные проверки и первые шаги обучения (данные пользователя, 2026-12-30)

Пользователь переключился на `dev/ncm-codebook-capacity-4096`. Первоначальный `pytest -q` не смог импортировать `cdlm` (`ModuleNotFoundError`), поскольку корень проекта не находился в Python import path. После активации `.venv` и добавления `export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"` импорт прошёл, затем `python -m pytest -q` завершился успешно: **38 passed in 1.55s**. `python -m compileall -q cdlm scripts tests` также завершился без ошибок. Интерпретатор пользователя: Python 3.14.10, `.venv/bin/python`; версия 3.14 сама по себе не вызвала показанной ошибки.

Пользователь запустил рекомендованный 4096-codebook scratch run в `runs/ncm-russian-tokenizer-codebook4096-100k/`. Инициализация K-means успешно завершилась на всех 12 уровнях: каждый codebook имеет 4096 записей и получил 8192 калибровочных вектора. Использовались CUDA и BF16 autocast. В train metadata/logs подтверждаются: train chunks 68 767, validation chunks 3 654, vocab 16 000, levels `(1,16,32,48,64,80,104,128,152,184,216,256)`, total codes per chunk 1281, effective batch 4, planned optimizer steps 100 000, `legacy_nested_dropout`.

Первые training windows, предоставленные пользователем:

| Step | Train loss | LR | Commitment loss | Mean selected levels |
|---:|---:|---:|---:|---:|
| 100 | 10.5156 | 5.727e-5 | 1.0974 | 9.215 |
| 200 | 9.5107 | 8.427e-5 | 1.0651 | 8.810 |
| 300 | 8.7762 | 1.1127e-4 | 1.0353 | 8.905 |
| 400 | 8.3863 | 1.3827e-4 | 1.0228 | 9.125 |
| 500 | 8.1652 | 1.6527e-4 | 1.0165 | 9.315 |
| 600 | 7.8548 | 1.9227e-4 | 1.0136 | 9.595 |

Train loss снижается на этом раннем отрезке; признаков численной нестабильности в предоставленных логах не видно. LR значения согласуются с warmup до 1000 шагов и заданным floor. Это только ранняя динамика обучения, не evidence об улучшении validation accuracy.

**Важное толкование `prefix_perplexity`:** training log усредняет perplexity, вычисленную отдельно по assignments одного microbatch. При batch size 2 и L1 sequence length 1 в microbatch есть всего две валидные позиции, поэтому L1 perplexity около 2 ожидаема и не свидетельствует о collapse codebook. На fine levels число assignments в одном microbatch больше; их train-window perplexity также не является агрегатной оценкой использования 4096 кодов по всему validation split. Для вывода о codebook usage использовать полную validation evaluation и её masked counts/perplexity.

Следующая контрольная точка — validation на шаге 1000 (quick, 32 batches), затем оценивать устойчивость кривой по дальнейшим checkpoint. Не менять гиперпараметры на основании первых 600 шагов. Полную validation выполнить на `best.pt` после завершения run и сравнить с 512-codebook baseline на том же split. Пользовательские данные, checkpoints, metrics и evaluation JSON остаются локальными и не коммитятся.

#### 13.17.2. Завершение 4096-codebook run и quick-validation результаты (2026-12-31)

Пользователь подтвердил конфигурацию из `runs/ncm-russian-tokenizer-codebook4096-100k/config.json`: 4096 кодов на каждом из 12 уровней; остальные параметры соответствуют плану раздела 13.17.

Пользователь загрузил полный `metrics.jsonl` для этого run. Файл содержит 1106 корректных JSONL records: 1000 train windows, 105 validation events и один final_validation. Training и final validation завершились на global step 100 000. Train logs: loss на step 100 = 10.5156, на step 100 000 = 2.7567; LR на последнем шаге = 3e-5; commitment loss = 1.1927; mean selected_levels в последнем train window = 9.30.

Quick-validation выполнялась на 64 sequences / 14 410 valid tokens (32 batches), а не на полном validation split. Лучший quick-validation checkpoint по CE и token accuracy — step 98 000:
- step 98 000: L12 accuracy = 95.3851%, L12 CE = 0.230062, mean prefix CE = 4.200158;
- step 100 000: L12 accuracy = 94.9618%, L12 CE = 0.248358, mean prefix CE = 4.201843;
- на step 100 000 `final_validation` повторяет quick validation на тех же 64 sequences / 14 410 tokens; это не полный split.

Quick-validation динамика (L12): step 1k 47.8279%, 10k 87.495%, 20k 91.888%, 30k 93.588%, 50k 94.400%, 80k 94.774%, 98k 95.385%, 100k 94.9618%. Последние точки колеблются; дальнейшее обучение до нового step budget без полной проверки не обосновано.

Quick validation codebook diagnostics на step 100 000 по этим 64 sequences: L12 использовал 1376/4096 кодов (33.59% distinct utilization), perplexity = 418.61 (effective utilization = 10.22%). Для L1 было только 64 assignments, поэтому 32 unique codes и perplexity 19.54 не являются основанием делать вывод о collapse. Все codebook metrics в этом событии рассчитаны по небольшой выборке и должны быть подтверждены полной validation. Train-window prefix perplexity усредняется по microbatches и не эквивалентна агрегированной validation perplexity.

**Обязательный следующий шаг:** выполнить full-split evaluation отдельно для `best.pt` и `latest.pt`. `best.pt` ожидаемо сохранён на step 98 000 по минимальному quick-validation CE, `latest.pt` — финальный step 100 000. Сравнить оба с legacy 512 baseline на 3654 sequences / 802310 valid tokens. Только эти full validation результаты позволят утверждать, дало ли увеличение codebook улучшение; quick-validation 95.385% нельзя непосредственно сравнивать с legacy full-split 94.4986%.

#### 13.17.3. Полная validation для codebook 4096: best и latest (2026-12-31)

Пользователь выполнил отдельную полную evaluation для обоих checkpoint через `scripts/evaluate_ncm_reconstruction.py`:

~~~bash
source .venv/bin/activate

python scripts/evaluate_ncm_reconstruction.py \
  --checkpoint runs/ncm-russian-tokenizer-codebook4096-100k/checkpoints/best.pt \
  --data-dir data/ncm-wikipedia-ru --split validation \
  --batch-size 2 --max-batches 0 --device auto --amp bf16 \
  --output runs/ncm-russian-tokenizer-codebook4096-100k/full-validation-best.json

python scripts/evaluate_ncm_reconstruction.py \
  --checkpoint runs/ncm-russian-tokenizer-codebook4096-100k/checkpoints/latest.pt \
  --data-dir data/ncm-wikipedia-ru --split validation \
  --batch-size 2 --max-batches 0 --device auto --amp bf16 \
  --output runs/ncm-russian-tokenizer-codebook4096-100k/full-validation-latest.json
~~~

Обе оценки завершились на полном validation split: 3 654 sequences, 802 310 valid tokens, 1 827 batches, CUDA и BF16 autocast. `best.pt` соответствует global step 98 000; `latest.pt` — step 100 000.

##### Основные результаты

| Checkpoint | Global step | L12 CE | L12 token accuracy | Exact sequence accuracy | Mean prefix CE |
|---|---:|---:|---:|---:|---:|
| 4096 best | 98 000 | **0.229907** | **95.3048%** | 1.9978% (73/3 654) | **4.107487** |
| 4096 latest | 100 000 | 0.238128 | 95.1643% | **2.3262% (85/3 654)** | 4.118377 |

На best checkpoint per-level результаты:

| Level | CE | Token accuracy | Exact sequence accuracy |
|---:|---:|---:|---:|
| L1 | 7.643469 | 4.8423% | 0.0000% |
| L2 | 7.253331 | 6.9062% | 0.0274% |
| L3 | 6.731331 | 10.7520% | 0.0274% |
| L4 | 6.094218 | 15.0929% | 0.0274% |
| L5 | 5.302943 | 21.7000% | 0.0547% |
| L6 | 4.584044 | 26.0707% | 0.0547% |
| L7 | 3.836620 | 33.1573% | 0.0547% |
| L8 | 2.789950 | 50.7694% | 0.1095% |
| L9 | 2.127809 | 57.6478% | 0.1095% |
| L10 | 1.564449 | 65.7850% | 0.1916% |
| L11 | 1.131772 | 73.3546% | 0.3284% |
| L12 | 0.229907 | 95.3048% | 1.9978% |

Для latest checkpoint L12 CE = 0.238128, token accuracy = 95.1643%, exact sequence accuracy = 2.3262%, mean prefix CE = 4.118377. Остальные per-level значения и codebook diagnostics сохранены в локальном JSON пользователя; их не нужно дублировать в Git.

##### Сравнение с полным validation legacy 512

Для legacy control 100k из раздела 13.16 на том же split зафиксированы L12 accuracy 94.4986%, L12 CE 0.246382, mean prefix CE 4.326365 и 7/3 654 exact sequences.

| Метрика | Legacy 512, 100k | 4096 best, 98k | Разница best vs legacy |
|---|---:|---:|---:|
| L12 token accuracy | 94.4986% | **95.3048%** | **+0.8062 п.п.** |
| L12 CE | 0.246382 | **0.229907** | **−0.016475 (−6.69%)** |
| Mean prefix CE | 4.326365 | **4.107487** | **−0.218878** |
| Exact sequences | 7/3 654 | 73/3 654 | +66 sequences |

Таким образом, увеличение codebook с 512 до 4096 подтвердило улучшение не только на quick validation, но и на полном validation split. Это результат конкретного контролируемого run с сохранёнными остальными параметрами; он не доказывает, что 4096 является глобально оптимальным размером codebook или что достигнута целевая accuracy 99%.

##### Codebook diagnostics для best checkpoint

| Level | Assignments | Used codes / 4096 | Perplexity | Effective utilization |
|---:|---:|---:|---:|---:|
| L1 | 3 654 | 314 (7.67%) | 81.44 | 1.99% |
| L2 | 50 613 | 1 301 (31.76%) | 77.72 | 1.90% |
| L3 | 100 735 | 1 983 (48.41%) | 117.92 | 2.88% |
| L4 | 150 904 | 2 565 (62.62%) | 189.05 | 4.62% |
| L5 | 200 967 | 3 231 (78.88%) | 329.47 | 8.04% |
| L6 | 251 211 | 3 332 (81.35%) | 299.26 | 7.31% |
| L7 | 326 438 | 3 601 (87.92%) | 422.57 | 10.32% |
| L8 | 401 405 | 3 950 (96.44%) | 657.15 | 16.04% |
| L9 | 476 856 | 3 790 (92.53%) | 294.98 | 7.20% |
| L10 | 577 146 | 3 778 (92.24%) | 250.29 | 6.11% |
| L11 | 677 433 | 3 714 (90.67%) | 247.67 | 6.05% |
| L12 | 802 310 | 4 027 (98.32%) | 533.18 | 13.02% |

`codebook_utilization` (used codes / codebook size) и `codebook_effective_utilization` (perplexity / codebook size) — разные показатели. На L12 хотя бы раз назначались 4 027 из 4 096 кодов, однако perplexity равна 533.18, то есть частоты назначений сильно неравномерны. Это не collapse по критерию количества используемых кодов, но и не равномерно используемый словарь. Для ранних уровней количество assignments существенно меньше, особенно L1; их distinct usage и perplexity нужно интерпретировать с учётом этого ограничения.

##### Интерпретация и зафиксированное решение

- `best.pt` на step 98 000 — лучший checkpoint по двум основным token-level метрикам (L12 CE и accuracy), поэтому использовать его как основной reference checkpoint для последующего анализа и controlled ablations.
- `latest.pt` на step 100 000 имеет немного более высокую exact sequence accuracy (85 против 73), но уступает по L12 CE и token accuracy. Сохранить это расхождение в отчётности; не сводить выбор к одному показателю.
- Улучшение относительно legacy 512 подтверждено на идентичном полном validation split.
- Codebook не демонстрирует простого collapse по числу различных назначенных кодов на fine levels. При этом effective utilization остаётся значительно ниже 100%; следующий анализ должен исследовать распределение частот назначений (top-k mass, хвост, энтропия/перплексия и стабильность между checkpoint), а не только количество уникальных кодов.
- CE и accuracy улучшаются coarse-to-fine, но переход L11→L12 особенно велик (CE 1.1318→0.2299; accuracy 73.35%→95.30%). Перед причинной интерпретацией следует проверить реализацию resize/mask и вычисления logits/loss для уровней в evaluator/model: убедиться, что сравниваемые значения относятся к сопоставимым позициям и одинаковой процедуре.
- На основании этой evaluation пока не увеличивать codebook выше 4096 и не менять число уровней. Сначала провести диагностику распределений assignments и qualitative reconstruction на фиксированных validation examples, затем выбрать одну контролируемую ablation.

Checkpoints, tokenizer/data artifacts и оба JSON остаются локальными; в Git фиксируется только текстовый экспериментальный отчёт. Эти full-validation результаты предоставлены пользователем; локальное повторное выполнение evaluation или pytest со стороны ассистента не заявляется.

#### 13.17.4. Промежуточные результаты learned L1, physical batch 16 (2026-12-31)

Пользователь запустил новый scratch training с нуля после реализации learned L1 sampling/cascade в ветке `dev/ncm-learned-l1-sampling`. Результаты переданы в `config(1).json` и `metrics(1).jsonl`; обучение на момент последней записи продолжается.

**Run и конфигурация**
- run directory: `runs/ncm-russian-tokenizer-learned-l1-batch16-100k/`;
- scratch initialization, без resume; все 12 codebooks размера 4096 инициализированы k-means из 512 training batches, по 8192 vectors на каждый уровень;
- physical batch size 16, gradient accumulation 2, effective optimizer batch 32;
- CUDA + BF16 autocast; learning rate 3e-4, weight decay 0.01, warmup 1000, cosine floor 3e-5;
- EMA decay 0.9801; seed 42;
- `legacy_nested_dropout`, `fine_drop_prob=0.5`, `fine_drop_min_keep=1`;
- `learned_l1_sampling=true`, `learned_l1_cascade=true`, cascade base 4;
- codebook sizes `(4096,) * 12`; уровни `(1,16,32,48,64,80,104,128,152,184,216,256)`; vocab 16 000, context 256, embedding dim 256;
- train split: 68 767 chunks; validation split: 3 654 chunks.

Последняя строка train log в предоставленном JSONL — global step 15 300 (epoch 8): train loss 3.0488, commitment loss 1.0731, mean selected levels 8.65, LR 2.8634e-4. Это не означает, что run завершён.

##### Quick-validation: динамика

Все приведённые ниже validation events используют 512 sequences и 108 967 valid tokens. Это примерно 14.0% validation sequences и 13.6% validation tokens полного split, а не full validation.

| Global step | L12 CE | L12 token accuracy | Mean prefix CE | L1 used codes / 4096 | L1 perplexity |
|---:|---:|---:|---:|---:|---:|
| 1 000 | 2.729958 | 69.4449% | 5.781775 | 6 | 3.51 |
| 2 000 | 0.987861 | 88.3855% | 4.845267 | 9 | 5.53 |
| 5 000 | 0.324068 | 95.1187% | 4.141507 | 14 | 11.50 |
| 10 000 | 0.145953 | 97.1735% | 3.781431 | 44 | 23.79 |
| 12 000 | 0.125791 | 97.5222% | 3.742636 | 191 | 102.87 |
| 15 043 | **0.093263** | **97.9865%** | **3.724171** | **282** | **197.25** |

На последней validation event (step 15 043) per-level показатели:
- L1: CE 7.9798, token accuracy 4.2380%, 512 assignments, 282 distinct used codes, perplexity 197.25;
- L8: CE 2.2311, token accuracy 54.4825%;
- L11: CE 0.7286, token accuracy 79.5424%;
- L12: CE 0.0933, token accuracy 97.9865%, exact sequence accuracy 5.8594% (30/512).
- L12 codebook: 3 714/4 096 used codes, perplexity 1 190.66.

##### Что можно считать улучшением на текущем этапе

1. **Финальная реконструкция по L12 заметно улучшилась в ходе текущего run:** между validation step 1 000 и 15 043 final CE снизился с 2.7300 до 0.0933, а token accuracy выросла с 69.44% до 97.99%. Mean prefix CE снизился с 5.7818 до 3.7242.
2. **L1 постепенно выходит из начального assignment collapse:** число различных назначенных кодов на quick-validation выросло с 6 (step 1 000) до 282 (step 15 043), perplexity — с 3.51 до 197.25. Особенно быстрый рост начинается после 10 000 шагов. Это положительный сигнал для разнообразия L1 representations.
3. **Улучшение L1 diversity пока не означает улучшение его текстовой реконструкции:** на step 15 043 L1 token accuracy остаётся около 4.24%, CE около 7.98. L1 содержит только одну позицию на sequence; число distinct codes ограничено числом validation sequences. При 512 assignments значение 282 used codes нельзя трактовать как оценку utilization на полном validation split или как доказательство, что весь codebook эффективно используется.
4. **Промежуточные уровни улучшаются медленнее финального:** L8 вырос с 53.15% на step 10 000 до 54.48% на step 15 043, тогда как L11 практически не изменился (79.53% → 79.54%). L12 за тот же период вырос с 97.17% до 97.99%. Разрыв L11→L12 остаётся существенным — около 18.44 процентного пункта.
5. Нельзя напрямую сравнивать эти quick-validation значения с результатами предыдущего 4096-codebook run на полном split (3 654 sequences / 802 310 tokens). В частности, текущие L1 used-count/perplexity рассчитаны по 512 assignments, а предыдущие — по 3 654 assignments. Улучшение относительно предыдущего full-validation baseline пока не установлено.

##### Текущий статус и следующие проверки

- Run продолжается; не менять batch, EMA decay, sampler или остальные параметры на основании этих промежуточных точек.
- После завершения или на согласованной контрольной точке выполнить full validation на всех 3 654 sequences / 802 310 valid tokens для best и latest checkpoints.
- Сравнить learned-L1 run с предыдущим 4096-codebook baseline на том же полном split: L12/L8/L11 CE и token accuracy, mean prefix CE, exact sequence accuracy, а также per-level codebook assignments/used-count/perplexity.
- При сравнении L1 обязательно учитывать разное число assignments и отдельно оценивать, превращается ли увеличившееся разнообразие coarse codes в полезную информацию для следующих уровней.
- Checkpoints, config, metrics и evaluation JSON остаются локальными; в Git фиксируется только этот текстовый промежуточный отчёт.

Эти GPU training и validation результаты предоставлены пользователем. Ассистент не запускал обучение или evaluation на GPU пользователя и не утверждает, что полный validation уже выполнен.

#### 13.17.5. Завершение learned L1 batch16 run: quick-validation итог (2026-12-31)

Пользователь завершил scratch run `runs/ncm-russian-tokenizer-learned-l1-batch16-100k/` на global step 100 000 и предоставил полный `metrics(2).jsonl`. JSONL содержит 1 147 валидных записей без ошибок парсинга: 1 000 train windows, 146 validation events и один final_validation. Последняя train запись: step 100 000, epoch 47, train loss 2.36291, LR 3e-5, commitment loss 1.04176. Последнее событие final_validation относится к step 100 000.

**Критически важное ограничение:** все validation events в этом JSONL, включая final_validation, рассчитаны на 512 последовательностях и 108 967 valid tokens. Это quick validation, а не полный split 3 654 sequences / 802 310 tokens. Поэтому приведённые ниже результаты пока нельзя напрямую сравнивать с опубликованными ранее full-validation цифрами 4096 baseline.

##### Лучший checkpoint и финальный checkpoint

Лучший validation checkpoint по минимальному `val_final_ce` и максимальной token accuracy среди validation events — step 75 000. На step 100 000 поле `best_val_final_ce` по-прежнему равно 0.0389262, что подтверждает сохранение лучшего результата с step 75 000.

| Метрика | Step 75 000 (best quick val) | Step 100 000 (final quick val) |
|---|---:|---:|
| L12 CE | **0.038926** | 0.045661 |
| L12 token accuracy | **98.9612%** | 98.7813% |
| Exact sequence accuracy | 17.7734% | 13.4766% |
| Mean prefix CE | **3.387721** | 3.394904 |
| Validation sequences | 512 | 512 |
| Valid tokens | 108 967 | 108 967 |

Step 75 215 имел максимальную exact sequence accuracy во всём логе — 17.9688% (при L12 CE 0.040809 и token accuracy 98.9208%). Следовательно, лучший checkpoint по CE/token accuracy и максимум exact-sequence accuracy приходятся на разные точки. Основным кандидатом по основному validation CE остаётся `checkpoints/best.pt` (ожидаемый global step 75 000); `latest.pt` соответствует step 100 000. Оба checkpoint следует сохранить и оценить отдельно.

##### Динамика после промежуточного отчёта 15k

Все точки ниже рассчитаны на той же quick-validation выборке из 512 sequences / 108 967 tokens:

| Step | L12 CE | L12 token accuracy | Exact sequence accuracy | Mean prefix CE |
|---:|---:|---:|---:|---:|
| 15 043 | 0.093263 | 97.9865% | 5.8594% | 3.724171 |
| 30 000 | 0.064808 | 98.3610% | 9.5703% | 3.541374 |
| 50 000 | 0.046049 | 98.8373% | 14.4531% | 3.437867 |
| 75 000 | **0.038926** | **98.9612%** | 17.7734% | **3.387721** |
| 100 000 | 0.045661 | 98.7813% | 13.4766% | 3.394904 |

Между step 15 043 и лучшей точкой step 75 000:
- L12 CE снизился примерно на 58.3%;
- L12 token accuracy выросла на 0.975 процентного пункта;
- exact sequence accuracy выросла с 5.86% до 17.77%;
- mean prefix CE снизился примерно на 9.0%.

После step 75 000 устойчивого улучшения не наблюдается: final checkpoint step 100 000 уступает по CE, token accuracy, exact sequence accuracy и mean prefix CE. Это ограниченное свидетельство плато/небольшого отката на quick-validation subset, а не доказательство общей переобученности на полном split.

##### Per-level результаты на лучшей quick-validation точке (step 75 000)

| Level | CE | Token accuracy | Codebook used / 4096 | Perplexity |
|---:|---:|---:|---:|---:|
| L1 | 7.9122 | 4.226% | 191 | 95.01 |
| L2 | 6.8623 | 7.559% | 455 | 156.24 |
| L3 | 6.1589 | 12.942% | 842 | 372.10 |
| L4 | 5.2371 | 18.715% | 1 427 | 782.88 |
| L5 | 4.2296 | 26.455% | 2 432 | 1 307.7 |
| L6 | 3.3610 | 32.333% | 2 633 | 1 079.6 |
| L7 | 2.5743 | 40.893% | 2 806 | 980.7 |
| L8 | 1.7036 | 58.567% | 3 053 | 1 068.0 |
| L9 | 1.2162 | 67.419% | 2 423 | 623.3 |
| L10 | 0.8142 | 76.541% | 2 522 | 669.0 |
| L11 | 0.5444 | 83.805% | 2 456 | 765.9 |
| L12 | 0.0389 | 98.961% | 3 398 | 1 125.1 |

Относительно промежуточной точки step 15 043 на той же quick-validation выборке:
- L8 token accuracy выросла с 54.48% до 58.57% (+4.08 п.п.);
- L11 выросла с 79.54% до 83.81% (+4.26 п.п.);
- L12 выросла с 97.99% до 98.96% (+0.97 п.п.).
Разрыв L11→L12 сократился приблизительно с 18.44 п.п. до 15.16 п.п., но остаётся большим. Таким образом, промежуточные уровни продолжали улучшаться после 15k, хотя после примерно 50–75k их прирост замедлился.

##### L1: итоговая интерпретация

| Step | L1 used codes (из 512 assignments) | L1 perplexity | L1 token accuracy |
|---:|---:|---:|---:|
| 1 000 | 6 | 3.51 | 3.60% |
| 15 043 | 282 | 197.25 | 4.24% |
| 50 000 | 192 | 105.21 | 4.26% |
| 75 000 | 191 | 95.01 | 4.23% |
| 100 000 | 165 | 78.29 | 4.25% |

Learned L1 дал заметный выход из начального состояния, в котором на validation использовалось лишь несколько кодов. При этом пик разнообразия на этой фиксированной подвыборке пришёлся примерно на 15k; далее distinct usage и perplexity снизились и стабилизировались на более низком уровне. На final step 100k L1 использовал 165 различных кодов из 512 возможных назначений, perplexity 78.29, тогда как L1 token accuracy осталась около 4.25%.

Следовательно, корректный вывод: learned L1 предотвратил возврат к начальным 6 кодам и удержал более разнообразное распределение, но не обеспечил дальнейший монотонный рост L1 diversity или заметное улучшение прямой текстовой reconstruction accuracy. Нельзя называть проблему L1 полностью решённой. Числа L1 основаны только на 512 assignments и не являются полным codebook utilization на validation split.

##### Конфигурация и решение по результату

Run обучался с physical batch 16, grad accumulation 2 (effective batch 32), EMA decay 0.9801, k-means initialization из 512 batches / 8192 vectors на уровень, codebook 4096 на каждом из 12 уровней, `legacy_nested_dropout`, `learned_l1_sampling=true`, `learned_l1_cascade=true`, cascade base 4, seed 42, BF16/CUDA. Run directory: `runs/ncm-russian-tokenizer-learned-l1-batch16-100k/`.

Зафиксировать как завершённый эксперимент с сильными quick-validation показателями и лучшим quick checkpoint на step 75 000, но **не объявлять улучшение относительно предыдущего 4096 full-validation baseline доказанным**. Не сравнивать 98.96% на 512 примерах напрямую с 95.3048% на полном split. Следующий обязательный шаг — full validation на 3 654 sequences / 802 310 tokens отдельно для `best.pt` и `latest.pt`, затем контролируемое сопоставление обеих оценок с прежним 4096 baseline. Checkpoints, config, metrics и evaluation JSON остаются локальными; в Git фиксируется только текстовый отчёт.

Все training и validation результаты этого раздела предоставлены пользователем; ассистент не запускал GPU training или evaluation на машине пользователя.

#### 13.17.6. Полная validation learned L1 batch16: сравнение с 4096 baseline (2026-12-31)

Пользователь выполнил полную evaluation обоих checkpoint завершённого run `runs/ncm-russian-tokenizer-learned-l1-batch16-100k/` с помощью `scripts/evaluate_ncm_reconstruction.py`, `--max-batches 0`, CUDA/BF16, batch size 2. Обе оценки обработали все 1 827 batches, 3 654 validation sequences и 802 310 valid tokens. Таким образом, в отличие от раздела 13.17.5, следующие результаты являются full-split validation и сопоставимы с предыдущим 4096-codebook baseline на том же split.

##### Основные результаты

| Checkpoint | Global step | L12 CE | L12 token accuracy | Exact sequence accuracy | Exact sequences | Mean prefix CE |
|---|---:|---:|---:|---:|---:|---:|
| Learned L1 best | 75 000 | **0.042394** | **98.8868%** | **13.5742%** | **496/3 654** | **3.453654** |
| Learned L1 latest | 100 000 | 0.045175 | 98.7866% | 11.5216% | 421/3 654 | 3.459217 |
| Previous 4096 baseline best | 98 000 | 0.229907 | 95.3048% | 1.9978% | 73/3 654 | 4.107487 |

Оба новых checkpoint заметно превосходят предыдущий 4096 baseline на полном split. Для learned L1 best относительно baseline:
- L12 CE снизился на 0.187513, или примерно 81.56%;
- L12 token accuracy выросла на 3.5820 процентного пункта;
- exact sequence accuracy выросла на 11.5764 п.п., примерно в 6.79 раза (496 корректных sequences против 73);
- mean prefix CE снизился на 0.653833.

Latest step 100 000 также лучше baseline по всем четырём указанным метрикам, однако уступает best step 75 000: CE 0.045175 против 0.042394, token accuracy 98.7866% против 98.8868%, exact sequence accuracy 11.5216% против 13.5742%, mean prefix CE 3.459217 против 3.453654. Для основного reference использовать `checkpoints/best.pt` (global step 75 000); сохранить `latest.pt` как отдельную точку сравнения.

##### Per-level comparison: previous 4096 best vs learned L1 best

Оба набора ниже получены на одном полном validation split. Token accuracy:

| Level | Previous 4096 baseline | Learned L1 best | Δ |
|---:|---:|---:|---:|
| L1 | 4.8423% | 3.9361% | −0.9062 п.п. |
| L2 | 6.9062% | 7.0420% | +0.1358 п.п. |
| L3 | 10.7520% | 12.2884% | +1.5364 п.п. |
| L4 | 15.0929% | 18.2716% | +3.1787 п.п. |
| L5 | 21.7000% | 25.9350% | +4.2350 п.п. |
| L6 | 26.0707% | 31.8561% | +5.7854 п.п. |
| L7 | 33.1573% | 40.3075% | +7.1502 п.п. |
| L8 | 50.7694% | 58.2312% | +7.4613 п.п. |
| L9 | 57.6478% | 67.1081% | +9.4603 п.п. |
| L10 | 65.7850% | 76.1360% | +10.3510 п.п. |
| L11 | 73.3546% | 83.3559% | +10.0013 п.п. |
| L12 | 95.3048% | 98.8868% | +3.5820 п.п. |

CE also improved on every level from L2 through L12, while L1 CE worsened:
- L1: 7.643469 → 7.938101;
- L2: 7.253331 → 7.002754;
- L8: 2.789950 → 1.742876;
- L11: 1.131772 → 0.563841;
- L12: 0.229907 → 0.042394.

The L11→L12 token-accuracy gap narrowed from approximately 21.95 p.p. in the previous baseline (95.3048% − 73.3546%) to 15.53 p.p. in learned L1 best (98.8868% − 83.3559%). It remains substantial, but the improvement is not restricted to the final level: all levels L2–L12 improved, with especially large gains across L7–L11. L1 itself did not improve in direct token reconstruction accuracy or CE.

##### Full-split codebook diagnostics

| Level | Previous used / 4096 | Learned L1 used / 4096 | Previous PPL | Learned L1 PPL |
|---:|---:|---:|---:|---:|
| L1 | 314 | 422 | 81.44 | 121.09 |
| L2 | 1 301 | 1 168 | 77.72 | 164.38 |
| L3 | 1 983 | 1 909 | 117.92 | 389.68 |
| L4 | 2 565 | 2 592 | 189.05 | 831.52 |
| L5 | 3 231 | 3 355 | 329.47 | 1 423.26 |
| L6 | 3 332 | 3 570 | 299.26 | 1 192.78 |
| L7 | 3 601 | 3 741 | 422.57 | 1 063.81 |
| L8 | 3 950 | 3 907 | 657.15 | 1 132.32 |
| L9 | 3 790 | 3 610 | 294.98 | 670.91 |
| L10 | 3 778 | 3 641 | 250.29 | 702.05 |
| L11 | 3 714 | 3 557 | 247.67 | 794.50 |
| L12 | 4 027 | 4 034 | 533.18 | 1 153.83 |

Для learned L1 best:
- L1 assignments = 3 654, used codes = 422/4 096 (10.30%), perplexity = 121.09, effective utilization = 2.96%;
- L12 assignments = 802 310, used codes = 4 034/4 096 (98.49%), perplexity = 1 153.83, effective utilization = 28.17%.

Относительно прошлого baseline L1 стал использовать больше различных кодов (422 против 314), и L1 perplexity выросла с 81.44 до 121.09, но direct L1 token accuracy и CE ухудшились. На L12 distinct used count почти не изменился (4 034 против 4 027), однако perplexity более чем удвоилась (1 153.83 против 533.18), что указывает на менее концентрированное assignment distribution. На большинстве уровней PPL также существенно выше; unique used counts при этом не обязаны возрастать на каждом уровне. Не интерпретировать одну лишь perplexity как доказательство лучшего семантического представления.

##### Причинная интерпретация и ограничения

Полная validation подтверждает, что **новая тренировочная конфигурация как целое** существенно превосходит прежний 4096 baseline на том же split. Улучшение L2–L12, exact sequence accuracy и mean prefix CE — сильное свидетельство более эффективной многоуровневой реконструкции.

При этом данный эксперимент не изолирует причинный вклад learned L1:
- предыдущий 4096 baseline использовал physical batch 2 × grad accumulation 2 (effective batch 4) и EMA decay 0.99;
- новый learned L1 run использовал physical batch 16 × grad accumulation 2 (effective batch 32) и EMA decay 0.9801;
- новый run включил learned L1 sampling/cascade base 4;
- оба использовали 4096 codebook на каждом из 12 уровней и data-dependent k-means initialization, но calibration batch count был скорректирован под physical batch (4096 × 2 для прежнего run против 512 × 16 для нового; по 8192 calibration sequences).

Поэтому нельзя приписывать весь прирост одному learned L1 механизму. Изменились как минимум physical/effective batch и EMA update regime, а также включён learned L1. Для причинного разделения нужен отдельный matched ablation при сопоставимых batch/EMA settings (без learned L1 или с отключённым cascade), без смешения факторов.

Другие ограничения:
- full validation проверяет token reconstruction, но сама по себе не доказывает читаемость, семантическую сохранность или пригодность представления для будущего NCM Decoder → H → Diffusion Decoder;
- L1 остаётся слабым по прямой текстовой reconstruction accuracy;
- full-split aggregate evaluation не заменяет qualitative reconstruction и дополнительные текстовые CER/WER metrics.

##### Зафиксированное решение

1. Считать learned L1 batch16 run успешным full-validation результатом относительно предыдущего 4096 baseline.
2. Использовать learned L1 `best.pt` step 75 000 как основной Stage 1 tokenizer checkpoint для следующих диагностик; `latest.pt` step 100 000 сохранить для анализа расхождения best/latest.
3. Сохранить оговорку: доказано превосходство пакета настроек на полном split, но не изолированный причинный эффект learned L1.
4. Следом провести qualitative reconstructions и text metrics на полном validation для best checkpoint; после этого отдельно спроектировать matched ablation, изменяющую только один фактор.
5. Не изменять текущие checkpoints/config/data и не начинать новый training run без отдельного согласования.

Пути локальных артефактов пользователя:
- `runs/ncm-russian-tokenizer-learned-l1-batch16-100k/checkpoints/best.pt`;
- `runs/ncm-russian-tokenizer-learned-l1-batch16-100k/checkpoints/latest.pt`;
- `runs/ncm-russian-tokenizer-learned-l1-batch16-100k/full-validation-best.json`;
- `runs/ncm-russian-tokenizer-learned-l1-batch16-100k/full-validation-latest.json`.

GPU training и full validation были выполнены пользователем локально; ассистент анализирует предоставленные результаты и не заявляет о самостоятельном запуске GPU evaluation.


## 13.18. Ревизия причин прироста реконструкции и план экспериментов к 99.9% (2026-12-31)

### Целевая метрика и исходная точка

Цель исследования на этом этапе — **L12 token accuracy не ниже 99.9% на полном validation split** существующей revision `data/ncm-wikipedia-ru`. Exact-sequence accuracy, CER/WER и качество текста публикуются отдельно; их нельзя заменять одной token accuracy.

Зафиксированный лучший checkpoint learned-L1 run:
- run: `runs/ncm-russian-tokenizer-learned-l1-batch16-100k/`;
- checkpoint: `checkpoints/best.pt`, global step 75 000;
- full validation: 3 654 sequences / 802 310 valid tokens;
- L12 CE = 0.042394;
- L12 token accuracy = 98.8868%;
- exact sequence accuracy = 13.5742% (496/3 654);
- mean prefix CE = 3.453654.

При 802 310 валидных токенах 99.9% соответствует примерно 802 ошибкам; результат 98.8868% — примерно 8 931 ошибке. Для достижения цели требуется уменьшить число ошибок приблизительно на 91%. Это сложная цель, а не небольшая настройка LR.

### Что уже подтверждено и что остаётся смешанным

1. **Рост codebook 512 → 4096 дал измеримый, но ограниченный прирост.** На одинаковом полном validation split L12 accuracy выросла с 94.4986% до 95.3048% (+0.8062 п.п.), CE снизился с 0.246382 до 0.229907. Это подтверждает полезность большей ёмкости в данном режиме, но не объясняет дальнейший прирост до 98.8868%.

2. **Learned L1 batch16 run значительно лучше предыдущего 4096 baseline, но его причинный эффект не изолирован.** L12 accuracy выросла с 95.3048% до 98.8868% (+3.5820 п.п.), а улучшение распространяется на уровни L2–L12. Однако одновременно изменились физический batch, EMA decay и Learned L1 sampling/cascade.

3. **Количество примеров, обработанных до лучшего checkpoint, сильно различается.** Предыдущий baseline: physical batch 2 × grad accumulation 2, step 98 000 — приблизительно 392 000 sequence exposures. Learned-L1 run: physical batch 16 × grad accumulation 2, step 75 000 — приблизительно 2.4 млн sequence exposures, то есть примерно в 6.1 раза больше. Оценки приблизительные и предполагают полные microbatches; точное число следует брать из нового счётчика `examples_seen` на последующих запусках.

4. **Изменился эффективный временной масштаб EMA.** Приближённый half-life EMA в количестве обработанных sequences на одну codebook update можно оценить как `physical_batch_size * ln(0.5) / ln(ema_decay)`. Для batch 2 / decay 0.99 это около 138 sequences; для batch 16 / decay 0.9801 — около 552. Следовательно, новый режим сглаживает codebook статистики примерно на вчетверо большем sample horizon. Это ещё один смешанный фактор, который не был отдельно проверен. Значение decay для сохранения прежнего sample horizon при batch16 было бы около `0.99 ** 8 = 0.922745`; это экспериментальный ориентир, а не утверждённая настройка.

5. **Prefix sampling не дал улучшения конечного L12 результата.** На полном split uniform sampling и mixed legacy/uniform уступили legacy control по L12 accuracy. Для экспериментов, нацеленных на конечную L12 реконструкцию, оставить `legacy_nested_dropout`, если отдельный matched experiment не покажет обратное.

6. **L1 остаётся слабым по прямой token reconstruction accuracy, но это не следует автоматически считать провалом coarse-level representation.** L1 — глобальный coarse уровень с одной code position на sequence; его прямую token accuracy нужно интерпретировать отдельно от роли в накопленном представлении.

Итог: имеющиеся данные подтверждают успех **пакета настроек** learned-L1 batch16, но не позволяют утверждать, что основной причиной был сам Learned L1. Наиболее крупный выявленный конфаундер — примерно 6.1× больший объём training examples до лучшего checkpoint; второй — изменение EMA sample horizon примерно в 4 раза.

### Архитектурный кандидат

Текущий tokenizer использует embed_dim=256, 8 heads, 1 decoder block и обычный MultiheadAttention без QK-Norm. В официальной конфигурации NCM для LM1B используется tokenizer с embed_dim=384, 6 heads, 4 decoder blocks и QK-Norm; размер codebook там 8192. Это подходящий reference для отдельного архитектурного эксперимента, но не доказательство, что он автоматически даст такой же результат на русском Wikipedia.

Официальные источники:
- NCM repository: https://github.com/HazyResearch/ncm
- LM1B tokenizer config: https://github.com/HazyResearch/ncm/blob/main/config/eval/lm1b-small.yaml
- VQ-VAE implementation: https://github.com/HazyResearch/ncm/blob/main/models/vqvae.py

Для первого архитектурного эксперимента проверить `embed_dim=384`, `n_heads=6`, `decoder_layers=4`, `use_qk_norm=true`, оставив `encoder_layers=0`, текущую 12-level hierarchy и codebook 4096. Начинать отдельный run с нуля: изменённая размерность и QK-Norm несовместимы с текущими checkpoint. Codebook 8192 проверять следующим отдельным фактором, а не менять одновременно с размерностью и глубиной.

### Изменения кода в экспериментальной ветке

Создана отдельная ветка `dev/ncm-reconstruction-99-9-study`, PR #4: https://github.com/Teru3301/Diffusion-LM/pull/4 (base: `dev/ncm-learned-l1-sampling`).

В ней добавлены:
- CLI `--adam-beta1`, `--adam-beta2`; defaults сохраняют прежние PyTorch betas;
- необязательный `--final-prefix-ce-weight` (default 0): дополнительный текстовый CE для полного L12 prefix на microbatches, где legacy policy выбрал укороченный prefix; full-prefix batch не учитывается повторно;
- counters `examples_seen` и `valid_tokens_seen`, physical/effective batch и optimizer betas в training logs/checkpoints;
- проверка несовпадения Adam betas при resume;
- необязательный `--use-qk-norm` для decoder attention. По умолчанию выключен; прежний MultiheadAttention и legacy state-dict keys сохраняются;
- unit tests для дополнительного L12 CE, QK-Norm gradients, all-padding rows, BF16 autocast и совместимости старых config defaults.

GitHub Actions на текущем HEAD `5ee51f3b370f590c86295d49f564f3d5f972df78` прошёл: compileall и pytest успешны (push run 52964279242; PR run 52964282925). GPU training и checkpoint evaluation в этой среде не запускались. PR открыт и не смержен; существующие checkpoint/data не изменялись.

### Следующий экспериментальный порядок

1. **Matched Learned-L1 ablation.** Запустить fresh control без `--learned-l1-sampling` и `--learned-l1-cascade`, но с теми же physical batch 16, grad accumulation 2, EMA 0.9801, codebook 4096, K-means calibration 512 batches × 16 = 8192 sequences, seed 42 и budget 75 000 optimizer steps. Сравнить full validation с существующим Learned-L1 best step 75 000. Это наиболее прямой тест вклада Learned L1 при сопоставимом количестве обработанных примеров.

2. **L12 auxiliary CE ablation.** От одного и того же learned-L1 `best.pt` step 75 000 выполнить два resume run до общего global step 100 000: `--final-prefix-ce-weight 0` и `--final-prefix-ce-weight 1` (при необходимости отдельный weight 2). Сохранить одинаковые batch, EMA, Adam betas, legacy prefix sampling, seed, LR schedule и validation protocol. Первое сравнение должно менять только auxiliary CE weight. Сравнивать по `valid_tokens_seen` и полному validation, а не только по optimizer steps.

3. **EMA ablation.** Если matched L1 control подтвердит вклад Learned L1, отдельно сравнить при batch16 EMA 0.9801 против примерно 0.922745, сохранив остальные настройки и число обработанных примеров. Так будет проверен вклад отличающегося EMA sample horizon.

4. **Architecture ablation.** Отдельный scratch run с 384d / 6 heads / 4 decoder blocks / QK-Norm; сначала codebook 4096 и фиксированный остальной recipe. Если physical batch приходится снизить с 16 до 8, использовать grad accumulation 4 для effective batch 32 и EMA decay около 0.99 как sample-horizon match к batch16 / 0.9801. K-means calibration — 1024 batches × 8 = 8192 sequences. Числа являются стартовыми параметрами ablation, а не принятыми константами.

5. Для выбранных checkpoint выполнить full-split reconstruction metrics, CER/WER, qualitative reconstruction и анализ ошибок по частоте токенов/позициям. Не принимать модель по одной token accuracy. Для строгого benchmark позже создать отдельную dataset revision с article split до обучения BPE и BPE, обученным только на train documents; существующие data/checkpoints не перезаписывать.

**Не запускать новые GPU runs, не заменять контрольные checkpoint и не менять текущий dataset автоматически.** Все перечисленные эксперименты требуют отдельных run directories и пользовательского запуска на GPU. Результаты записывать после получения фактических логов и full-validation JSON.


## 13.19. Два scratch-пилота на 15k шагов: matched comparison (2026-12-31)

Пользователь решил ограничить оба следующих training runs 15 000 optimizer steps из-за высокой стоимости полного обучения. Оба эксперимента запускаются **с нуля**, без resume, с одинаковыми batch/EMA/K-means/optimizer/data/scheduler settings.

### Историческая anchor-точка

Предыдущий Learned-L1 run runs/ncm-russian-tokenizer-learned-l1-batch16-100k/ содержит quick-validation event на global step 15 043:
- validation subset: 512 sequences / 108 967 valid tokens;
- L12 CE = 0.093263;
- L12 token accuracy = 97.9865%;
- L12 exact sequence accuracy = 5.8594%;
- mean prefix CE = 3.724171.

Это quick validation, не полный validation split. Протокол будущих запусков использует --eval-batches 32 и physical batch 16, то есть те же первые 512 validation sequences. Таким образом ранние точки будут сопоставимы; full validation для новых 15k checkpoints дополнительно запускается отдельно. Из старого run известен logged metric на step 15 043, но нет подтверждённого сохранённого checkpoint ровно на step 15 000.

### Общие условия A и B

- Fresh initialization, без --resume.
- Physical batch 16, gradient accumulation 2 (nominal effective batch 32).
- global_step=15 000; epochs=10 даёт запас планируемых шагов.
- LR = 3e-4; AdamW beta1=0.9, beta2=0.999; weight decay 0.01.
- Warmup 1 000; minimum LR 3e-5; cosine scheduler horizon **100 000 steps**.
- EMA decay 0.9801.
- 12 levels: 1,16,32,48,64,80,104,128,152,184,216,256.
- Codebook 4096 на каждом уровне.
- K-means init: 512 training batches × 16 = 8192 calibration sequences, 10 iterations, max 8192 residual vectors per level.
- Legacy nested dropout, fine-drop probability 0.5, minimum keep 1.
- Seed 42, BF16, validation каждые 1000 steps по 32 batches, checkpoints каждые 1000.
- Same data revision and tokenizer; new run directories, no overwrite of historical artifacts.

Train split содержит 68 767 chunks. При batch16 и drop-last DataLoader содержит 4 297 microbatches; при accumulation2 получается около 2 149 optimizer steps/epoch. epochs=10 даёт примерно 21 490 planned steps, а run cap останавливает обучение на 15 000.

**Почему scheduler horizon отделён от run cap:** предыдущий Learned-L1 training был запланирован на 100k steps. Если короткий run автоматически менял бы cosine horizon на 15k, LR на step15k уже упал бы к floor, и сравнение с исторической точкой было бы некорректным. В экспериментальной ветке добавлен --schedule-steps 100000, чтобы остановить обучение на 15k, но сохранить тот же 100k LR curve. Старое поведение не меняется, если параметр оставить равным 0.

### Experiment A — control без Learned L1

- Learned L1 sampling: disabled.
- Learned L1 cascade: disabled.
- --final-prefix-ce-weight 0.

Run directory: runs/ncm-russian-tokenizer-no-learned-l1-batch16-15k/.

~~~bash
python scripts/train_ncm_tokenizer.py \
  --run-dir runs/ncm-russian-tokenizer-no-learned-l1-batch16-15k \
  --device auto --amp bf16 \
  --batch-size 16 --grad-accum-steps 2 \
  --epochs 10 --max-steps 15000 --schedule-steps 100000 \
  --learning-rate 3e-4 --weight-decay 0.01 \
  --adam-beta1 0.9 --adam-beta2 0.999 \
  --warmup-steps 1000 --min-learning-rate 3e-5 \
  --ema-decay 0.9801 --codebook-size 4096 \
  --kmeans-init-batches 512 --kmeans-iters 10 --kmeans-max-vectors 8192 \
  --prefix-sampling-strategy legacy_nested_dropout \
  --fine-drop-prob 0.5 --fine-drop-min-keep 1 \
  --eval-steps 1000 --save-steps 1000 --eval-batches 32 \
  --seed 42 --final-prefix-ce-weight 0
~~~

### Experiment B — Learned L1 + auxiliary final-prefix CE

- Learned L1 sampling: enabled.
- Learned L1 cascade: enabled, base4.
- --final-prefix-ce-weight 1.
- QK-Norm remains disabled; embed_dim256 / 8 heads / decoder1 are held constant.

Run directory: runs/ncm-russian-tokenizer-learned-l1-prefixce1-batch16-15k/.

~~~bash
python scripts/train_ncm_tokenizer.py \
  --run-dir runs/ncm-russian-tokenizer-learned-l1-prefixce1-batch16-15k \
  --device auto --amp bf16 \
  --batch-size 16 --grad-accum-steps 2 \
  --epochs 10 --max-steps 15000 --schedule-steps 100000 \
  --learning-rate 3e-4 --weight-decay 0.01 \
  --adam-beta1 0.9 --adam-beta2 0.999 \
  --warmup-steps 1000 --min-learning-rate 3e-5 \
  --ema-decay 0.9801 --codebook-size 4096 \
  --learned-l1-sampling --learned-l1-cascade --learned-l1-cascade-base 4 \
  --kmeans-init-batches 512 --kmeans-iters 10 --kmeans-max-vectors 8192 \
  --prefix-sampling-strategy legacy_nested_dropout \
  --fine-drop-prob 0.5 --fine-drop-min-keep 1 \
  --eval-steps 1000 --save-steps 1000 --eval-batches 32 \
  --seed 42 --final-prefix-ce-weight 1
~~~

B выполняет дополнительный decoder forward для microbatches с неполным prefix, поэтому может работать медленнее A. Дополнительный loss отключён на microbatch, где уже выбран полный L12, чтобы не считать его дважды.

### Как интерпретировать сравнение

Два запуска не являются единственным сравнением A против B, потому что B меняет сразу Learned L1 и auxiliary CE. Для разделения факторов использовать три пары:

1. **A vs historical Learned-L1/no-aux anchor на step 15 043** — оценка эффекта удаления Learned L1 при сохранении batch16, EMA, k-means, scheduler horizon и остальных параметров. Из-за различия в 43 optimizer steps разница мала, но явно указать её.
2. **B vs historical Learned-L1/no-aux anchor на step 15 043** — оценка эффекта добавления auxiliary L12 CE=1 при сохранении Learned L1 и остального recipe.
3. **A vs B** — практическое сравнение двух предлагаемых конфигураций; само по себе не изолирует один механизм.

Primary early comparison: L12 CE, L12 token accuracy, exact sequence accuracy и mean prefix CE на одинаковой validation subset 512 sequences / 108 967 tokens, в первую очередь на step15k. Также сохранять validation points 1k–15k для кривой обучения. Не выбирать результат по одной точке: проверить стабильность последних 3–5 validation events.

После завершения каждого run выполнить full validation для checkpoints/latest.pt на всех 3 654 sequences / 802 310 valid tokens, используя scripts/evaluate_ncm_reconstruction.py, batch size16, --max-batches 0. Отдельно можно оценить best.pt, но для сравнения ровно step15k использовать latest.pt, поскольку он сохраняет состояние на global step15 000. Сопоставление с исторической anchor-точкой на step15 043 остаётся quick-subset comparison: исторический full validation checkpoint на этом шаге не зафиксирован.

После экспериментов обновить этот раздел фактическими результатами, run metadata, examples_seen, valid_tokens_seen, per-level metrics и full-validation JSON. Никаких GPU запусков от имени ассистента не заявлять; выполнять команды на локальной CUDA машине пользователя. Не перезаписывать исходный Learned-L1 run и его checkpoints.


**Implementation/CI state for the 15k pilots (2026-12-31):** PR #4 is open, mergeable, and based on `dev/ncm-learned-l1-sampling`; current head is `b75d893deb50693ee2f96f9d5de827618f2237ce`. The independent scheduler horizon implementation (`--schedule-steps`) is present. GitHub Actions push run 52966798872 and PR run 52966801762 both completed successfully; compileall and pytest steps passed. The two GPU runs have not been started by the assistant.

## 13.20. A/B scratch runs at 15k: full validation results (2026-12-31)

Оба scratch-запуска A и B завершены на global_step=15 000. Пользователь запустил полную reconstruction evaluation локально на CUDA с BF16. Приведённые ниже результаты получены с пользовательской машины; ассистент не запускал обучение или evaluation на GPU.

### Run metadata и matched conditions

| Параметр | A: no Learned L1 | B: Learned L1 + aux CE |
|---|---:|---:|
| Run directory | `runs/ncm-russian-tokenizer-no-learned-l1-batch16-15k/` | `runs/ncm-russian-tokenizer-learned-l1-prefixce1-batch16-15k/` |
| Global step | 15 000 | 15 000 |
| Physical batch / grad accumulation | 16 / 2 | 16 / 2 |
| Nominal effective batch | 32 | 32 |
| `examples_seen` | 479 904 | 479 904 |
| `valid_tokens_seen` | 105 650 802 | 105 648 245 |
| LR на step 15k | 2.8689508e-4 | 2.8689508e-4 |
| EMA decay | 0.9801 | 0.9801 |
| Codebook size на каждом уровне | 4096 | 4096 |
| AdamW betas | 0.9 / 0.999 | 0.9 / 0.999 |
| Seed | 42 | 42 |
| Prefix policy | legacy_nested_dropout | legacy_nested_dropout |
| Learned L1 sampling | false | true |
| Learned L1 cascade (base 4) | false | true |
| `final_prefix_ce_weight` | 0 | 1 |

Остальные параметры конфигурации совпадают: vocab 16 000, context 256, embed 256, 8 heads, encoder layers 0, decoder layers 1, QK-Norm off, dropout 0.1, уровни 1/16/32/48/64/80/104/128/152/184/216/256, commitment cost 0.25, EMA epsilon 1e-5, restart threshold 0, quant residual ratio 0.5, pre-quant GroupNorm 8, fine-drop probability 0.5 и minimum keep 1. Scheduler horizon для обоих запусков — 100 000 steps, run cap — 15 000.

Число обработанных примеров совпадает. Разница в valid_tokens_seen — 2 557 токенов, около 0.0024%, то есть training exposure практически одинаков.

### Full validation — основные метрики

Оба checkpoint оценены на одном полном split: 229 batches, 3 654 sequences, 802 310 valid tokens.

| Метрика | A | B | Лучше |
|---|---:|---:|---|
| L12 CE ↓ | 0.12358168 | **0.07191500** | B |
| L12 token accuracy ↑ | 97.4982% | **98.4295%** | B |
| L12 exact sequence accuracy ↑ | 4.5430% | **8.8396%** | B |
| Mean prefix CE ↓ | **3.65705780** | 3.79767414 | A |

B относительно A:
- L12 CE ниже на 41.81%.
- L12 token accuracy выше на 0.9313 процентного пункта.
- L12 exact sequence accuracy выше на 4.2967 п.п.; точная реконструкция 323 / 3 654 sequence у B против 166 / 3 654 у A (1.946×).
- Mean prefix CE выше на 3.85% — компромисс в пользу финального уровня.

### Метрики по уровням

CE и token accuracy на каждом уровне по результатам полного validation:

| Level | A CE ↓ | B CE ↓ | A token acc ↑ | B token acc ↑ |
|---:|---:|---:|---:|---:|
| L1 | 7.56636 | 7.94677 | 4.9030% | 4.3008% |
| L2 | 7.10729 | 7.24878 | 8.1311% | 7.5976% |
| L3 | 6.49669 | 6.64697 | 13.1894% | 13.0946% |
| L4 | 5.68818 | 5.82071 | 18.3275% | 18.7142% |
| L5 | 4.65890 | 4.81365 | 25.1904% | 25.8479% |
| L6 | 3.73941 | 3.94281 | 30.1291% | 30.9360% |
| L7 | 2.96752 | 3.14797 | 38.2625% | 38.7047% |
| L8 | 2.13794 | 2.28789 | 54.5096% | 53.7366% |
| L9 | 1.56750 | 1.68143 | 62.4503% | 61.6122% |
| L10 | 1.08981 | 1.17630 | 71.7371% | 70.4385% |
| L11 | 0.74150 | 0.78689 | 79.7358% | 78.7567% |
| L12 | 0.12358 | **0.07191** | 97.4982% | **98.4295%** |

Наблюдение: B имеет более высокий CE на каждом из L1–L11, хотя token accuracy у B выше на L4–L7. Значимое общее ухудшение качества промежуточных префиксов также отражено в mean prefix CE. Поэтому результат формулировать как улучшение финальной L12-реконструкции с компромиссом по промежуточным префиксам, а не как безусловное улучшение всех уровней.

### Codebook diagnostics

| Метрика | A | B |
|---|---:|---:|
| L1 codebook entries used | 299 / 4096 | 780 / 4096 |
| L1 perplexity | 63.45 | 292.38 |
| L12 entries used | 4064 / 4096 | 4078 / 4096 |
| L12 utilization | 99.22% | 99.56% |
| L12 perplexity | 1195.16 | 1242.06 |

B использует больше элементов L1 codebook; на L12 оба варианта используют почти всю ёмкость. Это диагностическое наблюдение, не доказательство причинности.

### Matched quick validation и историческая anchor-точка

Для сопоставимости с прежними логами сохранены quick-validation результаты на тех же первых 512 sequences / 108 967 valid tokens:

| Run / anchor | Step | L12 CE ↓ | L12 token acc ↑ | Exact sequence acc ↑ | Mean prefix CE ↓ |
|---|---:|---:|---:|---:|---:|
| A | 15 000 | 0.11373754 | 97.6608% | 5.4688% | 3.576469 |
| B | 15 000 | **0.06352721** | **98.5876%** | **8.9844%** | 3.722118 |
| Historical Learned-L1, no aux CE | 15 043 | 0.093263 | 97.9865% | 5.8594% | 3.724171 |

На одинаковом quick subset B превосходит historical Learned-L1/no-aux anchor по L12 CE на 31.9%, token accuracy на 0.601 п.п. и exact sequence accuracy на 3.125 п.п. Историческая точка — validation log, а не подтверждённый checkpoint на step 15 043; historical full-split evaluation для этого шага отсутствует. Не сравнивать quick-subset и full-split абсолютные значения между собой.

### Интерпретация и следующий matched ablation

A vs B одновременно меняет два фактора: Learned L1 sampling/cascade и auxiliary final-L12 CE. Поэтому эта пара сама по себе не изолирует причинный вклад каждого фактора.

Следующий запуск **C** должен сохранить recipe B, но выключить только auxiliary loss:
- `--learned-l1-sampling` включён;
- `--learned-l1-cascade` включён, base 4;
- `--final-prefix-ce-weight 0`;
- свежая инициализация, без resume, отдельный run directory;
- те же seed 42, batch 16 / accumulation 2, EMA 0.9801, K-means init, legacy nested dropout, LR 3e-4, warmup 1k, cosine horizon 100k, stop step 15k.

План интерпретации:
1. **C vs B** изолирует наличие auxiliary CE в recipe с Learned L1 (при одинаковых остальных заданных настройках).
2. **C vs A** оценивает добавление Learned L1 sampling/cascade без auxiliary CE.
3. Оценивать и quick validation, и полный validation; отдельно сохранять L12 quality и mean prefix CE. Для вывода о статистической устойчивости одного seed недостаточно; при небольших различиях повторить с другим seed.

#### Команда запуска C

Запускать из корня репозитория в свежем процессе/терминале. Это новый scratch run, не resume:

~~~bash
source .venv/bin/activate

python scripts/train_ncm_tokenizer.py \
  --run-dir runs/ncm-russian-tokenizer-learned-l1-no-auxce-batch16-15k \
  --device auto --amp bf16 \
  --batch-size 16 --grad-accum-steps 2 \
  --epochs 10 --max-steps 15000 --schedule-steps 100000 \
  --learning-rate 3e-4 --weight-decay 0.01 \
  --adam-beta1 0.9 --adam-beta2 0.999 \
  --warmup-steps 1000 --min-learning-rate 3e-5 \
  --ema-decay 0.9801 --codebook-size 4096 \
  --learned-l1-sampling --learned-l1-cascade --learned-l1-cascade-base 4 \
  --kmeans-init-batches 512 --kmeans-iters 10 --kmeans-max-vectors 8192 \
  --prefix-sampling-strategy legacy_nested_dropout \
  --fine-drop-prob 0.5 --fine-drop-min-keep 1 \
  --eval-steps 1000 --save-steps 1000 --eval-batches 32 \
  --seed 42 --final-prefix-ce-weight 0
~~~

После запуска выполнить full validation для `checkpoints/latest.pt` тем же evaluation command, что использовался для A/B, с отдельным output JSON в каталоге C.

**Статус:** A и B завершены; full validation по 3 654 sequences выполнен пользователем. Следующий запланированный run — C. Не заявлять, что GPU training/evaluation выполнялись ассистентом.

## 13.21. Experiment C: Learned L1 без auxiliary CE — full validation (2026-12-31)

Пользователь выполнил третий scratch run C и full validation на локальной CUDA машине. Обучение и evaluation не выполнялись ассистентом.

### Конфигурация и training exposure

- Run directory: `runs/ncm-russian-tokenizer-learned-l1-no-auxce-batch16-15k/`.
- Fresh training, завершён на global_step 15 000; latest checkpoint: `checkpoints/latest.pt`; best checkpoint: `checkpoints/best.pt`.
- `learned_l1_sampling=true`, `learned_l1_cascade=true`, cascade base 4.
- `final_prefix_ce_weight=0` — auxiliary full-L12 CE выключен.
- Остальные настройки совпадают с B: batch16, grad accumulation2 (effective32), EMA .9801, codebook4096, seed42, LR 3e-4, AdamW betas .9/.999, warmup1000, cosine schedule horizon100k, stop15000, BF16, legacy nested dropout, fine-drop .5/min keep1, K-means init 512×16=8192 sequences.
- Журнал `metrics(3).jsonl`: 600 train events; на последнем шаге `examples_seen=479904`, `valid_tokens_seen=105648245`, LR=0.0002868950826686939. Это совпадает с training exposure B; с A/B практически matched.
- Quick validation на step15k (512 sequences / 108 967 valid tokens): L12 CE=0.09788398, token accuracy=97.8746%, exact sequence accuracy=6.8359%, mean prefix CE=3.730258.

### Full validation — A/B/C comparison

C оценён на тех же 229 batches, 3 654 sequences и 802 310 valid tokens, что A и B.

| Метрика | A: no L1 | C: L1, no aux CE | B: L1 + aux CE |
|---|---:|---:|---:|
| L12 CE ↓ | 0.12358168 | 0.10494500 | **0.07191500** |
| L12 token accuracy ↑ | 97.4982% | 97.7586% | **98.4295%** |
| L12 exact sequence accuracy ↑ | 4.5430% | 5.0629% | **8.8396%** |
| Mean prefix CE ↓ | **3.65705780** | 3.80119489 | 3.79767414 |
| Exact reconstructed sequences | 166 / 3654 | 185 / 3654 | **323 / 3654** |

C против A (включение Learned L1 sampling + cascade при выключенном auxiliary CE):
- L12 CE ниже на 15.08%.
- L12 token accuracy выше на 0.2604 п.п.
- Exact sequence accuracy выше на 0.5200 п.п. (19 дополнительных последовательностей).
- Mean prefix CE хуже на 3.94%.

C против B (выключение auxiliary CE при сохранённом Learned L1 sampling/cascade):
- Без auxiliary CE L12 CE = 0.104945; с auxiliary CE B = 0.071915. Иными словами, B снижает CE на 31.47% относительно C.
- B повышает token accuracy на 0.6709 п.п.
- B повышает exact sequence accuracy на 3.7767 п.п.; число полностью реконструированных последовательностей растёт с 185 до 323, примерно в 1.75 раза.
- Mean prefix CE почти не меняется: C=3.80119489, B=3.79767414 (B лучше всего на 0.00352, около 0.093%).

### CE на каждом уровне по полной validation

| Level | A CE ↓ | C CE ↓ | B CE ↓ |
|---:|---:|---:|---:|
| L1 | 7.56636 | 8.00177 | 7.94677 |
| L2 | 7.10729 | 7.25600 | 7.24878 |
| L3 | 6.49669 | 6.64525 | 6.64697 |
| L4 | 5.68818 | 5.84527 | 5.82071 |
| L5 | 4.65890 | 4.84392 | 4.81365 |
| L6 | 3.73941 | 3.95370 | 3.94281 |
| L7 | 2.96752 | 3.15295 | 3.14797 |
| L8 | 2.13794 | 2.28672 | 2.28789 |
| L9 | 1.56750 | 1.65083 | 1.68143 |
| L10 | 1.08981 | 1.12321 | 1.17630 |
| L11 | 0.74150 | 0.74978 | 0.78689 |
| L12 | 0.12358 | 0.10495 | **0.07191** |

Интерпретация:
- A vs C показывает, что Learned L1 sampling/cascade без auxiliary CE даёт небольшой выигрыш на финальном L12 по сравнению с no-Learned-L1 control, но не улучшает общую prefix CE.
- C vs B — наиболее чистое сравнение роли auxiliary CE при включённом Learned L1. На этом одном seed и при 15k steps auxiliary CE существенно улучшает L12 CE/accuracy/exact reconstruction, при этом средняя prefix CE практически не меняется.
- Следовательно, основная часть разрыва B и C на финальном уровне связана с auxiliary CE, а не только с Learned L1 sampling/cascade. Это сильное экспериментальное свидетельство для данного recipe, но не универсальное причинное доказательство: для оценки устойчивости нужны независимые seeds и/или более длинные runs.

### Codebook diagnostics C

На полном validation:
- L1: 728 из 4096 entries used (17.77% utilization), perplexity 299.38, effective utilization 7.31%.
- L12: 4070 из 4096 entries used (99.37% utilization), perplexity 1241.34, effective utilization 30.31%.

У C utilization и perplexity L1 близки к B (B: 780 entries, perplexity 292.38), а у A заметно ниже L1 activity (299 entries, perplexity 63.45). Это подтверждает, что C фактически использует Learned-L1 кодбук в схожем режиме с B; однако codebook diagnostics сами по себе не объясняют улучшение финальной реконструкции.

### Итог трёх matched 15k runs

При приоритете финальной реконструкции предпочтительна конфигурация B (Learned L1 + auxiliary CE=1): она лучшая по L12 CE, token accuracy и exact sequence accuracy среди A/B/C. При этом prefix CE у A ниже, а у B и C практически одинаковая. Результат C уточняет первоначальную гипотезу: Learned L1 сам по себе даёт умеренный выигрыш по L12 против A, а auxiliary CE даёт основную дополнительную прибавку B над C.

До выбора окончательного recipe желательно повторить C/B с другим seed или сравнить auxiliary weights (например, 0.5 и 1.0) на matched runs. Не менять существующие checkpoint/run directories; новые эксперименты запускать в новых каталогах. Не заявлять, что GPU training/evaluation выполнялись ассистентом.

## 13.22. B continued training to 30k: full validation (2026-12-31)

Пользователь продолжил обучение run B (Learned L1 sampling + cascade base4 + `final_prefix_ce_weight=1`) из checkpoint `runs/ncm-russian-tokenizer-learned-l1-prefixce1-batch16-15k/checkpoints/latest.pt` до global_step=30 000, сохранив continuation в отдельном каталоге `runs/ncm-russian-tokenizer-learned-l1-prefixce1-batch16-30k/`. Затем пользователь запустил full reconstruction evaluation на CUDA / BF16. GPU training и evaluation выполнялись пользователем, не ассистентом.

### Training continuation

- Resume checkpoint: B `latest.pt` at global_step=15 000.
- Final global_step: 30 000 (добавлено ещё 15 000 optimizer steps).
- Final run directory: `runs/ncm-russian-tokenizer-learned-l1-prefixce1-batch16-30k/`.
- Architecture/config unchanged: vocab 16000, context256, embed256, 8 heads, encoder0, decoder1, QK-Norm off, 12 levels, codebooks4096, EMA .9801, Learned L1 + cascade base4, fine-drop .5/min keep1.
- Auxiliary final L12 CE weight = 1.0; AdamW betas .9/.999; physical batch16, accumulation2 (effective32); seed42; legacy nested dropout.
- Scheduler horizon remained 100 000 steps. At step30k LR = 0.00024675730776358497.
- Training journal `metrics(4).jsonl`: 600 train records and 23 validation/final-validation records. At step30k: `examples_seen=959792`, `valid_tokens_seen=211292517`.
- At initial B step15k: `examples_seen=479904`, `valid_tokens_seen=105648245`; continuation approximately doubled training exposure, with matching effective recipe.
- Resume restores model, optimizer and scheduler state. The training script does not save/restore RNG states, so random sampling and shuffled batch sequence are not bitwise-continuous with an uninterrupted 30k run. The checkpoint's weights/optimizer/scheduler did continue.
- The 30k run's quick validation log (512 sequences / 108 967 valid tokens) at step30k: L12 CE=0.03053205, token accuracy=99.2319%, exact sequence accuracy=24.21875%, mean prefix CE=3.529059. This is a quick subset; primary result below is full split.

### Full validation at step30k

Checkpoint: `runs/ncm-russian-tokenizer-learned-l1-prefixce1-batch16-30k/checkpoints/latest.pt`.

- Split: validation.
- 229 batches, 3 654 sequences, 802 310 valid tokens.
- Device CUDA, BF16.
- L12 CE = 0.0372570512.
- L12 token accuracy = 0.990908751 (99.0908751%).
- L12 exact sequence accuracy = 0.211548987 (21.1548987%; 773 / 3654 sequences).
- Mean prefix CE = 3.597710970.

### Matched full-validation comparison: B step15k vs B step30k

| Metric | B at 15k | B at 30k | Change |
|---|---:|---:|---:|
| L12 CE ↓ | 0.07191500 | **0.03725705** | −48.19% |
| L12 token accuracy ↑ | 98.4295% | **99.0909%** | +0.6613 p.p. |
| L12 exact sequence accuracy ↑ | 8.8396% | **21.1549%** | 2.393× |
| Exact reconstructed sequences | 323 / 3654 | **773 / 3654** | +450 |
| Mean prefix CE ↓ | 3.79767414 | **3.59771097** | −5.27% |
| Incorrect L12 tokens (derived from accuracy × 802310) | 12 600 | **7 294** | −42.11% |

The error counts are derived from the reported full-split token accuracies and total valid-token count; they are integer-consistent with the reported rounded accuracies.

### Per-level CE at 15k and 30k

| Level | B 15k CE ↓ | B 30k CE ↓ |
|---:|---:|---:|
| L1 | 7.94677 | 7.97067 |
| L2 | 7.24878 | 7.11933 |
| L3 | 6.64697 | 6.46283 |
| L4 | 5.82071 | 5.56985 |
| L5 | 4.81365 | 4.55346 |
| L6 | 3.94281 | 3.63924 |
| L7 | 3.14797 | 2.85905 |
| L8 | 2.28789 | 1.93875 |
| L9 | 1.68143 | 1.40485 |
| L10 | 1.17630 | 0.96704 |
| L11 | 0.78689 | 0.65019 |
| L12 | 0.07191 | **0.03726** |

CE improved from L2 through L12; L1 CE is essentially flat/slightly worse (7.94677 → 7.97067). Mean prefix CE nevertheless improved by 5.27%, so this continuation did not exhibit the earlier overall prefix-quality trade-off.

### What the result says about the 99.9% target

At 30k full validation the target gap is 0.8091 percentage points. The current error rate is about 0.9091%, while a 99.9% target permits 0.1%; reaching it requires reducing the remaining errors by approximately 89.0% (about 9.1× fewer errors than at 30k). The substantial continued improvement makes further training worthwhile, but this trajectory does not justify promising 99.9%. Generalization and the long-tail residual errors must be measured.

Recommended next checkpoint: continue the same B recipe from 30k to 45k or 50k, preserve the original 100k LR schedule, evaluate full validation, and inspect token-level residual error slices before changing architecture or auxiliary-loss weight. Keep each continuation in a new run directory and do not overwrite the 15k/30k artifacts.

**Status:** B reached 30k; full validation confirms 99.0909% L12 token accuracy and 21.1549% exact-sequence accuracy. The 99.9% goal remains unachieved.

## 13.23. Experiment D: QK-Norm ON, matched recipe B, 15k — full validation (2026-12-31)

Пользователь выполнил fresh scratch training D на локальной CUDA-машине с BF16 и отдельную полную reconstruction evaluation. Обучение и evaluation выполнялись пользователем, не ассистентом. Код, существующие B checkpoints и данные не изменялись.

### Конфигурация

- Run directory: `runs/ncm-russian-tokenizer-D-qk-norm-batch16-15k-20261231/`.
- Fresh initialization; обучение завершено на `global_step=15000`; full evaluation выполнена для `checkpoints/latest.pt`.
- Конфигурация модели подтверждена пользовательским `config.json`: vocab 16000, context 256, embed_dim 256, 8 heads, encoder layers 0, decoder layers 1, **`use_qk_norm=true`**, MLP ratio 4, dropout 0.1.
- Hierarchy: (1, 16, 32, 48, 64, 80, 104, 128, 152, 184, 216, 256); 12 codebooks по 4096 entries.
- Остальные tokenizer parameters совпадают с B: commitment 0.25, EMA decay 0.9801, epsilon 1e-5, restart threshold 0, quant residual ratio 0.5, pre-quant GroupNorm 8, Learned L1 sampling + cascade base 4, fine-drop 0.5 / min keep 1.
- Training recipe: fresh scratch run, seed 42, BF16, physical batch 16, accumulation 2 (effective batch 32), AdamW betas 0.9/0.999, LR 3e-4, weight decay 0.01, warmup 1000, cosine scheduler horizon 100000, run cap 15000, EMA 0.9801, K-means init 512 batches × 16 = 8192 calibration sequences, legacy nested dropout, auxiliary final-prefix CE weight 1.0.
- Основное отличие от B — включённый QK-Norm; размер модели, глубина decoder, batch, optimizer, loss, sampling, quantizer и training budget оставлены прежними.

### Training journal

Загруженный журнал `metrics(5).jsonl` содержит:
- 600 train records, 21 validation records и 1 final-validation record.
- Train records идут от step 25 до step 15000 с шагом 25; validation events — от step 1000 до step 15000.
- На step 15000: epoch 7, `examples_seen=479904`, `valid_tokens_seen=105648318`, LR = 0.0002868950826686939, physical batch 16, accumulation 2, effective batch 32.
- На последнем train event: train loss 3.35877157, selected-prefix CE 2.22645355, auxiliary final CE 0.03558026.
- Финальная quick validation из training log охватывает 512 sequences / 108967 valid tokens: L12 CE 0.0741122960, token accuracy 98.4399%, exact sequence accuracy 13.0859%, mean prefix CE 3.71433943.
- В просмотренных 600 train records не обнаружено нечисловых или бесконечных float-значений. Это проверка метрик в журнале, не отдельное утверждение о формальной проверке каждого внутреннего tensor на каждом шаге.

### Full validation at step 15k

Пользователь выполнил `scripts/evaluate_ncm_reconstruction.py` для `checkpoints/latest.pt`:
- Split: validation; 229 batches, 3654 sequences, 802310 valid tokens.
- Device CUDA; BF16 autocast включён.
- L12 CE = 0.0788779026.
- L12 token accuracy = 0.9829891189 (98.2989%).
- L12 exact sequence accuracy = 0.0889436234 (8.8944%; 325 / 3654 sequences).
- Mean prefix CE = 3.7906865584.

### Matched full-validation comparison: B vs D at 15k

B и D оценены на одинаковом полном validation split. Разница training exposure практически отсутствует: B — 479904 examples / 105648245 valid tokens; D — 479904 examples / 105648318 valid tokens (на 73 valid tokens больше у D). В обоих случаях effective batch 32, seed 42 и LR на step 15k совпадает с точностью логирования.

| Метрика | B, QK-Norm OFF | D, QK-Norm ON | D относительно B |
|---|---:|---:|---:|
| L12 CE ↓ | **0.07191500** | 0.07887790 | хуже на 9.68% |
| L12 token accuracy ↑ | **98.4295%** | 98.2989% | −0.1306 п.п. |
| L12 exact sequence accuracy ↑ | 8.8396% (323/3654) | **8.8944% (325/3654)** | +0.0548 п.п.; +2 sequences |
| Mean prefix CE ↓ | 3.79767414 | **3.79068656** | лучше на 0.184% |

### Per-level CE: B vs D

| Level | B CE ↓ | D CE ↓ | Что лучше |
|---:|---:|---:|---|
| L1 | 7.94677 | 7.94865 | B |
| L2 | 7.24878 | 7.23949 | D |
| L3 | 6.64697 | 6.60973 | D |
| L4 | 5.82071 | 5.79681 | D |
| L5 | 4.81365 | 4.80622 | D |
| L6 | 3.94281 | 3.93216 | D |
| L7 | 3.14797 | 3.14008 | D |
| L8 | 2.28789 | 2.26759 | D |
| L9 | 1.68143 | 1.68048 | D (незначительно) |
| L10 | 1.17630 | 1.18348 | B |
| L11 | 0.78689 | 0.80468 | B |
| L12 | **0.071915** | 0.078878 | B |

D имеет ниже CE на уровнях L2–L9; B — на L1 и L10–L12. Следовательно, включение QK-Norm в этом 15k run слегка сдвинуло компромисс в сторону средних уровней, но не улучшило финальную L12 token reconstruction по CE и accuracy.

### Codebook diagnostics

На полном validation:
- D L1: 804 / 4096 entries used (19.63%), perplexity 307.01.
- D L12: 4073 / 4096 entries used (99.44%), perplexity 1259.72.
- Для B соответствующие значения: L1 780 entries / perplexity 292.38; L12 4078 entries / perplexity 1242.06.

Использование codebooks у B и D близко. Эти diagnostics не показывают очевидного коллапса codebook у D и сами по себе не доказывают влияние QK-Norm на качество.

### Интерпретация и статус

1. Это matched 15k ablation, в котором основное изменённое условие — QK-Norm. Training exposure B/D практически идентичен.
2. По основным final-level метрикам B остаётся лучше: ниже L12 CE и выше L12 token accuracy.
3. D дал на две дополнительные полностью реконструированные validation sequences и немного более низкий mean prefix CE. Разрыв exact-sequence accuracy мал; один seed и один training budget не позволяют трактовать его как устойчивое преимущество.
4. На данном этапе результат **не подтверждает**, что QK-Norm улучшает конечную реконструкцию при recipe B. При этом результат не является основанием объявить QK-Norm бесполезным: это только один matched run на 15k.
5. B остаётся текущим контрольным/предпочтительным recipe для финальной L12 reconstruction. D сохраняется как исследовательская конфигурация с QK-Norm ON; не заменять B по результатам этого сравнения.
6. Возможное продолжение D от собственного step-15k checkpoint до 30k — дальнейший эксперимент, а не уже принятое решение. Если он будет выполнен, продолжать в отдельном run directory, сохранив scheduler horizon 100k и не перезаписывая D 15k.

**Статус:** D завершён на 15k; полная CUDA/BF16 validation выполнена пользователем на 3654 sequences / 802310 tokens. Результаты записаны для последующего сравнения. Ассистент не запускал GPU training или evaluation.



## 13.24. B continuation interrupted at ~52.4k: full validation of 47k and 52k checkpoints (2026-12-31)

Пользователь преждевременно остановил продолжение recipe B (Learned L1 sampling + cascade base 4 + auxiliary final-prefix CE weight 1.0), которое шло от checkpoint 30k к запланированному лимиту 100k. Остановка выполнена вручную через `Ctrl+C`; это **прерванный run, а не штатно завершённое обучение**. GPU training и обе full-validation оценки выполнены пользователем локально, не ассистентом.

### Run и состояние остановки

- Run directory: `runs/ncm-russian-tokenizer-learned-l1-prefixce1-batch16-100k/`.
- Плановый лимит: global_step 100 000; фактическое обучение остановлено в районе global_step 52 375.
- Журнал, показанный пользователем, содержит train events от step 52 175 до step 52 375 и traceback `KeyboardInterrupt` внутри `optimizer.step()`. Это ручное прерывание во время optimizer step, не ошибка вычисления loss и не свидетельство NaN/Inf.
- Последний видимый train event: step 52 375, epoch 25; `examples_seen=1 675 616`, `valid_tokens_seen=368 889 973`, LR = 0.00015697225742100182, physical batch 16, grad accumulation 2 (effective batch 32), `selected_levels=8.34`, `commitment_loss=1.0879841983318328`, `selected_prefix_ce=1.815498405219987`, `final_aux_ce=0.009310009993676996`.
- Последняя строка train log не доказывает, что optimizer step 52 375 был завершён и сохранён. По full-evaluation output checkpoint `latest.pt` содержит `global_step=52000`; это подтверждённая точка восстановления после прерывания.
- Checkpoint `best.pt` содержит `global_step=47000`. Он был выбран training script по quick-validation `val_final_ce`; однако последующая full validation на полном split показывает, что latest checkpoint 52k превосходит best checkpoint 47k по основным L12 метрикам. Поэтому метка `best.pt` здесь означает лучший checkpoint по встроенной quick validation, а не лучший по уже выполненной full validation.
- В приложенном terminal excerpt нет штатного `final_validation` training event и нет подтверждения достижения 100k. Не считать run завершённым.
- Параметры, видимые в train events, сохраняют recipe B: `legacy_nested_dropout`, `final_prefix_ce_weight=1.0`, Adam betas 0.9/0.999, physical batch 16, accumulation 2. Полная конфигурация run в этом приложенном excerpt не повторена; остальные параметры соответствуют предыдущему описанию B continuation, если не переопределены локально.

### Full validation — одинаковый полный validation split

Обе оценки выполнены пользователем через `scripts/evaluate_ncm_reconstruction.py`, CUDA, BF16, 229 batches, 3 654 sequences и 802 310 valid tokens.

| Метрика | best.pt, step 47k | latest.pt, step 52k |
|---|---:|---:|
| L12 CE ↓ | 0.0307491885 | **0.0282595301** |
| L12 token accuracy ↑ | 99.2150166% | **99.2602610%** |
| L12 exact sequence accuracy ↑ | 23.6726875% (865 / 3654) | **24.4663383% (894 / 3654)** |
| Mean prefix CE ↓ | 3.49078572 | **3.47845178** |

52k относительно 47k:
- L12 CE ниже примерно на 8.10%.
- Token accuracy выше на 0.04524 процентного пункта.
- Полностью реконструировано на 29 последовательностей больше; exact-sequence accuracy выше на 0.79365 п.п.
- Mean prefix CE ниже примерно на 0.35%.

### Сравнение с предыдущей полной оценкой B на 30k

| Метрика | step 30k | step 52k | Изменение |
|---|---:|---:|---:|
| L12 CE ↓ | 0.0372570512 | **0.0282595301** | −24.15% |
| L12 token accuracy ↑ | 99.0908751% | **99.2602610%** | +0.16939 п.п. |
| L12 exact sequence accuracy ↑ | 21.1548987% (773 / 3654) | **24.4663383% (894 / 3654)** | +3.31144 п.п.; +121 sequences |
| Mean prefix CE ↓ | 3.59771097 | **3.47845178** | −3.32% |

Продолжение с 30k до 52k дало улучшение на всех четырёх основных full-validation метриках. Это поддерживает вывод, что на данном отрезке обучение продолжало улучшать reconstruction; однако один run/seed не доказывает дальнейшую монотонность и не позволяет экстраполировать результат до 100k.

### Codebook diagnostics at step 52k

На полном validation split:
- L1: 420 / 4096 entries used (10.25%), perplexity 104.73, effective utilization 2.56%.
- L12: 4046 / 4096 entries used (98.78%), perplexity 1226.02, effective utilization 29.93%.
- Для сравнения, на step47k L1: 428 entries, perplexity 111.06; L12: 4060 entries, perplexity 1232.48.

Нет признака коллапса финального L12 codebook по числу использованных entries; при этом распределение assignment остаётся неравномерным, что видно по существенно меньшей effective utilization/perplexity относительно 4096 entries. Низкая активность L1 сохраняется и требует отдельной интерпретации; сама по себе она не доказывает дефект всей иерархии.

### Статус и дальнейшее использование

- **Run status: INTERRUPTED**, фактический подтверждённый latest checkpoint — step 52 000; planned 100k target не достигнут.
- Для возобновления использовать `checkpoints/latest.pt` из этого run directory, а не `best.pt`, поскольку latest сохраняет наиболее позднее подтверждённое состояние обучения. Продолжение должно сохранять исходный scheduler horizon 100 000 и оставшиеся параметры recipe; не запускать K-means init поверх resume.
- `best.pt` оставить для сравнения/инференса; не перезаписывать существующие артефакты.
- Результат full validation 52k — 99.2603% L12 token accuracy и 24.4663% exact-sequence accuracy на 3654 sequences / 802310 tokens. Цель 99.9% не достигнута.
- GPU обучение и evaluation выполнял пользователь. Ассистент анализировал предоставленные логи и результаты; локальные checkpoint-файлы ассистентом не открывались и не запускались.



## 13.25. NCM-128: context-128 tokenizer experiment and B/15k baseline (2026-12-31)

Пользователь решил перейти от экспериментов с context 256 к отдельной конфигурации context 128 по оригинальной 12-уровневой иерархии TinyStories NCM. **Сравнение проводить с experiment B на global step 15,000**, а не с более поздним продолжением B до step 52,000.

### Baseline: Experiment B at 15k

Источник: раздел 13.20, run `runs/ncm-russian-tokenizer-learned-l1-prefixce1-batch16-15k/`, checkpoint `checkpoints/latest.pt`.

Full validation, CUDA/BF16, 3,654 sequences, 802,310 valid tokens:

| Метрика | B / step 15k |
|---|---:|
| L12 CE ↓ | **0.07191500** |
| L12 token accuracy ↑ | **98.4295%** |
| L12 exact-sequence accuracy | 8.8396% (323 / 3654) |
| Mean prefix CE ↓ | 3.79767414 |
| Training examples seen | 479,904 |
| Training valid tokens seen | **105,648,245** |
| Codebook size | 4096 на каждом из 12 уровней |
| L1 codebook entries used / perplexity | 780 / 292.38 |
| L12 codebook entries used / perplexity | 4078 / 1242.06 |

B recipe: vocab 16,000; physical batch 16; gradient accumulation 2 (nominal effective batch 32); seed 42; BF16; AdamW betas 0.9/0.999; LR 3e-4; weight decay 0.01; warmup 1,000; cosine schedule horizon 100,000; minimum LR 3e-5; EMA decay 0.9801; K-means initialization 512 batches × 16 = 8192 calibration sequences; legacy nested dropout with fine-drop 0.5/min keep 1; Learned L1 sampling and cascade base 4; auxiliary final-prefix CE weight 1.0; QK-Norm OFF; embed 256; 8 heads; encoder layers 0; decoder layers 1; dropout 0.1.

### NCM-128 hierarchy and model configuration

Выбранное расписание позиций:

`(1, 8, 16, 24, 32, 40, 52, 64, 76, 92, 108, 128)`

Суммарно 641 code position на chunk, против 1281 при context 256. L1 остаётся одним глобальным кодом независимо от длины контекста.

Для первого NCM-128 run перенести B architecture/recipe без одновременной смены размерности, числа heads, decoder depth или normalization:
- context length 128; BPE vocabulary 16,000, тот же исходный `tokenizer.json`;
- embed_dim 256; 8 heads; encoder layers 0; decoder layers 1; QK-Norm OFF; dropout 0.1;
- 12 codebooks по 4096; EMA 0.9801; epsilon 1e-5; commitment 0.25; residual Phi ratio 0.5;
- Learned L1 sampling ON; Learned L1 Cascade ON, base 4;
- legacy nested dropout; fine-drop 0.5/min keep 1; auxiliary final-prefix CE weight 1.0;
- K-means++ initialization; остальные B optimizer/data settings без изменений.

Это контролируемый перенос лучшего русского recipe, а не утверждение, что эти параметры доказанно оптимальны для context 128. Оригинальный TinyStories VQ-VAE действительно использует context 128 и указанную иерархию; официальные reference параметры при этом отличаются (384d, 6 heads, dropout 0.3, QK-Norm ON, EMA decay 0.95), поэтому их не смешивать с первым matched experiment.

### Matched token-exposure protocol

B/15k обработал 105,648,245 валидных training tokens. При том же physical batch 16 и context 128 в одном optimizer step будет обрабатываться примерно вдвое меньше токенов. Поэтому для сопоставимого exposure планируется:

- run stop: `--max-steps 30000`;
- scheduler horizon: `--schedule-steps 200000`;
- warmup: 2000 steps;
- сохранить physical batch 16 / accumulation 2, LR 3e-4 и floor 3e-5;
- после run обязательно сверить фактический `valid_tokens_seen` с baseline 105.65M; 30k — предварительная оценка по отношению context lengths, а не гарантия точного совпадения.

Относительная точка cosine schedule совпадает: B/15k при warmup 1k/horizon 100k соответствует NCM-128/30k при warmup 2k/horizon 200k.

### Code implementation

Кодовая ветка: `dev/ncm-tokenizer-128`, base `dev/ncm-reconstruction-99-9-study` (base SHA `b75d893deb50693ee2f96f9d5de827618f2237ce`), текущий записанный HEAD на момент добавления раздела: `c3f2c7bda5ff95927d044ed0def5bb22e587311c`.

Открыт PR #5: https://github.com/Teru3301/Diffusion-LM/pull/5

Реализовано:
1. `NCMTokenizerConfig` выводит default level schedule из context length. Для 128 получается оригинальная TinyStories ladder; для 256 сохраняется прежнее расписание, включая L1=1.
2. `train_ncm_tokenizer.py` при отсутствии явного `--levels` использует контекстно-зависимое расписание. Значение по умолчанию context остаётся 256 для обратной совместимости; NCM-128 run должен явно передать `--context-length 128`.
3. `prepare_ncm_data.py` получил `--tokenizer-path` и `--tokenizer-metadata`. При reuse он не обучает новый BPE, загружает и копирует исходный tokenizer, проверяет dataset revision, vocabulary, source split/language, validation ratio, shuffle seed/buffer, article limit и special-token IDs. Новый output dir не должен перезаписывать исходные данные.
4. Добавлен `scripts/evaluate_ncm_articles.py`: evaluator повторно проходит тот же детерминированный article stream и article-level split, а каждую статью режет по context конкретного checkpoint. Это даёт сопоставимые full-article CER/WER и exact-article accuracy для B/15k и NCM-128, даже когда количество и длина chunks различаются. Evaluator проверяет checkpoint/data provenance.

### Commands for the user-local run

Подготовка контекста 128 с повторным использованием BPE из исходного контекста 256:

```bash
source .venv/bin/activate
python scripts/prepare_ncm_data.py \
  --output-dir data/ncm-wikipedia-ru-128 \
  --tokenizer-path data/ncm-wikipedia-ru/tokenizer.json \
  --tokenizer-metadata data/ncm-wikipedia-ru/metadata.json \
  --max-articles 20000 \
  --vocab-size 16000 \
  --sequence-length 128 \
  --validation-percent 5 \
  --revision 90f4255398cf28a623e5843079bd99bce484e8ba \
  --shuffle-seed 42 \
  --shuffle-buffer-size 10000
```

Обучение NCM-128, recipe B и token-matched бюджет:

```bash
source .venv/bin/activate
python scripts/train_ncm_tokenizer.py \
  --data-dir data/ncm-wikipedia-ru-128 \
  --run-dir runs/ncm-russian-tokenizer-128-learned-l1-prefixce1-batch16-30k \
  --device auto --amp bf16 \
  --context-length 128 \
  --batch-size 16 --grad-accum-steps 2 \
  --epochs 10 --max-steps 30000 --schedule-steps 200000 \
  --learning-rate 3e-4 --weight-decay 0.01 \
  --adam-beta1 0.9 --adam-beta2 0.999 \
  --warmup-steps 2000 --min-learning-rate 3e-5 \
  --ema-decay 0.9801 --codebook-size 4096 \
  --kmeans-init-batches 512 --kmeans-iters 10 --kmeans-max-vectors 8192 \
  --learned-l1-sampling --learned-l1-cascade --learned-l1-cascade-base 4 \
  --prefix-sampling-strategy legacy_nested_dropout \
  --fine-drop-prob 0.5 --fine-drop-min-keep 1 \
  --eval-steps 1000 --save-steps 1000 --eval-batches 32 \
  --seed 42 --final-prefix-ce-weight 1.0
```

Full chunk-level reconstruction metrics:

```bash
source .venv/bin/activate
python scripts/evaluate_ncm_reconstruction.py \
  --checkpoint runs/ncm-russian-tokenizer-128-learned-l1-prefixce1-batch16-30k/checkpoints/latest.pt \
  --data-dir data/ncm-wikipedia-ru-128 \
  --split validation --batch-size 16 --max-batches 0 \
  --device auto --amp bf16 \
  --output runs/ncm-russian-tokenizer-128-learned-l1-prefixce1-batch16-30k/full-validation.json
```

Article-level comparison: run evaluator for both B/15k and NCM-128 against the *same* `data/ncm-wikipedia-ru-128` metadata/tokenizer. The evaluator uses each checkpoint's own context length and verifies its stored data metadata.

```bash
source .venv/bin/activate
python scripts/evaluate_ncm_articles.py \
  --checkpoint runs/ncm-russian-tokenizer-learned-l1-prefixce1-batch16-15k/checkpoints/latest.pt \
  --data-dir data/ncm-wikipedia-ru-128 \
  --split validation --levels 8,11,12 --batch-size 16 \
  --device auto --amp bf16 \
  --output runs/ncm-russian-tokenizer-learned-l1-prefixce1-batch16-15k/article-validation.json

python scripts/evaluate_ncm_articles.py \
  --checkpoint runs/ncm-russian-tokenizer-128-learned-l1-prefixce1-batch16-30k/checkpoints/latest.pt \
  --data-dir data/ncm-wikipedia-ru-128 \
  --split validation --levels 8,11,12 --batch-size 16 \
  --device auto --amp bf16 \
  --output runs/ncm-russian-tokenizer-128-learned-l1-prefixce1-batch16-30k/article-validation.json
```

**Comparison cautions:** full-split token CE/accuracy use the same underlying source articles and BPE token IDs, so they remain primary chunk-level metrics. Chunk exact-sequence accuracy is not directly comparable because each sequence represents a different amount of text at context 128. Article-level CER/WER and exact-article accuracy are the primary context-agnostic comparison. Keep the historical B checkpoints/results unchanged.

### Validation and status

GitHub Actions run 53013233453 for HEAD `c3f2c7bda5ff95927d044ed0def5bb22e587311c` completed successfully: compileall passed and pytest **68 passed**. Earlier failed runs were from intermediate commits before the L1 schedule and provenance-test fixes; they are superseded by this successful HEAD run.

После первоначальной записи этого плана пользователь выполнил NCM-128-D256 и NCM-128-D384 runs по 30 000 шагов. Их training/quick-validation метрики, а также article-level evaluation обоих best checkpoints зафиксированы в разделе 13.26. Article-level evaluation охватывает общий validation stream: 1 016 статей / 802 310 токенов. Полная chunk-level reconstruction evaluation обоих checkpoint на всём validation split остаётся отдельной проверкой.



## 13.26. NCM-128: controlled comparison of embed_dim 256 vs 384 (2026-12-31)

Пользователь предоставил два training journal:
- D256: `metrics(10).jsonl`, run directory `runs/ncm-russian-tokenizer-128-learned-l1-prefixce1-batch16-30k/`.
- D384: `metrics(9).jsonl`, run directory `runs/ncm-russian-tokenizer-128-d384-learned-l1-prefixce1-batch16-30k/`; отдельно предоставленный `config.json` подтверждает `embed_dim=384`.

Это matched width experiment для context 128. Намеренное отличие — ширина latent/hidden representation: D256 использует `embed_dim=256`, D384 — `embed_dim=384`; в обоих случаях 8 heads. Для D256 применяется конфигурация NCM-128, описанная в §13.25. Полный D256 `config.json` вместе с journal не был приложен; поэтому совпадение остальных архитектурных параметров следует считать основанным на принятой конфигурации §13.25 и общем training journal, а не на независимом diff двух config-файлов.

### Общие условия и сопоставимость

Оба журнала содержат по 1 200 train events (steps 25–30 000), 37 validation events и один `final_validation` event. В обоих runs:
- context length 128; 12-level schedule `(1, 8, 16, 24, 32, 40, 52, 64, 76, 92, 108, 128)`;
- 12 codebooks по 4096 entries; Learned L1 sampling и cascade base 4;
- physical batch 16, gradient accumulation 2, effective batch 32;
- Adam betas 0.9 / 0.999; `legacy_nested_dropout`; `final_prefix_ce_weight=1.0`;
- 30 000 optimizer steps и 959 888 examples seen;
- final logged LR одинаковый: 0.0002868950826686939.

Training exposure практически идентичен:
- D256: 113 868 651 valid training tokens.
- D384: 113 859 125 valid training tokens.
- Разница: 9 526 tokens (около 0.0084% от exposure D256).

Оба final validation events оценивают ровно 512 sequences и 60 154 valid tokens. Следовательно, validation sample size и число токенов совпадают; это значительно более прямое сравнение, чем сравнение с B/15k из §13.25. Однако 512 sequences — только subset, не полный validation split из 3 654 sequences.

### Итоговые метрики на step 30k

| Метрика | D256 | D384 | Лучше |
|---|---:|---:|---|
| L12 CE ↓ | **0.06513291** | 0.06875104 | D256 |
| L12 token accuracy ↑ | **98.56369%** | 98.50883% | D256 |
| L12 exact-sequence accuracy | 24.60938% (126/512) | 24.60938% (126/512) | одинаково |
| Mean prefix CE ↓ | 3.80861375 | **3.75714250** | D384 |

На final step D256 имеет L12 CE ниже на 0.00361814 (D384 выше примерно на 5.56% относительно D256) и token accuracy выше на 0.05486 процентного пункта. Это соответствует примерно 864 ошибочным токенам у D256 против 897 у D384 на данном validation subset; количество оценённых токенов — 60 154. Количество полностью восстановленных sequences одинаковое: 126 из 512.

В противоположную сторону, D384 улучшает mean prefix CE на 0.05147 (примерно 1.35%). Значит увеличение ширины в этом run улучшило среднее качество реконструкции по префиксам уровней, но не улучшило финальную L12 reconstruction.

### CE по уровням

| Уровень | D256 CE ↓ | D384 CE ↓ | Преимущество |
|---:|---:|---:|---|
| L1 | 8.01337 | **7.93882** | D384 |
| L2 | 7.19130 | **7.14864** | D384 |
| L3 | 6.60281 | **6.59665** | D384 |
| L4 | 5.81870 | **5.80286** | D384 |
| L5 | 4.84302 | **4.78894** | D384 |
| L6 | 4.01960 | **3.91332** | D384 |
| L7 | 3.23670 | **3.14049** | D384 |
| L8 | 2.25394 | **2.18706** | D384 |
| L9 | 1.66455 | **1.59603** | D384 |
| L10 | 1.17657 | **1.12228** | D384 |
| L11 | 0.81768 | **0.78186** | D384 |
| L12 | **0.06513** | 0.06875 | D256 |

D384 показывает ниже CE на каждом из L1–L11, но теряет небольшое преимущество на финальном L12. По token accuracy D384 выше на L2–L11; D256 выше на L1 лишь на 0.0083 п.п. и на L12 на 0.0549 п.п. Наиболее заметные улучшения D384 по intermediate-level token accuracy — L10 (+1.31 п.п.), L11 (+1.15 п.п.) и L9 (+0.92 п.п.).

Это указывает на более сильные промежуточные prefix reconstructions при D384, но не на улучшение конечной реконструкции.

### Codebook diagnostics

Diagnostics ниже рассчитаны на тех же validation subsets по 512 sequences, а не на полном validation split.

| Диагностика | D256 L1 | D384 L1 | D256 L12 | D384 L12 |
|---|---:|---:|---:|---:|
| Used entries / 4096 | 223 | 200 | 3050 | 3047 |
| Utilization | 5.44% | 4.88% | 74.46% | 74.39% |
| Perplexity | 156.55 | 102.41 | 869.51 | 757.89 |
| Effective utilization | 3.82% | 2.50% | 21.23% | 18.50% |

D384 имеет ниже codebook perplexity и effective utilization на каждом из 12 уровней в этом sample. При этом число активных entries на L12 практически одинаково (3047 против 3050), поэтому это не свидетельство коллапса финального codebook. Скорее, assignments у D384 распределены менее равномерно. L1 остаётся слабым по utilization в обеих конфигурациях; у D384 показатели L1 ещё ниже.

### Лучшие validation snapshots и выбор checkpoint

По training journal у D256 минимальный наблюдавшийся `val_final_ce` был на step 27 916: 0.05903718, token accuracy 98.60358%, exact-sequence accuracy 23.04688%, mean prefix CE 3.83922. Последний step-30k snapshot имеет CE 0.06513291 и exact-sequence accuracy 24.60938%.

У D384 лучший зафиксированный `val_final_ce` пришёлся на step 30 000 и равен 0.06875104. Не смешивать best quick-validation snapshot D256 на step 27 916 с last checkpoint D384 на step 30 000 при сравнении latest checkpoints. Эти значения получены на quick validation subset и не заменяют full validation.

### Article-level evaluation: best checkpoints

После training journals пользователь запустил `scripts/evaluate_ncm_articles.py` для обоих best checkpoints. Результаты представлены в локальных файлах:
- D256: `128_d256_article-validation-best.json`; checkpoint `best.pt`, `global_step=27916`.
- D384: `128_d384_article-validation-best.json`; checkpoint `best.pt`, `global_step=30000`.

Оценка сопоставима по данным и покрытию:
- одинаковый dataset revision `90f4255398cf28a623e5843079bd99bce484e8ba`;
- одинаковый article-level validation split: 1 016 статей из 20 000 просмотренных source articles;
- одинаковое число reference tokens with BOS/EOS: 802 310;
- одинаковые reference characters: 2 816 369; reference words: 387 490;
- CUDA, BF16; тот же повторно использованный BPE tokenizer;
- одинаковая нормализация текста (Unicode NFC, whitespace collapsed, case-sensitive, punctuation retained).

Важно: сравниваются best checkpoints с разными global steps: D256 — 27 916, D384 — 30 000. Это сравнение выбранных best checkpoint каждого run, не synchronized-step comparison.

#### Article-level metrics by prefix

| Level | Metric | D256 | D384 | Better |
|---:|---|---:|---:|---|
| L8 | Corpus CER ↓ | 46.7012% | **46.1029%** | D384 |
| L8 | Corpus WER ↓ | 74.2055% | **73.1701%** | D384 |
| L8 | Mean article CER ↓ | 45.5138% | **44.7941%** | D384 |
| L8 | Mean article WER ↓ | 72.2139% | **70.9840%** | D384 |
| L11 | Corpus CER ↓ | 25.6879% | **24.3990%** | D384 |
| L11 | Corpus WER ↓ | 48.0340% | **45.2200%** | D384 |
| L11 | Mean article CER ↓ | 24.6284% | **23.2316%** | D384 |
| L11 | Mean article WER ↓ | 45.7135% | **42.6395%** | D384 |
| L12 | Corpus CER ↓ | **2.4880%** | 2.6318% | D256 |
| L12 | Corpus WER ↓ | 4.3482% | **4.3459%** | D384 (negligible) |
| L12 | Mean article CER ↓ | **2.1247%** | 2.2004% | D256 |
| L12 | Mean article WER ↓ | 3.7391% | **3.6511%** | D384 |
| L12 | Exact article accuracy ↑ | **13.3858%** | 12.2047% | D256 |

L8 and L11: D384 wins on all four article-level error metrics. At L11 the gap is meaningful on this validation stream: corpus WER is lower by 2.814 percentage points, corpus CER by 1.289 p.p.

L12: the result is mixed. D256 has 70 072 character edits vs 74 121 for D384 (4 049 fewer); corpus CER is lower by 0.14377 p.p. and mean article CER by 0.07574 p.p. D256 reconstructs 136/1 016 articles exactly (13.3858%) vs 124/1 016 (12.2047%) for D384 — 12 more exact articles, a 1.1811 p.p. advantage.

D384 has 16 840 word edits vs 16 849 for D256 — only 9 fewer across 387 490 reference words. Corpus WER difference is just 0.00232 p.p., effectively a tie at this scale. Mean article WER favours D384 by 0.08794 p.p. Corpus WER weights all reference words globally, while mean article WER gives each article equal weight; their slight direction difference is possible because article lengths and per-article error rates vary.

The article-level result refines the chunk-level quick-validation result: D384's stronger intermediate prefixes carry through clearly at L8/L11, but they do not yield a clear L12 article reconstruction advantage. At L12, D256 is stronger on character-level fidelity and exact whole-article recovery, while word-level fidelity is essentially tied.

### Интерпретация и статус

1. Это почти token-exposure-matched width comparison: steps, examples, validation sequences/tokens и основные train recipe fields совпадают; разница в training token exposure составляет всего 0.0084%.
2. На данном validation subset D384 улучшает все prefix CE с L1 по L11 и mean prefix CE, а также token accuracy на L2–L11. Это аргумент в пользу лучшей промежуточной реконструкции при большей ширине.
3. D256 остаётся лучше по финальному L12 CE и token accuracy; exact-sequence accuracy на последнем checkpoint одинакова. Следовательно, D384 не показал преимущества по конечной реконструкции.
4. Увеличение embed_dim с 256 до 384 не даёт однозначного выигрыша. По текущей выборке D256 — provisional reference для final L12 reconstruction; D384 — интересный вариант, если важна самостоятельная реконструкция промежуточных префиксов.
5. Article-level evaluation уже выполнена на одинаковом полном article-level validation stream (1 016 статей / 802 310 токенов). Она подтверждает преимущество D384 на L8/L11, но на L12 даёт смешанный результат с преимуществом D256 по CER и exact-article accuracy и практически равным corpus WER. Это пока сравнение двух best checkpoints с разными global steps (27 916 и 30 000), поэтому архитектурный победитель не установлен. Для окончательного решения остаются full chunk-level reconstruction evaluation обоих checkpoint и желательно повторение width comparison с несколькими seeds.
6. Raw `metrics(9).jsonl`, `metrics(10).jsonl`, article-validation JSON и checkpoint-файлы остаются пользовательскими локальными артефактами; в канонический документ внесены run paths, сводные training/article-level метрики и ограничения сравнения. Обучение и evaluation выполнял пользователь; ассистент анализировал предоставленные журналы и JSON и не запускал GPU training или локальные checkpoints.


## 13.27. NCM-128-D384: two-stage continuous-to-VQ training (2027-01-01)

### Статус решения

Пользователь согласовал отдельную стратегию обучения NCM tokenizer в два последовательных этапа. Это **экспериментальная гипотеза**: предварительное обучение непрерывного представления может дать Encoder/Decoder более полезную начальную точку перед включением residual vector quantization. Улучшение качества относительно одностадийного VQ training пока не доказано; вывод возможен только после запуска и сопоставимой оценки.

Эта стратегия относится к текущему NCM tokenizer experiment path. Она **не реализует CDLM Diffusion Decoder, semantic merge или cyclic refinement** и не меняет общую архитектуру CDLM, описанную в разделах 3–4.

### Согласованный training protocol

**Stage 1 — continuous autoencoder, без квантайзера**

```text
input token IDs -> Encoder -> continuous dense latents -> Decoder -> token logits
```

- Создаётся модель из существующих `Encoder` и `Decoder`; модуль quantizer на этом этапе не создаётся.
- Latents имеют форму `[batch, context_length, embed_dim]`.
- Оптимизируются только Encoder и Decoder.
- Основной objective: masked reconstruction cross-entropy по исходным BPE token IDs; padding исключён через `pad_token_id`.
- Сохраняются `stage1/checkpoints/best.pt` и `latest.pt`. Checkpoint содержит отдельные state dict Encoder/Decoder, конфигурацию, шаг, validation metric и dataset metadata.

**Stage 2 — включение residual VQ и совместное дообучение**

```text
input -> pretrained Encoder -> continuous features
                         -> multiscale residual quantizer
                         -> cumulative quantized latents -> pretrained Decoder -> logits
```

- Создаётся полноценная `NCMTokenizer` с quantizer.
- Encoder и Decoder weights строго переносятся из выбранного Stage-1 checkpoint; несовпадающая конфигурация приводит к явной ошибке, не к частичной загрузке.
- Residual codebooks последовательно инициализируются k-means++ по остаткам, полученным от уже обученного Stage-1 Encoder. После инициализации очередного уровня его quantized contribution вычитается перед калибровкой следующего residual level.
- После calibration совместно оптимизируются все обучаемые параметры Encoder, Decoder и quantizer (в том числе residual transforms / learned L1 sampler, если включены). EMA codebooks обновляются существующим механизмом quantizer.
- Основной objective: reconstruction CE + существующий commitment / quantization loss; сохраняется prefix sampling, а дополнительная CE финального префикса включается параметром `final_prefix_ce_weight`.
- Evaluation использует существующий многоуровневый evaluator, чтобы видеть качество каждого prefix, финальную CE/accuracy и codebook diagnostics.
- Консоль во время Stage 1 печатает validation token accuracy и sequence accuracy. Во время Stage 2 печатаются token accuracy финального (полного) уровня, sequence accuracy финального уровня и `mean_prefix_token_accuracy`.
- `val_final_token_accuracy` агрегируется по всем непаддинговым токенам финального уровня. `val_mean_prefix_token_accuracy` — невзвешенное арифметическое среднее token accuracy отдельных уровней иерархии (каждый уровень имеет одинаковый вес); метрика нужна для общей оценки качества префиксов, но не заменяет точность финального уровня.

### D384 initial configuration

Стартовая конфигурация переносит NCM-128-D384 recipe из §13.25–13.26, не смешивая эксперимент с дополнительным изменением архитектуры:

| Параметр | Значение |
|---|---:|
| Context length | 128 |
| Embed dimension | 384 |
| Attention heads | 8 |
| Encoder Transformer layers | 0 |
| Decoder Transformer layers | 1 |
| QK-Norm | OFF |
| Dropout | 0.1 |
| Hierarchy | `(1, 8, 16, 24, 32, 40, 52, 64, 76, 92, 108, 128)` |
| Codebook size | 4096 на каждом из 12 уровней |
| EMA decay | 0.9801 |
| Commitment cost | 0.25 |
| Learned L1 sampling / cascade | ON / ON, cascade base 4 |
| Prefix policy | legacy nested dropout; fine-drop 0.5, min keep 1 |
| Auxiliary final-prefix CE weight | 1.0 |
| Physical batch / grad accumulation | 16 / 2 (nominal effective batch 32) |
| Optimizer | AdamW, LR 3e-4, betas 0.9 / 0.999, weight decay 0.01 |
| Stage 1 budget | 15,000 optimizer steps, warmup 1,000 |
| Stage 2 budget | 30,000 optimizer steps, warmup 2,000 |
| Stage 2 LR schedule horizon | 200,000 steps; LR floor 3e-5 |
| Seed | 42 |
| Stage-2 codebook calibration | 512 batches × 16 examples, max 8,192 vectors, 10 k-means iterations |

These are initial defaults for the controlled first run, not proven optimal values. The dataset must be the previously prepared NCM-128 split and tokenizer; script validates that dataset sequence length equals 128 and derives the actual vocabulary size / pad ID from metadata. Initial code does not prepare or replace dataset artifacts.

### Implementation

- Code branch: `dev/ncm-d384-two-stage-training`.
- Trainer: `scripts/train_ncm_two_stage.py`.
- Tests: `tests/test_ncm_two_stage_training.py`.
- CI: `.github/workflows/ncm-tokenizer-checks.yml` runs the existing compileall + full pytest workflow for this branch.
- Initial implementation commit: `78893afb20b0d9deb28482002f550e599f14dc4e`.
- Follow-up test-hardening commit: `c958a08b02b9f3214e5d733664d3597f4d9d9731`.
- Validation accuracy output commit: `daf51493088d1eb04c3aab8bab4a0c0514242fe1`.
- Validation accuracy test commit: `883489fe0f14d4120514639cb137d5efa8a35cb8`.
- Expected output root: `runs/ncm-russian-tokenizer-128-d384-two-stage/`; separate Stage-1 and Stage-2 checkpoints and metrics are kept under `stage1/` and `stage2/`.
- Stage-2 checkpoint stores the standard `model`, `config`, and `data_metadata` fields used by the existing NCM evaluation scripts, together with the source Stage-1 checkpoint path and training provenance.

### Reproducible command

With the NCM-128 dataset already prepared and the project virtual environment active:

```bash
source .venv/bin/activate
python scripts/train_ncm_two_stage.py \
  --data-dir data/ncm-wikipedia-ru-128 \
  --run-dir runs/ncm-russian-tokenizer-128-d384-two-stage \
  --context-length 128 --embed-dim 384 \
  --batch-size 16 --grad-accum-steps 2 \
  --stage1-steps 15000 --stage2-steps 30000
```

The script also exposes individual CLI options for both stages, optimizer, warmup/schedule, calibration, evaluation, and model dimensions. Do not start Stage 2 from an arbitrary or differently configured checkpoint; the trainer uses the best Stage-1 checkpoint produced in the same run and validates configuration equality before transfer.

After completion, evaluate Stage-2 `best.pt` and `latest.pt` with the existing `scripts/evaluate_ncm_reconstruction.py` and `scripts/evaluate_ncm_articles.py`, comparing against the existing one-stage D384 run using the same dataset metadata / article stream. Preserve all earlier run artifacts.

### Validation status and open questions

The implementation and CPU smoke coverage are committed. The smoke test exercises continuous Stage 1, strict weight transfer, sequential k-means calibration, one Stage-2 optimizer step, evaluation, and checkpoint writing. GitHub Actions for the current implementation commits were still running when this section was first recorded; update this status with the final CI result. No full model training or GPU run has been started by the assistant.

Open empirical questions:
1. Does continuous warm-up improve final L12 reconstruction and/or intermediate prefix reconstructions after quantization?
2. Does Stage-1 duration 15k provide a useful initialization, or does it overfit / constrain the latent geometry?
3. Is the initial sequential k-means calibration sample enough for stable L1 and later residual codebooks?
4. How do token exposure and total compute compare to the one-stage 30k D384 baseline? Report Stage-1 and Stage-2 exposure separately as well as cumulative exposure.
5. Does joint Stage-2 optimization preserve useful continuous latent structure, and which of `best.pt` / `latest.pt` is best on the full chunk-level and article-level validation streams?

Until these evaluations are supplied, this two-stage method remains a documented and implemented experimental strategy, not an established improvement.

## 13.28. Final NCM representation: Gaussian shaping for the downstream model (2027-01-01)

### Статус и мотивация

**Открытая исследовательская задача; это целевое требование для эксперимента, а не утверждённое архитектурное решение. Первая реализация Stage-2 Gaussian moment regularization подготовлена в отдельной ветке; training и downstream evaluation ещё не проводились.**

Главная цель — сформировать такое распределение непрерывных векторов, которые NCM выдаёт после прохождения всех 12 уровней и передаёт следующей модели, чтобы их было проще обрабатывать следующей моделью. В первую очередь требуется приблизить распределение итогового представления к стандартному многомерному Gaussian:

\[
Z_{12} \approx \mathcal{N}(0,I).
\]

Здесь \(Z_{12}\) — **фактический финальный кумулятивный тензор выхода NCM после всех 12 уровней**: результат объединения вкладов всех уровней с учётом существующих residual transforms, upsampling и прочих операций quantizer. Это именно непрерывные векторы, которые будут переданы следующей модели, а не индексы codebook и не входные residual-векторы последнего уровня.

Вторичная желательная цель — по возможности приблизить к Gaussian и отдельные residual-векторы \(r_l\), поступающие на вход соответствующего codebook на каждом уровне \(l=1,\ldots,12\). Это отдельные распределения: \(r_l\) формируется после downsampling и вычитания вкладов предыдущих уровней, поэтому его нельзя отождествлять с финальным кумулятивным \(Z_{12}\).

Приоритеты:
1. Сначала сохранить информацию и добиться приемлемого Gaussian-приближения именно для финального \(Z_{12}\).
2. Дополнительно улучшать Gaussian-подобность residual-векторов каждого уровня, если это не ухудшает финальный выход и реконструкцию.
3. Не требовать равномерного использования всех codebook entries: равномерность дискретных назначений — другая задача и не является определением Gaussian distribution.

### Наблюдения, мотивирующие задачу

- В двухэтапном D384 run Stage 1 достиг почти идеальной реконструкции на использованной validation-подвыборке: на step 15 000 val CE = 1.321e-6, token accuracy и exact-sequence accuracy — 100% (512 sequences / 60 154 непаддинговых токена). Это показывает способность непрерывного autoencoder восстанавливать эту подвыборку, но само по себе не доказывает обобщение или подходящую для последующей модели геометрию итогового выхода NCM.
- Предварительное сравнение Stage 2 с one-stage D384 на той же подвыборке даёт смешанный результат: val_final_ce у two-stage ниже (0.065086 против 0.068751), но exact-sequence accuracy ниже (22.07% против 24.61%), а mean prefix CE выше (3.79129 против 3.75714). Следовательно, преимущество двухэтапного обучения по этим данным не является однозначным.
- Текущий Encoder использует GroupNorm, но это не гарантирует, что финальный кумулятивный выход после quantization имеет глобальное распределение N(0,I).
- Stage 2 использует Euclidean nearest-neighbor quantization и последовательную residual-декомпозицию. Входом каждого следующего codebook является downsampled residual после вычитания вкладов предыдущих уровней. Поэтому статистики residual-векторов и финального кумулятивного представления нужно измерять отдельно.

Эти наблюдения не доказывают, что Gaussian-регуляризация улучшит следующую модель. Это гипотеза для контролируемой проверки.

### Цель и точные объекты распределения

**Основной объект — финальное представление.**

Пусть фактический выход после L12 имеет форму [B, T, D] (для текущего эксперимента ожидается D=384). Для статистик по отдельным векторам объединить batch и все валидные, непаддинговые позиции в матрицу \(Z_{12}\in\mathbb{R}^{N\times D}\). Цель — сделать эмпирическое распределение этих D-мерных векторов близким к \(\mathcal{N}(0,I)\), сохраняя исходную семантическую/токенную информацию и пригодность для передачи следующей модели.

**Дополнительные объекты — residual-векторы каждого уровня.**

Для каждого уровня \(l\) отдельно измерять и, если возможно, приближать распределение residual-векторов \(r_l\), фактически поступающих на вход соответствующего codebook после предусмотренных downsampling и residual subtraction. В идеале каждый уровень имеет хорошо обусловленное, центрированное и Gaussian-подобное распределение. Не следует заранее требовать одинаковую единичную covariance для всех \(r_l\): масштабы и энергетика residual-уровней могут отличаться. Целевую covariance/масштаб для каждого уровня следует определить по baseline и проверить абляциями.

**Не путать три разных объекта:**
- \(Z_{12}\): финальный кумулятивный непрерывный выход после всех 12 уровней — основная Gaussian-цель;
- \(r_l\): отдельный непрерывный residual на входе codebook уровня \(l\) — дополнительная Gaussian-цель;
- discrete code indices / assignment frequencies: дискретные назначения в codebooks — не Gaussian-объект.

Gaussian не является uniform distribution. Более того, Gaussian-подобные маргинальные распределения отдельных векторов не означают, что последовательность векторов должна стать независимой или потерять временную/позиционную структуру. Не навязывать независимость между позициями: следующая модель должна по-прежнему получать полезные зависимости и информацию последовательности.

Задача относится к NCM-128-D384 two-stage tokenizer experiment path. Она не реализует и не утверждает архитектуру CDLM Diffusion Decoder, semantic merge или cyclic refinement. Изменения кода и training recipe выполняются только после отдельного согласования.


### Реализация Stage 2 — initial implementation

Кодовая реализация первой экспериментальной версии находится в отдельной ветке:

- Branch: `dev/ncm-stage2-gaussian-output`.
- Base: `dev/ncm-d384-two-stage-training` at `883489fe0f14d4120514639cb137d5efa8a35cb8`.
- Current implementation commit при записи этого раздела: `fca6c87d55684a226617b53c9903c3db34d0bed7`.
- Файлы: `cdlm/ncm_tokenizer/gaussian.py`, `cdlm/ncm_tokenizer/quantizer.py`, `cdlm/ncm_tokenizer/model.py`, `scripts/train_ncm_two_stage.py`, `tests/test_ncm_two_stage_training.py`, `.github/workflows/ncm-tokenizer-checks.yml`.

Реализован начальный **moment matching**, а не полноценное matching всей Gaussian density:

- Для финального кумулятивного выхода после L12 применяется loss на zero mean, unit per-channel variance и reduced off-diagonal correlation. Forward value loss-input совпадает с фактическим quantized output; отдельный straight-through gradient path передаёт градиент к Encoder и trainable contribution transforms.
- Для residual inputs каждого уровня добавлен отдельный опциональный loss. Он вычисляется по фактическим downsampled residual vectors, поступающим в соответствующий codebook. Каждый уровень считается отдельно; residual loss сохраняет свой средний variance level-specific (стремится к isotropic covariance с текущим средним масштабом уровня), а не принуждает все уровни к единичной дисперсии.
- Padding positions исключаются из loss и validation statistics.
- Финальный и residual Gaussian losses имеют независимые weights, общую линейную ramp-up и по умолчанию выключены, чтобы запуск без новых флагов сохранял прежний Stage-2 objective.
- Validation statistics вычисляются накоплением глобальных sufficient statistics по validation stream в CPU float64; per-minibatch covariance не усредняются как будто они глобальная covariance.

CLI для Stage 2:

- `--gaussian-final-weight`: вес moment matching финального L12 output; default `0.0`.
- `--gaussian-residual-weight`: общий вес среднего moment loss по уровням L1–L12; default `0.0`.
- `--gaussian-ramp-steps`: число optimizer steps для линейного включения Gaussian loss; default `2000`, значение `0` включает вес сразу.
- `--stage1-checkpoint`: путь к существующему continuous Stage-1 checkpoint; при передаче этого аргумента Stage 1 пропускается. Script проверяет наличие файла, совместимость model config и совпадение dataset metadata (если оно сохранено в checkpoint).

Для controlled Stage-2 ablation следует использовать новый `--run-dir`, чтобы не затронуть старые checkpoints/metrics, и один и тот же Stage-1 `best.pt` для baseline и Gaussian variants. Сначала измерить loss/gradient scales и подобрать малый положительный weight; значение lambda в качестве оптимального не зафиксировано и не должно угадываться. Residual weight следует испытывать отдельно после проверки финального-output-only варианта.

**Проверки:** GitHub Actions run #73 для commit `85cd9d1510fb7e7105220fdf36354b5079fc99f7` завершился success: compileall и полный pytest прошли, включая тесты Gaussian regularizer, padding mask, accumulator, straight-through gradient path и Stage-2 smoke run с обеими Gaussian losses. После этого добавлена возможность Stage-2-only запуска с существующим Stage-1 checkpoint; GitHub Actions run #75 для commit `fca6c87d55684a226617b53c9903c3db34d0bed7` завершился success (run #75: dependency installation, compileall и полный pytest). Полноценное обучение на GPU и оценка реальных NCM checkpoints ещё не проводились. Успешный CPU smoke/CI не доказывает улучшение Gaussian geometry или downstream model quality.

### Реализация Stage 1 — Gaussian ablations before quantization

Отдельная реализация Stage-1 экспериментов находится в ветке:

- Branch: dev/ncm-stage1-gaussian-ablation.
- Base: dev/ncm-stage2-gaussian-output at fca6c87d55684a226617b53c9903c3db34d0bed7.
- Current implementation commit при записи этого раздела: 82af706e39085c43fccdb79c9fc1de5cb27e3082.
- Изменены: cdlm/ncm_tokenizer/gaussian.py, scripts/train_ncm_two_stage.py, tests/test_ncm_two_stage_training.py, .github/workflows/ncm-tokenizer-checks.yml.

Эта абляция применяется **к непрерывным encoder latents Stage 1 до residual quantization**. Она исследует, помогает ли предварительная геометрическая подготовка latent space последующей k-means calibration и Stage-2 residual VQ. Она не заменяет и не гарантирует Gaussian-распределение финального кумулятивного выхода \(Z_{12}\): для него остаётся отдельный Stage-2 loss из предыдущей реализации.

Для валидных, непаддинговых векторов \(Z_{\text{enc}}\in\mathbb{R}^{N\times D}\) реализованы три независимо взвешиваемых компонента:

- \(L_{\text{mean}}=\|\mu\|_2^2/D\) — центрирование;
- \(L_{\text{variance}}=\operatorname{mean}_j(\log(\operatorname{Var}(Z_{\text{enc}})_j+\epsilon)^2)\) — приближение variance каждого канала к единице;
- \(L_{\text{correlation}}=\operatorname{mean}_{i\ne j}(R_{ij}^2)\) — уменьшение межканальной корреляции.

Stage-1 objective:

\[
L_{\text{Stage1}}=L_{\text{CE}}+
s(t)(\lambda_\mu L_{\text{mean}}+
\lambda_v L_{\text{variance}}+
\lambda_c L_{\text{correlation}}),
\]

где \(s(t)\) — линейный ramp-up. Компоненты вычисляются по valid positions текущего physical microbatch; padding исключается. Это moment matching, не полное distribution matching и не доказательство Gaussian density.

CLI:

- --stage1-gaussian-mean-weight: вес mean penalty, default 0.0.
- --stage1-gaussian-variance-weight: вес variance penalty, default 0.0.
- --stage1-gaussian-correlation-weight: вес decorrelation penalty, default 0.0.
- --stage1-gaussian-ramp-steps: ramp-up для Stage-1 loss, default 2000; 0 включает веса сразу.
- --stage1-gaussian-diagnostics: считать глобальные validation-статистики latent vectors даже при нулевых loss weights.
- --stage1-only: выполнить Stage 1, сохранить best/latest checkpoints и выйти до Stage 2.

Без заданных положительных весов Stage-1 objective остаётся исходным reconstruction CE. Новые поля metadata сохраняются в Stage-1 checkpoint; структура encoder/decoder state dict не меняется, и перенос старых/новых Stage-1 checkpoints в Stage 2 остаётся strict по model config.

Предусмотренные controlled ablations:

1. **Baseline:** все три веса равны нулю; добавить --stage1-gaussian-diagnostics, чтобы записать исходную геометрию.
2. **Centering + variance:** ненулевые mean и variance weights, correlation weight равен нулю.
3. **Decorrelation:** ненулевой correlation weight, mean и variance weights равны нулю.
4. **Combined:** ненулевые все три веса.

Коэффициенты намеренно не зафиксированы как рекомендуемые или оптимальные. Сначала следует выполнить baseline diagnostics и сравнить масштабы CE и каждого unweighted moment component; затем начать с малых коэффициентов и ramp-up. Для всех вариантов использовать разные run directories, одинаковые data revision/split, tokenizer, Stage-1 schedule и seed. --stage1-only позволяет получить сопоставимые Stage-1 checkpoints; затем Stage 2 запускается отдельно через существующий --stage1-checkpoint с одинаковым Stage-2 recipe. В Stage-2 Gaussian weights оставить нулевыми, если эксперимент измеряет именно эффект Stage-1 инициализации.

Validation diagnostics для Stage 1 используют глобальный accumulator по всей выбранной validation-выборке (CPU float64 sufficient statistics): mean, variance, covariance-derived correlation и count. Это не усреднение covariance minibatch.

**Проверки:** новые тесты покрывают независимое включение mean/variance/correlation components, parser defaults и Stage-1-only mode, checkpoint metadata, validation diagnostics и CPU smoke training с включённым Stage-1 Gaussian loss. GitHub Actions run #76 для commit 82af706e39085c43fccdb79c9fc1de5cb27e3082 завершился success: dependency installation, compileall и полный pytest прошли. GPU training, k-means calibration и сравнение Stage-2 качества на реальных Stage-1 ablation checkpoints ещё не проводились.

### Этап 0 — измерить исходные распределения

До добавления регуляризации сохранить диагностический baseline на одинаковом достаточно большом наборе данных:

1. Для финального \(Z_{12}\) измерить mean по каналам, variance, covariance/correlation matrix, нормы векторов и масштабы по позициям/примерам.
2. Для каждого residual-входа \(r_1,\ldots,r_{12}\) отдельно измерить mean, variance, covariance/correlation, нормы и масштабы. Считать именно фактические тензоры, поступающие на вход соответствующего codebook после downsampling и вычитания предыдущих вкладов.
3. При необходимости отдельно измерить промежуточные кумулятивные prefix outputs после L1, L2, ... L11, но не путать их с residual-входами этих уровней.
4. Зафиксировать начальную k-means distortion и per-level codebook diagnostics, чтобы видеть, как изменение распределений влияет на quantization.
5. Проверить, какие свойства уже обеспечиваются GroupNorm и текущей логикой quantizer.

Диагностики должны быть рассчитаны на достаточно большой и одинаковой выборке. Показатели codebook usage на 512 validation sequences нельзя трактовать как полную статистику назначений на training corpus.

### Этап 1 — основная Gaussian-регуляризация финального выхода в Stage 2

Первая проверка должна применять Gaussian-регуляризацию **к фактическому финальному \(Z_{12}\) после завершения всех 12 уровней**, то есть к тому самому тензору, который будет получать следующая модель. Не заменять его регуляризацией только Stage-1 encoder latents или residual-входа L12.

Для матрицы валидных финальных векторов \(Z_{12}\in\mathbb{R}^{N\times D}\) определить mean \(\mu_{12}\), covariance \(C_{12}\) и correlation matrix \(R_{12}\). Начальный вариант — мягкое matching первых двух моментов:

- \(L_{\text{mean}}=\|\mu_{12}\|_2^2/D\) — центрирование;
- \(L_{\text{var}}=\operatorname{mean}_j(\log(C_{12,jj}+\epsilon)^2)\) — приближение дисперсии каналов к единице;
- \(L_{\text{corr}}=\operatorname{mean}_{i\ne j}(R_{12,ij}^2)\) — уменьшение линейной межканальной корреляции.

Кандидатный objective Stage 2:

\[
L = L_{\text{reconstruction}} + L_{\text{commitment}}
+ \lambda_{\text{final}}L_{\text{Gaussian}}(Z_{12}).
\]

Это matching первых/вторых моментов, а не гарантия полного Gaussian distribution. Коэффициент \(\lambda_{\text{final}}\) должен быть слабым на старте и постепенно увеличиваться (ramp-up). До выбора коэффициента измерить масштабы loss и соответствующих gradient contributions. Не допускать, чтобы Gaussian-приоритет вытеснил reconstruction objective.

### Этап 2 — Gaussian-приближение residual-векторов L1–L12 как дополнительная цель

После проверки варианта с финальным \(Z_{12}\) добавить отдельную абляцию с Gaussian-подобной регуляризацией residual-входов \(r_l\):

\[
L_{\text{residual}}=\sum_{l=1}^{12}\lambda_l L_{\text{Gaussian}}(r_l).
\]

- Статистики и регуляризатор считаются отдельно для каждого уровня, не объединять residual-векторы разных уровней в один общий batch без level-specific нормализации/параметров.
- Не предполагать, что все уровни имеют одинаковые масштаб и covariance. Для residual-входов можно сначала стремиться к центрированному Gaussian-подобному виду с level-specific scale/covariance, а не автоматически принуждать каждый уровень к \(\mathcal{N}(0,I)\).
- Сначала проверить финальную Gaussian-регуляризацию без residual-регуляризации; затем добавить residual terms с малыми \(\lambda_l\) и ramp-up.
- При конфликте целей уменьшать или отключать residual-регуляризацию раньше, чем жертвовать качеством финального \(Z_{12}\) и reconstruction.
- Измерить, какие уровни действительно выигрывают от дополнительного ограничения. Не требовать, чтобы все 12 уровней обязательно стали одинаково Gaussian.

### Этап 3 — полное distribution matching и альтернативный adapter

Если moment regularization заметно улучшает mean/covariance, но распределение всё ещё далеко от Gaussian по форме, отдельно рассмотреть MMD или Sliced Wasserstein Distance между эмпирическими векторами и образцами из стандартного Gaussian для \(Z_{12}\). Для residual-векторов использовать отдельные level-specific сравнения и target scales.

Отдельный Gaussianizing Adapter (например, whitening или обучаемое обратимое преобразование/Normalizing Flow) можно проверить как альтернативу изменению самого NCM. Whitening приводит первые два момента к заданным значениям, но само по себе не превращает произвольное распределение в полноценное Gaussian. Adapter должен оцениваться на том же downstream objective; он не должен скрыто менять интерфейс или удалять информацию, нужную последующей модели.

Эти методы не объединять с первым тестом: сначала установить эффект финального moment matching, затем отдельно тестировать более сильные методы.

### Протокол сравнения и метрики

Для каждой выбранной конфигурации использовать одинаковые dataset revision и split, tokenizer, hierarchy, codebook sizes, optimizer/schedule, calibration budget, prefix policy и общий бюджет обучения. Явно показывать token exposure и compute обеих стадий. Начальный screening можно провести на seed 42; любые выводы об устойчивом улучшении подтвердить несколькими seeds.

Обязательные группы метрик:

- **Финальный выход \(Z_{12}\):** mean, per-channel variance, covariance/correlation, vector norms и отдельная оценка близости полного эмпирического распределения к Gaussian (например, MMD или Sliced Wasserstein после начального moment-matching теста).
- **Residual-векторы \(r_1,\ldots,r_{12}\):** те же статистики по каждому уровню отдельно; не скрывать уровни усреднённой метрикой.
- **Stage 2 reconstruction:** CE и token accuracy каждого prefix, final L12 CE/token accuracy/exact-sequence accuracy, mean prefix CE/token accuracy.
- **Quantizer diagnostics:** initial k-means distortion, per-level assignments, used entries, perplexity и effective utilization.
- **Downstream usability:** когда следующая модель будет доступна, сравнить её validation loss, скорость/стабильность сходимости и качество при одинаковой архитектуре, compute и training budget на исходном и Gaussian-регуляризованном \(Z_{12}\).
- **Итоговая реконструкция:** одинаковая full chunk-level validation и article-level evaluation для baseline и вариантов; quick validation subset использовать только для screening, не для окончательного вывода.

Codebook utilization и perplexity — диагностические показатели, а не самостоятельная целевая функция. Более Gaussian-подобные распределения и более равномерные назначения не считать успехом, если они ухудшают реконструкцию или downstream performance.

### Критерий результата и открытые вопросы

Эксперимент считается полезным, если при сопоставимом token exposure/compute:
1. Финальный \(Z_{12}\) становится заметно ближе к заданному Gaussian по заранее выбранным статистическим и distribution-level метрикам.
2. Качество NCM reconstruction не ухудшается неприемлемо.
3. Дополнительная Gaussian-подобность residual-векторов L1–L12 достигается там, где это возможно, без ухудшения финального \(Z_{12}\) и реконструкции.
4. Улучшается или как минимум не ухудшается обучение следующей модели; окончательное утверждение о пользе для downstream делается только после отдельной оценки следующей модели.

Открытые вопросы:

1. Насколько далеко baseline финальный \(Z_{12}\) находится от \(\mathcal{N}(0,I)\), и какие каналы/позиции вносят наибольший вклад в отклонение?
2. Улучшает ли Gaussian-moment regularization только финального \(Z_{12}\) обучение следующей модели при сохранении NCM reconstruction?
3. Можно ли дополнительно приблизить residual-векторы \(r_1,\ldots,r_{12}\) к level-appropriate Gaussian distributions без ущерба для финального выхода?
4. Какие уровни допускают Gaussian-регуляризацию, а на каких она конфликтует с их ролью в residual decomposition?
5. Достаточно ли moment matching или нужно полноценное distribution matching / отдельный Gaussianizing Adapter?
6. Сохраняются ли межпозиционные и семантические зависимости, необходимые следующей модели, после Gaussian-регуляризации отдельных векторов?

**Текущий статус:** Stage-2 Gaussian moment regularization реализован в `dev/ncm-stage2-gaussian-output`; Stage-1 continuous-latent moment ablations реализованы отдельно в `dev/ncm-stage1-gaussian-ablation`. Stage 1 формирует геометрию encoder latents до VQ; Stage 2 отдельно формирует финальный кумулятивный выход \(Z_{12}\) и опционально residual-векторы. Stage-2 CPU CI run #75 завершился success. Stage-1 CPU CI run #76 завершился success; GPU training и сравнительное downstream evaluation ещё не проводились. Эмпирическое преимущество Gaussian shaping не установлено.


## 13.29. Согласованный план двух Gaussian-shaping экспериментов NCM-128-D384 (2027-01-01)

### Решение пользователя

Провести **ровно два основных controlled experiment runs**, оба как полное двухстадийное обучение NCM-128-D384. В обоих запусках включается Gaussian moment regularization Stage 2 для фактического финального кумулятивного выхода Z12. Различается только набор Gaussian-компонентов, включённых на Stage 1.

| Run | Stage 1 mean | Stage 1 variance | Stage 1 correlation | Stage 2 final Z12 | Stage 2 residual r_l |
|---|---:|---:|---:|---:|---:|
| **EXP-2: Centering + variance** | ON | ON | OFF | ON | OFF |
| **EXP-3: Decorrelation** | OFF | OFF | ON | ON | OFF |

Точные условия:

- **EXP-2** соответствует ранее определённому Stage-1 experiment 2: положительные --stage1-gaussian-mean-weight и --stage1-gaussian-variance-weight; --stage1-gaussian-correlation-weight 0.0.
- **EXP-3** соответствует ранее определённому Stage-1 experiment 3: --stage1-gaussian-mean-weight 0.0, --stage1-gaussian-variance-weight 0.0; положительный --stage1-gaussian-correlation-weight.
- **В обоих запусках Stage 2:** положительный --gaussian-final-weight для moment matching финального Z12; --gaussian-residual-weight 0.0. Residual regularization L1–L12 намеренно выключена, чтобы текущая серия проверяла одну и ту же Stage-2 цель и не смешивала дополнительный фактор.
- Значение --gaussian-final-weight должно быть одинаковым в EXP-2 и EXP-3. Все остальные параметры, seed, dataset revision/splits, k-means calibration, batch sizes, training steps, optimizer/scheduler и evaluation protocol должны совпадать.
- Общие параметры сохраняются из D384 recipe §13.27: context 128, embed dimension 384, 12 levels, codebook size 4096 per level, batch 16, gradient accumulation 2, Stage 1 15,000 optimizer steps, Stage 2 30,000 optimizer steps, seed 42, AdamW LR 3e-4, k-means calibration 512 batches × 16, at most 8,192 vectors and 10 iterations.
- Ramp-up по умолчанию: 2,000 optimizer steps отдельно в каждой стадии (--stage1-gaussian-ramp-steps 2000, --gaussian-ramp-steps 2000).

### Коэффициенты регуляризации

**Численные lambda пока намеренно не зафиксированы.** До запуска необходимо подобрать малые положительные значения по масштабу соответствующих unweighted moment losses и reconstruction/commitment objectives. Нельзя считать 0.01, 0.1 или иное произвольное число оптимальным без измерения. В частности:

1. Для EXP-2 выбрать и записать два положительных коэффициента Stage-1 mean и variance; не включать correlation.
2. Для EXP-3 выбрать и записать положительный коэффициент Stage-1 correlation; mean и variance выключить.
3. Выбрать один положительный Stage-2 final weight и использовать его без изменения в обоих запусках.
4. Stage-2 residual weight строго равен нулю в этой серии.
5. Если для обоснованного выбора коэффициентов нужны дополнительные gradient-scale diagnostics, их следует выполнить отдельным calibration step; текущая реализация автоматически не подбирает lambda и не должна считаться измеряющей независимые gradient norms всех компонентов.

Каждый run автоматически сохраняет фактические аргументы запуска в config.json, параметры Gaussian shaping — в checkpoint metadata, а train/validation metrics — в stage1/metrics.jsonl и stage2/metrics.jsonl. Использовать разные run directories; не перезаписывать артефакты предыдущих запусков.

### Кодовая база

Оба варианта поддерживаются в ветке dev/ncm-stage1-gaussian-ablation, которая основана на dev/ncm-stage2-gaussian-output и содержит обе реализации Gaussian shaping. Основной entry point: scripts/train_ncm_two_stage.py. Для этой серии не требуется менять код; запускаются две конфигурации одного и того же trainer.

### Получение ветки и подготовка окружения

Сначала убедиться, что нет незакоммиченных изменений, которые могут быть затронуты переключением ветки:

```bash
git status --short --branch
git fetch origin
```

Если локальной ветки ещё нет:

```bash
git switch --track -c dev/ncm-stage1-gaussian-ablation origin/dev/ncm-stage1-gaussian-ablation
```

Если локальная ветка уже существует:

```bash
git switch dev/ncm-stage1-gaussian-ablation
git pull --ff-only origin dev/ncm-stage1-gaussian-ablation
```

Не выполнять переключение при незакоммиченных пользовательских изменениях, пока они не сохранены безопасным способом. После переключения проверить код и подготовленный dataset:

```bash
git rev-parse --short HEAD
git status --short --branch
test -f data/ncm-wikipedia-ru-128/metadata.json
```

Для запусков в каждом новом терминале:

```bash
source .venv/bin/activate
```

### Команда EXP-2 — Stage 1 mean + variance, Stage 2 final Gaussian

Перед запуском задать S1_MEAN_WEIGHT, S1_VARIANCE_WEIGHT и S2_FINAL_WEIGHT как подобранные положительные значения. S1_CORRELATION_WEIGHT для этого прогона фиксирован в нуле.

```bash
source .venv/bin/activate

: "${S1_MEAN_WEIGHT:?Set a positive calibrated Stage-1 mean weight}"
: "${S1_VARIANCE_WEIGHT:?Set a positive calibrated Stage-1 variance weight}"
: "${S2_FINAL_WEIGHT:?Set a positive Stage-2 final-output weight}"

python scripts/train_ncm_two_stage.py \
  --data-dir data/ncm-wikipedia-ru-128 \
  --run-dir runs/ncm-gaussian-exp2-stage1-meanvar-stage2-final \
  --context-length 128 --embed-dim 384 \
  --batch-size 16 --grad-accum-steps 2 --seed 42 \
  --stage1-steps 15000 --stage2-steps 30000 \
  --stage1-gaussian-mean-weight "$S1_MEAN_WEIGHT" \
  --stage1-gaussian-variance-weight "$S1_VARIANCE_WEIGHT" \
  --stage1-gaussian-correlation-weight 0.0 \
  --stage1-gaussian-ramp-steps 2000 \
  --stage1-gaussian-diagnostics \
  --gaussian-final-weight "$S2_FINAL_WEIGHT" \
  --gaussian-residual-weight 0.0 \
  --gaussian-ramp-steps 2000
```

### Команда EXP-3 — Stage 1 decorrelation, Stage 2 final Gaussian

Перед запуском задать S1_CORRELATION_WEIGHT как подобранное положительное значение. Mean и variance на Stage 1 фиксированы в нуле. Использовать **тот же** S2_FINAL_WEIGHT, что и в EXP-2.

```bash
source .venv/bin/activate

: "${S1_CORRELATION_WEIGHT:?Set a positive calibrated Stage-1 correlation weight}"
: "${S2_FINAL_WEIGHT:?Use the same positive Stage-2 final-output weight as EXP-2}"

python scripts/train_ncm_two_stage.py \
  --data-dir data/ncm-wikipedia-ru-128 \
  --run-dir runs/ncm-gaussian-exp3-stage1-correlation-stage2-final \
  --context-length 128 --embed-dim 384 \
  --batch-size 16 --grad-accum-steps 2 --seed 42 \
  --stage1-steps 15000 --stage2-steps 30000 \
  --stage1-gaussian-mean-weight 0.0 \
  --stage1-gaussian-variance-weight 0.0 \
  --stage1-gaussian-correlation-weight "$S1_CORRELATION_WEIGHT" \
  --stage1-gaussian-ramp-steps 2000 \
  --stage1-gaussian-diagnostics \
  --gaussian-final-weight "$S2_FINAL_WEIGHT" \
  --gaussian-residual-weight 0.0 \
  --gaussian-ramp-steps 2000
```

The two commands intentionally use the same Stage-2 Gaussian objective and training recipe. The different Stage-1 checkpoints then initialize their respective Stage-2 runs through the trainer's normal strict weight-transfer and sequential residual k-means calibration path.

### Полная оценка результатов после каждого запуска

После завершения каждого обучения запускать evaluation на полном validation split. Ниже для EXP-2; для EXP-3 заменить имя run directory на ncm-gaussian-exp3-stage1-correlation-stage2-final.

```bash
source .venv/bin/activate

RUN_DIR=runs/ncm-gaussian-exp2-stage1-meanvar-stage2-final
CHECKPOINT="$RUN_DIR/stage2/checkpoints/best.pt"

python scripts/evaluate_ncm_reconstruction.py \
  --checkpoint "$CHECKPOINT" \
  --data-dir data/ncm-wikipedia-ru-128 \
  --split validation --max-batches 0 \
  --batch-size 16 --device cuda --amp bf16 \
  --output "$RUN_DIR/reconstruction-validation.json"

python scripts/evaluate_ncm_articles.py \
  --checkpoint "$CHECKPOINT" \
  --data-dir data/ncm-wikipedia-ru-128 \
  --split validation --max-articles 0 \
  --levels 12 --batch-size 16 --device cuda --amp bf16 \
  --output "$RUN_DIR/articles-validation.json"
```

Повторить evaluation с RUN_DIR=runs/ncm-gaussian-exp3-stage1-correlation-stage2-final. Если CUDA-устройство не поддерживает BF16, использовать --amp none. Не сравнивать quick validation на 32 batches с полным validation stream: финальные выводы делать по одинаковому полному split и article stream.

### Что сравнивать

- Stage 1: validation CE, token accuracy, exact-sequence accuracy, val_gaussian_latents_* (mean, variance, correlation и count), train reconstruction/Gaussian component losses и фактический ramp factor.
- Stage 2: final L12 CE/token accuracy/sequence accuracy, mean prefix accuracy/CE, val_gaussian_final_* diagnostics для Z12, commitment loss, codebook utilization/perplexity и k-means distortion.
- Обе стадии: examples seen, valid tokens seen, optimizer steps, wall-clock/compute (если фиксируется), идентичность dataset metadata, tokenizer, seed и одинаковые validation files.
- Итоговая проверка: оба полных chunk-level и article-level evaluation outputs. Сохранить исходные best.pt, latest.pt, config.json, metrics.jsonl и evaluation JSON для обоих вариантов.

**Статус:** решение о двух конфигурациях зафиксировано; код уже содержит необходимые Stage-1 и Stage-2 флаги. Численные lambda остаются открытыми до калибровки. GPU-запуски этих двух конфигураций ещё не выполнены, поэтому сравнительный результат пока отсутствует.


## 13.30. Первые результаты двухстадийного Gaussian NCM — EXP-2 (2027-01-01)

### Статус запуска и источники

**EXP-2 (Stage 1 centering + variance; Stage 2 final Z12 Gaussian regularization) выполнен на всех запланированных optimizer steps.**

- Run directory по протоколу: `runs/ncm-gaussian-exp2-stage1-meanvar-stage2-final`.
- Stage 1: 15,000 / 15,000 шагов, фаза `continuous`.
- Stage 2: 30,000 / 30,000 шагов, фаза `quantized`.
- Validation в обоих логах: 60,154 токена и 512 последовательностей.
- Переданные пользователем логи: `metrics(20270101-010732).jsonl` (Stage 1, 616 записей) и `metrics(20270101-010736).jsonl` (Stage 2, 1,231 записей).
- Сводные результаты ниже внесены в этот канонический документ. Сами JSONL, checkpoint-файлы и прочие run artifacts не добавлялись в Git; их следует сохранять в соответствующих локальных run directories.

### Фактические коэффициенты и objective

Разложение train loss в логах согласуется со следующей фактически использованной конфигурацией:

| Компонент | Вес |
|---|---:|
| Stage 1 mean | 0.05 |
| Stage 1 variance | 0.05 |
| Stage 1 correlation | 0.0 |
| Stage 2 final cumulative output Z12 | 0.1 |
| Stage 2 residual vectors | 0.0 |

Ramp-up завершён к концу каждой стадии (`gaussian_ramp_factor = 1.0`). На Stage 1 correlation-компонент присутствует в диагностическом логе, но выключен из objective. На Stage 2 residual Gaussian loss остаётся нулевым; регуляризуется только финальный Z12.

### Stage 1 — continuous autoencoder

Validation на последнем шаге 15,000:

| Метрика | Значение |
|---|---:|
| Validation CE | 0.0000012957 |
| Token accuracy | 100.00% |
| Exact-sequence accuracy | 100.00% (512 / 512) |
| Latent mean RMS | 0.0084623 |
| Средняя latent variance | 1.0223491 |
| Mean moment component | 0.00007161 |
| Variance moment component | 0.00056101 |
| Correlation diagnostic (не включён в loss) | 0.00299770 |
| Суммарный диагностический moment loss | 0.00363032 |

За Stage 1 обработано 480,000 примеров и 56,948,556 valid tokens. По validation-метрикам Stage 1 достигает практически идеальной реконструкции на данном split; среднее латентов близко к нулю, средняя дисперсия — к target variance 1.

### Stage 2 — quantized NCM

Сравнение последнего validation и лучшего наблюдавшегося validation-checkpoint среди записанных проверок:

| Метрика | Step 29,000 (лучшее наблюдаемое) | Step 30,000 (последняя проверка) |
|---|---:|---:|
| Final L12 CE | **0.0669232** | 0.0695989 |
| Final L12 token accuracy | **98.5637%** | 98.5205% |
| Final L12 exact-sequence accuracy | **25.1953%** (129 / 512) | 20.3125% (104 / 512) |
| Mean prefix CE | 3.7906694 | **3.7765222** |
| Mean prefix token accuracy | 42.2510% | **42.2819%** |

Step 29,000 — лучший из validation steps, записанных с интервалом 1,000 шагов, по final CE и final exact-sequence accuracy. Это характеристика метрик в логе; фактическое наличие сохранённого checkpoint для этого шага необходимо подтвердить по локальным artifacts. Не следует автоматически считать, что он сохранён как `best.pt`.

Gaussian diagnostics на последней проверке (step 30,000):

| Метрика Z12 | Значение |
|---|---:|
| Mean RMS | 0.0328819 |
| Mean component | 0.00108122 |
| Средняя variance | 0.9536071 (target 1.0) |
| Variance component | 0.00347568 |
| Correlation component | 0.00396728 |
| Суммарный moment loss | 0.00852417 |

За Stage 2 обработано 960,000 примеров и 113,884,437 valid tokens.

### Codebook diagnostics на последней validation-проверке

Размер каждого codebook — 4,096 entries. Число использованных entries и доля utilization по уровням:

| Уровень | Used entries | Utilization |
|---:|---:|---:|
| L1 | 238 | 5.81% |
| L2 | 294 | 7.18% |
| L3 | 476 | 11.62% |
| L4 | 798 | 19.48% |
| L5 | 1,475 | 36.01% |
| L6 | 1,902 | 46.44% |
| L7 | 2,162 | 52.78% |
| L8 | 2,388 | 58.30% |
| L9 | 1,946 | 47.51% |
| L10 | 1,927 | 47.05% |
| L11 | 1,877 | 45.83% |
| L12 | 2,952 | 72.07% |

Использование кодбуков неоднородно между уровнями. Эти значения являются диагностикой, а не самостоятельной целевой метрикой; codebook utilization не доказывает ни качество реконструкции, ни Gaussianity распределения.

### Промежуточный вывод и незавершённые проверки

1. Stage 1 достиг 100% token и exact-sequence accuracy на данном validation split.
2. Stage 2 достиг 98.52% final token accuracy на последнем шаге; exact-sequence accuracy составила 20.31%. Лучшие наблюдавшиеся final CE и exact-sequence accuracy были на step 29,000.
3. На Stage 2 средняя variance финального Z12 приблизилась к 1.0, а mean RMS составил 0.0329. Это подтверждает улучшение контролируемых моментов относительно начала обучения, но **не доказывает, что полное эмпирическое распределение стало Gaussian**.
4. Эти два лога сами по себе не доказывают преимущество над baseline без Gaussian regularization и не дают downstream-оценки.

**Остаётся выполнить:** полные `evaluate_ncm_reconstruction.py` и `evaluate_ncm_articles.py` оценки на validation split для выбранного checkpoint; проверить локальное наличие checkpoint на step 29,000 и сравнить его с финальным checkpoint. Результаты этих evaluation-команд пока не представлены в приложенных JSONL и не считаются выполненными.

### Обязательное продолжение фиксации — EXP-3

**Результаты EXP-3 добавлены в §13.31 на основании предоставленных пользователем Stage-1 и Stage-2 JSONL.**

При фиксации EXP-3:
- записать фактические веса, run/config metadata, число шагов, token exposure и validation sample;
- внести Stage 1 validation CE/token/exact-sequence accuracy и Gaussian diagnostics;
- внести Stage 2 final L12 CE/token/exact-sequence accuracy, prefix metrics и Z12 moment diagnostics;
- добавить per-level codebook utilization/perplexity;
- зафиксировать полные chunk-level и article-level evaluation outputs, когда они будут доступны;
- обновить сравнительную таблицу EXP-2 vs EXP-3 и сформулировать вывод только после проверки одинаковости dataset revision/splits, seed, training recipe и evaluation protocol.

До получения EXP-3 не объявлять победителя между двумя вариантами и не менять задним числом зафиксированные метрики EXP-2.


## 13.31. Результаты NCM Gaussian EXP-3 — Stage 1 decorrelation + Stage 2 final Z12 (2027-01-01)

### Источники и воспроизводимость

Пользователь предоставил два training journal:
- Stage 1 continuous: `metrics(20270101-015700).jsonl`, 616 записей.
- Stage 2 quantized: `metrics(20270101-015704).jsonl`, 1 231 запись.

Run directory: `runs/ncm-gaussian-exp3-stage1-correlation-stage2-final/`.

Фактические журналы содержат:
- Stage 1: 15 000 / 15 000 optimizer steps, 480 000 examples seen, 56 948 556 valid training tokens.
- Stage 2: 30 000 / 30 000 optimizer steps, 960 000 examples seen, 113 884 437 valid training tokens.
- Validation на каждом записанном validation event: 512 sequences и 60 154 valid tokens.
- Конфигурация модели соответствует плану NCM-128-D384: context 128, embed dimension 384, 12 уровней и codebook size 4096.

Разложение train loss согласуется с предусмотренной конфигурацией EXP-3: Stage-1 decorrelation weight 0.05 при выключенных mean/variance objective; Stage-2 final Z12 weight 0.1 при residual weight 0.0. В частности, на последнем Stage-1 train event raw correlation component 0.00248618 даёт train Gaussian loss 0.00012431 при коэффициенте 0.05. В Stage 2 на последнем train event contribution final Gaussian loss согласуется с коэффициентом 0.1. Числа lambda следует окончательно сверить с локальным `config.json`, который не входил в переданные файлы; здесь записана проверка по loss decomposition, а не содержимое config.json.

### Stage 1 — continuous validation

На step 15 000:
| Метрика | EXP-3 |
|---|---:|
| Validation CE | 0.00000133331 |
| Token accuracy | 100.00% |
| Exact-sequence accuracy | 100.00% (512/512) |
| Latent mean RMS | 0.0852600 |
| Средняя latent variance | 1.01650385 |
| Mean component diagnostic | 0.00726927 |
| Variance component diagnostic | 0.00699391 |
| Correlation component diagnostic | 0.00256578 |
| Суммарный диагностический moment loss | 0.01682895 |

Mean и variance diagnostics вычисляются и записываются, хотя в EXP-3 эти компоненты не являются активными Stage-1 loss terms. По сравнению с EXP-2 Stage 1 сохраняет практически идеальную реконструкцию, но latent mean RMS заметно выше; это ожидаемо при decorrelation-only objective и не означает ошибку реализации.

### Stage 2 — best observed validation и last validation

Лучший по final L12 CE среди 30 validation snapshots — step 27 000. На нём также наблюдается максимальная exact-sequence accuracy среди поздних точек training journal.

| Метрика | Step 27 000 (best CE) | Step 30 000 (last) |
|---|---:|---:|
| Final L12 CE ↓ | **0.06583470** | 0.06626611 |
| Final L12 token accuracy ↑ | 98.56535% | 98.56701% |
| Final L12 exact-sequence accuracy ↑ | **24.21875% (124/512)** | 22.46094% (115/512) |
| Mean prefix CE ↓ | 3.78386282 | **3.76976380** |
| Mean prefix token accuracy ↑ | 42.13643% | **42.29921%** |
| Z12 mean RMS | 0.03299603 | 0.03110696 |
| Z12 average variance | 0.95557313 | 0.94943726 |
| Z12 variance component | 0.00331020 | 0.00416677 |
| Z12 correlation component | 0.00408472 | 0.00386643 |
| Z12 total moment loss | 0.00848366 | 0.00900085 |

На best-CE validation sample (60 154 tokens) token accuracy соответствует приблизительно 863 ошибочным токенам. Это оценка числа ошибок, округлённая из агрегированной accuracy.

### Stage 2 — per-level reconstruction на step 27 000

Все показатели ниже рассчитаны на одном validation subset: 512 sequences / 60 154 valid tokens. Ошибки по каждому уровню — округление `(1 - token_accuracy) × 60 154`.

| Уровень | CE ↓ | Token accuracy ↑ | Ошибок, примерно | Sequence accuracy |
|---:|---:|---:|---:|---:|
| L1 | 7.954247 | 4.3588% | 57 532 | 0.0000% |
| L2 | 7.187654 | 7.2913% | 55 768 | 0.0000% |
| L3 | 6.620302 | 11.7266% | 53 100 | 0.0000% |
| L4 | 5.818897 | 17.9074% | 49 382 | 0.0000% |
| L5 | 4.829330 | 25.4081% | 44 870 | 0.0000% |
| L6 | 3.958429 | 31.0536% | 41 474 | 0.1953% |
| L7 | 3.185728 | 38.9467% | 36 726 | 0.1953% |
| L8 | 2.212774 | 55.7303% | 26 630 | 0.1953% |
| L9 | 1.625425 | 63.5220% | 21 943 | 0.1953% |
| L10 | 1.151817 | 71.8639% | 16 925 | 0.1953% |
| L11 | 0.795916 | 79.2632% | 12 474 | 0.3906% |
| L12 | 0.065835 | 98.5653% | 863 | 24.2188% |

### Codebook diagnostics — best step 27 000

Размер каждого codebook — 4096 entries. Validation subset — тот же набор из 512 sequences.

| Уровень | Used entries | Utilization | Perplexity | Effective utilization |
|---:|---:|---:|---:|---:|
| L1 | 205 | 5.0049% | 115.48 | 2.8193% |
| L2 | 260 | 6.3477% | 62.48 | 1.5253% |
| L3 | 446 | 10.8887% | 152.41 | 3.7210% |
| L4 | 753 | 18.3838% | 337.46 | 8.2388% |
| L5 | 1 498 | 36.5723% | 710.33 | 17.3421% |
| L6 | 1 896 | 46.2891% | 657.14 | 16.0434% |
| L7 | 2 148 | 52.4414% | 614.48 | 15.0020% |
| L8 | 2 480 | 60.5469% | 762.14 | 18.6069% |
| L9 | 1 910 | 46.6309% | 350.25 | 8.5510% |
| L10 | 1 974 | 48.1934% | 370.97 | 9.0569% |
| L11 | 1 944 | 47.4609% | 417.55 | 10.1941% |
| L12 | 2 993 | 73.0713% | 708.50 | 17.2973% |

### Сравнение трёх основных двухстадийных экспериментов

Доступные сопоставимые агрегированные результаты:

| Эксперимент | Stage-1 val CE | Stage-2 L12 CE | L12 token accuracy | Exact-sequence accuracy | Mean prefix CE |
|---|---:|---:|---:|---:|---:|
| Two-stage baseline, без Gaussian | 0.000001321 | **0.065086** | не сохранена в сводке | 22.07% | 3.79129 |
| EXP-2: Stage-1 mean + variance, Stage-2 final Gaussian | 0.0000012957 | 0.0669232 (step 29k) | 98.5637% | **25.1953%** | 3.7906694 |
| EXP-3: Stage-1 decorrelation, Stage-2 final Gaussian | 0.00000133331 | 0.06583470 (step 27k) | 98.56535% | 24.21875% | **3.7838628** |

Для EXP-2 также сохранена последняя точка step 30 000: L12 CE 0.0695989, token accuracy 98.5205%, exact-sequence accuracy 20.3125%, mean prefix CE 3.7765222. Для EXP-3 последняя точка — значения в таблице предыдущего подраздела. Сравнение best checkpoints использует минимальный записанный validation CE для каждого запуска, но соответствующие steps различаются (baseline step не указан в сводке, EXP-2 29k, EXP-3 27k).

Предварительное наблюдение: EXP-3 улучшает mean prefix CE относительно baseline и EXP-2 в их best-CE точках; EXP-2 имеет наивысшую записанную exact-sequence accuracy; baseline имеет наименьший записанный L12 CE. Это разные критерии и не дают единственного победителя.

### Сравнение codebook utilization EXP-2 vs EXP-3 на step 30 000

EXP-2 values взяты из §13.30; EXP-3 — из последнего validation event в предоставленном JSONL. Сопоставление на одинаковой validation sample и одинаковом шаге.

| Уровень | EXP-2 used | EXP-2 utilization | EXP-3 used | EXP-3 utilization |
|---:|---:|---:|---:|---:|
| L1 | 238 | 5.81% | 205 | 5.0049% |
| L2 | 294 | 7.18% | 276 | 6.7383% |
| L3 | 476 | 11.62% | 469 | 11.4502% |
| L4 | 798 | 19.48% | 769 | 18.7744% |
| L5 | 1 475 | 36.01% | 1 502 | 36.6699% |
| L6 | 1 902 | 46.44% | 1 915 | 46.7529% |
| L7 | 2 162 | 52.78% | 2 178 | 53.1738% |
| L8 | 2 388 | 58.30% | 2 424 | 59.1797% |
| L9 | 1 946 | 47.51% | 1 873 | 45.7275% |
| L10 | 1 927 | 47.05% | 1 972 | 48.1445% |
| L11 | 1 877 | 45.83% | 1 912 | 46.6797% |
| L12 | 2 952 | 72.07% | 2 968 | 72.4609% |

EXP-3 perplexity на step 30 000: L1–L12 = 133.90, 68.77, 157.20, 340.01, 704.60, 665.95, 612.04, 745.81, 340.63, 363.55, 389.99, 692.80. EXP-2 per-level perplexity и baseline per-level codebook diagnostics в сохранённой сводке отсутствуют. Utilization — диагностическая метрика, а не самостоятельный критерий качества.

### Ограничения сравнения и необходимые продолжения

1. Для baseline без Gaussian в текущей документации есть только агрегированные Stage-2 показатели; per-level CE/accuracy и per-level codebook assignments отсутствуют.
2. Для EXP-2 имеются агрегаты Stage-1/Stage-2 и per-level codebook used/utilization, но исходный JSONL не был повторно приложен к этому сравнению; per-level CE/accuracy и perplexity в сводке отсутствуют.
3. Поэтому не строить и не публиковать фиктивные трёхсерийные per-level curves. Полное сравнение L1–L12 для всех трёх запусков требует исходных Stage-2 journals baseline и EXP-2.
4. Полная chunk-level validation на 3 654 sequences и article-level evaluation для EXP-2/EXP-3 ещё не представлены; текущие результаты относятся к subset из 512 sequences / 60 154 tokens.
5. Эти логи не доказывают, что эмпирическое распределение стало полноценным Gaussian, и не показывают downstream benefit для следующей модели.
6. Для полного закрытия сравнения запросить/сохранить исходные Stage-2 JSONL baseline и EXP-2, локальные config.json всех run directories, затем выполнить одинаковые full chunk-level и article-level evaluations.

**Итог:** EXP-3 обучен на полном запланированном бюджете. Результаты per-level reconstruction и codebook diagnostics внесены в этот раздел. До получения отсутствующих baseline/EXP-2 журналов выводы по каждому из 12 уровней для всех трёх двухстадийных экспериментов остаются неполными.


## 13.32. Сравнение one-stage NCM-128-D384 с двухстадийными Gaussian runs (2027-01-01)

### Назначение сравнения

Добавлен четвёртый вариант: исходный **one-stage NCM-128-D384**, который обучался сразу с residual VQ без отдельной continuous Stage 1. Это позволяет отдельно оценить:
1. эффект перехода от one-stage к двухстадийному continuous-to-VQ recipe;
2. эффект разных Stage-1 Gaussian shaping objectives внутри двухстадийной схемы.

Нельзя приписывать разницу one-stage vs two-stage только Gaussian regularization: здесь одновременно меняются training procedure и общее количество optimizer steps / compute.

### Четыре сравниваемых варианта

| ID | Вариант | Training procedure | Gaussian objective |
|---|---|---|---|
| A | One-stage D384 | Сразу quantized NCM, 30k steps | Нет |
| B | Two-stage baseline | Continuous 15k + quantized 30k | Нет |
| C | EXP-2 | Continuous 15k + quantized 30k | Stage 1 mean + variance; Stage 2 final Z12 |
| D | EXP-3 | Continuous 15k + quantized 30k | Stage 1 decorrelation; Stage 2 final Z12 |

Вариант A взят из §13.26: run `runs/ncm-russian-tokenizer-128-d384-learned-l1-prefixce1-batch16-30k/`. Его финальный validation — 512 sequences / 60 154 valid tokens, step 30 000. Вариант B — предварительный двухстадийный baseline из §13.28. Варианты C и D — EXP-2 (§13.30) и EXP-3 (§13.31).

### Сводные метрики — лучший доступный validation snapshot

| Метрика | A: one-stage D384 | B: two-stage no Gaussian | C: EXP-2 | D: EXP-3 |
|---|---:|---:|---:|---:|
| Stage 1 validation CE | — | 0.000001321 | 0.0000012957 | 0.00000133331 |
| Stage 2 L12 CE ↓ | 0.06875104 (30k) | **0.065086** (step не указан) | 0.0669232 (29k) | 0.06583470 (27k) |
| L12 token accuracy ↑ | 98.50883% | нет значения в сводке | 98.5637% | **98.56535%** |
| L12 token errors, approx. ↓ | 897 | нет значения | 864 | **863** |
| Exact-sequence accuracy ↑ | 24.60938% (126/512) | 22.07% (около 113/512) | **25.1953% (129/512)** | 24.21875% (124/512) |
| Mean prefix CE ↓ | **3.75714250** | 3.79129 | 3.7906694 | 3.78386282 |

Все validation metrics в этой таблице относятся к одной записанной подвыборке 512 sequences / 60 154 valid tokens, насколько подтверждено имеющимися записями. Лучшие snapshots получены на разных шагах, а step для варианта B в исходной сводке не сохранён. Это best-reported comparison, а не строгий synchronized-step benchmark.

Количество token errors для A, C и D пересчитано из опубликованной token accuracy и 60 154 tokens; это округлённые оценки. Для B token accuracy в сохранённой сводке отсутствует, поэтому число ошибок не выводится.

### Победители по отдельным параметрам

| Параметр | Лидер среди доступных результатов | Значение | Ограничение |
|---|---|---:|---|
| Final L12 CE ↓ | B: two-stage без Gaussian | 0.065086 | Step не указан; baseline accuracy отсутствует |
| L12 token accuracy ↑ | D: EXP-3 | 98.56535% | Преимущество над EXP-2 — всего 0.00165 п.п. (примерно 1 token) |
| Меньше L12 token errors | D: EXP-3 | около 863 | Расчёт из округлённой accuracy |
| Exact-sequence accuracy ↑ | C: EXP-2 | 25.1953% | 129/512 |
| Mean prefix CE ↓ | A: one-stage D384 | 3.75714250 | Mean over 12 levels; не заменяет финальную метрику |
| Stage-1 latent centering | C: EXP-2 | Mean RMS 0.0084623 | У one-stage нет continuous Stage 1 |
| Stage-1 decorrelation diagnostic | D: EXP-3 | 0.00256578 | Сравнивается diagnostic component, не downstream utility |
| Stage-2 final total moment loss ↓ | C: EXP-2 | 0.00852417 (step 30k) | У EXP-3 0.00900085 на step 30k; для A/B diagnostics нет |
| Codebook utilization L1 ↑ | C: EXP-2 | 5.81% | Только максимум числа used entries, не доказательство лучшего tokenizer |
| Codebook utilization L12 ↑ | A: one-stage D384 | 74.39% | У EXP-3 72.46%, EXP-2 72.07%; выше utilization не обязательно лучше |
| Codebook perplexity L1 ↑ | D: EXP-3 | 133.90 | У EXP-2 perplexity отсутствует |
| Codebook perplexity L12 ↑ | A: one-stage D384 | 757.89 | У EXP-2 perplexity отсутствует |

Для Stage-1 decorrelation leader используется меньшая off-diagonal correlation component: EXP-3 0.00256578 против EXP-2 0.00299770. Для Stage-1 variance component, напротив, EXP-2 ниже: 0.00056101 против EXP-3 0.00699391. Для Stage-2 финального Z12 EXP-2 имеет меньший total moment loss, variance component и variance closer to 1; EXP-3 имеет немного меньшие mean RMS и correlation component. Следовательно, Gaussian moment diagnostics не дают одного победителя по всем свойствам.

### Per-level CE: one-stage D384 vs EXP-3

| Level | A: one-stage D384 CE ↓ | D: EXP-3 CE ↓ (27k) | Лидер по известным значениям |
|---:|---:|---:|---|
| L1 | **7.93882** | 7.954247 | A |
| L2 | **7.14864** | 7.187654 | A |
| L3 | **6.59665** | 6.620302 | A |
| L4 | **5.80286** | 5.818897 | A |
| L5 | **4.78894** | 4.829330 | A |
| L6 | **3.91332** | 3.958429 | A |
| L7 | **3.14049** | 3.185728 | A |
| L8 | **2.18706** | 2.212774 | A |
| L9 | **1.59603** | 1.625425 | A |
| L10 | **1.12228** | 1.151817 | A |
| L11 | **0.78186** | 0.795916 | A |
| L12 | 0.06875104 | **0.06583470** | D |

Таким образом, среди этих двух опубликованных per-level series one-stage D384 имеет ниже CE на L1–L11, а EXP-3 — на L12. Это не является полным четырёхсторонним per-level comparison: для B и C per-level CE в доступной сводке отсутствует.

### Codebook comparison: значения, которые доступны

| Level | A: one-stage D384 used / util. | C: EXP-2 used / util. (30k) | D: EXP-3 used / util. (30k) |
|---:|---:|---:|---:|
| L1 | 200 / 4.88% | **238 / 5.81%** | 205 / 5.0049% |
| L12 | **3 047 / 74.39%** | 2 952 / 72.07% | 2 968 / 72.4609% |

Для one-stage D384 в §13.26 также сохранены perplexity: L1 102.41, L12 757.89. Для EXP-3 на step 30 000: L1 133.90, L12 692.80. EXP-2 per-level perplexity в сводке отсутствует. Для двухстадийного baseline B codebook diagnostics не сохранены.

Не интерпретировать максимальное utilization/perplexity как универсальную победу. Это описание распределения assignment frequencies на validation subset, а не прямая мера количества полезной информации или качества восстановления.

### Интерпретация: что добавило two-stage training

Сравнение A vs B показывает:
- Two-stage baseline имеет лучший записанный L12 CE: 0.065086 против 0.06875104 у one-stage D384.
- При этом one-stage D384 имеет более высокий mean-prefix quality: 3.75714 против 3.79129.
- Exact-sequence accuracy у one-stage D384 выше: 24.60938% против 22.07% у двухстадийного baseline.

Значит, двухстадийный переход сам по себе не даёт однозначного улучшения: final token CE становится лучше, а exact-sequence и средняя prefix reconstruction — хуже. Кроме того, two-stage runs включают дополнительную Stage 1 с 15k шагами; их общий compute/exposure больше, поэтому нельзя считать это matched-compute comparison.

Сравнение A vs C/D смешивает эффект two-stage procedure с эффектом Gaussian shaping. Для отделения этих факторов наиболее информативны B vs C и B vs D, но для полного анализа нужны одинаковые checkpoint selection rules, синхронизированные evaluation steps и полный validation.

### Ограничения и дальнейшие действия

1. Per-level CE/accuracy для варианта B (two-stage baseline) и per-level CE/accuracy для EXP-2 в доступной сводке отсутствуют.
2. Полная 12-level codebook table для one-stage D384 отсутствует: доступны endpoints L1 и L12; для EXP-2/EXP-3 utilization есть по всем уровням, но EXP-2 perplexity отсутствует.
3. Per-level token accuracy для one-stage D384 не включена в опубликованную таблицу точными значениями; доступно только сравнительное текстовое резюме относительно D256.
4. Article-level evaluation из §13.26 имеется для one-stage D384, но не предоставлена для EXP-2/EXP-3. Не объявлять победителя по article-level quality среди всех четырёх вариантов.
5. Все краткие chunk-level сравнения относятся к subset из 512 sequences / 60 154 tokens; полный split содержит 3 654 sequences. Нужна единая full validation для четырёх выбранных checkpoints.
6. Различия best CE могут отражать разные global steps и правила выбора checkpoint; для окончательного сравнения следует сохранить все four configs/checkpoint metadata и оценить их одним evaluator на одном full split.

**Итог по текущим данным:** one-stage D384 лидирует по mean prefix CE и по опубликованным per-level CE на L1–L11; two-stage baseline лидирует по записанному final L12 CE; EXP-2 лидирует по exact-sequence accuracy и Stage-2 total moment loss; EXP-3 лидирует по минимально лучшей точечной token error rate и Stage-1 decorrelation diagnostic. Эти лидеры относятся к разным критериям и не дают единственного общего победителя.


## 13.33. EXP-2: диагностика аномального L1 и роли ResidualPhi (2027-01-01)

### Назначение и статус

В этом разделе собраны все предоставленные пользователем результаты диагностики проблемы аномально большого L1 residual/codebook в запуске EXP-2:

- Run: `runs/ncm-gaussian-exp2-stage1-meanvar-stage2-final`.
- Кодовая ветка эксперимента: `dev/ncm-stage1-gaussian-ablation`.
- Проверенный commit кодовой ветки: `82af706e39085c43fccdb79c9fc1de5cb27e3082`.
- Checkpoints: `best.pt` на global step 29 000 и `latest.pt` на global step 30 000.
- Full validation: 6 771 sequences, 802 310 valid tokens, 424 batches, batch size 16.
- Dataset: `data/ncm-wikipedia-ru-128`.
- Evaluation: CUDA, BF16 autocast.
- Исследуемая конфигурация: context 128, embed dimension 384, уровни (1, 8, 16, 24, 32, 40, 52, 64, 76, 92, 108, 128), codebook size 4 096 на каждом уровне, learned L1 sampling и cascade включены, cascade base 4, ResidualPhi ratio 0.5.

**Код и checkpoints не изменялись.** Все дополнительные проверки ниже были inference-only диагностическими вычислениями. Они не запускали optimizer, не обновляли EMA и не записывали изменения в checkpoint.

### 13.33.1. Устройство L1-пути в текущей реализации

При hierarchy L1=1 и context=128 learned L1 cascade факторизует stride 128 на четыре стадии:

`128 -> 32 -> 8 -> 2 -> 1`.

Каждая downsampling-стадия — обучаемый `Conv1d(384, 384)` с kernel size и stride, равными соответствующему фактору. Инициализация является average-pooling-подобной: диагональные kernel weights равны `1/stride`, остальные веса и bias равны нулю. После инициализации параметры обучаются совместно с остальными параметрами quantizer.

L1 использует специальный learned upsampling cascade из четырёх `ConvTranspose1d` стадий. Для L2–L12 используется обычный area downsampling и linear upsampling. Таким образом, аномалия L1 локализуется в отдельном learned path, которого нет у остальных уровней.

L1 contribution после upsampling проходит через `ResidualPhi`:

`Phi(x) = (1 - ratio) * x + ratio * Conv1d(x)`.

В EXP-2 `ratio = 0.5`. Реализация: `cdlm/ncm_tokenizer/quantizer.py`, функции `_make_learned_l1_downsample`, `_make_learned_l1_upsample`, класс `ResidualPhi` и методы `_downsample` / `_level_contribution`.

### 13.33.2. Full-validation reconstruction: исходные checkpoints

Оба checkpoint оценены одним evaluator на полном validation split. Это исходная, неизменённая модель с настоящим learned L1 ResidualPhi.

| Level | BEST CE | BEST token acc. | BEST sequence acc. | LATEST CE | LATEST token acc. | LATEST sequence acc. |
|---:|---:|---:|---:|---:|---:|---:|
| L1 | 7.956155 | 4.1793% | 0.0000% | 7.941565 | 4.2178% | 0.0000% |
| L2 | 7.284832 | 6.6687% | 0.0443% | 7.239752 | 6.7956% | 0.0295% |
| L3 | 6.708702 | 11.3752% | 0.2068% | 6.662181 | 11.5774% | 0.1772% |
| L4 | 5.911431 | 17.4826% | 0.2215% | 5.887648 | 17.5288% | 0.2363% |
| L5 | 4.923823 | 25.0915% | 0.2511% | 4.907482 | 25.1458% | 0.2511% |
| L6 | 4.093726 | 30.7956% | 0.2806% | 4.062526 | 30.9404% | 0.2806% |
| L7 | 3.304369 | 38.7507% | 0.3101% | 3.273325 | 39.0689% | 0.3545% |
| L8 | 2.282500 | 55.6983% | 0.3545% | 2.285584 | 55.8886% | 0.3988% |
| L9 | 1.682414 | 63.8365% | 0.4135% | 1.678031 | 64.1336% | 0.4726% |
| L10 | 1.180448 | 72.2344% | 0.5169% | 1.170053 | 72.5797% | 0.5908% |
| L11 | 0.818672 | 79.5061% | 0.6941% | 0.813258 | 79.7183% | 0.6794% |
| L12 | 0.075906 | 98.4095% | 21.2229% | 0.074997 | 98.4042% | 20.5140% |

| Aggregate metric | BEST, step 29k | LATEST, step 30k |
|---|---:|---:|
| Validation tokens | 802 310 | 802 310 |
| Evaluation sequences | 6 771 | 6 771 |
| Final L12 CE | 0.07590596 | 0.07499731 |
| Final L12 token accuracy | 98.4095% | 98.4042% |
| Final L12 exact-sequence accuracy | 21.2229% | 20.5140% |
| Mean prefix CE | 3.85191450 | 3.83303358 |

The L1 CE is high and L1 exact-sequence accuracy is zero, but L1 is not mathematically absent: its learned, strongly transformed contribution affects the later cumulative prefixes. The inference interventions in §§13.33.7–13.33.8 show that later reconstruction is sensitive to the learned L1 transform even though the L1 contribution RMS is small.

### 13.33.3. Per-level residual-flow diagnostics

The user ran `scripts/diagnose_ncm_residual_flow.py` on all 6 771 validation sequences for both checkpoints, with 8 192 rank samples. The script measures residual inputs and the changes contributed by each level.

**BEST — step 29 000**

| Level | Input residual RMS | Residual after level RMS | Delta RMS | cos(R,d) | |d|/|R| | Energy gain | Codebook PPL | Used |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| L1 | 256557.2396 | 1.0359 | 0.0881 | 0.0438 | 0.0851 | 0.0002 | 239.7098 | 578 |
| L2 | 0.2995 | 1.0358 | 0.0758 | 0.1180 | 0.0731 | 0.0119 | 78.4171 | 958 |
| L3 | 0.3864 | 1.0296 | 0.0876 | 0.1359 | 0.0851 | 0.0159 | 175.5165 | 1570 |
| L4 | 0.4253 | 1.0214 | 0.1251 | 0.1645 | 0.1225 | 0.0253 | 369.0566 | 2225 |
| L5 | 0.4997 | 1.0084 | 0.1837 | 0.2058 | 0.1821 | 0.0418 | 785.5188 | 3000 |
| L6 | 0.4643 | 0.9871 | 0.2069 | 0.2043 | 0.2096 | 0.0417 | 791.9322 | 3400 |
| L7 | 0.4877 | 0.9663 | 0.2266 | 0.2270 | 0.2345 | 0.0515 | 712.8106 | 3746 |
| L8 | 0.6261 | 0.9411 | 0.2702 | 0.3219 | 0.2872 | 0.1024 | 798.2679 | 3953 |
| L9 | 0.5051 | 0.8916 | 0.2076 | 0.2427 | 0.2329 | 0.0588 | 378.0787 | 3740 |
| L10 | 0.5037 | 0.8650 | 0.2007 | 0.2509 | 0.2320 | 0.0626 | 418.3841 | 3776 |
| L11 | 0.5006 | 0.8375 | 0.1826 | 0.2368 | 0.2180 | 0.0557 | 410.6452 | 3658 |
| L12 | 0.8138 | 0.8138 | 0.5486 | 0.5649 | 0.6741 | 0.3071 | 740.9265 | 4068 |

**LATEST — step 30 000**

| Level | Input residual RMS | Residual after level RMS | Delta RMS | cos(R,d) | |d|/|R| | Energy gain | Codebook PPL | Used |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| L1 | 320741.1014 | 1.0359 | 0.0853 | 0.0472 | 0.0823 | 0.0010 | 246.3102 | 629 |
| L2 | 0.3000 | 1.0354 | 0.0757 | 0.1198 | 0.0731 | 0.0122 | 82.9883 | 1003 |
| L3 | 0.3866 | 1.0291 | 0.0872 | 0.1372 | 0.0848 | 0.0161 | 177.2871 | 1601 |
| L4 | 0.4253 | 1.0208 | 0.1251 | 0.1655 | 0.1226 | 0.0255 | 375.4518 | 2220 |
| L5 | 0.4994 | 1.0077 | 0.1831 | 0.2059 | 0.1817 | 0.0418 | 762.5396 | 3057 |
| L6 | 0.4641 | 0.9864 | 0.2063 | 0.2044 | 0.2091 | 0.0418 | 790.2234 | 3399 |
| L7 | 0.4875 | 0.9656 | 0.2284 | 0.2290 | 0.2366 | 0.0524 | 720.8870 | 3744 |
| L8 | 0.6252 | 0.9399 | 0.2695 | 0.3213 | 0.2868 | 0.1020 | 782.1244 | 3954 |
| L9 | 0.5045 | 0.8907 | 0.2089 | 0.2440 | 0.2345 | 0.0594 | 375.9590 | 3748 |
| L10 | 0.5028 | 0.8638 | 0.2031 | 0.2524 | 0.2351 | 0.0634 | 417.9676 | 3795 |
| L11 | 0.4991 | 0.8360 | 0.1831 | 0.2364 | 0.2190 | 0.0556 | 414.7113 | 3690 |
| L12 | 0.8124 | 0.8124 | 0.5456 | 0.5661 | 0.6716 | 0.3093 | 745.4553 | 4068 |

The key discontinuity is isolated to L1: its downsampled residual RMS is roughly 2.6e5–3.2e5, while L2–L12 inputs are roughly 0.30–0.81. The L1 residual after subtracting its learned contribution is again approximately 1.036 RMS. This shows that the huge L1 input is transformed into an ordinary-scale contribution before the residual stream proceeds to L2.

#### Length-bucket energy reduction

Values are energy reduction by length buckets 001–032, 033–064, 065–096 and 097–128, respectively.

| Level | BEST: 001–032 | BEST: 033–064 | BEST: 065–096 | BEST: 097–128 | LATEST: 001–032 | LATEST: 033–064 | LATEST: 065–096 | LATEST: 097–128 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| L1 | 0.0176 | 0.0045 | 0.0023 | -0.0007 | 0.0178 | 0.0045 | 0.0030 | 0.0001 |
| L2 | 0.0231 | 0.0175 | 0.0169 | 0.0111 | 0.0213 | 0.0177 | 0.0170 | 0.0114 |
| L3 | 0.0253 | 0.0199 | 0.0200 | 0.0152 | 0.0264 | 0.0203 | 0.0198 | 0.0154 |
| L4 | 0.0313 | 0.0292 | 0.0280 | 0.0248 | 0.0318 | 0.0281 | 0.0289 | 0.0251 |
| L5 | 0.0430 | 0.0415 | 0.0447 | 0.0416 | 0.0438 | 0.0414 | 0.0438 | 0.0417 |
| L6 | 0.0416 | 0.0440 | 0.0444 | 0.0415 | 0.0413 | 0.0443 | 0.0446 | 0.0416 |
| L7 | 0.0475 | 0.0528 | 0.0542 | 0.0515 | 0.0471 | 0.0527 | 0.0547 | 0.0525 |
| L8 | 0.0810 | 0.0990 | 0.1047 | 0.1032 | 0.0811 | 0.0994 | 0.1042 | 0.1028 |
| L9 | 0.0543 | 0.0555 | 0.0560 | 0.0592 | 0.0526 | 0.0535 | 0.0555 | 0.0601 |
| L10 | 0.0579 | 0.0598 | 0.0630 | 0.0629 | 0.0577 | 0.0601 | 0.0635 | 0.0637 |
| L11 | 0.0539 | 0.0538 | 0.0579 | 0.0558 | 0.0537 | 0.0558 | 0.0589 | 0.0555 |
| L12 | 0.3004 | 0.3729 | 0.3687 | 0.3025 | 0.3034 | 0.3686 | 0.3686 | 0.3049 |

L1 energy reduction is very small in all length buckets (and slightly negative in BEST's longest bucket). The rest of the hierarchy shows materially larger changes, especially L12.

### 13.33.4. Learned L1 parameter and codebook diagnostics

All reported parameters are finite. The checkpoint inspection printed RMS and maximum absolute value for each learned sampling parameter.

**Learned downsampling — BEST / LATEST**

| Layer | BEST weight RMS | BEST weight max abs | BEST bias RMS | BEST bias max abs | LATEST weight RMS | LATEST weight max abs | LATEST bias RMS | LATEST bias max abs |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.272383 | 1.42015 | 0.113288 | 0.295727 | 0.291817 | 1.52225 | 0.124854 | 0.329736 |
| 1 | 0.329688 | 1.57871 | 0.0452743 | 0.139810 | 0.354806 | 1.65710 | 0.0469075 | 0.140837 |
| 2 | 0.124939 | 1.10285 | 0.0396237 | 0.101996 | 0.131441 | 1.13649 | 0.0396150 | 0.102163 |
| 3 | 0.0829941 | 1.14917 | 0.0477047 | 0.127684 | 0.0851437 | 1.14371 | 0.0475794 | 0.128110 |

**Learned upsampling — BEST / LATEST**

| Layer | BEST weight RMS | BEST weight max abs | BEST bias RMS | BEST bias max abs | LATEST weight RMS | LATEST weight max abs | LATEST bias RMS | LATEST bias max abs |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.0123402 | 0.300521 | 0.0867592 | 0.200992 | 0.0119462 | 0.287481 | 0.0867335 | 0.200558 |
| 1 | 0.00379418 | 0.0665313 | 0.0527951 | 0.161971 | 0.00361749 | 0.0643340 | 0.0532595 | 0.163695 |
| 2 | 0.00277818 | 0.0558310 | 0.0404703 | 0.215473 | 0.00261059 | 0.0541303 | 0.0420631 | 0.234397 |
| 3 | 0.00192625 | 0.0727127 | 0.0181705 | 0.0589597 | 0.00175517 | 0.0577671 | 0.0180268 | 0.0685908 |

**Selected codebook embeddings**

| Level | BEST embedding RMS | BEST max abs | LATEST embedding RMS | LATEST max abs |
|---:|---:|---:|---:|---:|
| L1 | 220269 | 1.43375e6 | 263830 | 1.88722e6 |
| L2 | 0.271563 | 3.02747 | 0.269041 | 2.82751 |
| L8 | 0.609390 | 7.22226 | 0.614550 | 8.99574 |
| L12 | 0.792887 | 14.4676 | 0.781012 | 9.82452 |

The full-validation evaluator's L1 codebook assignment diagnostics were: BEST used 577 entries / perplexity 239.6154; LATEST used 629 entries / perplexity 246.3917. The residual-flow script reported 578 / 239.7098 and 629 / 246.3102, respectively; small differences are due to separate diagnostic implementations/aggregation paths. L1 does not collapse to a single assigned entry, although its embedding scale is pathological relative to the other levels.

**ResidualPhi parameters**

| Parameter | BEST RMS | BEST max abs | LATEST RMS | LATEST max abs |
|---|---:|---:|---:|---:|
| conv.weight | 0.0295071 | 1.00452 | 0.0294951 | 1.00492 |
| conv.bias | 0.0332720 | 0.115310 | 0.0333504 | 0.120029 |

### 13.33.5. Intermediate L1 activation magnitudes

The user instrumented the actual BEST and LATEST forward path, measuring valid activations after each operation.

**BEST — step 29 000**

| Stage | Shape for one sequence | RMS | p99 abs | Max abs |
|---|---:|---:|---:|---:|
| Encoder residual | 128 x 384 | 1.0499 | 2.8910 | 8.4486 |
| Down layer 0 | 32 x 384 | 37.369 | 91.674 | 267.19 |
| Down layer 1 | 8 x 384 | 3548.7 | 9193.6 | 21634 |
| Down layer 2 | 2 x 384 | 63388 | 168310 | 302800 |
| Down layer 3 / L1 down output | 1 x 384 | 264290 | 690070 | 1007500 |
| L1 nearest code vectors | 1 x 384 | 92318 | 274040 | 551430 |
| Up layer 0 | 2 x 384 | 8453.2 | 29137 | 69945 |
| Up layer 1 | 8 x 384 | 696.94 | 2467.5 | 8343.6 |
| Up layer 2 | 32 x 384 | 40.45 | 123.92 | 864.29 |
| Up layer 3 / L1 up output | 128 x 384 | 1.7522 | 4.7897 | 72.679 |
| After ResidualPhi | 128 x 384 | 0.089081 | 0.27349 | 1.1755 |

**LATEST — step 30 000**

| Stage | Shape for one sequence | RMS | p99 abs | Max abs |
|---|---:|---:|---:|---:|
| Encoder residual | 128 x 384 | 1.0499 | 2.8911 | 8.4554 |
| Down layer 0 | 32 x 384 | 39.927 | 97.697 | 284.59 |
| Down layer 1 | 8 x 384 | 4082.7 | 10582 | 24516 |
| Down layer 2 | 2 x 384 | 76878 | 204150 | 359160 |
| Down layer 3 / L1 down output | 1 x 384 | 329480 | 857550 | 1265800 |
| L1 nearest code vectors | 1 x 384 | 101700 | 282470 | 643970 |
| Up layer 0 | 2 x 384 | 8908.9 | 30376 | 61493 |
| Up layer 1 | 8 x 384 | 696.98 | 2611.0 | 8267.3 |
| Up layer 2 | 32 x 384 | 37.815 | 113.84 | 673.67 |
| Up layer 3 / L1 up output | 128 x 384 | 1.4834 | 3.8019 | 43.372 |
| After ResidualPhi | 128 x 384 | 0.075130 | 0.22580 | 0.86313 |

**Correction to an earlier diagnostic printout:** an initial ad-hoc script computed downsample/codebook RMS with a denominator inconsistent with the number of valid L1 scalar values. The corrected values are those in the intermediate activation tables above and the residual-flow tables in §13.33.3: for BEST L1 downsample RMS is approximately 256 557, code-vector RMS approximately 92 318; for LATEST approximately 329 480 and 101 700. A later aggregate diagnostic that averaged the one L1 vector across batch/token dimensions printed 23 568.9 / 8 524.7 and 29 465.2 / 10 698.3; those are not directly comparable because its denominator counts the original sequence token positions. Prefer the per-L1-vector RMS from the instrumented path when comparing against L2–L12.

### 13.33.6. ResidualPhi cancellation geometry

A dedicated full-validation diagnostic measured the actual convolution output and its relation to the upsampled L1 code vectors.

| Metric | BEST, step 29k | LATEST, step 30k |
|---|---:|---:|
| ratio | 0.5 | 0.5 |
| Downsample output RMS (L1 positions) | 256557.2396 | 320741.1014 |
| Codebook vector RMS (L1 positions) | 92318 (approximately) | 101700 (approximately) |
| Upsample output RMS | 1.685356 | 1.663207 |
| Conv output RMS | 1.685326 | 1.660277 |
| ResidualPhi output RMS | 0.0881064 | 0.0852586 |
| cosine(upsample, conv) | **-0.9945340** | **-0.9947368** |
| relative RMS error of conv + identity | **0.1045552** | **0.1025232** |
| ResidualPhi / upsample RMS ratio | **0.0522776** | **0.0512616** |
| Central-kernel diagonal mean | **-1.000297** | **-1.000110** |
| Central-kernel diagonal std | 0.002152 | 0.002175 |
| Central-kernel diagonal min | -1.004517 | -1.004919 |
| Central-kernel diagonal max | -0.982532 | -0.982473 |
| Central-kernel off-diagonal RMS | 0.001452 | 0.001319 |
| Side-kernel RMS (left/right taps) | 0.001443 | 0.001301 |

The convolution is therefore very close to `-Identity` on the observed validation activations: its central diagonal is approximately -1, off-diagonal and side-tap weights are very small, and its output is almost perfectly anti-correlated with the upsampled input. With ratio 0.5 the two terms nearly cancel, leaving roughly 5.1–5.2% of the upsample RMS.

This is strong direct evidence for learned cancellation, not merely an inference from parameter RMS. It does **not** by itself establish why this solution was selected by optimization or whether every input outside this validation distribution behaves identically.

### 13.33.7. Counterfactual A — bypass ResidualPhi

A full-validation inference-only test set `phi.ratio = 0.0` for L1, thereby returning the upsampled code vectors unchanged. No weights were modified or saved.

**Aggregate results**

| Metric | BEST original | BEST bypass | LATEST original | LATEST bypass |
|---|---:|---:|---:|---:|
| Final L12 CE | 0.075906 | 1.590524 | 0.074997 | 1.477091 |
| Final token accuracy | 98.4095% | 76.7370% | 98.4042% | 77.9355% |
| Final exact-sequence accuracy | 21.2229% | 0.2954% | 20.5140% | 0.3545% |
| Mean prefix CE | 3.851915 | 7.682382 | 3.833034 | 7.578395 |

**Per-level CE and token accuracy after bypass**

| Level | BEST bypass CE | BEST bypass acc. | LATEST bypass CE | LATEST bypass acc. |
|---:|---:|---:|---:|---:|
| L1 | 11.929988 | 0.9751% | 11.912702 | 0.9458% |
| L2 | 11.545015 | 1.3365% | 11.501203 | 1.3140% |
| L3 | 11.100031 | 2.1437% | 11.047139 | 2.1294% |
| L4 | 10.470728 | 3.6320% | 10.402913 | 3.6832% |
| L5 | 9.507133 | 6.6416% | 9.419572 | 6.8424% |
| L6 | 8.589483 | 9.6160% | 8.485474 | 9.9397% |
| L7 | 7.583332 | 13.8131% | 7.446055 | 14.3832% |
| L8 | 5.966642 | 26.0326% | 5.835185 | 26.9156% |
| L9 | 5.274602 | 29.7892% | 5.123057 | 30.8626% |
| L10 | 4.587061 | 34.8064% | 4.420734 | 36.0492% |
| L11 | 4.044041 | 39.4674% | 3.869612 | 40.9652% |
| L12 | 1.590524 | 76.7370% | 1.477091 | 77.9355% |

Bypass therefore catastrophically degrades not only L1 but all cumulative prefixes and final reconstruction. This rejects the simplistic fix “turn ResidualPhi off”. The decoder and later hierarchy levels were trained with the transformed L1 contribution and do not tolerate this direct replacement at inference.

### 13.33.8. Counterfactual B — replace ResidualPhi with a scaled identity

A second full-validation inference-only test replaced the L1 ResidualPhi forward function with `scale * x`, using the observed per-checkpoint RMS ratios:

- BEST: scale = 0.0522775969.
- LATEST: scale = 0.0512615804.

This preserves approximately the output amplitude of ResidualPhi while removing its learned cancellation geometry. No weights or checkpoints were modified. Per-level exact-sequence accuracy was not included in the output of this test; only final exact-sequence accuracy was reported.

**Aggregate results**

| Metric | BEST original | BEST scaled identity | LATEST original | LATEST scaled identity |
|---|---:|---:|---:|---:|
| Final L12 CE | 0.075906 | 0.075723 | 0.074997 | 0.074020 |
| Final token accuracy | 98.4095% | 98.4163% | 98.4042% | 98.4218% |
| Final exact-sequence accuracy | 21.2229% | 21.4001% | 20.5140% | 20.7355% |
| Mean prefix CE | 3.851915 | 4.426537 | 3.833034 | 4.375801 |
| L1 CE | 7.956155 | 12.602311 | 7.941565 | 12.451153 |
| L1 token accuracy | 4.1793% | 0.0201% | 4.2178% | 0.0130% |

**Per-level CE and token accuracy — BEST, scaled identity**

| Level | CE | Token accuracy |
|---:|---:|---:|
| L1 | 12.602311 | 0.0201% |
| L2 | 8.145657 | 4.4447% |
| L3 | 7.147260 | 9.7877% |
| L4 | 6.206673 | 15.5044% |
| L5 | 5.147601 | 22.5321% |
| L6 | 4.220614 | 28.4666% |
| L7 | 3.395111 | 36.6319% |
| L8 | 2.367930 | 53.9881% |
| L9 | 1.739872 | 62.6022% |
| L10 | 1.221464 | 71.4001% |
| L11 | 0.848233 | 78.9135% |
| L12 | 0.075723 | 98.4163% |

**Per-level CE and token accuracy — LATEST, scaled identity**

| Level | CE | Token accuracy |
|---:|---:|---:|
| L1 | 12.451153 | 0.0130% |
| L2 | 8.009819 | 4.6605% |
| L3 | 7.012209 | 9.8914% |
| L4 | 6.130310 | 15.5941% |
| L5 | 5.053482 | 23.0377% |
| L6 | 4.172462 | 28.7481% |
| L7 | 3.375519 | 36.7589% |
| L8 | 2.399828 | 54.0276% |
| L9 | 1.753280 | 62.7012% |
| L10 | 1.225122 | 71.4580% |
| L11 | 0.852411 | 78.9083% |
| L12 | 0.074020 | 98.4218% |

Differences versus the original checkpoint:

| Delta (scaled identity minus original) | BEST | LATEST |
|---|---:|---:|
| Final CE | -0.00018343 | -0.00097739 |
| Final token accuracy | +0.00686 percentage points | +0.01757 percentage points |
| Final exact-sequence accuracy | +0.1772 percentage points | +0.2215 percentage points |
| Mean prefix CE | +0.574623 | +0.542768 |
| L1 CE | +4.646156 | +4.509587 |
| L1 token accuracy | -4.1592 percentage points | -4.2049 percentage points |

The scaled-identity counterfactual is particularly informative. Preserving the approximate RMS amplitude while removing the learned convolution geometry almost destroys L1 reconstruction and worsens every intermediate prefix. Yet final L12 CE and token accuracy remain almost unchanged (slightly improve in this inference-only comparison). Later levels can therefore compensate for a substantial change in the coarse prefix, while prefix quality itself depends on the learned ResidualPhi geometry.

This test rejects a second simplistic fix: replacing ResidualPhi with a scalar attenuation chosen only to match its RMS.

### 13.33.9. Consolidated interpretation

The observations support the following conclusions, with the distinction between direct measurements and causal interpretation kept explicit.

**Directly measured:**

1. The input to L1 learned downsampling has ordinary encoder scale (RMS approximately 1.05), but the four learned downsampling layers amplify it to an L1 vector RMS of approximately 256 557 at BEST and 329 480 at LATEST.
2. The L1 codebook inherits an enormous embedding scale (RMS 220 269 / 263 830), while L2, L8 and L12 codebooks remain at ordinary scale.
3. Learned upsampling returns L1 vectors to RMS approximately 1.68 / 1.66.
4. ResidualPhi convolution output is almost exactly anti-aligned with its input (cosine approximately -0.995); central diagonal weights are approximately -1 and other measured kernel components are small.
5. The final ResidualPhi output is only approximately 5.1–5.2% of the upsampled RMS.
6. Disabling ResidualPhi destroys reconstruction. Replacing it with a scalar scaled identity preserves final L12 reconstruction but severely degrades L1 and intermediate prefix reconstruction.

**Interpretation:**

- The learned downsampling cascade has developed an extreme-gain parameterization. The codebook scale is a consequence of the scale of the vectors it receives; codebook usage statistics do not indicate a simple single-entry collapse.
- ResidualPhi has learned a near-cancellation transform on validation activations. It is not safe to treat this as a disposable scalar shrinkage operation: its learned direction/geometry is important for the coarse prefix and for the distribution expected by subsequent levels.
- The model appears to use a large internal L1 scale followed by a highly specific upsampling-plus-cancellation transform to produce a small but geometrically useful contribution. This is a plausible learned compensation mechanism, but the present diagnostics do not establish the optimizer's causal path or prove that this behavior is uniquely optimal.
- The high L1 CE alone does not demonstrate that L1 is unused. The counterfactual tests show that the learned L1 transform matters to the cumulative hierarchy, even though its contribution RMS is small.
- The similar behavior of BEST and LATEST indicates that this is a stable learned property of the final EXP-2 checkpoints, not an isolated numerical spike at one save step.

### 13.33.10. What is not established yet

1. We have not proved whether the cascade's extreme gain is caused primarily by the reconstruction objective, commitment/straight-through gradients, EMA codebook adaptation, the learned upsampler, interaction with ResidualPhi, or their combination.
2. We have not computed singular values/operator norms of each downsampling layer or isolated channel-wise gains and activation distributions at every training checkpoint.
3. The inference-only substitutions were not fine-tuned. Their results describe compatibility of the existing decoder with altered L1 transforms, not the converged quality of a model trained with those alternative transforms.
4. These experiments do not establish that the L1 scale itself harms downstream use of final Z12; no downstream model evaluation has been reported.
5. No architecture/code fix has been implemented or tested as part of this diagnostic record.

### 13.33.11. Next diagnostic/experiment direction

Before changing the training architecture, retain the original EXP-2 checkpoints as immutable anchors. The next controlled study should separately address:

1. **Downsampling conditioning:** quantify per-layer operator/spectral gain, channel-wise output RMS and gradient norms; inspect how the cascade weights evolve during Stage 2.
2. **Parameterization stability:** test a minimally invasive bounded-gain or normalized downsampling parameterization, keeping the rest of the recipe fixed.
3. **ResidualPhi role:** preserve the learned transform initially; do not simply set `ratio=0` or replace it with a scalar attenuation. If changing its parameterization, compare prefix reconstruction and final L12 metrics.
4. **Matched retraining:** change one factor at a time, retain identical data, seed, calibration, optimizer, schedule and evaluation split, and report all 12 prefix metrics plus final reconstruction.
5. **Downstream validation:** evaluate the final Z12 with the intended downstream model before concluding that reducing L1 internal scale is beneficial.

No implementation decision has been made yet. The evidence supports investigating and stabilizing the learned L1 cascade while preserving the useful ResidualPhi geometry, not applying a blind inference-time bypass.



## 13.34. EXP-2 L1 cascade normalization — implementation for controlled Stage-2 retraining (2027-01-01)

### Decision and implementation status

Following the L1 diagnostics in §13.33, implement the first controlled architecture intervention: add the two normalization options already present in the upstream HazyResearch NCM learned L1 cascade, while preserving the learned down/up convolutions and the trained ResidualPhi transform.

- Code branch: `dev/ncm-exp2-l1-cascade-norm`.
- Base code branch / commit: `dev/ncm-stage1-gaussian-ablation` at `82af706e39085c43fccdb79c9fc1de5cb27e3082`.
- Implementation commit: `89756b880b3c6c069021f8af47677372792f2272`.
- CI trigger commit: `80e394057d05d771d87a68363e48ee1fd116bfdf`.
- Upstream reference: `HazyResearch/ncm`, `models/quant.py`, source commit `d1acbf2acbac25a790b6c178a9aad1a7e32580a4`.
- Reference helpers: `_cascade_norm(D) = GroupNorm(8, D, affine=False)`, `_make_cascaded_down_l1(... inter_norm, final_norm)`, and `_make_cascaded_up_l1(... inter_norm)`.

### Exact normalization semantics

For the cascade strides `[4, 4, 4, 2]` in the D384 / context-128 / L1=1 configuration:

- **Intermediate downsample normalization:** insert `GroupNorm(8, 384, affine=False)` before each downsampling Conv1d stage after the first.
- **Final downsample normalization:** insert one `GroupNorm(8, 384, affine=False)` after the last downsampling Conv1d and before L1 codebook assignment.
- **Intermediate upsample normalization:** insert `GroupNorm(8, 384, affine=False)` before each ConvTranspose1d stage after the first.
- No normalization is inserted before the first downsampling or first upsampling layer.
- No normalization is inserted after the last upsampling layer.
- The convolutional weights retain their existing average-pooling / repeat-expansion initialization.
- Both options affect only the learned multi-stage cascade. With the cascade disabled they are not inserted, matching upstream option semantics.

The implementation names the settings `learned_l1_cascade_norm` and `learned_l1_cascade_norm_final`. The general `NCMTokenizerConfig` defaults both to false to preserve existing configurations; the two-stage EXP trainer defaults both to true for this new run. CLI overrides `--no-learned-l1-cascade-norm` and `--no-learned-l1-cascade-norm-final` are available.

### Compatibility

1. GroupNorm uses `affine=False`, so it introduces no trainable parameters or persistent buffers. However, interleaving GroupNorm modules inside `nn.Sequential` changes the numeric child indices of later Conv/ConvTranspose layers, and therefore changes their state-dict key names when normalization is toggled. Existing Stage-2 checkpoints must be instantiated from their own saved config: old EXP-2 checkpoints use both flags false, while the new normalized run uses both flags true. Do not strict-load Stage-2 weights across these two different layouts.
2. Old Stage-1 checkpoints predate the two config fields. The Stage-2 transfer check ignores only these two quantizer-only normalization fields and still strictly compares all remaining config values before copying Encoder/Decoder state dicts. This is safe because Stage 1 contains only Encoder/Decoder weights, not the Stage-2 quantizer.
3. The normalization flags are recorded in `config.json` and Stage-2 checkpoint metadata.
4. ResidualPhi architecture and ratio 0.5 are unchanged. No inference-time bypass or scalar replacement is used.
5. The Stage-1 Encoder/Decoder weights from EXP-2 may be reused because they are structurally identical and the new normalization affects only the Stage-2 quantizer.

### Files changed

- `cdlm/ncm_tokenizer/config.py`: two config fields and GroupNorm dimension validation.
- `cdlm/ncm_tokenizer/quantizer.py`: upstream-compatible cascade norm module and insertion points.
- `cdlm/ncm_tokenizer/model.py`: pass config fields into the quantizer.
- `scripts/train_ncm_tokenizer.py`: propagate optional fields through config construction.
- `scripts/train_ncm_two_stage.py`: enable both flags by default for this trainer, serialize them, and permit legacy Stage-1 transfer.
- `tests/test_ncm_tokenizer.py`: check module order, normalization properties, normalized output scale, and absence of GroupNorm state tensors.
- `tests/test_ncm_two_stage_training.py`: check old Stage-1 checkpoint transfer and trainer defaults/overrides.
- `.github/workflows/ncm-tokenizer-checks.yml`: include the new branch in push and pull-request filters.

### Tests and verification

GitHub Actions workflow `NCM tokenizer checks`, job `cpu-tests`, was triggered for commit `80e394057d05d771d87a68363e48ee1fd116bfdf`. `compileall` passed and pytest reported 79 passed / 1 failed. The only failure was an over-strict test assertion that expected identical `state_dict` key names across sequential layouts; the inserted parameter-free GroupNorm modules correctly shift numeric child indices. This test assertion was corrected in follow-up code commit `f1622cb16867c602ffda2641e4d04a78b51a86fc`; the follow-up CI run must be checked before declaring the suite green. The follow-up CI run for commit `f1622cb16867c602ffda2641e4d04a78b51a86fc` also reached 79 passed / 1 failed; that remaining failure was only an overly tight unit-RMS tolerance (`0.9999786` vs. `1.0`, tolerance `1e-5`). The assertion was relaxed to `5e-5` in commit `5b32efe973cbff73e27dc4aa796ac23701616951`. Its new CI run (`53154862363`) had started and was still in dependency installation at the time of this update. That final run completed successfully for commit `5b32efe973cbff73e27dc4aa796ac23701616951`: `compileall` passed and the full pytest suite reported **80 passed in 4.02s** (GitHub Actions run #79).

No GPU training, k-means calibration on the user's machine, full validation evaluation, or article-level evaluation has been run by the assistant. Those remain user-local steps.

### Stage-2-only retraining command

Reuse the original EXP-2 Stage-1 best checkpoint, create a new run directory, and start Stage 2 from a fresh model / fresh codebooks / fresh optimizer:

```bash
source .venv/bin/activate

OLD_RUN=runs/ncm-gaussian-exp2-stage1-meanvar-stage2-final
NEW_RUN=runs/ncm-gaussian-exp2-l1norm-stage2-final

python scripts/train_ncm_two_stage.py \
  --data-dir data/ncm-wikipedia-ru-128 \
  --run-dir "$NEW_RUN" \
  --stage1-checkpoint "$OLD_RUN/stage1/checkpoints/best.pt" \
  --context-length 128 --embed-dim 384 \
  --batch-size 16 --grad-accum-steps 2 --seed 42 \
  --stage2-steps 30000 \
  --gaussian-final-weight 0.1 \
  --gaussian-residual-weight 0.0 \
  --gaussian-ramp-steps 2000 \
  --learned-l1-sampling \
  --learned-l1-cascade \
  --learned-l1-cascade-base 4 \
  --learned-l1-cascade-norm \
  --learned-l1-cascade-norm-final
```

This intentionally skips Stage 1 and reuses its checkpoint; it does **not** resume or fine-tune the old Stage-2 checkpoint. Stage 2 performs fresh sequential k-means initialization using the normalized L1 downsampling path and then trains for 30,000 optimizer steps. The new `NEW_RUN` directory must not already contain artifacts from a different run.

After training, evaluate `$NEW_RUN/stage2/checkpoints/best.pt` and `latest.pt` on the complete validation split (`--max-batches 0`) with `scripts/evaluate_ncm_reconstruction.py` and run `scripts/diagnose_ncm_residual_flow.py`. Compare against both original EXP-2 checkpoints using the same full split and diagnostic definitions. Keep all original EXP-2 checkpoints immutable.

### Launch-time metadata bug fix (2027-01-01)

The first user launch failed before Stage 1/Stage 2 work began while constructing `config.json`: the Python metadata dictionary used JSON's lowercase literal `false` for the `affine` field, causing `NameError: name 'false' is not defined`. Fixed in code commit `f8378204f74ac8567a92d70d850041e159cc8a5b` by using Python `False`; `json.dumps` serializes it to JSON `false` as intended.

Execution order shows `args.run_dir.mkdir(...)` happens before config serialization, while stage checkpoint loading / k-means / training happen after it. Since the failure happened during argument evaluation for `Path.write_text(json.dumps(...))`, `config.json` was not written and training did not start. The only expected residue is the newly-created empty run root. Use `rmdir` (which refuses to delete a non-empty directory) before retrying; do not recursively delete it.

The fix commit triggered CI run `53155849888`; at the time of this documentation update, the `cpu-tests` job was queued/in progress. The preceding full test run on parent code commit `5b32efe973cbff73e27dc4aa796ac23701616951` passed: compileall and **80 pytest tests**.

### Success criteria and interpretation

Primary comparisons against original EXP-2:

- L1 downsample output and L1 codebook RMS should be ordinary-scale rather than hundreds of thousands.
- L1 reconstruction CE and early-prefix reconstruction should improve relative to the original EXP-2 values.
- Final L12 CE, token accuracy and exact-sequence accuracy must not materially regress from approximately 0.075 / 98.4% / 20–21% on the full validation split.
- Inspect ResidualPhi geometry after retraining; do not assume its current near-`-Identity` solution must remain or must disappear.
- Continue to report all 12 prefix metrics, codebook diagnostics and final Gaussian moments.

This is the first controlled normalization experiment, not yet a proven fix. If it stabilizes internal L1 scale but harms final reconstruction, investigate the down/up operator gains and ResidualPhi interaction separately rather than combining multiple architectural changes in one run.



## 13.35. EXP-2 L1-normalized Stage-2 training results (2027-01-01)

### Run provenance and configuration

The normalized L1-cascade ablation completed successfully on the user's GPU. Stage 1 was reused from the original EXP-2 checkpoint; only Stage 2 was trained from scratch.

- Code branch: `dev/ncm-exp2-l1-cascade-norm`.
- Code revision at launch: `f8378204f74ac8567a92d70d850041e159cc8a5b` (includes the Python `False` metadata serialization fix).
- Run directory: `runs/ncm-gaussian-exp2-l1norm-stage2-final`.
- Reused Stage-1 BEST: `runs/ncm-gaussian-exp2-stage1-meanvar-stage2-final/stage1/checkpoints/best.pt`.
- Dataset: `data/ncm-wikipedia-ru-128`, context 128.
- Model: D384, 8 attention heads, levels `(1, 8, 16, 24, 32, 40, 52, 64, 76, 92, 108, 128)`, 12 codebooks, 4096 entries per book.
- Runtime: CUDA, BF16 autocast enabled.
- Seed: 42; batch size 16; gradient accumulation 2; effective batch size 32.
- Stage 2: 30,000 optimizer steps; reported peak LR \(3.0\times 10^{-4}\), terminal LR approximately \(2.87\times 10^{-4}\).
- Gaussian regularization: final weight 0.1, residual weight 0.0, ramp 2,000 steps.
- L1 cascade: learned sampling and cascade base 4, both `learned_l1_cascade_norm=true` and `learned_l1_cascade_norm_final=true`.
- K-means initialization: 512 calibration batches, 8,192 vectors per level, codebook size 4,096 (10 iterations by trainer default).
- Stage 1 was not retrained. The Stage-2 model, codebooks and optimizer were newly initialized; the original Stage-2 EXP-2 checkpoint was not resumed.

### K-means calibration RMS

The initial residual vectors presented to K-means were at ordinary scale across all levels:

| Level | Calibration vectors | Initial residual RMS |
|---:|---:|---:|
| L1 | 8,192 | 1.0000 |
| L2 | 8,192 | 0.5701 |
| L3 | 8,192 | 0.4939 |
| L4 | 8,192 | 0.4818 |
| L5 | 8,192 | 0.5289 |
| L6 | 8,192 | 0.5041 |
| L7 | 8,192 | 0.5348 |
| L8 | 8,192 | 0.6690 |
| L9 | 8,192 | 0.5761 |
| L10 | 8,192 | 0.5887 |
| L11 | 8,192 | 0.5957 |
| L12 | 8,192 | 0.8917 |

This is a major contrast with the original unnormalized EXP-2's trained L1 cascade / codebook scales measured in the \(10^5\) range. It confirms that the normalized path starts calibration at a sensible scale. These are **initialization-time residual RMS values**, not post-training activation or codebook RMS measurements; post-training diagnostics remain required.

### Periodic validation trajectory

The trainer defaults to evaluating 32 validation batches every 1,000 steps. With batch size 16 and the validation loader in deterministic order, the numbers below describe the first 512 validation sequences, not the complete 6,771-sequence / 424-batch validation split used by the earlier full evaluation. Treat this table as a training-curve subset only.

| Step | Final CE | Final token accuracy | Mean 12-prefix token accuracy | Exact sequence accuracy |
|---:|---:|---:|---:|---:|
| 1,000 | 1.69763 | 81.70% | 29.41% | 0.78% |
| 2,000 | 0.71772 | 90.65% | 35.97% | 1.56% |
| 3,000 | 0.47558 | 93.06% | 36.72% | 2.15% |
| 4,000 | 0.32871 | 94.69% | 38.11% | 3.32% |
| 5,000 | 0.27865 | 95.37% | 38.22% | 2.73% |
| 6,000 | 0.24425 | 95.80% | 38.60% | 4.49% |
| 7,000 | 0.20533 | 96.34% | 38.96% | 6.25% |
| 8,000 | 0.19678 | 96.47% | 37.40% | 6.05% |
| 9,000 | 0.16057 | 96.99% | 39.59% | 7.23% |
| 10,000 | 0.14927 | 97.22% | 39.73% | 7.81% |
| 11,000 | 0.14142 | 97.29% | 40.10% | 7.42% |
| 12,000 | 0.12824 | 97.53% | 40.13% | 9.96% |
| 13,000 | 0.12134 | 97.67% | 40.60% | 11.52% |
| 14,000 | 0.11989 | 97.59% | 40.68% | 9.96% |
| 15,000 | 0.11289 | 97.72% | 40.89% | 12.50% |
| 16,000 | 0.10914 | 97.83% | 41.18% | 12.50% |
| 17,000 | 0.10454 | 97.91% | 41.26% | 13.09% |
| 18,000 | 0.09606 | 98.10% | 41.45% | 16.60% |
| 19,000 | 0.09838 | 98.08% | 41.70% | 16.41% |
| 20,000 | 0.09802 | 98.05% | 41.60% | 14.06% |
| 21,000 | 0.09197 | 98.07% | 41.85% | 17.58% |
| 22,000 | 0.08228 | 98.37% | 42.11% | 19.53% |
| 23,000 | 0.07762 | 98.39% | 42.55% | 21.09% |
| 24,000 | 0.07705 | 98.40% | 42.83% | 22.27% |
| 25,000 | 0.07425 | 98.46% | 42.98% | 21.68% |
| 26,000 | 0.07516 | 98.47% | 43.14% | 22.66% |
| 27,000 | 0.06499 | 98.62% | 43.22% | 25.98% |
| 28,000 | 0.06658 | 98.56% | 43.50% | 23.44% |
| 29,000 | 0.06358 | 98.59% | 43.43% | 24.80% |
| 30,000 | 0.06193 | 98.65% | 43.75% | 25.59% |

Trainer's completion summary:
- Best Stage-2 subset validation CE: **0.061932**.
- Final token accuracy on that subset: **98.6468%**.
- Mean prefix token accuracy: **43.7535%**.
- Final subset exact-sequence accuracy at step 30,000: **25.59%**.
- Because validation was only 32 batches, these values are not yet comparable to the prior EXP-2 full-validation figures (BEST CE 0.0759059647 / token accuracy 98.4095% / exact sequence accuracy 21.2229%; LATEST CE 0.0749973072 / 98.4042% / 20.51396%). Run full validation on all checkpoints before drawing a final comparison.

The new run wrote `stage2/checkpoints/best.pt` and `stage2/checkpoints/latest.pt`. The logged final CE is lower than every earlier 1k checkpoint in the reported subset, so the final step 30,000 is expected to be the BEST checkpoint; verify the saved `global_step` from the checkpoints during evaluation rather than assuming.

### Post-training diagnostic commands

Run the following from the main repository directory on the same branch. These commands do not modify checkpoints.

```bash
cd ~/Diffusion-LM
source .venv/bin/activate
set -o pipefail

OLD=runs/ncm-gaussian-exp2-stage1-meanvar-stage2-final
NEW=runs/ncm-gaussian-exp2-l1norm-stage2-final
DIAG="$NEW/diagnostics"
mkdir -p "$DIAG"

# Full validation reconstruction: original EXP-2 BEST/LATEST and normalized BEST/LATEST.
for ITEM in \
  "old-best:$OLD/stage2/checkpoints/best.pt" \
  "old-latest:$OLD/stage2/checkpoints/latest.pt" \
  "l1norm-best:$NEW/stage2/checkpoints/best.pt" \
  "l1norm-latest:$NEW/stage2/checkpoints/latest.pt"
do
  TAG="${ITEM%%:*}"
  CKPT="${ITEM#*:}"
  python scripts/evaluate_ncm_reconstruction.py \
    --checkpoint "$CKPT" \
    --data-dir data/ncm-wikipedia-ru-128 \
    --split validation \
    --batch-size 16 \
    --max-batches 0 \
    --device cuda \
    --amp bf16 \
    --output "$DIAG/reconstruction-$TAG-full.json" || exit 1
done

# Per-level residual/contribution RMS, residual reduction, cosine and codebook geometry.
# Separate output directories avoid best.pt/latest.pt filename collisions across runs.
for ITEM in \
  "old-best:$OLD/stage2/checkpoints/best.pt" \
  "old-latest:$OLD/stage2/checkpoints/latest.pt" \
  "l1norm-best:$NEW/stage2/checkpoints/best.pt" \
  "l1norm-latest:$NEW/stage2/checkpoints/latest.pt"
do
  TAG="${ITEM%%:*}"
  CKPT="${ITEM#*:}"
  python scripts/diagnose_ncm_residual_flow.py \
    --checkpoint "$CKPT" \
    --data-dir data/ncm-wikipedia-ru-128 \
    --split validation \
    --device cuda \
    --batch-size 16 \
    --max-batches 0 \
    --rank-samples 8192 \
    --output-dir "$DIAG/residual-flow-$TAG" || exit 1
done

# Codebook assignment usage/perplexity, per-level input and codebook RMS.
# Same seed and same 64-batch shuffled train sample for every checkpoint.
for ITEM in \
  "old-best:$OLD/stage2/checkpoints/best.pt" \
  "old-latest:$OLD/stage2/checkpoints/latest.pt" \
  "l1norm-best:$NEW/stage2/checkpoints/best.pt" \
  "l1norm-latest:$NEW/stage2/checkpoints/latest.pt"
do
  TAG="${ITEM%%:*}"
  CKPT="${ITEM#*:}"
  python scripts/diagnose_ncm_tokenizer.py \
    --checkpoint "$CKPT" \
    --data-dir data/ncm-wikipedia-ru-128 \
    --device cuda \
    --batch-size 16 \
    --batches 64 \
    --seed 42 \
    | tee "$DIAG/tokenizer-$TAG.txt" || exit 1
done
```

The reconstruction evaluator processes the complete validation split (`--max-batches 0`) and records checkpoint `global_step`, final CE, all prefix metrics, token accuracy and exact-sequence accuracy. The residual-flow script also processes all validation batches and saves one JSON per checkpoint. The tokenizer diagnostic uses the same deterministic 64-batch shuffled training subset per checkpoint and prints codebook usage/perplexity, input RMS and codebook geometry. The last diagnostic is a representative codebook sample, not the complete training set.

### Interpretation at this stage

1. **Initialization scale:** the k-means residual RMS values are all approximately 0.48–1.00, indicating the new normalization prevents the initial L1 path from entering the old extreme-scale regime.
2. **Learning curve:** the periodic 512-sequence subset improves from CE 1.69763 at step 1,000 to 0.06193 at step 30,000; token accuracy reaches 98.65%, and subset exact-sequence accuracy reaches 25.59%.
3. **Not yet a full success claim:** full 6,771-sequence evaluation and post-training codebook/residual-flow diagnostics have not yet been supplied. The key next checks are trained L1 input/codebook RMS, codebook utilization/perplexity, all 12 prefix metrics, full-split L12 quality, and Gaussian output moments.
4. Preserve both original EXP-2 checkpoints and the normalized run's BEST/LATEST artifacts. Do not compare subset training validations against old full-validation metrics.



## 13.36. L1 cascade GroupNorm — full-validation and codebook diagnostics (2027-01-01)

### Run provenance and completeness

The user completed the previously requested three diagnostic groups for the original EXP-2 and the L1-normalized EXP-2 checkpoints:

- Original run: `runs/ncm-gaussian-exp2-stage1-meanvar-stage2-final`.
- Normalized run: `runs/ncm-gaussian-exp2-l1norm-stage2-final`.
- Dataset: `data/ncm-wikipedia-ru-128`.
- Full validation: 424 batches, 6,771 sequences, 802,310 valid tokens, batch size 16.
- Full reconstruction: CUDA + BF16 autocast.
- Residual flow: full validation split, 8,192 rank samples.
- Tokenizer/codebook comparison: identical deterministic 64-batch training sample, seed 42, batch size 16 (1,024 sequences).
- All diagnostics were inference-only. Checkpoints, optimizer state and EMA buffers were not changed.

Both normalized BEST and LATEST report global step 30,000 and the same printed reconstruction, residual-flow and tokenizer metrics. This establishes that the reported diagnostics agree for both files; it does not independently establish byte-for-byte checkpoint identity.

### Full-validation reconstruction

Comparison of original EXP-2 BEST (step 29,000) against normalized EXP-2 BEST (step 30,000), using the same evaluator and all 6,771 validation sequences:

| Metric | Original EXP-2 BEST | L1 GroupNorm BEST | Change |
|---|---:|---:|---:|
| Final L12 CE ↓ | 0.07590596 | **0.07154982** | -5.74% |
| Final L12 token accuracy ↑ | 98.4095% | **98.4776%** | +0.0682 pp |
| Final L12 exact-sequence accuracy ↑ | 21.2229% | **22.5816%** | +1.3587 pp |
| Mean 12-prefix CE ↓ | 3.85191450 | **3.69763199** | -4.01% |

Per-level CE also improved at every prefix:

| Level | Original BEST CE | L1 GroupNorm CE | Relative change |
|---:|---:|---:|---:|
| L1 | 7.956155 | **7.845242** | -1.39% |
| L2 | 7.284832 | **7.125953** | -2.18% |
| L3 | 6.708702 | **6.554005** | -2.31% |
| L4 | 5.911431 | **5.758003** | -2.60% |
| L5 | 4.923823 | **4.760243** | -3.32% |
| L6 | 4.093726 | **3.858190** | -5.75% |
| L7 | 3.304369 | **3.059554** | -7.41% |
| L8 | 2.282500 | **2.080175** | -8.86% |
| L9 | 1.682414 | **1.501944** | -10.73% |
| L10 | 1.180448 | **1.041401** | -11.78% |
| L11 | 0.818671 | **0.715325** | -12.62% |
| L12 | 0.075906 | **0.071550** | -5.74% |

The normalized run therefore improves the measured full-validation reconstruction, not just the earlier 512-sequence training-time subset. The comparison uses the best available checkpoints at different global steps (29k vs 30k), so it is a best-checkpoint comparison rather than a synchronized-step ablation.

### L1 residual scale and cascade diagnostics

Full-validation residual-flow output:

| L1 metric | Original BEST, step 29k | Original LATEST, step 30k | Normalized BEST/LATEST, step 30k |
|---|---:|---:|---:|
| L1 downsample input RMS | 256,557.2396 | 320,741.1014 | **1.0000** |
| Residual after L1 RMS | 1.0359 | 1.0359 | 1.0365 |
| L1 contribution RMS | 0.0881 | 0.0853 | 0.0541 |
| Residual energy reduction | 0.0002 | 0.0010 | 0.0026 |
| L1 codebook perplexity | 239.71 | 246.31 | **107.49** |
| Validation L1 codes used | 578 | 629 | **110** |

The scale anomaly is removed: the first-level downsampled residual now has RMS 1.0 instead of approximately 2.6e5–3.2e5. The residual stream after L1 remains around 1.036 RMS, similar to the original run.

However, L1 codebook utilization/perplexity has deteriorated substantially. On full validation, only 110 of 4,096 entries are selected for the normalized model, compared with 577–629 entries for the original checkpoints. The normalized L1 assignment perplexity falls to approximately 107.5 from approximately 240–246.

### Train-sample codebook and effective-rank diagnostics

On the same deterministic 1,024-sequence training sample:

| L1 diagnostic | Original BEST | Original LATEST | Normalized BEST/LATEST |
|---|---:|---:|---:|
| Input RMS | 258,377.80 | 323,181.57 | **1.0000** |
| Input effective rank | 162.2 / 384 | 162.2 / 384 | **16.8 / 384** |
| Codebook centered RMS | 220,223.05 | 263,774.13 | **0.1149** |
| Codebook effective rank | 173.4 / 384 | 174.4 / 384 | **14.3 / 384** |
| Used codebook entries | 353 | 356 | **110** |
| Assignment perplexity | 216.71 | 198.57 | **102.49** |
| Random-normal codebook used entries | 831 | 820 | 305 |
| Random-normal codebook perplexity | 770.15 | 758.17 | 160.56 |

For the normalized L1 codebook, the sampled embedding norm distribution reported p50 = 0.000 and maximum = 16.621. This is consistent with many entries having zero or nearly zero norm, but the EMA state itself has not yet been inspected in the reported run. The new diagnostic script below explicitly reports the stored `ema_count` and `ema_sum` distributions, the number of near-zero embedding vectors, and validation assignment counts.

**Diagnostic print correction:** the previous `diagnose_ncm_tokenizer.py` printed the effective-rank denominator as `/256` even for D384 checkpoints. The eigenvalue calculation used the configured 384-dimensional vectors; only the displayed denominator was stale. The display is corrected in code commit `011d4912595ecfd2b805318bcdf69580216a1860`. The rank values in the table above are therefore reported as /384.

### Interpretation

The first controlled outcome is positive for reconstruction and numerical stability:

1. GroupNorm prevents the learned L1 downsampler from amplifying the encoder residual by five orders of magnitude.
2. All 12 measured prefix CE values improve on full validation; final CE, token accuracy and exact-sequence accuracy also improve.
3. The normalized L1 codebook has substantially lower assignment utilization, lower perplexity, a sharply reduced input effective rank (16.8/384), and a sharply reduced codebook effective rank (14.3/384). The p50 code-vector norm is zero in the fixed training diagnostic sample.

This is evidence of a separate L1 representational/codebook concentration problem after scale stabilization. It is not yet proof that EMA itself caused the concentration: the available outputs do not include the stored EMA count/sum distributions, the training-time trajectory of codebook updates, or per-channel activations at each cascade operation. The random-codebook baseline is a reference, not a quality target.

Do not disable ResidualPhi or replace it with a scalar identity as an inference-time intervention. The counterfactual results in §13.33 show that such substitutions are not compatible with the trained cumulative hierarchy.

### Next diagnostic implementation

A read-only script was added:

- `scripts/diagnose_ncm_l1_cascade.py`
- Code branch: `dev/ncm-exp2-l1-cascade-norm`.
- Current code HEAD at this update: `a6952a6b4cf2d475af59a89e9b3407b8d0db091a`.
- Script addition: `c8b54eba286355e191735941147b9385f08ac1a4`.
- Follow-up fixes: `52bce1654f9b444cdc198c270d63d877d03f3c85`, `5cb33eb1533ab6a17ac986e49f5513ffce7a2aeb`, `a6cbaa673a7d086cb48316581ec62f1b37532060`, `a6952a6b4cf2d475af59a89e9b3407b8d0db091a`.
- Tests: `tests/test_ncm_l1_cascade_diagnostics.py` (effective-rank bounds, rank-1 detection, activation-stat aggregation).

The script loads checkpoints in evaluation/inference mode and does not update model parameters, codebooks, EMA state or checkpoints. It reports:
- RMS, sampled p99 absolute activation, effective rank, per-channel RMS spread and RMS gain after every Conv1d / GroupNorm / ConvTranspose1d child in the learned down/up cascades;
- convolution weight/bias RMS, diagonal/off-diagonal weight RMS, kernel sizes and strides;
- L1 codebook embedding norm quantiles, near-zero entry count, centered RMS and effective rank;
- EMA count quantiles, low-count entry counts and EMA sum RMS;
- validation assignment counts, perplexity and zero-assignment entries;
- pre/post ResidualPhi RMS, cosine between its input and convolution output, and relative norm of conv(x)+x.

Run the diagnostic against all four existing checkpoints; separate labels create separate JSON reports:

```bash
cd ~/Diffusion-LM
source .venv/bin/activate
set -o pipefail

OLD=runs/ncm-gaussian-exp2-stage1-meanvar-stage2-final
NEW=runs/ncm-gaussian-exp2-l1norm-stage2-final
DIAG="$NEW/diagnostics/l1-cascade"
mkdir -p "$DIAG"

python scripts/diagnose_ncm_l1_cascade.py \
  --checkpoint "$OLD/stage2/checkpoints/best.pt" --label old-best \
  --checkpoint "$OLD/stage2/checkpoints/latest.pt" --label old-latest \
  --checkpoint "$NEW/stage2/checkpoints/best.pt" --label l1norm-best \
  --checkpoint "$NEW/stage2/checkpoints/latest.pt" --label l1norm-latest \
  --data-dir data/ncm-wikipedia-ru-128 \
  --split validation \
  --device cuda \
  --amp bf16 \
  --batch-size 16 \
  --max-batches 0 \
  --output-dir "$DIAG"

echo "L1 cascade diagnostics completed: $DIAG"
```

This is a full-validation, inference-only pass. It can take longer than the 64-batch tokenizer sample because the default `--max-batches 0` means all 424 validation batches. Preserve the existing run directories and all checkpoints.

### Decision gate after the next diagnostic

Before changing architecture or starting another full training run, inspect:

1. Whether activations lose effective rank abruptly at a specific GroupNorm/Conv stage, especially the final downsample GroupNorm on length-1 vectors.
2. Whether the L1 codebook `ema_count` distribution contains many near-zero entries or whether embeddings are near-zero despite non-negligible EMA counts.
3. Whether codebook entries are unused on validation because of geometry/nearest-neighbor assignments, or because EMA state itself collapsed.
4. Whether the upsampling cascade and ResidualPhi preserve the normalized L1 signal without a new cancellation or gain pathology.

Do not change optimizer, EMA decay, restart threshold, GroupNorm placement, ResidualPhi or codebook initialization together. Use the stage-wise diagnostic to select one narrowly controlled follow-up experiment.


## 13.37. Stage-wise L1 cascade diagnosis — rank collapse and EMA dead-code evidence (2027-01-01)

### Inputs and scope

The user supplied all four full-validation JSON reports generated by scripts/diagnose_ncm_l1_cascade.py:

- old-best-l1-cascade.json: original EXP-2 BEST, step 29,000.
- old-latest-l1-cascade.json: original EXP-2 LATEST, step 30,000.
- l1norm-best-l1-cascade.json: normalized EXP-2 BEST, step 30,000.
- l1norm-latest-l1-cascade.json: normalized EXP-2 LATEST, step 30,000.

All four reports cover the same validation split: 6,771 sequences, 424 batches, 802,310 valid tokens, CUDA BF16. The L1 hierarchy is context 128, embed dimension 384, levels (1, 8, 16, 24, 32, 40, 52, 64, 76, 92, 108, 128). Original checkpoints have both cascade norm flags false; normalized checkpoints have both flags true. All four report restart_threshold=0.0.

After removing only the label and checkpoint-path metadata, the normalized BEST and LATEST JSON reports are identical in all measured fields. This establishes identical diagnostic outputs, but not byte-for-byte checkpoint identity. Original BEST and LATEST have small, expected differences.

### Encoder output is not the source of the rank collapse

| Metric | Original BEST | Normalized BEST |
|---|---:|---:|
| Encoder feature RMS | 1.035929 | 1.036527 |
| Encoder sampled effective rank | 246.23 / 384 | 241.68 / 384 |

The encoder representations are therefore very similar in scale and effective rank. The large divergence begins inside the learned L1 downsampling cascade, not at the encoder output.

### Downsampling cascade: the rank divergence begins at the second convolution

The per-stage activation objects in each JSON report contain split-wide accumulated statistics. The table below uses those global activation RMS/effective-rank values and computes the aggregate RMS gain as current-stage RMS divided by the preceding stage RMS.

**Original EXP-2 BEST — no GroupNorm**

| Operation | Output length | Activation RMS | Sampled effective rank | Aggregate RMS gain |
|---|---:|---:|---:|---:|
| Encoder output | 128 | 1.035929 | 246.23 | — |
| Conv1d | 32 | 35.723331 | 7.45 | 34.48x |
| Conv1d | 8 | 3,375.481194 | 24.88 | 94.49x |
| Conv1d | 2 | 61,438.397151 | 94.91 | 18.20x |
| Conv1d | 1 | 256,554.224113 | 175.96 | 4.18x |

**L1 GroupNorm EXP-2 BEST — inter-stage and final GroupNorm enabled**

| Operation | Output length | Activation RMS | Sampled effective rank | Aggregate RMS gain |
|---|---:|---:|---:|---:|
| Encoder output | 128 | 1.036527 | 241.68 | — |
| Conv1d | 32 | 2.647400 | 10.58 | 2.55x |
| GroupNorm | 32 | 1.038241 | 11.38 | 0.39x |
| Conv1d | 8 | 11.401094 | **3.46** | 10.98x |
| GroupNorm | 8 | 1.034404 | 3.61 | 0.09x |
| Conv1d | 2 | 13.159222 | 8.74 | 12.72x |
| GroupNorm | 2 | 1.018824 | 9.27 | 0.08x |
| Conv1d | 1 | 6.324480 | 14.88 | 6.21x |
| Final GroupNorm | 1 | 1.000000 | 16.98 | 0.16x |

The first downsampling convolution already reduces effective rank sharply in both runs (7.45 old vs 10.58 normalized). The critical divergence is the next operation: the original second Conv1d raises rank from 7.45 to 24.88 while greatly amplifying the activations; the normalized second Conv1d instead maps rank 11.38 to only 3.46. Later normalized stages recover some rank, but the final L1 vector reaches only 16.98 / 384, versus 175.96 / 384 in the original BEST.

This means the final GroupNorm at sequence length one is not the only, nor the earliest, rank bottleneck: the severe restriction is already visible at the second convolution (length 8), after the first inter-stage GroupNorm.

The normalized downsampling Conv1d weights are also much more diagonal-dominant than the original ones. For example, the normalized down.02.Conv1d has diagonal weight RMS 0.2525 vs off-diagonal RMS 0.0320; the original second Conv1d has 0.7674 vs 0.3278. This is a useful parameter-geometry observation, not proof by itself that diagonal dominance caused the rank reduction.

### L1 codebook: EMA underflow and dead embeddings are directly visible

| Metric | Original BEST | Original LATEST | Normalized BEST/LATEST |
|---|---:|---:|---:|
| Validation codes used | 578 | 629 | **110** |
| Validation perplexity | 239.92 | 246.00 | **107.49** |
| Validation entries with zero assignments | 3,518 | 3,467 | **3,986** |
| Embedding effective rank | 173.35 / 384 | 174.36 / 384 | **14.28 / 384** |
| Near-zero embedding vectors (norm < 1e-6) | 0 | 0 | **3,986** |
| Embedding norm p50 | 4,583,635 | 5,494,205 | **0** |
| Embedding norm p99 | 5,640,743 | 6,858,228 | **13.86** |
| EMA count p50 | 0.0005906 | 0.0003646 | **3.503e-44** |
| EMA count entries below 0.01 | 3,641 | 3,657 | **3,986** |
| EMA count entries below 0.1 | 4,091 | 4,091 | **4,007** |
| EMA sum RMS | 1,950.78 | 2,515.90 | **0.01745** |

For the normalized codebook, 3,986 entries have near-zero embedding norm, exactly matching the number of validation entries with zero assignments and the number of EMA counts below 0.01. The EMA count p0, p10, p50 and p90 quantiles all equal approximately 3.503e-44, the smallest positive subnormal-scale float32 magnitude observed in this run. Only 110 entries receive validation assignments. Since the checkpoint uses restart_threshold=0.0, dead-code replacement is disabled.

This is strong direct evidence that the final L1 codebook contains a large dead/underflowed population, rather than merely having a somewhat skewed assignment histogram. The old codebook also has many low EMA counts, but none of its embedding vectors are near-zero; its selected embeddings retain an enormous scale and its sampled embedding effective rank remains around 173–174.

The exact one-to-one count match (3,986 near-zero embeddings, zero validation assignments and EMA counts below 0.01) strongly associates the normalized codebook's unused entries with near-underflow EMA state. The static checkpoints do not reveal the exact training step at which each entry died, nor prove whether the initiating factor was the low-rank input distribution, EMA decay, codebook initialization, or their interaction.

### Upsampling cascade and ResidualPhi

**Normalized EXP-2 BEST**

| Operation | Output length | Activation RMS | Sampled effective rank |
|---|---:|---:|---:|
| Quantized L1 input | 1 | 0.700892 | 13.94 |
| ConvTranspose1d | 2 | 2.650468 | 7.42 |
| GroupNorm | 2 | 1.003641 | 8.91 |
| ConvTranspose1d | 8 | 7.413162 | **1.47** |
| GroupNorm | 8 | 0.989090 | 1.58 |
| ConvTranspose1d | 32 | 6.273894 | **1.05** |
| GroupNorm | 32 | 0.986891 | 1.05 |
| ConvTranspose1d | 128 | 0.086208 | 18.23 |

The original BEST upsampler starts from RMS 92,827.77 and rank 123.88; its four transposed-convolution outputs have RMS 8,407.99, 674.17, 38.9187 and 1.68602, with sampled ranks 139.84, 147.81, 129.67 and 103.13, respectively.

The normalized upsampler starts from a much smaller and lower-rank codebook input (RMS 0.7009, rank 13.94). Its effective rank drops to 1.47 at length 8 and approximately 1.05 at length 32, then the final transposed convolution returns a rank estimate of 18.23 while reducing RMS to 0.0862. This is a second concentration point downstream of the codebook.

The ResidualPhi behavior also changes materially, even though its ratio remains 0.5:

| Metric | Original BEST | Normalized BEST/LATEST |
|---|---:|---:|
| Upsample input RMS (mean of per-batch RMS values) | 1.68547 | 0.08631 |
| ResidualPhi convolution output RMS | 1.68497 | 0.12743 |
| ResidualPhi blended output RMS | 0.08808 | 0.05416 |
| Cosine between upsample input and convolution output | -0.99455 | -0.54378 |
| Relative RMS of conv(x) + x | 0.10439 | 1.25471 |

The original checkpoints exhibit near-Identity cancellation in ResidualPhi. The normalized checkpoints do not: their convolution output is only moderately anti-correlated with its input, and conv(x) + x is larger than the input RMS. Therefore, the normalized model's smaller L1 contribution is **not** explained by the old near-perfect ResidualPhi cancellation geometry. The upstream codebook and upsampling path are already much lower scale and much lower rank.

The ResidualPhi RMS/cosine values in the supplied JSON are arithmetic averages of per-batch metrics, not exact token-weighted global aggregates. The updated diagnostic script now accumulates squared norms and dot products across all valid scalars for exact split-wide RMS/cosine/relative-error estimates. This changes aggregation precision, not the qualitative conclusion above.

### Interpretation and next controlled experiment

The combined evidence gives a more precise picture:

1. Encoder output statistics are nearly unchanged.
2. The learned downsampling path fails to recover/expand feature rank after its first operation; the sharp divergence versus the original run appears at the second Conv1d (length 8).
3. The final L1 vector has effective rank only 16.98 / 384.
4. The codebook then has effective rank 14.28 / 384 and 3,986 dead/near-zero entries, coincident with underflowed EMA counts.
5. The upsampling path further compresses the representation before the final contribution; ResidualPhi is no longer operating in the old near-cancellation regime.

This is stronger evidence than the earlier provisional diagnosis based only on low codebook perplexity. It supports the working hypothesis that the learned inter-stage normalization setup changes the residual geometry, producing a low-rank L1 distribution that is poorly served by the current 4,096-entry EMA codebook with dead-code restart disabled. It does not yet isolate the causal contribution of each GroupNorm placement.

**Do not change several factors at once.** The next controlled study should separate the two independent switches already present in the implementation:

| Inter-stage GroupNorm (learned_l1_cascade_norm) | Final downsample GroupNorm (learned_l1_cascade_norm_final) | Purpose |
|---|---|---|
| false | false | Original cascade baseline |
| true | false | Isolate inter-stage down/up GroupNorm |
| false | true | Isolate final L1-vector GroupNorm |
| true | true | Existing normalized EXP-2 result |

Keep the reused Stage-1 checkpoint, data, seed, k-means calibration, optimizer, learning-rate schedule, Gaussian objective and all other settings identical. First use a short pilot to inspect stage-wise rank and codebook active entries, then extend only the most informative configuration. The final decision should still be based on full-validation reconstruction and stable codebook use, not rank or perplexity alone.

### Diagnostic-script report correction

Inspection of the four supplied JSON files found that the first script version appended a down/up layer record once per validation batch (for example 3,392 down-stage rows for 8 operations × 424 batches). The embedded activation object was correctly accumulated over the full split, but the duplicated per-row input_rms, output_rms, rms_gain and parameter fields were batch-level. The analysis above deduplicates operations and uses the split-wide activation.rms values to calculate aggregate stage gains; it does not treat the first repeated row's gain as a split-wide gain.

The script has now been corrected to emit one row per actual operation and to calculate input_rms, output_rms and rms_gain from split-wide activation statistics. ResidualPhi RMS/cosine aggregation is also now token-weighted over all valid scalar elements rather than an unweighted mean of batch metrics. A regression test covers stage deduplication and aggregate RMS calculation.

Code changes:
- f6a27608c35219d318d3312ab8709fdaefba15ab — aggregate stage and ResidualPhi metrics globally.
- ab7ecb48cdabeb7cabaef07dce74c4d4a3fb9d02 — add regression test for aggregation and deduplication.
- b5b5a67735009456c84c2af6e914856868dbbcab — correct the regression test's aggregate RMS expectation.

The latest code commit b5b5a67735009456c84c2af6e914856868dbbcab passed the complete GitHub Actions workflow: compileall succeeded and 84 tests passed in 3.18 seconds.


## 13.38. Wavelet-based alternative to NCM Stage 2 (2027-01-01)

### Назначение и границы эксперимента

По запросу пользователя подготовлена отдельная экспериментальная реализация Stage 2, в которой многоуровневое разложение NCM residual hierarchy заменено фиксированным ортонормальным Haar wavelet transform.

Это **альтернативная ветка исследования, а не утверждённая замена NCM в основной архитектуре CDLM**. Эксперимент использует уже существующие Stage-1 Encoder/Decoder и их continuous checkpoint, чтобы изолировать изменение Stage-2 представления/квантования. Stage 1 не переобучается с нуля, но Encoder и Decoder продолжают совместно оптимизироваться на Stage 2.

Эксперимент не реализует CDLM Diffusion Decoder, semantic merge или cyclic refinement. Он не меняет утверждённую последовательность этапов CDLM и не доказывает, что волновые полосы автоматически соответствуют семантическим компонентам текста.

### 13.38.1. Выбранное wavelet-разложение

Вход Encoder:
\[
Z \in \mathbb{R}^{B \times T \times D}.
\]

Используется однострочное, критически дискретизированное ортонормальное Haar DWT вдоль оси последовательности \(T\), независимо для каждого канала \(D\). Для каждой пары позиций:

\[
a_j = \frac{x_{2j}+x_{2j+1}}{\sqrt{2}},
\qquad
d_j = \frac{x_{2j}-x_{2j+1}}{\sqrt{2}}.
\]

Низкочастотное приближение рекурсивно раскладывается дальше. Выходные полосы расположены coarse-to-fine:

\[
[A_L,\ D_L,\ D_{L-1},\ldots,D_1].
\]

Для текущего контекста \(T=128\) и трёх уровней получаются четыре полосы с длинами 16, 16, 32 и 64; суммарное число коэффициентных векторов остаётся равным 128. Само DWT не сжимает и не удаляет информацию: до квантования обратное Haar-преобразование восстанавливает вход с точностью float arithmetic. Потери появляются при последующем VQ.

Обратное преобразование строит представление из квантованных полос. Поддерживаются частичные coarse-to-fine префиксы: сначала только \(A_L\), затем добавляется \(D_L\), далее \(D_{L-1}\), затем \(D_1\). Для отсутствующих detail-полос при частичной реконструкции используются нулевые коэффициенты.

Требование к длине: \(T\) должно делиться на \(2^L\). Текущий эксперимент использует контекст 128 и \(L=3\). Валидность коэффициента распространяется по receptive pair: коэффициент считается валидным, если исходный интервал содержит хотя бы один непаддинговый токен; padded encoder positions предварительно зануляются.

### 13.38.2. Квантование и обучение Stage 2

Каждая wavelet-полоса имеет **собственный независимый EMA Vector Quantizer / codebook**. Текущий default — 4096 entries на каждую из четырёх полос.

Отличия от NCM tokenizer:
- нет последовательной residual-декомпозиции между уровнями;
- нет вычитания вклада предыдущего уровня перед квантованием следующего;
- нет NCM learned L1 down/up cascade;
- каждая полоса квантуется независимо в своём коэффициентном пространстве;
- итоговый непрерывный latent восстанавливается суммирующим inverse DWT, а не сложением upsampled residual contributions.

Каждый codebook независимо инициализируется k-means++ по коэффициентам соответствующей полосы, полученным из Stage-1 Encoder. В отличие от sequential NCM k-means calibration, при инициализации одной полосы не вычитается contribution из входа следующей.

Во время Stage 2:
- Encoder → Haar DWT → independent EMA VQ per band → inverse DWT → общий исходный Decoder;
- reconstruction objective — token-level cross-entropy;
- commitment loss усредняется по всем валидным коэффициентным полосам;
- EMA каждого codebook обновляется на всех полосах;
- для text reconstruction равномерно выбирается префикс от 1 до \(L+1\) полос, если --prefix-sampling uniform; full всегда использует все полосы;
- опционально сохраняется Gaussian moment regularization фактического полного восстановленного latent \(Z_{\text{hat}}\), по умолчанию вес 0.1 и ramp 2000 шагов, чтобы сопоставлять этот интерфейс с текущими Gaussian Stage-2 экспериментами.

Текущие стартовые defaults (экспериментальные, не утверждённые архитектурные константы): Haar levels 3, 4 codebooks × 4096 entries, EMA decay берётся из Stage-1 config (если не переопределён), commitment cost берётся из Stage-1 config, restart threshold 0.0, batch 16, gradient accumulation 2, 30 000 Stage-2 optimizer steps, AdamW LR 3e-4, warmup 2 000, schedule horizon 200 000, seed 42, k-means calibration 512 batches / не более 8 192 vectors на каждую полосу.

### 13.38.3. Реализация и проверки

- Кодовая ветка: dev/wavelet-stage2.
- База: dev/ncm-exp2-l1-cascade-norm at b5b5a67735009456c84c2af6e914856868dbbcab.
- Текущий HEAD на момент фиксации: b2498f8d78afc0f33bab1942704304777cf078cf.
- Wavelet transform и модель: cdlm/ncm_tokenizer/wavelet.py.
- Stage-2 trainer: scripts/train_wavelet_stage2.py.
- Full-split evaluator: scripts/evaluate_wavelet_stage2.py.
- Unit tests: tests/test_wavelet_stage2.py.
- CI workflow NCM tokenizer checks расширен для push и pull request в dev/wavelet-stage2.

Проверено GitHub Actions для трёх последовательных коммитов wavelet-ветки:
- run #91 / commit 52a65208f11133efc18e3bb74f0008a3bad5a4ff: compileall успешно, 91 tests passed;
- run #92 / commit 79c40030ada33ecd601131534dda9b42bff688d8: compileall успешно, 91 tests passed;
- run #93 / HEAD b2498f8d78afc0f33bab1942704304777cf078cf: compileall успешно, 91 tests passed in 3.12s.

Эти проверки выполнялись в GitHub Actions на CPU. Полное обучение, k-means calibration на пользовательской машине, CUDA/BF16 run и полная validation wavelet-модели **ещё не запускались**. CI подтверждает unit-level transform/model behavior и корректность Python-кода, но не подтверждает качество текстовой реконструкции или полезность разложения.

### 13.38.4. Получение ветки и Stage-2 training

Dataset data/ncm-wikipedia-ru-128 и Stage-1 continuous checkpoint от Gaussian EXP-2 должны уже существовать. Не переключать ветку при наличии незакоммиченных изменений.

~~~bash
git status --short --branch
git fetch origin
git switch --track -c dev/wavelet-stage2 origin/dev/wavelet-stage2
~~~

В новом терминале активировать окружение:

~~~bash
source .venv/bin/activate
~~~

Запуск Stage 2:

~~~bash
source .venv/bin/activate

python scripts/train_wavelet_stage2.py \
  --stage1-checkpoint runs/ncm-gaussian-exp2-stage1-meanvar-stage2-final/stage1/checkpoints/best.pt \
  --data-dir data/ncm-wikipedia-ru-128 \
  --run-dir runs/wavelet-haar-d384-stage2 \
  --wavelet-levels 3 \
  --codebook-size 4096 \
  --batch-size 16 \
  --grad-accum-steps 2 \
  --steps 30000 \
  --schedule-steps 200000 \
  --warmup-steps 2000 \
  --eval-steps 1000 \
  --eval-batches 32 \
  --kmeans-init-batches 512 \
  --kmeans-max-vectors 8192 \
  --gaussian-final-weight 0.1 \
  --gaussian-ramp-steps 2000
~~~

Trainer проверяет совместимость Stage-1 checkpoint с dataset metadata и строго загружает Encoder/Decoder. Он отказывается использовать непустую --run-dir, чтобы не перезаписывать существующие результаты. Выбрать новый путь для каждого отдельного запуска.

### 13.38.5. Полная evaluation после обучения

После завершения обучения выполнить отдельную полную evaluation без повторного обучения и без EMA updates:

~~~bash
source .venv/bin/activate

python scripts/evaluate_wavelet_stage2.py \
  --checkpoint runs/wavelet-haar-d384-stage2/stage2/checkpoints/best.pt \
  --data-dir data/ncm-wikipedia-ru-128 \
  --split validation \
  --max-batches 0 \
  --batch-size 16 \
  --device cuda \
  --amp bf16 \
  --output runs/wavelet-haar-d384-stage2/validation-full.json
~~~

Evaluator сохраняет CE, token accuracy и exact-sequence accuracy для каждого wavelet prefix, final full-band metrics, per-band codebook utilization/perplexity и Gaussian moment diagnostics полного восстановленного latent. --max-batches 0 означает весь split. Output-файл не перезаписывается, если уже существует.

### 13.38.6. Что необходимо установить экспериментально

Основная гипотеза — заранее заданный ортогональный frequency/scale basis может сделать разделение coarse и detail информации более устойчивым, чем обучаемая NCM residual hierarchy. Но Haar DWT разделяет изменения по позиции, а не по гарантированным семантическим категориям. Низкие частоты не следует заранее трактовать как «тему», а высокие — как «слова» или «детали смысла».

После запуска сравнить с NCM Stage 2 на том же Stage-1 checkpoint, tokenizer, dataset revision/splits, seed, optimizer, token exposure и validation protocol:
1. Full-band L4 CE / token accuracy / exact-sequence accuracy.
2. CE и accuracy каждого из четырёх coarse-to-fine prefixes.
3. Per-band input RMS, coefficient variance/effective rank и codebook utilization/perplexity.
4. Финальные Gaussian moments и сохранность информации в полном восстановленном \(Z_{\text{hat}}\).
5. Устойчивость обучения и наличие dead/underflowed EMA entries.

Не объявлять wavelet-вариант лучше NCM только по обратимости DWT или низкому moment loss. Решение зависит прежде всего от реконструкции и от качества интерфейсного представления для следующей модели. NCM baseline и его checkpoints сохраняются неизменными.


## 13.39. Wavelet Stage 2 objective and schedule corrections (2027-01-01)

A post-run review of the first 30k-step Haar Stage 2 experiment identified two training-configuration defects. The original run reached best validation CE 3.2558, but coarse-prefix reconstruction remained weak and the final accuracy degraded after its early plateau. Those metrics are diagnostic only and must not be interpreted as a controlled comparison with NCM.

Corrections on `dev/wavelet-stage2`:

1. **Commitment weighting.** `WaveletQuantizedAutoencoder.commitment_loss` remains the raw mean squared distance between valid encoder coefficients and their assigned EMA code vectors, averaged across bands. The trainer now applies `model.commitment_cost` when composing the total loss:
   `CE + commitment_cost * commitment_loss + ramped_gaussian_weight * gaussian_loss`.
   The value comes from the reused Stage-1 config (0.25 in the current checkpoint), unless explicitly overridden with `--commitment-cost`. The metrics log both the raw `train_commitment_loss` and its weighted contribution `train_weighted_commitment_loss`.

2. **Learning-rate schedule horizon.** `--schedule-steps` now defaults to `--steps`, rather than a fixed 200,000 steps. An explicitly supplied larger horizon remains supported for experiments that intentionally want a slower LR decay. For a 30,000-step run, the default cosine schedule now spans 30,000 steps.

Regression tests cover both the commitment coefficient and schedule default/override. The changes do not alter the Haar transform, coefficient ordering, codebooks, prefix sampling policy, Stage-1 checkpoint, or dataset.

Recommended fresh run (do not reuse a non-empty run directory):

```bash
python scripts/train_wavelet_stage2.py \
  --stage1-checkpoint runs/ncm-gaussian-exp2-stage1-meanvar-stage2-final/stage1/checkpoints/best.pt \
  --data-dir data/ncm-wikipedia-ru-128 \
  --run-dir runs/wavelet-haar-d384-stage2-corrected \
  --wavelet-levels 3 \
  --codebook-size 4096 \
  --batch-size 16 \
  --grad-accum-steps 2 \
  --steps 30000 \
  --schedule-steps 30000 \
  --warmup-steps 2000 \
  --eval-steps 1000 \
  --eval-batches 32 \
  --kmeans-init-batches 512 \
  --kmeans-max-vectors 8192 \
  --gaussian-final-weight 0.1 \
  --gaussian-ramp-steps 2000
```

The previous run and its checkpoints are preserved as the uncorrected baseline. No claim that these fixes improve validation metrics should be made until the corrected run has completed and has been evaluated on the same validation protocol.


## 13.40. Frozen Haar Wavelet feasibility probe (2027-01-01)

A fast diagnostic was added to separate the mathematical/value of the fixed Haar decomposition and independent VQ codebooks from Stage-2 gradient training.

Script: `scripts/probe_frozen_wavelet.py` on `dev/wavelet-stage2`.

Protocol:
- Load the existing `stage='continuous'` Stage-1 checkpoint and freeze both Encoder and Decoder.
- Calibrate one independent codebook per Haar coefficient band from the training split using K-means. This is data-dependent codebook initialization only; it performs no gradient updates.
- Keep the model in eval mode. No optimizer is created, and EMA codebooks are not updated on validation.
- Evaluate the unquantized Stage-1 Encoder→Decoder baseline and each quantized coarse-to-fine prefix on a bounded validation subset.
- Report per-band coefficient RMS, quantization RMSE/relative RMSE, codebook usage/utilization/perplexity, plus the numerical Haar round-trip RMSE.
- Output is a JSON report. The output path must not already exist.

Quick defaults are deliberately smaller than the full Stage-2 training setup: 1024 entries per band, 128 K-means calibration batches, at most 2048 calibration vectors per band, 10 K-means iterations, and 32 validation batches. This is a feasibility probe, not the final 4096-entry tokenizer comparison. For a stronger diagnostic, increase calibration vectors or codebook size and/or run full validation with `--eval-batches 0`.

Quick command:

```bash
python scripts/probe_frozen_wavelet.py \\
  --stage1-checkpoint runs/ncm-gaussian-exp2-stage1-meanvar-stage2-final/stage1/checkpoints/best.pt \\
  --data-dir data/ncm-wikipedia-ru-128 \\
  --output runs/frozen-wavelet-probe-1024/metrics.json \\
  --device cuda \\
  --amp bf16 \\
  --wavelet-levels 3 \\
  --codebook-size 1024 \\
  --batch-size 16 \\
  --kmeans-init-batches 128 \\
  --kmeans-max-vectors 2048 \\
  --kmeans-iters 10 \\
  --eval-batches 32 \\
  --seed 42
```

Interpretation:
- Compare `baseline_unquantized.ce` with prefix 4 CE. This is the direct cost of wavelet-band quantization at the selected codebook rate.
- Compare prefix 1/2/3/4 to see whether coarse-to-fine prefixes progressively contribute useful information.
- Use relative quantization RMSE and codebook perplexity/utilization to spot poorly represented or underused bands.
- `haar_roundtrip_rmse` should be close to numerical precision and is not a measure of lossy quantization quality.
- A successful round trip alone does not establish semantic usefulness. Decide whether to proceed based on the frozen decoder's reconstruction metrics and the incremental value of each prefix.

This probe does not replace Stage 2. A poor frozen result may be improved by adapting the decoder, but that is a separate ablation and should only be attempted after this baseline is recorded.


## 13.41. Product-quantized Haar bands with decoder-only adaptation (2027-01-01)

The frozen single-codebook-per-band probe was a negative result at its tested bitrate: with a 1024-entry codebook and one index per 384-D coefficient, the entire sequence used 1,280 index bits, relative coefficient RMSE stayed around 0.70 after improved K-means calibration, and the frozen Stage-1 decoder reconstructed poorly. This does not isolate whether the information was destroyed by the low-capacity quantizer or whether the pretrained decoder was simply mismatched to quantized latents.

A higher-capacity, better-isolated experiment is implemented on `dev/wavelet-stage2`:

- Module: `cdlm/ncm_tokenizer/wavelet_pq.py`.
- Trainer: `scripts/train_wavelet_pq_decoder_only.py`.
- Tests: `tests/test_wavelet_pq.py`.
- Haar decomposition remains fixed, orthonormal, and unchanged.
- Each 384-D coefficient vector is split into 8 disjoint 48-D subspaces. Every subspace has its own 256-entry K-means-initialized EMA VQ codebook; there are 8 codebooks per wavelet band, 32 in total for 4 bands.
- Each subspace index costs 8 bits, so the nominal index payload is 8 × 8 × 128 = 8,192 bits per 128-position sequence (excluding codebook storage and any container/metadata overhead). This is 6.4× the original single-index-per-vector probe. It is not a claim of equal rate to NCM; the final comparison must calculate the actual NCM index payload from its configured codebook sizes and valid code counts.
- Encoder and product codebooks are frozen after K-means calibration. Only the Stage-1 Decoder is trained.
- Every training batch supervises all four coarse-to-fine prefixes with the mean of their token cross-entropies. This prevents a random prefix draw from leaving some scales under-supervised.
- Before the first optimizer update, the trainer logs and saves a step-0 baseline. Best checkpoint selection uses mean CE over all four prefixes, so the adaptation is not allowed to select a checkpoint based only on full-band CE.
- Validation logs include a continuous-latent decoder control, every prefix CE/token accuracy, per-band quantization RMSE, and subspace codebook usage/perplexity. At step 0 this control is the original Stage-1 Encoder→Decoder baseline; after adaptation it uses the current Decoder on unquantized Encoder features and must not be mistaken for an unchanged Stage-1 reference.
- The run directory must be fresh. This experiment is an ablation, not yet an approved replacement for NCM or the earlier Wavelet Stage 2 implementation.

Recommended quick run on the existing D384 / context-128 setup:

~~~bash
python scripts/train_wavelet_pq_decoder_only.py \
  --stage1-checkpoint runs/ncm-gaussian-exp2-stage1-meanvar-stage2-final/stage1/checkpoints/best.pt \
  --data-dir data/ncm-wikipedia-ru-128 \
  --run-dir runs/wavelet-pq-decoder-only-d384 \
  --device cuda \
  --amp bf16 \
  --wavelet-levels 3 \
  --num-subspaces 8 \
  --codebook-size 256 \
  --batch-size 16 \
  --grad-accum-steps 1 \
  --steps 10000 \
  --schedule-steps 10000 \
  --warmup-steps 500 \
  --learning-rate 1e-4 \
  --min-learning-rate 1e-5 \
  --eval-steps 500 \
  --eval-batches 32 \
  --kmeans-init-batches 512 \
  --kmeans-max-vectors 16384 \
  --kmeans-iters 10 \
  --seed 42
~~~

Interpretation:
1. Compare step-0 full-prefix CE with the best full-prefix CE. Decoder adaptation should produce a clear decrease; otherwise the selected PQ representation is not usable by the current decoder. Step 0 also records the original Stage-1 continuous-latent baseline.
2. Compare step-0 and best mean-prefix CE. Since this is the optimized metric, improvement should appear here as well.
3. Check all four prefix metrics. Full-band progress with no coarse-prefix improvement means the desired hierarchy remains weak.
4. Check per-band relative quantization RMSE and subspace perplexity. If PQ still has large distortion or collapsed subspaces, consider changing the quantizer before any encoder unfreezing.
5. The script's bounded validation (32 batches by default) is for iteration speed. After training, use `scripts/evaluate_wavelet_pq_decoder_only.py` with `--max-batches 0` for full-split validation without further optimization.

Full validation command:

~~~bash
python scripts/evaluate_wavelet_pq_decoder_only.py \
  --checkpoint runs/wavelet-pq-decoder-only-d384/stage2/checkpoints/best.pt \
  --data-dir data/ncm-wikipedia-ru-128 \
  --output runs/wavelet-pq-decoder-only-d384/validation-full.json \
  --device cuda \
  --amp bf16 \
  --batch-size 16 \
  --max-batches 0
~~~

CI validates CPU unit tests and Python compilation only. It does not execute this calibration/training workload or establish GPU memory/runtime behavior. No claim of successful training or improved reconstruction is made until the user's CUDA run completes.

## 13.42. Full-validation results for Wavelet PQ decoder-only adaptation (2027-01-01)

The user completed the 10,000-step decoder-only experiment using fixed Haar DWT, 8-way product quantization per band, and a frozen Stage-1 encoder/codebooks. The full validation evaluator (--max-batches 0) reported:

- Continuous-latent control CE after decoder adaptation: 0.00011. The adapted decoder still reconstructs essentially perfectly when given the original unquantized Stage-1 encoder features.
- Nominal Wavelet PQ payload: 8,192 index bits per 128-token sequence.
- Prefix 1 (A3): CE 6.76097, token accuracy 13.04%, exact-sequence accuracy 0.12%.
- Prefix 2 (A3 + D3): CE 5.98555, token accuracy 18.17%, exact-sequence accuracy 0.12%.
- Prefix 3 (+ D2): CE 4.94965, token accuracy 27.65%, exact-sequence accuracy 0.12%.
- Prefix 4 (+ D1): CE 3.78749, token accuracy 41.05%, exact-sequence accuracy 0.12%.
- Mean of the four Wavelet prefix CEs: 5.370915.
- Per-band relative quantization RMSE: A3 0.7022, D3 0.6946, D2 0.7084, D1 0.7218.
- Mean subspace perplexity: A3 227.1, D3 226.3, D2 219.6, D1 194.6.
- Mean subspace utilization: 98.8%, 97.8%, 98.9%, 99.5%, respectively.

On the bounded training-time validation slice (32 batches), full-prefix CE improved from 6.50539 at step 0 to 3.74964 at step 10,000, token accuracy improved from 22.46% to 41.54%, and mean four-prefix CE improved from 8.59746 to 5.32025. Full validation confirms that the improvement generalizes to the entire validation split; it is not merely a small-slice artifact.

### Interpretation

1. **The PQ codebooks are not collapsing.** Nearly all subspace entries are used and average perplexity is close to the 256-entry capacity. The remaining large relative RMSE (~0.70) indicates substantial coefficient distortion despite good assignment utilization.
2. **The quantized representation contains recoverable text information.** Decoder-only adaptation improves every prefix materially while the Encoder and all codebooks remain frozen.
3. **The quantization interface remains the bottleneck.** The current decoder still achieves CE 0.00011 on continuous latents, but CE 3.78749 / 41.05% token accuracy on the full PQ representation. The difference is attributable to quantized-latent information loss and the representational mismatch introduced by fixed Haar + block PQ, not decoder forgetting.
4. **Nominal bitrate is close to NCM.** For the D384/context-128 NCM configuration with levels (1, 8, 16, 24, 32, 40, 52, 64, 76, 92, 108, 128), there are 641 discrete indices. With 4096-entry codebooks this is 641 × 12 = 7,692 nominal index bits per sequence. Wavelet PQ uses 8,192 bits, about 6.5% more. This makes the gap important, although it is not a perfectly controlled head-to-head: NCM uses 12 learned residual levels and full end-to-end Stage-2 optimization, while this Wavelet experiment freezes Encoder and codebooks and has four Haar bands.
5. The recorded L1-normalized EXP-2 NCM full-validation result was final L12 CE 0.07154982, token accuracy 98.4776%, exact-sequence accuracy 22.5816%, and mean 12-prefix CE 3.69763199 on 6,771 validation sequences (§13.35). The Wavelet full-prefix CE and token accuracy are therefore far from replacement quality, even though its within-experiment learning curve is strong. Prefix-average values are not directly identical objectives (4 vs 12 prefixes).

### Decision

- Do not replace or alter the NCM path. Preserve all NCM checkpoints and configs.
- Do not run another decoder-only extension with the same frozen Encoder/codebooks; the observed curve is already flattening and the main quantization distortion is unchanged.
- If the project elects to allow exactly one final Wavelet feasibility experiment, the informative next ablation is to keep Haar fixed and the PQ bitrate unchanged, but unfreeze the Stage-1 Encoder together with the Decoder so the latent distribution can adapt to the PQ subspaces. Compare full validation against the same NCM baseline. If end-to-end adaptation cannot close most of the gap, archive fixed-Haar PQ as a failed alternative rather than trying more LR/codebook calibration variants.
- The current result proves that fixed Haar + PQ has a learnable decoder interface and preserves some useful information; it does **not** prove competitive tokenizer quality or semantic coarse-to-fine organization.


## 13.43. Final decision: archive the fixed-Haar Wavelet Stage-2 direction (2027-01-01)

**Status: CLOSED / ARCHIVED. No further Wavelet training runs are planned for this project line.**

After the frozen single-VQ probe, improved K-means calibration, product quantization, decoder-only adaptation and full-split validation, the fixed-Haar Wavelet tokenizer direction is not competitive enough to justify further engineering or GPU time.

Final measured Wavelet PQ full-validation metrics (§13.42):
- Full-band CE 3.78749, token accuracy 41.05%, exact-sequence accuracy 0.12%.
- Four-prefix mean CE 5.370915.
- Relative coefficient quantization RMSE remains 0.6946–0.7218 despite 97.8–99.5% subspace codebook utilization.
- Nominal index payload 8,192 bits/sequence.

Recorded full-validation NCM L1-normalized EXP-2 reference (§13.35):
- Final L12 CE 0.07154982, token accuracy 98.4776%, exact-sequence accuracy 22.5816%.
- Nominal index payload for the configured 641 indices and 4096-entry codebooks: 7,692 bits/sequence.

The bitrate is close (Wavelet PQ is about 6.5% higher), while the reconstruction gap is decisive. Prefix means are not directly identical objectives (4 Wavelet prefixes versus 12 NCM levels), and the experiments do not constitute a perfectly controlled head-to-head training comparison. Nonetheless, the full-prefix CE/token-accuracy gap is too large to justify another round of fixed-Haar PQ tuning under the current project constraints.

What the experiments established:
1. Haar DWT/IDWT is numerically correct and energy preserving.
2. Product quantization activates its codebooks effectively.
3. A decoder can learn to use the quantized Wavelet representation, and every prefix improves during decoder-only adaptation.
4. Even after these measures, quantization distortion remains large and text reconstruction remains far behind NCM at a similar nominal index bitrate.
5. The coarse prefix remains weak and the desired semantic coarse-to-fine hierarchy was not demonstrated.

Project decision:
- Retain NCM as the active tokenizer/Stage-2 direction.
- Do not schedule the proposed final end-to-end Encoder+Decoder Wavelet training experiment.
- Do not spend additional compute on more Haar levels, K-means calibration, learning-rate variations, or extensions of the same fixed-Haar/PQ setup.
- Keep the existing `dev/wavelet-stage2` branch and its code as a historical reproducibility record. It is inactive and should not receive further feature work. The branch is intentionally preserved rather than deleted, so the negative results and implementation history remain inspectable.
- Preserve all NCM branches, checkpoints, and experiment artifacts unchanged.

Reopening this direction would require a materially different hypothesis and a strong reason to expect a substantial improvement at matched bitrate—not another tuning iteration of the experiments documented in §§13.38–13.42.

## 13.44. Fourier-based latent representation — three matched axis experiments (2027-01-01)

### Статус решения

**Решение пользователя:** после признания фиксированного Haar/Wavelet направления нецелесообразным проверить Fourier-based разложение вместо привычной residual hierarchy NCM. Сохранение уровневой/coarse-to-fine структуры не является обязательным требованием для этого исследования.

Создана отдельная кодовая ветка:

- Branch: `dev/fourier-representation-study`.
- Base code branch: `dev/ncm-exp2-l1-cascade-norm`.
- Base commit: `b5b5a67735009456c84c2af6e914856868dbbcab`.
- Implementation commit: `c26cad520eb0185136f6f2937151904431c75dc9`.
- Follow-up naming/CI commit: `668637d6697d0b9ca06c514ac07ba8cf5b5d6741`.
- FFT-kernel optimization and explicit basis-equivalence test: `76773cc29c3a6df0e2bcbd369ba2daa7f64b834d`.
- Canonical documentation remains this file in `dev/docs-source-of-truth`.

Это исследование проверяет альтернативное компактное латентное представление на Stage 2. Оно **не реализует Diffusion Decoder, semantic merge или cyclic refinement** и пока не меняет целевую архитектуру CDLM за пределами экспериментального пути представления латентов.

### Три сравниваемых варианта

В модуле `cdlm/ncm_tokenizer/fourier.py` реализован shape-preserving ортонормированный вещественный Fourier basis на основе `torch.fft.rfft/irfft`. Он эквивалентен вещественной форме DFT: коэффициенты расположены как DC, пары cosine/sine для частот и Nyquist-компонента для чётных размеров. Преобразование остаётся вещественным, не хранит дублирующие комплексно-сопряжённые коэффициенты, сохраняет исходную форму и имеет точное обратное преобразование с точностью до численной ошибки. Плотная матрица базиса оставлена только как reference implementation для теста соответствия коэффициентов.

Вход и выход transform имеют одинаковую форму `[B,T,D]`. Проверяются три режима:

1. **sequence** — Fourier decomposition вдоль оси последовательности `T`; feature/channel dimension не преобразуется.
2. **channels** — Fourier decomposition вдоль оси feature channels `D`; последовательностная ось не преобразуется.
3. **both** — separable Fourier decomposition сначала вдоль `T`, затем вдоль `D`; обратное преобразование выполняется в обратном порядке.

Это три альтернативных режима одного transform, а не три последовательных стадии одной модели. Никакая residual hierarchy или обязательное coarse-to-fine расписание уровней здесь не используется.

### Общая quantization interface и сопоставимость

После transform каждый coefficient row имеет размерность `D` и квантуется одной и той же Product Quantization схемой:

- 8 disjoint subspaces на каждую coefficient row;
- размерность subspace для D384 — 48;
- независимый EMA codebook размера 256 в каждом subspace;
- 8 bits на один subspace index;
- при context length 128 — 128 coefficient rows × 8 indices × 8 bits = **8,192 nominal bits per sequence**.

Это одинаковый номинальный bitrate для всех трёх Fourier режимов. Для ориентира: записанная NCM-128-D384 конфигурация имеет 641 indices с 4096-entry codebooks, то есть 7,692 nominal bits/sequence. Fourier PQ использует примерно на 6.5% больше nominal index bits; поэтому прямое сравнение с NCM нужно трактовать как близкое по bitrate, но не абсолютно rate-matched. Основное причинное сравнение трёх Fourier вариантов остаётся rate-matched.

Padding semantics:

- при `channels` последовательностная позиция сохраняет локальную поддержку, поэтому padded positions исключаются из quantizer assignments и EMA updates;
- при `sequence` и `both` каждый coefficient по оси sequence имеет глобальную поддержку по всему chunk, поэтому все frequency rows непустого примера участвуют в quantization; полностью padded примеры исключаются.

### Реализация

Добавлены:

- `cdlm/ncm_tokenizer/fourier.py` — real Fourier basis, обратимое преобразование, PQ quantizer и FourierTokenizer;
- `scripts/train_fourier_tokenizer.py` — k-means++ initialization, совместное Stage-2 обучение Encoder/Decoder с EMA PQ, reconstruction CE, commitment loss и одинаковым Gaussian final-output regularizer;
- `scripts/evaluate_fourier_tokenizer.py` — отдельная полная evaluation;
- `tests/test_fourier_tokenizer.py` — orthonormality, inverse round-trip, три режима, gradients, encode/decode consistency и padding masks;
- `.github/workflows/ncm-tokenizer-checks.yml` — CPU compileall/pytest для новой ветки.

Stage-1 continuous checkpoint используется как одинаковая начальная точка во всех трёх запусках. Encoder и Decoder переносятся строго; PQ codebooks заново калибруются k-means++ по Fourier coefficients train split. Затем Encoder и Decoder совместно обучаются через straight-through quantization; codebooks обновляются EMA.

### Matched experimental protocol

Источник для всех трёх запусков:

- Stage-1 checkpoint: `runs/ncm-gaussian-exp2-stage1-meanvar-stage2-final/stage1/checkpoints/best.pt`;
- dataset/tokenizer: `data/ncm-wikipedia-ru-128/`;
- context length: 128;
- embedding dimension: 384;
- seed: 42;
- physical batch: 16;
- gradient accumulation: 2 (nominal effective batch 32);
- Stage-2 optimizer: AdamW, LR 3e-4, weight decay 0.01, betas 0.9/0.999;
- 30,000 optimizer steps; cosine schedule horizon 30,000; warmup 2,000; LR floor 3e-5;
- PQ: 8 subspaces × 256 codes;
- EMA decay/epsilon/restart threshold are taken from the same Stage-1 config unless explicitly overridden;
- sequential k-means++ initialization: 512 train batches, maximum 8,192 vectors per subspace, 10 iterations;
- reconstruction objective: token CE + commitment cost from the shared model config;
- Gaussian regularization on reconstructed continuous latent: weight 0.1, linear ramp 2,000 steps;
- quick validation: 32 batches each 1,000 steps; checkpoint selection by validation CE.

Only `--mode` differs between the three runs. Do not change data, checkpoint, seed, optimizer, quantizer, loss weights, or training budget between variants. Use a distinct run directory for each experiment; never overwrite existing checkpoints.

Commands (activate `.venv` in every new terminal):

**A. Fourier along sequence axis**

```bash
source .venv/bin/activate
python scripts/train_fourier_tokenizer.py \\
  --mode sequence \\
  --stage1-checkpoint runs/ncm-gaussian-exp2-stage1-meanvar-stage2-final/stage1/checkpoints/best.pt \\
  --data-dir data/ncm-wikipedia-ru-128 \\
  --run-dir runs/fourier-sequence \\
  --device cuda --amp bf16 \\
  --batch-size 16 --grad-accum-steps 2 \\
  --steps 30000 --schedule-steps 30000 --warmup-steps 2000 \\
  --learning-rate 3e-4 --min-learning-rate 3e-5 \\
  --num-subspaces 8 --codebook-size 256 \\
  --kmeans-init-batches 512 --kmeans-max-vectors 8192 --kmeans-iters 10 \\
  --gaussian-final-weight 0.1 --gaussian-ramp-steps 2000 --seed 42
```

**B. Fourier along feature-channel axis**

```bash
source .venv/bin/activate
python scripts/train_fourier_tokenizer.py \\
  --mode channels \\
  --stage1-checkpoint runs/ncm-gaussian-exp2-stage1-meanvar-stage2-final/stage1/checkpoints/best.pt \\
  --data-dir data/ncm-wikipedia-ru-128 \\
  --run-dir runs/fourier-channels \\
  --device cuda --amp bf16 \\
  --batch-size 16 --grad-accum-steps 2 \\
  --steps 30000 --schedule-steps 30000 --warmup-steps 2000 \\
  --learning-rate 3e-4 --min-learning-rate 3e-5 \\
  --num-subspaces 8 --codebook-size 256 \\
  --kmeans-init-batches 512 --kmeans-max-vectors 8192 --kmeans-iters 10 \\
  --gaussian-final-weight 0.1 --gaussian-ramp-steps 2000 --seed 42
```

**C. Fourier along both axes**

```bash
source .venv/bin/activate
python scripts/train_fourier_tokenizer.py \\
  --mode both \\
  --stage1-checkpoint runs/ncm-gaussian-exp2-stage1-meanvar-stage2-final/stage1/checkpoints/best.pt \\
  --data-dir data/ncm-wikipedia-ru-128 \\
  --run-dir runs/fourier-both \\
  --device cuda --amp bf16 \\
  --batch-size 16 --grad-accum-steps 2 \\
  --steps 30000 --schedule-steps 30000 --warmup-steps 2000 \\
  --learning-rate 3e-4 --min-learning-rate 3e-5 \\
  --num-subspaces 8 --codebook-size 256 \\
  --kmeans-init-batches 512 --kmeans-max-vectors 8192 --kmeans-iters 10 \\
  --gaussian-final-weight 0.1 --gaussian-ramp-steps 2000 --seed 42
```

After each run, evaluate the best checkpoint on the **full** validation split, not only the 32-batch training-time subset:

```bash
source .venv/bin/activate
python scripts/evaluate_fourier_tokenizer.py \\
  --checkpoint runs/fourier-sequence/stage2/checkpoints/best.pt \\
  --data-dir data/ncm-wikipedia-ru-128 --split validation \\
  --batch-size 16 --max-batches 0 --device cuda --amp bf16 \\
  --output runs/fourier-sequence/full-validation-best.json
```

Repeat the same command for `fourier-channels` and `fourier-both`, changing only the checkpoint/output paths. The current validation split has 6,771 sequences and 802,310 valid tokens (424 batches at batch size 16).

### Evaluation criteria

Compare the three Fourier variants on the same complete validation split:

1. final reconstruction CE, token accuracy and exact-sequence accuracy;
2. full quantization relative RMSE;
3. used-code counts, perplexity and effective utilization for each of the eight PQ subspaces;
4. Gaussian moments of the reconstructed `Z_hat`;
5. stability of the training curve and consistency between best and latest checkpoints.

Do not choose a variant based only on codebook utilization/perplexity or quick validation. Reconstruction quality is the primary criterion; codebook statistics, quantization distortion and Gaussian moments explain the behavior. Also inspect decoded text examples before declaring a winner.

The Fourier transform itself is invertible and norm-preserving; it does not guarantee that semantic information is localized in low/high frequencies or that coefficient rows have a useful semantic interpretation. That must be established experimentally.

### Verification status

GitHub Actions run `53192691623` for commit `668637d6697d0b9ca06c514ac07ba8cf5b5d6741` completed successfully: Python compileall passed and pytest reported **100 passed in 3.07s**. That run validated the preceding dense-matrix transform implementation. The subsequent FFT-kernel commit `76773cc29c3a6df0e2bcbd369ba2daa7f64b834d` adds the FFT/explicit-basis equivalence test. GitHub Actions run `53192925968` completed successfully: compileall passed and pytest reported **103 passed in 3.55s**. The latest Fourier implementation is therefore CI-green on CPU. No GPU calibration, training, or full validation has been run by the assistant. No GPU calibration, training, or full validation has been run by the assistant. The three experiments require the user's local dataset and Stage-1 checkpoint and must be run sequentially on the available GPU.


## 13.45. Fourier axis comparison: full validation results (2027-01-02)

### Статус и происхождение результатов

**Эксперименты завершены пользователем локально; результаты записаны по предоставленному терминальному выводу.** Это три полных validation evaluation для единого matched Fourier-протокола из §13.44. Assistant не запускал GPU training/evaluation и не имеет прямого доступа к локальным checkpoints/dataset.

Все три запуска использовали один Stage-1 checkpoint, один dataset, `seed 42`, CUDA BF16, batch 16 × gradient accumulation 2, 30,000 optimizer steps, AdamW (LR 3e-4, floor 3e-5, weight decay 0.01), PQ 8 × 256 и Gaussian final regularizer 0.1 с ramp 2,000 шагов. Полная validation оценка выполнена на 424 batches, 6,771 sequences и 802,310 valid tokens. Best checkpoints: `sequence` — step 30,000; `channels` — step 30,000; `both` — step 28,000.

### Сводные результаты

| Fourier mode | Validation CE ↓ | Token accuracy ↑ | Exact-sequence accuracy ↑ | Quantization relative RMSE ↓ | Gaussian moment loss ↓ | Mean variance (target 1.0) |
|---|---:|---:|---:|---:|---:|---:|
| sequence | 0.0008240843 | 99.98579% | 98.64126% | 0.698149 | 0.478845 | 0.536931 |
| channels | **0.0000224305** | **99.99988%** | **99.98523%** | **0.369909** | **0.074773** | **0.850716** |
| both | 0.0007177021 | 99.98841% | 98.77418% | 0.693029 | 0.472868 | 0.545743 |

На этом validation split Channels имеет примерно в 36.7 раза меньший CE, чем Sequence, и в 32.0 раза меньший CE, чем Both. Он также показывает меньшую coefficient quantization RMSE и лучшее соответствие указанным Gaussian moments.

### Codebook behavior и padding

| Mode | Per-subspace perplexity range | Effective utilization range | Assignments per subspace |
|---|---:|---:|---:|
| sequence | 251.69–254.51 | 98.32–99.42% | 866,688 |
| channels | 150.72–198.98 | 58.87–77.73% | 802,310 |
| both | 251.00–254.76 | 98.05–99.51% | 866,688 |

Во всех трёх режимах все 256 code IDs встречаются в каждом из восьми PQ subspaces. Однако Channels использует codebook менее равномерно, чем Sequence и Both. В этой оценке нет dead code IDs: каждый из 256 кодов был задействован в каждом subspace. Поэтому lower utilization здесь нельзя автоматически трактовать как codebook collapse. Sequence и Both демонстрируют высокую utilization, но заметно хуже восстанавливают текст; utilization сама по себе не является критерием выбора tokenizer.

Разница в assignments связана с padding semantics из §13.44: Channels сохраняет локальную поддержку по позициям последовательности и исключает padded rows; Sequence/Both создают frequency rows с глобальной поддержкой по chunk и квантуют все 128 rows непустых примеров. Фактический сериализованный bitrate с учётом длины и mask ещё отдельно не измерялся.

### Эмпирическая интерпретация

1. В рамках этих трёх запусков **Channels — явный лидер по reconstruction quality**: лучший full-validation CE, token accuracy, exact-sequence accuracy и quantization relative RMSE.
2. Channels также ближе к target variance 1.0 и имеет наименьший Gaussian moment loss.
3. Его PQ assignments распределены менее равномерно, но все 256 code IDs используются в каждом subspace. Это наблюдение, а не доказательство того, что менее равномерное распределение в целом предпочтительно.
4. Sequence и Both имеют почти максимальную effective utilization, но их reconstruction результаты близки друг к другу и существенно хуже Channels.
5. Результаты не показывают сами по себе, что частотные компоненты имеют семантический coarse-to-fine порядок или что Channels уже является подходящим latent для Diffusion Decoder.

### Ограничения и статус решения

- Это **один seed (42)** и один validation split; multi-seed stability и независимый test split не проверены.
- Fourier PQ nominal payload составляет 8,192 bits/sequence против 7,692 bits/sequence у записанной NCM reference-конфигурации (§13.44), то есть примерно на 6.5% больше. Сравнение между Fourier-вариантами matched по номинальному bitrate; прямое сравнение с NCM не является строго rate-matched.
- Не оценивались фактическое entropy-coded/serialized bitrate, downstream Diffusion Decoder, semantic merge или cyclic refinement.
- Следующие необходимые проверки перед архитектурным выбором: повторить Channels с несколькими seed, проверить независимый test split и провести сравнение с NCM при matched фактическом bitrate. Отдельно исследовать спектральные статистики и корреляции каналов, чтобы объяснить наблюдаемое преимущество.

**Текущий статус:** Channels фиксируется как *предварительный эмпирический лидер данного Fourier ablation*, а не как утверждённая замена NCM или окончательное архитектурное решение CDLM. Архитектуру CDLM не менять на основании только этих трёх запусков.

Полные per-subspace и Gaussian metrics сохранены в `results/fourier-axis-study-validation-2027-01-02.json` на ветке `dev/fourier-representation-study`. Кодовая ветка сохраняет training/evaluation implementation; настоящий раздел остаётся канонической записью результатов.
