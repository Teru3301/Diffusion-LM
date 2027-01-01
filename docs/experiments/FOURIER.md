# Журнал экспериментов: представления на основе преобразования Фурье

> **ЖУРНАЛ ЭКСПЕРИМЕНТОВ — АЛЬТЕРНАТИВНОЕ ЛАТЕНТНОЕ ПРЕДСТАВЛЕНИЕ.** Здесь собраны протоколы, запуски, диагностика, метрики, ограничения и выводы, относящиеся к этому направлению. Это исторические исследовательские записи, а не автоматически действующая спецификация архитектуры.
>
> Карта архитектуры: [ARCHITECTURE_MAP.md](../ARCHITECTURE_MAP.md). Подробное описание блоков: [ARCHITECTURE.md](../ARCHITECTURE.md). Общий индекс исследований: [EXPERIMENT_LOG.md](../EXPERIMENT_LOG.md).

Здесь собраны три Fourier-варианта по осям, matched-протокол, реализация, полная validation-оценка и ограничения вывода. Исходная нумерация сохранена (§§13.44–13.45).

---
## 13.44. Латентное представление на основе преобразования Фурье: три сопоставимых эксперимента по осям (2027-01-01)

### Статус решения

**Решение пользователя:** после признания фиксированного Haar/Wavelet направления нецелесообразным проверить Fourier-based разложение вместо привычной residual hierarchy NCM. Сохранение уровневой/от грубого к точному структуры не является обязательным требованием для этого исследования.

Создана отдельная кодовая ветка:

- Branch: `dev/fourier-representation-study`.
- Base code branch: `dev/ncm-exp2-l1-cascade-norm`.
- Base commit: `b5b5a67735009456c84c2af6e914856868dbbcab`.
- Реализация commit: `c26cad520eb0185136f6f2937151904431c75dc9`.
- Follow-up naming/CI commit: `668637d6697d0b9ca06c514ac07ba8cf5b5d6741`.
- FFT-kernel optimization and explicit basis-equivalence test: `76773cc29c3a6df0e2bcbd369ba2daa7f64b834d`.
- Canonical documentation remains this file in `dev/docs-source-of-truth`.

Это исследование проверяет альтернативное компактное латентное представление на Stage 2. Оно **не реализует Diffusion Декодер, semantic merge или cyclic refinement** и пока не меняет целевую архитектуру CDLM за пределами экспериментального пути представления латентов.

### Три сравниваемых варианта

В модуле `cdlm/ncm_tokenizer/fourier.py` реализован shape-preserving ортонормированный вещественный Fourier basis на основе `torch.fft.rfft/irfft`. Он эквивалентен вещественной форме DFT: коэффициенты расположены как DC, пары cosine/sine для частот и Nyquist-компонента для чётных размеров. Преобразование остаётся вещественным, не хранит дублирующие комплексно-сопряжённые коэффициенты, сохраняет исходную форму и имеет точное обратное преобразование с точностью до численной ошибки. Плотная матрица базиса оставлена только как reference реализация для теста соответствия коэффициентов.

Вход и выход transform имеют одинаковую форму `[B,T,D]`. Проверяются три режима:

1. **sequence** — Fourier decomposition вдоль оси последовательности `T`; feature/channel dimension не преобразуется.
2. **channels** — Fourier decomposition вдоль оси feature channels `D`; последовательностная ось не преобразуется.
3. **both** — separable Fourier decomposition сначала вдоль `T`, затем вдоль `D`; обратное преобразование выполняется в обратном порядке.

Это три альтернативных режима одного transform, а не три последовательных стадии одной модели. Никакая residual hierarchy или обязательное от грубого к точному расписание уровней здесь не используется.

### Общий интерфейс квантования и сопоставимость

После transform каждый coefficient row имеет размерность `D` и квантуется одной и той же Product Quantization схемой:

- 8 disjoint subspaces на каждую coefficient row;
- размерность subspace для D384 — 48;
- независимый EMA кодовая книга размера 256 в каждом subspace;
- 8 bits на один subspace index;
- при context length 128 — 128 coefficient rows × 8 indices × 8 bits = **8,192 nominal bits per sequence**.

Это одинаковый номинальный bitrate для всех трёх Fourier режимов. Для ориентира: записанная NCM-128-D384 конфигурация имеет 641 indices с 4096-entry кодовая книгаs, то есть 7,692 nominal bits/sequence. Fourier PQ использует примерно на 6.5% больше nominal index bits; поэтому прямое сравнение с NCM нужно трактовать как близкое по bitrate, но не абсолютно rate-сопоставимый. Основное причинное сравнение трёх Fourier вариантов остаётся rate-сопоставимый.

Padding semantics:

- при `channels` последовательностная позиция сохраняет локальную поддержку, поэтому padded positions исключаются из quantizer assignments и EMA updates;
- при `sequence` и `both` каждый coefficient по оси sequence имеет глобальную поддержку по всему chunk, поэтому все frequency rows непустого примера участвуют в quantization; полностью padded примеры исключаются.

### Реализация

Добавлены:

- `cdlm/ncm_tokenizer/fourier.py` — real Fourier basis, обратимое преобразование, PQ quantizer и FourierТокенизатор;
- `scripts/train_fourier_tokenizer.py` — k-means++ initialization, совместное Stage-2 обучение Энкодер/Декодер с EMA PQ, реконструкция CE, commitment loss и одинаковым Gaussian final-output regularizer;
- `scripts/evaluate_fourier_tokenizer.py` — отдельная полная evaluation;
- `tests/test_fourier_tokenizer.py` — orthonormality, inverse round-trip, три режима, gradients, encode/decode consistency и padding masks;
- `.github/workflows/ncm-tokenizer-checks.yml` — CPU compileall/pytest для новой ветки.

Stage-1 continuous контрольная точка используется как одинаковая начальная точка во всех трёх запусках. Энкодер и Декодер переносятся строго; PQ кодовая книгаs заново калибруются k-means++ по Fourier coefficients train split. Затем Энкодер и Декодер совместно обучаются через straight-through quantization; кодовая книгаs обновляются EMA.

### Сопоставимый протокол эксперимента

Источник для всех трёх запусков:

- Stage-1 контрольная точка: `runs/ncm-gaussian-exp2-stage1-meanvar-stage2-final/stage1/checkpoints/best.pt`;
- dataset/токенизатор: `data/ncm-wikipedia-ru-128/`;
- context length: 128;
- embedding dimension: 384;
- seed: 42;
- physical batch: 16;
- gradient accumulation: 2 (nominal effective batch 32);
- Stage-2 optimizer: AdamW, LR 3e-4, weight decay 0.01, betas 0.9/0.999;
- 30,000 optimizer steps; cosine расписание горизонт 30,000; warmup 2,000; LR floor 3e-5;
- PQ: 8 subspaces × 256 codes;
- Значения `EMA decay`, `epsilon` и `restart threshold` берутся из той же конфигурации Stage 1, если явно не переопределены;
- Последовательная инициализация k-means++: 512 обучающих пакетов, не более 8 192 векторов на подпространство, 10 итераций;
- реконструкция целевая функция: token CE + commitment cost from the shared model config;
- Гауссовская регуляризация восстановленного непрерывного латента: вес 0.1, линейное нарастание в течение 2 000 шагов;
- быстрая валидация: 32 batches each 1,000 steps; контрольная точка selection by validation CE.

Only `--mode` differs between the three runs. Do not change data, контрольная точка, seed, optimizer, quantizer, loss weights, or обучение budget between variants. Use a distinct run directory for each эксперимент; never overwrite existing контрольная точкаs.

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

After each run, evaluate the best контрольная точка on the **full** валидационная выборка, not only the 32-batch обучение-time subset:

```bash
source .venv/bin/activate
python scripts/evaluate_fourier_tokenizer.py \\
  --checkpoint runs/fourier-sequence/stage2/checkpoints/best.pt \\
  --data-dir data/ncm-wikipedia-ru-128 --split validation \\
  --batch-size 16 --max-batches 0 --device cuda --amp bf16 \\
  --output runs/fourier-sequence/full-validation-best.json
```

Repeat the same command for `fourier-channels` and `fourier-both`, changing only the контрольная точка/output paths. The current валидационная выборка has 6,771 sequences and 802,310 valid tokens (424 batches at batch size 16).

### Критерии оценки

Compare the three Fourier variants on the same complete валидационная выборка:

1. final реконструкция CE, точность токенов and точность совпадения всей последовательности;
2. full quantization relative RMSE;
3. число использованных кодов, перплексия и эффективная доля использования в каждом из восьми подпространств PQ;
4. Gaussian moments of the reconstructed `Z_hat`;
5. stability of the обучение curve and consistency between best and latest контрольная точкаs.

Не выбирайте вариант только по использованию кодовой книги, перплексии или быстрой валидации. Главный критерий — качество реконструкции; статистика кодовых книг, искажение квантования и гауссовские моменты помогают объяснить наблюдаемое поведение. Перед объявлением победителя также необходимо посмотреть примеры декодированного текста.

Само преобразование Фурье обратимо и сохраняет норму, но это не гарантирует, что семантическая информация локализуется на низких или высоких частотах либо что строки коэффициентов имеют полезную семантическую интерпретацию. Это необходимо установить экспериментально.

### Статус проверки

Запуск GitHub Actions `53192691623` для коммита `668637d6697d0b9ca06c514ac07ba8cf5b5d6741` завершился успешно: компиляция Python прошла, pytest сообщил **100 успешных тестов за 3.07 с**. Этот запуск проверял предыдущую реализацию преобразования через плотную матрицу. Последующий коммит с FFT-ядрами `76773cc29c3a6df0e2bcbd369ba2daa7f64b834d` добавил тест эквивалентности FFT и явного базиса. Запуск GitHub Actions `53192925968` также завершился успешно: компиляция прошла, pytest сообщил **103 успешных теста за 3.55 с**. Таким образом, последняя реализация Fourier проходит CI на CPU. Ассистент не выполнял калибровку, обучение или полную оценку на GPU. Для трёх экспериментов требуются локальные данные пользователя и контрольная точка Stage 1; запуски следует выполнять последовательно на доступном GPU.


## 13.45. Сравнение вариантов преобразования Фурье по осям: результаты полной проверки (2027-01-02)

### Статус и происхождение результатов

**Эксперименты завершены пользователем локально; результаты записаны по предоставленному терминальному выводу.** Это три полных validation evaluation для единого сопоставимый Fourier-протокола из §13.44. Assistant не запускал GPU обучение/evaluation и не имеет прямого доступа к локальным контрольная точкаs/dataset.

Все три запуска использовали один Stage-1 контрольная точка, один dataset, `seed 42`, CUDA BF16, batch 16 × gradient accumulation 2, 30,000 optimizer steps, AdamW (LR 3e-4, floor 3e-5, weight decay 0.01), PQ 8 × 256 и Gaussian final regularizer 0.1 с ramp 2,000 шагов. Полная validation оценка выполнена на 424 batches, 6,771 sequences и 802,310 valid tokens. Best контрольная точкаs: `sequence` — step 30,000; `channels` — step 30,000; `both` — step 28,000.

### Сводные результаты

| Fourier mode | Validation CE ↓ | Точность токенов ↑ | Exact-sequence accuracy ↑ | Quantization relative RMSE ↓ | Gaussian moment loss ↓ | Mean variance (target 1.0) |
|---|---:|---:|---:|---:|---:|---:|
| sequence | 0.0008240843 | 99.98579% | 98.64126% | 0.698149 | 0.478845 | 0.536931 |
| channels | **0.0000224305** | **99.99988%** | **99.98523%** | **0.369909** | **0.074773** | **0.850716** |
| both | 0.0007177021 | 99.98841% | 98.77418% | 0.693029 | 0.472868 | 0.545743 |

На этом валидационная выборка Channels имеет примерно в 36.7 раза меньший CE, чем Sequence, и в 32.0 раза меньший CE, чем Both. Он также показывает меньшую coefficient quantization RMSE и лучшее соответствие указанным Gaussian moments.

### Поведение кодовых книг и обработка дополнения

| Mode | Per-subspace perplexity range | Effective utilization range | Assignments per subspace |
|---|---:|---:|---:|
| sequence | 251.69–254.51 | 98.32–99.42% | 866,688 |
| channels | 150.72–198.98 | 58.87–77.73% | 802,310 |
| both | 251.00–254.76 | 98.05–99.51% | 866,688 |

Во всех трёх режимах все 256 code IDs встречаются в каждом из восьми PQ subspaces. Однако Channels использует кодовая книга менее равномерно, чем Sequence и Both. В этой оценке нет dead code IDs: каждый из 256 кодов был задействован в каждом subspace. Поэтому lower utilization здесь нельзя автоматически трактовать как кодовая книга collapse. Sequence и Both демонстрируют высокую utilization, но заметно хуже восстанавливают текст; utilization сама по себе не является критерием выбора токенизатор.

Разница в assignments связана с padding semantics из §13.44: Channels сохраняет локальную поддержку по позициям последовательности и исключает padded rows; Sequence/Both создают frequency rows с глобальной поддержкой по chunk и квантуют все 128 rows непустых примеров. Фактический сериализованный bitrate с учётом длины и mask ещё отдельно не измерялся.

### Эмпирическая интерпретация

1. В рамках этих трёх запусков **Channels — явный лидер по реконструкция quality**: лучший полная валидация CE, точность токенов, точность совпадения всей последовательности и quantization relative RMSE.
2. Channels также ближе к target variance 1.0 и имеет наименьший Gaussian moment loss.
3. Его PQ assignments распределены менее равномерно, но все 256 code IDs используются в каждом subspace. Это наблюдение, а не доказательство того, что менее равномерное распределение в целом предпочтительно.
4. Sequence и Both имеют почти максимальную effective utilization, но их реконструкция результаты близки друг к другу и существенно хуже Channels.
5. Результаты не показывают сами по себе, что частотные компоненты имеют семантический от грубого к точному порядок или что Channels уже является подходящим latent для Diffusion Декодер.

### Ограничения и статус решения

- Это **один seed (42)** и один валидационная выборка; multi-seed stability и независимый test split не проверены.
- Fourier PQ nominal payload составляет 8,192 bits/sequence против 7,692 bits/sequence у записанной NCM reference-конфигурации (§13.44), то есть примерно на 6.5% больше. Сравнение между Fourier-вариантами сопоставимый по номинальному bitrate; прямое сравнение с NCM не является строго rate-сопоставимый.
- Не оценивались фактическое entropy-coded/serialized bitrate, downstream Diffusion Декодер, semantic merge или cyclic refinement.
- Следующие необходимые проверки перед архитектурным выбором: повторить Channels с несколькими seed, проверить независимый test split и провести сравнение с NCM при сопоставимый фактическом bitrate. Отдельно исследовать спектральные статистики и корреляции каналов, чтобы объяснить наблюдаемое преимущество.

**Текущий статус:** Channels фиксируется как *предварительный эмпирический лидер данного Fourier ablation*, а не как утверждённая замена NCM или окончательное архитектурное решение CDLM. Архитектуру CDLM не менять на основании только этих трёх запусков.

Полные per-subspace и Gaussian metrics сохранены в `results/fourier-axis-study-validation-2027-01-02.json` на ветке `dev/fourier-representation-study`. Кодовая ветка сохраняет обучение/evaluation реализация; настоящий раздел остаётся канонической записью результатов.
