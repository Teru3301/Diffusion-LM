# Журнал экспериментов: вейвлет-представления

> **ЖУРНАЛ ЭКСПЕРИМЕНТОВ — АЛЬТЕРНАТИВНОЕ ЛАТЕНТНОЕ ПРЕДСТАВЛЕНИЕ.** Здесь собраны протоколы, запуски, диагностика, метрики, ограничения и выводы, относящиеся к этому направлению. Это исторические исследовательские записи, а не автоматически действующая спецификация архитектуры.
>
> Карта архитектуры: [ARCHITECTURE_MAP.md](../ARCHITECTURE_MAP.md). Подробное описание блоков: [ARCHITECTURE.md](../ARCHITECTURE.md). Общий индекс исследований: [EXPERIMENT_LOG.md](../EXPERIMENT_LOG.md).

Здесь собраны Haar/Wavelet Stage-2 пробы, квантование полос, адаптация декодера и итоговое решение об архивировании направления. Исходная нумерация сохранена (§§13.38–13.43).

---
## 13.38. Вейвлет-альтернатива для этапа 2 NCM (2027-01-01)

### Назначение и границы эксперимента

По запросу пользователя подготовлена отдельная экспериментальная реализация Stage 2, в которой многоуровневое разложение NCM residual hierarchy заменено фиксированным ортонормальным Haar wavelet transform.

Это **альтернативная ветка исследования, а не утверждённая замена NCM в основной архитектуре CDLM**. Эксперимент использует уже существующие Stage-1 Энкодер/Декодер и их continuous контрольная точка, чтобы изолировать изменение Stage-2 представления/квантования. Stage 1 не переобучается с нуля, но Энкодер и Декодер продолжают совместно оптимизироваться на Stage 2.

Эксперимент не реализует CDLM Diffusion Декодер, semantic merge или cyclic refinement. Он не меняет утверждённую последовательность этапов CDLM и не доказывает, что волновые полосы автоматически соответствуют семантическим компонентам текста.

### 13.38.1. Выбранное вейвлет-разложение

Вход Энкодер:
\[
Z \in \mathbb{R}^{B \times T \times D}.
\]

Используется однострочное, критически дискретизированное ортонормальное Haar DWT вдоль оси последовательности \(T\), независимо для каждого канала \(D\). Для каждой пары позиций:

\[
a_j = \frac{x_{2j}+x_{2j+1}}{\sqrt{2}},
\qquad
d_j = \frac{x_{2j}-x_{2j+1}}{\sqrt{2}}.
\]

Низкочастотное приближение рекурсивно раскладывается дальше. Выходные полосы расположены от грубого к точному:

\[
[A_L,\ D_L,\ D_{L-1},\ldots,D_1].
\]

Для текущего контекста \(T=128\) и трёх уровней получаются четыре полосы с длинами 16, 16, 32 и 64; суммарное число коэффициентных векторов остаётся равным 128. Само DWT не сжимает и не удаляет информацию: до квантования обратное Haar-преобразование восстанавливает вход с точностью float arithmetic. Потери появляются при последующем VQ.

Обратное преобразование строит представление из квантованных полос. Поддерживаются частичные от грубого к точному префиксы: сначала только \(A_L\), затем добавляется \(D_L\), далее \(D_{L-1}\), затем \(D_1\). Для отсутствующих detail-полос при частичной реконструкции используются нулевые коэффициенты.

Требование к длине: \(T\) должно делиться на \(2^L\). Текущий эксперимент использует контекст 128 и \(L=3\). Валидность коэффициента распространяется по receptive pair: коэффициент считается валидным, если исходный интервал содержит хотя бы один непаддинговый токен; padded энкодер positions предварительно зануляются.

### 13.38.2. Квантование и обучение на этапе 2

Каждая wavelet-полоса имеет **собственный независимый EMA Vector Quantizer / кодовая книга**. Текущий default — 4096 entries на каждую из четырёх полос.

Отличия от NCM токенизатор:
- нет последовательной residual-декомпозиции между уровнями;
- нет вычитания вклада предыдущего уровня перед квантованием следующего;
- нет NCM learned L1 down/up cascade;
- каждая полоса квантуется независимо в своём коэффициентном пространстве;
- итоговый непрерывный latent восстанавливается суммирующим inverse DWT, а не сложением upsampled residual contributions.

Каждый кодовая книга независимо инициализируется k-means++ по коэффициентам соответствующей полосы, полученным из Stage-1 Энкодер. В отличие от sequential NCM k-means calibration, при инициализации одной полосы не вычитается contribution из входа следующей.

Во время Stage 2:
- Энкодер → Haar DWT → independent EMA VQ per band → inverse DWT → общий исходный Декодер;
- реконструкция целевая функция — token-level cross-entropy;
- commitment loss усредняется по всем валидным коэффициентным полосам;
- EMA каждого кодовая книга обновляется на всех полосах;
- для text реконструкция равномерно выбирается префикс от 1 до \(L+1\) полос, если --префикс-sampling uniform; full всегда использует все полосы;
- опционально сохраняется Gaussian moment regularization фактического полного восстановленного latent \(Z_{\text{hat}}\), по умолчанию вес 0.1 и ramp 2000 шагов, чтобы сопоставлять этот интерфейс с текущими Gaussian Stage-2 экспериментами.

Текущие стартовые defaults (экспериментальные, не утверждённые архитектурные константы): Haar levels 3, 4 кодовая книгаs × 4096 entries, EMA decay берётся из Stage-1 config (если не переопределён), commitment cost берётся из Stage-1 config, restart threshold 0.0, batch 16, gradient accumulation 2, 30 000 Stage-2 optimizer steps, AdamW LR 3e-4, warmup 2 000, расписание горизонт 200 000, seed 42, k-means calibration 512 batches / не более 8 192 vectors на каждую полосу.

### 13.38.3. Реализация и проверки

- Кодовая ветка: dev/wavelet-stage2.
- База: dev/ncm-exp2-l1-cascade-norm at b5b5a67735009456c84c2af6e914856868dbbcab.
- Текущий HEAD на момент фиксации: b2498f8d78afc0f33bab1942704304777cf078cf.
- Wavelet transform и модель: cdlm/ncm_токенизатор/wavelet.py.
- Stage-2 trainer: scripts/train_wavelet_stage2.py.
- Всей выборки evaluator: scripts/evaluate_wavelet_stage2.py.
- Unit tests: tests/test_wavelet_stage2.py.
- CI workflow NCM токенизатор checks расширен для push и pull request в dev/wavelet-stage2.

Проверено GitHub Actions для трёх последовательных коммитов wavelet-ветки:
- run #91 / commit 52a65208f11133efc18e3bb74f0008a3bad5a4ff: compileall успешно, 91 tests passed;
- run #92 / commit 79c40030ada33ecd601131534dda9b42bff688d8: compileall успешно, 91 tests passed;
- run #93 / HEAD b2498f8d78afc0f33bab1942704304777cf078cf: compileall успешно, 91 tests passed in 3.12s.

Эти проверки выполнялись в GitHub Actions на CPU. Полное обучение, k-means calibration на пользовательской машине, CUDA/BF16 run и полная validation wavelet-модели **ещё не запускались**. CI подтверждает unit-level transform/model behavior и корректность Python-кода, но не подтверждает качество текстовой реконструкции или полезность разложения.

### 13.38.4. Получение ветки и обучение на этапе 2

Dataset data/ncm-wikipedia-ru-128 и Stage-1 continuous контрольная точка от Gaussian EXP-2 должны уже существовать. Не переключать ветку при наличии незакоммиченных изменений.

~~~bash
git статус --short --branch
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
  --stage1-контрольная точка runs/ncm-gaussian-exp2-stage1-meanvar-stage2-final/stage1/контрольная точкаs/best.pt \
  --data-dir data/ncm-wikipedia-ru-128 \
  --run-dir runs/wavelet-haar-d384-stage2 \
  --wavelet-levels 3 \
  --кодовая книга-size 4096 \
  --batch-size 16 \
  --grad-accum-steps 2 \
  --steps 30000 \
  --расписание-steps 200000 \
  --warmup-steps 2000 \
  --eval-steps 1000 \
  --eval-batches 32 \
  --kmeans-init-batches 512 \
  --kmeans-max-vectors 8192 \
  --gaussian-final-weight 0.1 \
  --gaussian-ramp-steps 2000
~~~

Trainer проверяет совместимость Stage-1 контрольная точка с dataset metadata и строго загружает Энкодер/Декодер. Он отказывается использовать непустую --run-dir, чтобы не перезаписывать существующие результаты. Выбрать новый путь для каждого отдельного запуска.

### 13.38.5. Полная проверка после обучения

После завершения обучения выполнить отдельную полную evaluation без повторного обучения и без EMA updates:

~~~bash
source .venv/bin/activate

python scripts/evaluate_wavelet_stage2.py \
  --контрольная точка runs/wavelet-haar-d384-stage2/stage2/контрольная точкаs/best.pt \
  --data-dir data/ncm-wikipedia-ru-128 \
  --split validation \
  --max-batches 0 \
  --batch-size 16 \
  --device cuda \
  --amp bf16 \
  --output runs/wavelet-haar-d384-stage2/validation-full.json
~~~

Evaluator сохраняет CE, точность токенов и точность совпадения всей последовательности для каждого wavelet префикс, final full-band metrics, per-band кодовая книга utilization/perplexity и Gaussian moment диагностика полного восстановленного latent. --max-batches 0 означает весь split. Output-файл не перезаписывается, если уже существует.

### 13.38.6. Что необходимо установить экспериментально

Основная гипотеза — заранее заданный ортогональный frequency/scale basis может сделать разделение coarse и detail информации более устойчивым, чем обучаемая NCM residual hierarchy. Но Haar DWT разделяет изменения по позиции, а не по гарантированным семантическим категориям. Низкие частоты не следует заранее трактовать как «тему», а высокие — как «слова» или «детали смысла».

После запуска сравнить с NCM Stage 2 на том же Stage-1 контрольная точка, токенизатор, dataset revision/splits, seed, optimizer, token exposure и validation protocol:
1. Full-band L4 CE / точность токенов / точность совпадения всей последовательности.
2. CE и accuracy каждого из четырёх от грубого к точному префиксes.
3. Per-band input RMS, coefficient variance/эффективный ранг и кодовая книга utilization/perplexity.
4. Финальные Gaussian moments и сохранность информации в полном восстановленном \(Z_{\text{hat}}\).
5. Устойчивость обучения и наличие dead/underflowed EMA entries.

Не объявлять wavelet-вариант лучше NCM только по обратимости DWT или низкому moment loss. Решение зависит прежде всего от реконструкции и от качества интерфейсного представления для следующей модели. NCM базовый вариант и его контрольная точкаs сохраняются неизменными.


## 13.39. Исправления целевой функции и расписания обучения для вейвлет-варианта (2027-01-01)

A post-run review of the first 30k-step Haar Stage 2 эксперимент identified two обучение-configuration defects. The original run reached best validation CE 3.2558, but coarse-префикс реконструкция remained weak and the final accuracy degraded after its early plateau. Those metrics are диагностический only and must not be interpreted as a controlled сравнение with NCM.

Corrections on `dev/wavelet-stage2`:

1. **Commitment weighting.** `WaveletQuantizedAutoencoder.commitment_loss` remains the raw mean squared distance between valid энкодер coefficients and their assigned EMA code vectors, averaged across bands. The trainer now applies `model.commitment_cost` when composing the total loss:
   `CE + commitment_cost * commitment_loss + ramped_gaussian_weight * gaussian_loss`.
   The value comes from the reused Stage-1 config (0.25 in the current контрольная точка), unless explicitly overridden with `--commitment-cost`. The metrics log both the raw `train_commitment_loss` and its weighted contribution `train_weighted_commitment_loss`.

2. **Learning-rate расписание горизонт.** `--schedule-steps` now defaults to `--steps`, rather than a fixed 200,000 steps. An explicitly supplied larger горизонт remains supported for экспериментs that intentionally want a slower LR decay. For a 30,000-step run, the default cosine расписание now spans 30,000 steps.

Regression tests cover both the commitment coefficient and расписание default/override. The changes do not alter the Haar transform, coefficient ordering, кодовая книгаs, префикс sampling policy, Stage-1 контрольная точка, or dataset.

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

Предыдущий запуск и его контрольные точки сохранены как исходный вариант без исправлений. Нельзя утверждать, что эти изменения улучшают метрики валидации, пока исправленный запуск не будет завершён и оценён по тому же протоколу.


## 13.40. Проверка реализуемости замороженного разложения Haar (2027-01-01)

Добавлена быстрая диагностика, позволяющая отделить математические свойства и ценность фиксированного Haar-разложения с независимыми VQ-кодовыми книгами от влияния градиентного обучения Stage 2.

Script: `scripts/probe_frozen_wavelet.py` on `dev/wavelet-stage2`.

Protocol:
- Load the existing `stage='continuous'` Stage-1 контрольная точка and freeze both Энкодер and Декодер.
- Calibrate one independent кодовая книга per Haar coefficient band from the обучение split using K-means. This is data-dependent кодовая книга initialization only; it performs no gradient updates.
- Keep the model in eval mode. No optimizer is created, and EMA кодовая книгаs are not updated on validation.
- Evaluate the unquantized Stage-1 Энкодер→Декодер базовый вариант and each quantized от грубого к точному префикс on a bounded validation subset.
- Report per-band coefficient RMS, quantization RMSE/relative RMSE, кодовая книга usage/utilization/perplexity, plus the numerical Haar round-trip RMSE.
- Output is a JSON report. The output path must not already exist.

Параметры быстрой проверки намеренно меньше параметров полного обучения Stage 2: 1 024 элемента в каждой полосе, 128 пакетов для калибровки K-means, не более 2 048 калибровочных векторов на полосу, 10 итераций K-means и 32 пакета валидации. Это проверка реализуемости, а не итоговое сравнение токенизатора с кодовой книгой на 4 096 элементов. Для более строгой диагностики увеличьте число калибровочных векторов или размер кодовой книги и/или выполните полную валидацию с `--eval-batches 0`.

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

Интерпретация:
- Compare `baseline_unquantized.ce` with префикс 4 CE. This is the direct cost of wavelet-band quantization at the selected кодовая книга rate.
- Compare префикс 1/2/3/4 to see whether от грубого к точному префиксes progressively contribute useful information.
- Use relative quantization RMSE and кодовая книга perplexity/utilization to spot poorly represented or underused bands.
- `haar_roundtrip_rmse` должен быть близок к машинной точности и не является мерой качества необратимого квантования.
- A successful round trip alone does not establish semantic usefulness. Decide whether to proceed based on the замороженный декодер's реконструкция metrics and the incremental value of each префикс.

Эта проверка не заменяет Stage 2. Слабый результат при замороженных параметрах может улучшиться после адаптации декодера, однако это отдельная абляция, которую следует проводить только после фиксации данного базового результата.


## 13.41. Квантование полос Haar с обучением только декодера (2027-01-01)

Проверка с одной замороженной кодовой книгой на каждую полосу дала отрицательный результат при испытанном битрейте: при кодовой книге из 1 024 элементов и одном индексе на 384-мерный коэффициент на всю последовательность приходилось 1 280 бит индексов. После улучшенной калибровки K-means относительная RMSE коэффициентов оставалась около 0.70, а замороженный декодер Stage 1 плохо восстанавливал текст. Этот результат не позволяет определить, была ли информация потеряна из-за низкой ёмкости квантователя или предварительно обученный декодер просто не соответствовал квантованным латентам.

В ветке `dev/wavelet-stage2` реализован эксперимент с большей ёмкостью и более изолированными условиями:

- Module: `cdlm/ncm_tokenizer/wavelet_pq.py`.
- Trainer: `scripts/train_wavelet_pq_decoder_only.py`.
- Tests: `tests/test_wavelet_pq.py`.
- Haar decomposition remains fixed, orthonormal, and unchanged.
- Each 384-D coefficient vector is split into 8 disjoint 48-D subspaces. Every subspace has its own 256-entry K-means-initialized EMA VQ кодовая книга; there are 8 кодовая книгаs per wavelet band, 32 in total for 4 bands.
- Each subspace index costs 8 bits, so the nominal index payload is 8 × 8 × 128 = 8,192 bits per 128-position sequence (excluding кодовая книга storage and any container/metadata overhead). This is 6.4× the original single-index-per-vector проверка. It is not a claim of equal rate to NCM; the final сравнение must calculate the actual NCM index payload from its configured кодовая книга sizes and valid code counts.
- Энкодер and product кодовая книгаs are замороженный after K-means calibration. Only the Stage-1 Декодер is trained.
- Every обучение batch supervises all four от грубого к точному префиксes with the mean of their token cross-entropies. This prevents a random префикс draw from leaving some scales under-supervised.
- Before the first optimizer update, the trainer logs and saves a step-0 базовый вариант. Best контрольная точка selection uses mean CE over all four префиксes, so the adaptation is not allowed to select a контрольная точка based only on full-band CE.
- Validation logs include a continuous-latent декодер control, every префикс CE/точность токенов, per-band quantization RMSE, and subspace кодовая книга usage/perplexity. At step 0 this control is the original Stage-1 Энкодер→Декодер базовый вариант; after adaptation it uses the current Декодер on unquantized Энкодер features and must not be mistaken for an unchanged Stage-1 reference.
- The run directory must be fresh. This эксперимент is an ablation, not yet an approved replacement for NCM or the earlier вейвлет-вариант Stage 2 реализация.

Recommended quick run on the existing D384 / context-128 setup:

~~~bash
python scripts/train_wavelet_pq_декодер_only.py \
  --stage1-контрольная точка runs/ncm-gaussian-exp2-stage1-meanvar-stage2-final/stage1/контрольная точкаs/best.pt \
  --data-dir data/ncm-wikipedia-ru-128 \
  --run-dir runs/wavelet-pq-декодер-only-d384 \
  --device cuda \
  --amp bf16 \
  --wavelet-levels 3 \
  --num-subspaces 8 \
  --кодовая книга-size 256 \
  --batch-size 16 \
  --grad-accum-steps 1 \
  --steps 10000 \
  --расписание-steps 10000 \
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

Интерпретация:
1. Compare step-0 full-префикс CE with the best full-префикс CE. Декодер adaptation should produce a clear decrease; otherwise the selected PQ representation is not usable by the current декодер. Step 0 also records the original Stage-1 continuous-latent базовый вариант.
2. Compare step-0 and best mean-префикс CE. Since this is the optimized metric, improvement should appear here as well.
3. Check all four префикс metrics. Full-band progress with no coarse-префикс improvement means the desired hierarchy remains weak.
4. Check per-band relative quantization RMSE and subspace perplexity. If PQ still has large distortion or collapsed subspaces, consider changing the quantizer before any энкодер unfreezing.
5. The script's bounded validation (32 batches by default) is for iteration speed. After обучение, use `scripts/evaluate_wavelet_pq_decoder_only.py` with `--max-batches 0` for всей выборки validation without further optimization.

Полная валидация command:

~~~bash
python scripts/evaluate_wavelet_pq_декодер_only.py \
  --контрольная точка runs/wavelet-pq-декодер-only-d384/stage2/контрольная точкаs/best.pt \
  --data-dir data/ncm-wikipedia-ru-128 \
  --output runs/wavelet-pq-декодер-only-d384/validation-full.json \
  --device cuda \
  --amp bf16 \
  --batch-size 16 \
  --max-batches 0
~~~

CI проверяет только модульные тесты на CPU и компиляцию Python. Она не выполняет калибровку и обучение в этом эксперименте и не подтверждает поведение по памяти или времени работы на GPU. Нельзя заявлять об успешном обучении или улучшении реконструкции, пока пользовательский запуск на CUDA не завершён.

## 13.42. Результаты полной проверки вейвлет-PQ после обучения только декодера (2027-01-01)

Пользователь завершил эксперимент на 10 000 шагов с обучением только декодера, фиксированным Haar DWT, восьмичастным product quantization для каждой полосы и замороженными энкодером и кодовыми книгами Stage 1. Полная проверка с `--max-batches 0` дала следующие результаты:

- Continuous-latent control CE after декодер adaptation: 0.00011. The adapted декодер still reconstructs essentially perfectly when given the original unquantized Stage-1 энкодер features.
- Nominal вейвлет-PQ payload: 8,192 index bits per 128-token sequence.
- Префикс 1 (A3): CE 6.76097, точность токенов 13.04%, точность совпадения всей последовательности 0.12%.
- Префикс 2 (A3 + D3): CE 5.98555, точность токенов 18.17%, точность совпадения всей последовательности 0.12%.
- Префикс 3 (+ D2): CE 4.94965, точность токенов 27.65%, точность совпадения всей последовательности 0.12%.
- Префикс 4 (+ D1): CE 3.78749, точность токенов 41.05%, точность совпадения всей последовательности 0.12%.
- Mean of the four Wavelet префикс CEs: 5.370915.
- Относительная RMSE квантования по полосам: A3 0.7022, D3 0.6946, D2 0.7084, D1 0.7218.
- Mean subspace perplexity: A3 227.1, D3 226.3, D2 219.6, D1 194.6.
- Mean subspace utilization: 98.8%, 97.8%, 98.9%, 99.5%, respectively.

На ограниченном фрагменте валидации, использовавшемся во время обучения (32 пакета), CE полного префикса снизился с 6.50539 на шаге 0 до 3.74964 на шаге 10 000, точность токенов выросла с 22.46% до 41.54%, а средний CE четырёх префиксов снизился с 8.59746 до 5.32025. Полная валидация подтверждает, что улучшение распространяется на всю валидационную выборку и не является артефактом небольшого фрагмента.

### Интерпретация

1. **Кодовые книги PQ не схлопываются.** Используется почти всё множество элементов каждого подпространства, а средняя перплексия близка к ёмкости в 256 кодов. При этом высокая относительная RMSE (около 0.70) указывает на значительное искажение коэффициентов, несмотря на хорошее распределение назначений.
2. **Квантованное представление сохраняет информацию, пригодную для восстановления текста.** Адаптация только декодера заметно улучшает каждый префикс, пока энкодер и все кодовые книги остаются замороженными.
3. **Узким местом остаётся интерфейс квантования.** На непрерывных латентах текущий декодер по-прежнему достигает CE 0.00011, но на полном представлении PQ — CE 3.78749 и точности токенов 41.05%. Разница объясняется потерей информации при квантовании и несоответствием представлений, внесённым фиксированным Haar-разложением и блочным PQ, а не забыванием со стороны декодера.
4. **Номинальный битрейт близок к NCM.** В конфигурации NCM D384 с контекстом 128 и уровнями (1, 8, 16, 24, 32, 40, 52, 64, 76, 92, 108, 128) имеется 641 дискретный индекс. При кодовых книгах на 4 096 элементов это 641 × 12 = 7 692 номинальных бита индексов на последовательность. вейвлет-PQ использует 8 192 бита, примерно на 6.5% больше. Разница важна, хотя сравнение не является полностью контролируемым: NCM использует 12 обучаемых остаточных уровней и полную сквозную оптимизацию Stage 2, а в этом Wavelet-эксперименте энкодер и кодовые книги заморожены и используются четыре полосы Haar.
5. The recorded L1-normalized EXP-2 NCM полная валидация result was final L12 CE 0.07154982, точность токенов 98.4776%, точность совпадения всей последовательности 22.5816%, and mean 12-префикс CE 3.69763199 on 6,771 validation sequences (§13.35). The Wavelet full-префикс CE and точность токенов are therefore far from replacement quality, even though its within-эксперимент learning curve is strong. Префикс-average values are not directly identical целевая функцияs (4 vs 12 префиксes).

### Решение

- Do not replace or alter the NCM path. Preserve all NCM контрольная точкаs and configs.
- Do not run another декодер-only extension with the same замороженный Энкодер/кодовая книгаs; the observed curve is already flattening and the main quantization distortion is unchanged.
- If the project elects to allow exactly one final Wavelet возможности эксперимент, the informative next ablation is to keep Haar fixed and the PQ bitrate unchanged, but unfreeze the Stage-1 Энкодер together with the Декодер so the latent distribution can adapt to the PQ subspaces. Compare полная валидация against the same NCM базовый вариант. If end-to-end adaptation cannot close most of the gap, archive fixed-Haar PQ as a failed alternative rather than trying more LR/кодовая книга calibration variants.
- The current result proves that fixed Haar + PQ has a learnable декодер interface and preserves some useful information; it does **not** prove competitive токенизатор quality or semantic от грубого к точному organization.


## 13.43. Итоговое решение: архивировать направление этапа 2 с фиксированным разложением Haar (2027-01-01)

**Статус: CLOSED / ARCHIVED. No further Wavelet запуск обученияs are planned for this project line.**

After the замороженный single-VQ проверка, improved K-means calibration, product quantization, декодер-only adaptation and всей выборки validation, the fixed-Haar Wavelet токенизатор direction is not competitive enough to justify further engineering or GPU time.

Final measured вейвлет-PQ полная валидация metrics (§13.42):
- Full-band CE 3.78749, точность токенов 41.05%, точность совпадения всей последовательности 0.12%.
- Four-префикс mean CE 5.370915.
- Relative coefficient quantization RMSE remains 0.6946–0.7218 despite 97.8–99.5% subspace кодовая книга utilization.
- Nominal index payload 8,192 bits/sequence.

Recorded полная валидация NCM L1-normalized EXP-2 reference (§13.35):
- Final L12 CE 0.07154982, точность токенов 98.4776%, точность совпадения всей последовательности 22.5816%.
- Nominal index payload for the configured 641 indices and 4096-entry кодовая книгаs: 7,692 bits/sequence.

Битрейт близок (у вейвлет-PQ он примерно на 6.5% выше), но разрыв в качестве реконструкции решающий. Средние значения по префиксам не являются одной и той же целевой метрикой (4 префикса Wavelet против 12 уровней NCM), поэтому эксперименты не образуют идеально контролируемого прямого сравнения обучения. Тем не менее разрыв по CE и точности токенов полного префикса слишком велик, чтобы оправдать ещё один цикл настройки фиксированного Haar + PQ при текущих ограничениях проекта.

What the экспериментs established:
1. Haar DWT/IDWT is numerically correct and energy preserving.
2. Product quantization activates its кодовая книгаs effectively.
3. A декодер can learn to use the quantized Wavelet representation, and every префикс improves during декодер-only adaptation.
4. Even after these measures, quantization distortion remains large and text реконструкция remains far behind NCM at a similar nominal index bitrate.
5. The coarse префикс remains weak and the desired semantic от грубого к точному hierarchy was not demonstrated.

Project решение:
- Retain NCM as the active токенизатор/Stage-2 direction.
- Do not расписание the proposed final end-to-end Энкодер+Декодер Wavelet обучение эксперимент.
- Не тратить дополнительные вычислительные ресурсы на новые уровни Haar, варианты калибровки K-means, подбор скорости обучения или дальнейшее развитие той же схемы фиксированного Haar + PQ.
- Keep the existing `dev/wavelet-stage2` branch and its code as a historical reproducibility record. It is inactive and should not receive further feature work. The branch is intentionally preserved rather than deleted, so the negative results and реализация history remain inspectable.
- Preserve all NCM branches, контрольная точкаs, and эксперимент artifacts unchanged.

Возвращаться к этому направлению имеет смысл только при существенно иной гипотезе и веских основаниях ожидать заметного улучшения при одинаковом битрейте, а не ради очередного цикла настройки экспериментов из §§13.38–13.42.
