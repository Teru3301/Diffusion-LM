# Журнал исследований: Streaming Recurrent Memory Merge

> Этот документ — план и журнал нового направления Merge. Он не утверждает успех экспериментов до получения пользовательских GPU-логов и полной валидации. Код текущего первого этапа находится в `dev/merge-srm-stage-a`; каноническая документация ведётся в `dev/docs-source-of-truth`.

## Цель

Разработать направленный оператор последовательного накопления:

`M_{t+1} = Merge(M_t, C_{t+1})`

где `M_t` — фиксированное накопленное представление, а `C_{t+1}` — очередной фрагмент. Приоритет — сохранение смысла, фактов и отношений с возможностью переформулировки; дословная реконструкция — только вспомогательный диагностический сигнал. Порядок фрагментов существенен.

Предварительный исследовательский ориентир, выбранный пользователем 2027-01-02, — **Streaming Recurrent Memory (SRM)**: Elsayed, Pham, Mahmood, [arXiv:2610.34833](https://arxiv.org/abs/2610.34833). Адаптация CDLM может использовать content/time addressing, отдельное tracking state и обучаемое чтение при фиксированных write projections. Это не предполагает буквального копирования всей оригинальной модели; конкретные отклонения должны документироваться по мере экспериментов.

## Общие ограничения

- Текущий tokenizer baseline: Fourier Channels, фиксированные codebooks PQ 8×256; контекст tokenizer — 128 токенов.
- Входные части кодируются независимо одним и тем же замороженным Fourier Channels checkpoint.
- PQ-индексы не складываются и не усредняются. Перед Merge они деквантуются исходными codebooks и обратным Fourier-преобразованием в непрерывные латенты.
- Выход Merge имеет тот же фиксированный размер [B,128,384]; затем он проходит через тот же Fourier Channels transform/PQ.
- Decoder Fourier Tokenizer на первом этапе используется только как замороженный диагностический readout. Он не является Diffusion Decoder CDLM.
- Train/validation разделяются на уровне исходных статей до sentence splitting, чтобы производные пары одной статьи не утекали между split.
- Последующие этапы не включаются в обучение до завершения и рассмотрения результатов предыдущего этапа. Один commit/конфигурация соответствует одному этапу.

## План экспериментов A–D

### A. Contiguous sentence reconstruction — первый этап

Для каждого предложения `X=(x_1,…,x_N)`, после добавления BOS/EOS и проверки `N≤128`, случайно выбирается внутренняя граница `k`. Формируются неперекрывающиеся фрагменты:

- `X_1 = X[:k]`
- `X_2 = X[k:]`

Оба фрагмента независимо проходят Fourier Channels. Merge получает непрерывные декодированные PQ-латенты в правильном порядке и должен сформировать фиксированное представление полного предложения. Обучающая цель — восстановить исходное предложение через замороженный диагностический decoder после повторного PQ-квантования результата.

Основные сигналы:
- token-level reconstruction CE по всем непаддинговым токенам исходного предложения;
- auxiliary latent alignment к полному Fourier Channels представлению исходного предложения;
- оценка реконструкции именно после PQ roundtrip, чтобы не обучать только непрерывный обход квантователя.

Validation использует детерминированную внутреннюю границу. Метрики: validation CE, token accuracy, exact-sequence accuracy, latent cosine/alignment, стабильность обучения и примеры реконструкций. Сравнения: full-sentence tokenizer baseline, простой no-op/concatenation control, SRM Merge. Необходима ручная проверка примеров. Этап A считается пройденным только после полной валидации и согласования результатов пользователем; численные пороги заранее не назначаются без исходного baseline.

**Запрещено на этапе A:** overlap, gap, обучение на нескольких последовательных merge-вызовах. Эти режимы не должны появляться в train/validation генераторе этапа A.

### B. Overlap reconstruction

После успешного A для `X) выбираются границы `a,b` при `a>b`:
- `X_1=X[:a]`
- `X_2=X[b:]`
- пересечение содержит `X[b:a]`.

Цель — восстановить исходное предложение, устранив повторяющуюся информацию, но не удалив уникальные сведения. Отдельно измерять качество при разных длинах overlap, включая повторные фразы и границу одного/нескольких токенов. Сначала проверить устойчивость без передачи Merge точной длины пересечения; затем, если нужно, провести отдельную абляцию с явным offset/overlap metadata. Этап B не смешивать с gap.

### C. Gap reconstruction / semantic infilling

Для `a<b`:
- `X_1=X[:a]`
- `X_2=X[b:]`
- фрагмент `X[a:b]` отсутствует в обоих входах.

Здесь точное восстановление скрытых токенов не гарантируется принципиально: в контексте могут быть допустимы разные продолжения. Поэтому gap-этап оценивает связность, сохранение доступной семантики и качество правдоподобного infilling; exact match с единственным исходным продолжением остаётся вспомогательной метрикой, а не критерием корректности. Увеличивать длину gap постепенно и отдельно отчётно показывать качество по диапазонам пропуска. Если задача реального применения не предоставляет дополнительных данных о пропуске, не подавать точную скрытую длину в Merge.

### D. Recurrent accumulation over 4 and 8 fragments

После приемлемых результатов предыдущих режимов строить упорядоченные последовательности из 4 и 8 фрагментов и многократно применять один и тот же Merge с переносом состояния. Проверять деградацию после каждого обновления, сохранность ранних фактов, порядок событий, противоречия и ошибки после каждого PQ roundtrip. На D отдельно сравнить короткий и длинный поток, а также full-context teacher baseline. Циклическое уточнение CDLM по Dory 2.0 остаётся вне этого плана и не должно добавляться к Merge до отдельного согласования.

## Первоначальная реализация A

Кодовая ветка: `dev/merge-srm-stage-a`, базовая ветка: `dev/fourier-representation-study` (Fourier Channels). В рамках первой итерации реализуются:
- sentence-level dataset builder с pinned Wikipedia revision и reuse существующего BPE;
- article-level deterministic train/validation split;
- contiguous-only pair generator;
- SRM-inspired chunk-level memory update с content/time addressing и tracking state;
- замороженный Fourier Channels encoder/quantizer/decoder;
- reconstruction + latent-alignment losses;
- unit tests для данных, масок, формы выхода, порядка и градиентов.

В первом запуске обучение Merge-only: параметры Fourier checkpoint, EMA codebooks и diagnostic decoder заморожены. Training script не включает B/C/D.

## Критерий перехода между этапами

Перед каждым следующим этапом:
1. завершить обучение текущего этапа;
2. выполнить полную validation на отдельном split;
3. сохранить конфигурацию, checkpoint и примеры;
4. сопоставить результаты с контрольными вариантами;
5. обсудить результаты с пользователем и только после явного подтверждения включить следующий этап.

Отрицательные результаты сохранять; не перескакивать к следующему режиму только потому, что код готов.


## Реализационная запись — Stage A, первый кодовый прототип (2027-01-02)

**Кодовая ветка:** `dev/merge-srm-stage-a`  
**Текущий commit:** `67621e66d684b66c99642dd2ebb5a9fa4e6ed8bf`  
**Базовая ветка:** `dev/fourier-representation-study`, исходный SHA `cb8ca7f27116f20ae3e0aed3794e0d3a7b80b648`.

Добавлены:
- SRM-inspired `StreamingRecurrentMemoryMerge` с фиксированными semi-orthogonal write projections, content/time addressing, диагональным retention, отдельным Householder tracking channel, trainable associative reads, self-attention и FFN;
- fixed-size выход `[B,128,384]` для текущего Fourier Channels baseline;
- замороженный tokenizer path: encoder, Fourier transform, EMA-PQ codebooks и диагностический text decoder;
- differentiable PQ roundtrip для latents без обновления EMA codebooks;
- sentence-level dataset builder с pinned Wikipedia revision, reuse BPE и article-level split;
- contiguous-only pair generation, random train boundary и deterministic validation boundary;
- Stage-A training/evaluation CLI с CE reconstruction, cosine latent-alignment и метриками exact/token accuracy;
- unit tests для модели, порядка, масок, data pipeline и frozen tokenizer interfaces.

**Важное уточнение SRM-адаптации:** фиксированный нулевой tracking state инвариантен при Householder transitions и не может отражать последовательность. В CDLM-прототипе используется фиксированный ненулевой единичный seed-вектор tracking state; последующие input-dependent reflections остаются отдельными от associative memory. Это осознанное отличие адаптации от нулевой инициализации общего hidden state в псевдокоде one-step BPTT исходной статьи; оно должно быть проверено в обучении.

**Проверки GitHub Actions:** workflow run [53219187909](https://github.com/Teru3301/Diffusion-LM/actions/runs/53219187909) для commit 67621e66d684b66c99642dd2ebb5a9fa4e6ed8bf завершился успешно: Python compileall прошёл, **117 unit-тестов прошли за 4.56 секунды**. Ранее два прогона выявили и помогли исправить нулевую инициализацию tracking state; актуальный commit включает фиксированный ненулевой seed-вектор tracking и проходит полный CPU CI.

**Команды Stage A (каждый новый терминал активирует виртуальное окружение отдельно):**

Подготовить sentence-level набор из того же закреплённого Wikipedia revision и BPE tokenizer. Train/validation разделяются по статье до сегментации предложений; слишком длинные предложения (>128 токенов вместе с BOS/EOS) пропускаются.

~~~bash
source .venv/bin/activate
python scripts/prepare_merge_sentences.py \
  --source-data-dir data/ncm-wikipedia-ru-128 \
  --output-dir data/merge-sentences-128
~~~

В новом терминале запустить Merge-only пилот A. Замороженный Fourier Channels checkpoint предполагается в каталоге, использованном в §13.44–13.45:

~~~bash
source .venv/bin/activate
python scripts/train_merge_srm.py \
  --tokenizer-checkpoint runs/fourier-channels/stage2/checkpoints/best.pt \
  --tokenizer-dir data/ncm-wikipedia-ru-128 \
  --data-dir data/merge-sentences-128 \
  --run-dir runs/merge-srm-stage-a \
  --device cuda --amp bf16 \
  --batch-size 2 --grad-accum-steps 4 \
  --steps 2000 --schedule-steps 2000 --warmup-steps 100 \
  --eval-steps 200 --eval-batches 32 \
  --learning-rate 3e-4 --latent-weight 0.1 --seed 42
~~~

Быстрая validation во время обучения ограничена 32 пакетами. После завершения обучения в новом терминале выполнить полную validation и вывести 8 примеров реконструкции:

~~~bash
source .venv/bin/activate
python scripts/train_merge_srm.py \
  --tokenizer-checkpoint runs/fourier-channels/stage2/checkpoints/best.pt \
  --tokenizer-dir data/ncm-wikipedia-ru-128 \
  --data-dir data/merge-sentences-128 \
  --eval-only \
  --checkpoint runs/merge-srm-stage-a/checkpoints/best.pt \
  --device cuda --amp bf16 \
  --batch-size 2 --eval-batches 0 --num-examples 8
~~~

Validation выводит CE, token/exact-sequence accuracy, cosine latent alignment и full-context baseline CE/accuracy/exact accuracy для тех же полных предложений без Merge. num-examples печатает reference и merge prediction для ручной проверки. Все результаты и конфигурация сохраняются в runs/merge-srm-stage-a/.

**Статус проверки:** CPU unit/compile CI пройден. Ассистент не выполнял локальную подготовку предложений, GPU обучение или полную оценку; этих результатов пока нет. Поэтому Merge Stage A **ещё не считается экспериментально пройденным**. Пользователь должен запустить команды, предоставить metrics.jsonl, полную validation и примеры реконструкций. Этапы B/C/D остаются выключенными до обсуждения и приёмки результатов A.


## Диагностика первого прототипа и copy-preserving rewrite (2027-01-02)

### Результат исходного Stage A v1

Пользователь запустил 2 000 шагов обучения старого SRM Merge на GPU. Результат не принят:
- На validation в конце обучения (32 batch) CE = 14.847065, token accuracy = 0%, exact-sequence accuracy = 0%; full-context CE = 0.000003.
- Дополнительная оценка checkpoint на 4 batch / 8 предложениях: CE = 14.433606, token accuracy = 1.587%, exact-sequence accuracy = 0%. Несколько выдач были пустыми, остальные содержали повторяющиеся или не связанные с эталоном слова.
- На тех же 8 примерах full-context baseline дал CE = 1.0599e-6 и 100% token/exact accuracy.
- Отдельный диагностический контроль прямой конкатенации двух независимо закодированных Fourier Channels латентов дал CE = 0.000005 и 100% token accuracy на 378 токенах; full-context контроль на том же небольшом наборе — CE = 0.000001 и 100%.

Интерпретация: Stage-A pair encoding и frozen Fourier decoder способны работать совместно без обучаемого Merge. Провал локализован в старом пути SRM: он заменял последовательность исходных латентов обучаемым associative readout вместо сохранения доступного порядка и содержимого. Эти наблюдения не доказывают, что SRM в целом непригоден; они опровергают конкретную v1 реализацию.

### Copy-preserving Stage A v2

Кодовая ветка: `dev/merge-srm-stage-a-fix`  
База: `dev/merge-srm-stage-a` на `67621e66d684b66c99642dd2ebb5a9fa4e6ed8bf`  
Реализация: `378bfc2306f2f4c985473a1fd0f52aa1c3dfb1d5`

Изменения:
- Входные латенты сначала упаковываются без role embeddings в исходном временном порядке.
- Если суммарная длина не превышает фиксированное число slots, базовый выход — точная ordered copy конкатенации.
- SRM associative reader, time/content addressing и tracking channel сохраняются, но их выход становится residual proposal.
- Финальная residual projection инициализируется нулём. Поэтому при старте обучения короткий stream не разрушается; модель может учить поправки, не теряя исходный путь.
- При переполнении фиксированного бюджета slots associative proposal используется как базовое сжатое состояние; residual branch может его уточнять. Это отдельный режим и ещё не считается проверенным для D.
- Evaluation теперь дополнительно считает concat baseline (CE, token accuracy, exact-sequence accuracy) и выводит его текст рядом с Merge prediction.
- Checkpoint получает новую метку `srm_merge_stage_a_v2`; v1 checkpoint архитектурно несовместим. Для v2 использовать новый run directory и не перезаписывать `runs/merge-srm-stage-a`.

Добавлены тесты точного упорядоченного copy при инициализации, обучаемой residual-поправки, градиентного пути в SRM reader/retention/tracking и режима переполнения.

**Статус:** реализация v2 закоммичена. GitHub Actions run [53225253625](https://github.com/Teru3301/Diffusion-LM/actions/runs/53225253625) завершился успешно: Python compileall прошёл, **119 unit-тестов прошли за 4.89 секунды**. Это CPU-проверка реализации, а не подтверждение качества на данных. GPU-пилот v2, полная validation и ручная проверка реконструкций ещё впереди. Поэтому Stage A остаётся экспериментально открытым; B/C/D выключены.

### Уточнение v2: baseline checkpoint и безопасный run directory

Дополнительные коммиты кодовой ветки:
- `b6154ab76062fec00ccd4a0dd373a7487011fa13` — перед optimizer step выполняется начальная validation identity-модели; сохраняются `checkpoints/initial.pt`, начальные `best.pt` и `latest.pt`. Это гарантирует, что обучаемая residual-поправка не перезапишет уже работающую конкатенацию, если ухудшит CE.
- В этом коммите CI run [53225556958](https://github.com/Teru3301/Diffusion-LM/actions/runs/53225556958) прошёл: compileall и **120 unit-тестов**.
- `3c4b3b49383580bb28f0fe047d30ed16eadd4bf8` — исправлено разделение первой JSONL-записи в `metrics.jsonl`; итоговый HEAD ветки. CI для этого последнего небольшого коммита ещё выполняется на момент записи.
- По умолчанию v2 пишет в `runs/merge-srm-stage-a-v2`; старый v1 run directory и его чекпойнты не перезаписываются.



## Строгий identity gate и изоляция overflow-компрессора — Stage A v3 (2027-01-02)

### Фактический результат GPU-пилота v2

Пользователь завершил запуск v2 на 2 000 шагах. Он подтверждает первоначальный риск, а не исправляет его:
- step 0: Merge CE = 0.000055, token accuracy = 100%, exact-sequence accuracy = 100%; direct-concat CE = 0.000055.
- step 200: Merge CE = 0.000057 при тех же 100% token/exact accuracy.
- После ~step 275 CE резко растёт; step 400 — 14.067380, token accuracy 5.249%; step 600 — CE 15.606704, exact accuracy 0%; step 2 000 — CE 18.046510, token accuracy 3.522%, exact accuracy 0%.
- На всех validation checkpoints direct concat сохраняет CE = 0.000055 и token accuracy = 100%; full-context CE = 0.000003.

Вывод: обучение residual correction портит рабочий путь, хотя исходная упорядоченная конкатенация уже проходит диагностику. Это не признак недостаточного числа шагов. В Stage A суммарная длина входов не превышает 128 slots, поэтому обучаемое сжатие вообще не требуется. Оптимизировать learned readout в этом режиме — некорректная постановка задачи.

### Реализация v3

Кодовая ветка: `dev/merge-srm-stage-a-v3`  
База: `dev/merge-srm-stage-a-fix` на `3c4b3b49383580bb28f0fe047d30ed16eadd4bf8`  
Последний кодовый commit на момент записи: `5358cff6497ce5979685aae63b80d5a3ae7abee4`.

Изменения:
- Удалён `update_projection`: больше нет обучаемой residual-поправки поверх точной конкатенации.
- Для каждой строки с суммарной длиной ≤ slots Merge маршрутизирует выход напрямую в exact ordered copy. Этот путь не зависит от значений обучаемых параметров; градиенты от memory loss не попадают в overflow-компрессор. Если весь batch не содержит переполнения, associative reader вообще не вычисляется — выполняется ранний выход после обновления отдельного tracking state.
- Для реального overflow используется отдельный learned associative readout. Он не обучен текущим Stage-A corpus, поэтому по умолчанию overflow вызывает явный `RuntimeError`. Включить его можно только явным `allow_untrained_overflow=True` — для будущего отдельного эксперимента/диагностики, не для production inference.
- `train_merge_srm.py` теперь выполняет Stage A как evaluation-only identity gate: сопоставляет CE/token/exact accuracy с direct-concat control, сохраняет initial/best/latest checkpoint и не создаёт optimizer или training loop. Старые training CLI-флаги оставлены только ради совместимости; они не запускают обучение.
- Новый run directory по умолчанию: `runs/merge-srm-stage-a-v3`. Старые v1/v2 каталоги не перезаписываются. Checkpoint marker: `srm_merge_stage_a_v3`.
- Добавлены тесты независимости exact-copy от параметров, отсутствия градиента в overflow-компрессор на non-overflow, явного запрета не обученного overflow и раздельной маршрутизации смешанного batch.

### Статус и ограничения

v3 — исправление границ между двумя режимами, а не свидетельство, что SRM-компрессор уже качественно сжимает переполнение. GitHub Actions run [53228856206](https://github.com/Teru3301/Diffusion-LM/actions/runs/53228856206) для финального commit `5358cff` завершился успешно: compileall и **121 unit-тест прошли за 3.11 секунды**. Предыдущие промежуточные CI-прогоны фиксировали рассинхронизацию тестов во время правок; в финальном HEAD она устранена. GPU overflow quality не измерялась. Для обучения overflow нужен отдельный objective/dataset, где суммарный поток действительно превышает 128 slots и target формулируется без невозможного требования восстановить 256 независимых токенов из 128 слотов. Такой этап нельзя маскировать Stage A и нельзя включать без отдельной постановки эксперимента.

Следующий локальный запуск — только identity validation Stage A на новой ветке и новом каталоге:

~~~bash
source .venv/bin/activate
python scripts/train_merge_srm.py \
  --tokenizer-checkpoint runs/fourier-channels/stage2/checkpoints/best.pt \
  --tokenizer-dir data/ncm-wikipedia-ru-128 \
  --data-dir data/merge-sentences-128 \
  --run-dir runs/merge-srm-stage-a-v3 \
  --device cuda --amp bf16 \
  --batch-size 2 --eval-batches 0 --seed 42
~~~

Ожидаемое поведение: один полный validation без optimizer steps; в выводе должны совпасть Merge и concat метрики, а в `metrics.jsonl` — `identity_gate_passed: true`. Это подтверждает только A (точное объединение contiguous частей), но не обученную компрессию overflow. B/C/D остаются выключенными.


## Альтернативная реализация: dual-input Perceiver bottleneck (2027-01-02)

### Уточнённый входной контракт

Для следующей реализации пользователь отдельно уточнил обязательный случай: **каждый из двух входов может иметь максимальную длину 128**. Следовательно, оператор должен принимать до 256 входных латентных векторов и выдавать фиксированное представление из 128 векторов:

```text
memory: [B, 128, 384]
chunk:  [B, 128, 384]
Merge(memory, chunk) -> S_out: [B, 128, 384]
```

Это полноценное сжатие 256 → 128, а не случай Stage A v3. Прежняя Stage-A постановка делила одно предложение длиной не более 128 на две части, поэтому суммарное число входных позиций никогда не превышало выходной бюджет и обучать overflow-компрессор не могла. Stage A v3, в свою очередь, был evaluation-only identity gate и намеренно отклонял overflow. Его успешный identity path не подтверждает работоспособность требуемого двухполноразмерного Merge.

### Кандидат Perceiver Merge v1

Кодовая ветка: `dev/merge-perceiver-256`  
Базовый commit: `5358cff6497ce5979685aae63b80d5a3ae7abee4`  
Текущий кодовый HEAD на момент записи: `f3b100f1561a61d5b0899d2da48321bb3b80ee5b`  
Draft PR: [#6 — Prototype Perceiver Merge for two full-length inputs](https://github.com/Teru3301/Diffusion-LM/pull/6).

Новая реализация не использует SRM associative reader, tracking channel, hard exact-copy route или не обученную overflow-ветку. Предлагаемый путь одинаков для всех примеров:

1. К каждому входу добавляются отдельная learned role embedding (накопленная память / новый chunk) и локальное позиционное представление.
2. Два входа конкатенируются в поток длиной до 256 и совместно обрабатываются bidirectional Transformer source mixer.
3. Набор из 128 learned latent queries выполняет cross-attention к полному source stream; latent self-attention позволяет слотам согласовать совместное представление.
4. Результат имеет фиксированную форму `[B, 128, D]`. Маска выхода содержит `min(valid_memory + valid_chunk, 128)` валидных позиций.

Это Perceiver-подобная гипотеза. Сам факт наличия cross-attention не гарантирует сохранение смысла обоих входов; это должно быть подтверждено обучением и контролями.

### Обучение и диагностическое чтение

Добавлены `scripts/prepare_merge_sentences.py` и `scripts/train_merge_perceiver.py`.

**Подготовка примеров двухполноразмерного сжатия:**
- Подготовщик теперь сохраняет рядом с каждой строкой sentence-level набора ID исходной статьи в `train.grp` / `validation.grp`.
- `PackedSentenceChunkPairDataset` последовательно упаковывает предложения одной статьи в чанки не длиннее `context_length` (обычно 128 токенов). Граница статьи всегда завершает текущий чанк.
- В качестве пары берутся два последовательных неперекрывающихся чанка **одной статьи**. Поэтому каждый вход может занимать все 128 позиций, а target — их конкатенацию до 256 токенов. Непарный последний чанк статьи отбрасывается.
- Подготовленные ранее `.bin/.idx` без файлов `.grp` для новой реализации не подходят: набор нужно пересоздать с `--overwrite`.

Два чанка независимо кодируются замороженным Fourier Channels tokenizer. Perceiver Merge читает до 256 латентных векторов и выдаёт 128. Затем выход Merge повторно проходит через те же замороженные Fourier PQ codebooks через `tokenizer.quantize_latents`; это проверяет совместимость выходного `S` с выбранным tokenizer/PQ интерфейсом. Для градиента используется straight-through путь, а EMA codebooks остаются в eval и не обновляются. В loss включается commitment term.

Новый `MergeTextReadout`:
- принимает сжатые 128 латентов;
- использует bidirectional output queries и cross-attention к Merge memory;
- выдаёт до 256 token logits и обучается восстанавливать оба исходных чанка в исходном порядке.

Во время training используется также direct-concat control: тот же readout получает исходные до 256 деквантизированных латентов без сжатия. Контрольная CE добавляется с отдельным весом (по умолчанию 0.25), чтобы обучить readout работать и с полным потоком; этот loss не проходит через Merge. Validation отдельно сообщает CE/token accuracy/exact-sequence accuracy для Merge и direct-concat. Разница показывает цену bottleneck относительно несжатого контрольного пути. Readout не является Diffusion Decoder CDLM и не должен интерпретироваться как его реализация.

**Команды запуска (каждый новый терминал активирует `.venv`):**

Пересоздать sentence dataset с article group IDs:

~~~bash
source .venv/bin/activate
python scripts/prepare_merge_sentences.py \\
  --source-data-dir data/ncm-wikipedia-ru-128 \\
  --output-dir data/merge-sentences-128 \\
  --overwrite
~~~

В новом терминале запустить GPU-пилот:

~~~bash
source .venv/bin/activate
python scripts/train_merge_perceiver.py \\
  --tokenizer-checkpoint runs/fourier-channels/stage2/checkpoints/best.pt \\
  --tokenizer-dir data/ncm-wikipedia-ru-128 \\
  --data-dir data/merge-sentences-128 \\
  --run-dir runs/merge-perceiver-256 \\
  --device cuda --amp bf16 \\
  --batch-size 2 --grad-accum-steps 4 \\
  --steps 2000 --warmup-steps 100 \\
  --eval-steps 200 --eval-batches 32 \\
  --learning-rate 3e-4 --seed 42
~~~

После обучения, в новом терминале выполнить полную validation:

~~~bash
source .venv/bin/activate
python scripts/train_merge_perceiver.py \\
  --tokenizer-checkpoint runs/fourier-channels/stage2/checkpoints/best.pt \\
  --tokenizer-dir data/ncm-wikipedia-ru-128 \\
  --data-dir data/merge-sentences-128 \\
  --eval-only --checkpoint runs/merge-perceiver-256/checkpoints/best.pt \\
  --device cuda --amp bf16 --batch-size 2 --eval-batches 0
~~~

Если BF16 недоступен в текущем окружении, использовать `--amp none`. Эти команды — исходный пилотный конфиг, а не утверждение, что обучение уже запускалось или что параметры оптимальны.

### Ограничения текущего кандидата

- Тренировочная цель пока строже исходной семантической цели: exact token reconstruction двух фрагментов. Хорошая reconstruction будет аргументом в пользу сохранности информации; плохая метрика сама по себе ещё не докажет, что семантическое слияние невозможно.
- Новый readout обучается вместе с Merge и может выучивать языковые priors. Поэтому необходим direct-concat control и, при интерпретации метрик, проверка зависимости предсказаний от обоих входов.
- Pairing теперь ограничен одной статьёй через явные `.grp` IDs; подготовленные старые данные без этих файлов нужно пересоздать. Разбиение train/validation по статьям выполняется до упаковки, поэтому фрагменты одной статьи не перетекают между split.
- Unit-тесты проверяют форму, маршрутизацию масок, влияние обоих входов, чувствительность к порядку, градиенты, 256-позиционный readout, packing в полные чанки и сохранение границ статей. Они не проверяют семантическое качество, convergence или GPU memory.
- GPU обучение и оценка на пользовательском окружении не выполнялись.

### Текущий статус

Perceiver Merge v1 добавлен как **альтернативный экспериментальный кандидат**, не как утверждённая замена архитектуры. Существующая SRM-реализация сохранена без изменений для истории и сравнения. Не переходить к overlap/gap/recurrent accumulation и не начинать циклический блок, пока двухвходовое сжатие 128+128→128 не пройдёт согласованную проверку.

GitHub Actions PR run [53231751838](https://github.com/Teru3301/Diffusion-LM/actions/runs/53231751838) для кода HEAD `f3b100f` завершился успешно: Python compileall и **136 unit-тестов** прошли за 3.75 секунды. Это CPU structural/unit validation; локальное GPU обучение, полная data validation и качество сжатия/сохранения смысла не проверялись.
