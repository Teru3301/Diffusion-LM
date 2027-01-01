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
