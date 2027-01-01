# Журнал экспериментов: гауссовская регуляризация и каскад L1 в NCM

> **ЖУРНАЛ РЕШЕНИЙ И ЭКСПЕРИМЕНТОВ — GAUSSIAN / L1.** Здесь собраны эксперименты по формированию распределения непрерывных латентов, гауссовская регуляризация, диагностике остаточного потока L1, GroupNorm и схлопыванию ранга/кодовой книги.
>
> Это история исследований, а не автоматически действующая спецификация. Текущие архитектурные требования находятся в [ARCHITECTURE.md](../ARCHITECTURE.md).

Исходная нумерация сохранена: §§13.28–13.37.


> Карта архитектуры: [ARCHITECTURE_MAP.md](../ARCHITECTURE_MAP.md). Подробное описание: [ARCHITECTURE.md](../ARCHITECTURE.md). Общий индекс исследований: [EXPERIMENT_LOG.md](../EXPERIMENT_LOG.md).

---

## 13.28. Итоговое представление NCM: согласование с гауссовским распределением для последующей модели (2027-01-01)

### Статус и мотивация

**Открытая исследовательская задача; это целевое требование для эксперимента, а не утверждённое архитектурное решение. Первая реализация Stage-2 Gaussian moment regularization подготовлена в отдельной ветке; обучение и downstream evaluation ещё не проводились.**

Главная цель — сформировать такое распределение непрерывных векторов, которые NCM выдаёт после прохождения всех 12 уровней и передаёт следующей модели, чтобы их было проще обрабатывать следующей моделью. В первую очередь требуется приблизить распределение итогового представления к стандартному многомерному Gaussian:

\[
Z_{12} \approx \mathcal{N}(0,I).
\]

Здесь \(Z_{12}\) — **фактический финальный кумулятивный тензор выхода NCM после всех 12 уровней**: результат объединения вкладов всех уровней с учётом существующих residual transforms, повышение разрешения и прочих операций quantizer. Это именно непрерывные векторы, которые будут переданы следующей модели, а не индексы кодовая книга и не входные residual-векторы последнего уровня.

Вторичная желательная цель — по возможности приблизить к Gaussian и отдельные residual-векторы \(r_l\), поступающие на вход соответствующего кодовая книга на каждом уровне \(l=1,\ldots,12\). Это отдельные распределения: \(r_l\) формируется после понижение разрешения и вычитания вкладов предыдущих уровней, поэтому его нельзя отождествлять с финальным кумулятивным \(Z_{12}\).

Приоритеты:
1. Сначала сохранить информацию и добиться приемлемого Gaussian-приближения именно для финального \(Z_{12}\).
2. Дополнительно улучшать Gaussian-подобность residual-векторов каждого уровня, если это не ухудшает финальный выход и реконструкцию.
3. Не требовать равномерного использования всех кодовая книга entries: равномерность дискретных назначений — другая задача и не является определением Gaussian distribution.

### Наблюдения, мотивирующие задачу

- В двухэтапном D384 run Stage 1 достиг почти идеальной реконструкции на использованной validation-подвыборке: на step 15 000 val CE = 1.321e-6, точность токенов и точность совпадения всей последовательности — 100% (512 sequences / 60 154 непаддинговых токена). Это показывает способность непрерывного autoэнкодер восстанавливать эту подвыборку, но само по себе не доказывает обобщение или подходящую для последующей модели геометрию итогового выхода NCM.
- Предварительное сравнение Stage 2 с one-stage D384 на той же подвыборке даёт смешанный результат: val_final_ce у two-stage ниже (0.065086 против 0.068751), но точность совпадения всей последовательности ниже (22.07% против 24.61%), а mean префикс CE выше (3.79129 против 3.75714). Следовательно, преимущество двухэтапного обучения по этим данным не является однозначным.
- Текущий Энкодер использует GroupNorm, но это не гарантирует, что финальный кумулятивный выход после quantization имеет глобальное распределение N(0,I).
- Stage 2 использует Euclidean nearest-neighbor quantization и последовательную residual-декомпозицию. Входом каждого следующего кодовая книга является downsampled residual после вычитания вкладов предыдущих уровней. Поэтому статистики residual-векторов и финального кумулятивного представления нужно измерять отдельно.

Эти наблюдения не доказывают, что Gaussian-регуляризация улучшит следующую модель. Это гипотеза для контролируемой проверки.

### Цель и точные объекты распределения

**Основной объект — финальное представление.**

Пусть фактический выход после L12 имеет форму [B, T, D] (для текущего эксперимента ожидается D=384). Для статистик по отдельным векторам объединить batch и все валидные, непаддинговые позиции в матрицу \(Z_{12}\in\mathbb{R}^{N\times D}\). Цель — сделать эмпирическое распределение этих D-мерных векторов близким к \(\mathcal{N}(0,I)\), сохраняя исходную семантическую/токенную информацию и пригодность для передачи следующей модели.

**Дополнительные объекты — residual-векторы каждого уровня.**

Для каждого уровня \(l\) отдельно измерять и, если возможно, приближать распределение residual-векторов \(r_l\), фактически поступающих на вход соответствующего кодовая книга после предусмотренных понижение разрешения и residual subtraction. В идеале каждый уровень имеет хорошо обусловленное, центрированное и Gaussian-подобное распределение. Не следует заранее требовать одинаковую единичную covariance для всех \(r_l\): масштабы и энергетика residual-уровней могут отличаться. Целевую covariance/масштаб для каждого уровня следует определить по базовый вариант и проверить абляциями.

**Не путать три разных объекта:**
- \(Z_{12}\): финальный кумулятивный непрерывный выход после всех 12 уровней — основная Gaussian-цель;
- \(r_l\): отдельный непрерывный residual на входе кодовая книга уровня \(l\) — дополнительная Gaussian-цель;
- discrete code indices / assignment frequencies: дискретные назначения в кодовые книги — не Gaussian-объект.

Gaussian не является uniform distribution. Более того, Gaussian-подобные маргинальные распределения отдельных векторов не означают, что последовательность векторов должна стать независимой или потерять временную/позиционную структуру. Не навязывать независимость между позициями: следующая модель должна по-прежнему получать полезные зависимости и информацию последовательности.

Задача относится к NCM-128-D384 two-stage токенизатор эксперимент path. Она не реализует и не утверждает архитектуру CDLM Diffusion Декодер, semantic merge или cyclic refinement. Изменения кода и обучение recipe выполняются только после отдельного согласования.


### Реализация этапа 2 — первоначальный вариант

Кодовая реализация первой экспериментальной версии находится в отдельной ветке:

- Branch: `dev/ncm-stage2-gaussian-output`.
- Base: `dev/ncm-d384-two-stage-training` at `883489fe0f14d4120514639cb137d5efa8a35cb8`.
- Current реализация commit при записи этого раздела: `fca6c87d55684a226617b53c9903c3db34d0bed7`.
- Файлы: `cdlm/ncm_tokenizer/gaussian.py`, `cdlm/ncm_tokenizer/quantizer.py`, `cdlm/ncm_tokenizer/model.py`, `scripts/train_ncm_two_stage.py`, `tests/test_ncm_two_stage_training.py`, `.github/workflows/ncm-tokenizer-checks.yml`.

Реализован начальный **moment matching**, а не полноценное matching всей Gaussian density:

- Для финального кумулятивного выхода после L12 применяется loss на zero mean, unit per-channel variance и reduced off-diagonal correlation. Forward value loss-input совпадает с фактическим quantized output; отдельный straight-through gradient path передаёт градиент к Энкодер и trainable contribution transforms.
- Для residual inputs каждого уровня добавлен отдельный опциональный loss. Он вычисляется по фактическим downsampled остаточные векторы, поступающим в соответствующий кодовая книга. Каждый уровень считается отдельно; residual loss сохраняет свой средний variance level-specific (стремится к isotropic covariance с текущим средним масштабом уровня), а не принуждает все уровни к единичной дисперсии.
- Padding positions исключаются из loss и validation statistics.
- Финальный и residual Gaussian losses имеют независимые weights, общую линейную ramp-up и по умолчанию выключены, чтобы запуск без новых флагов сохранял прежний Stage-2 целевая функция.
- Validation statistics вычисляются накоплением глобальных sufficient statistics по validation stream в CPU float64; per-minibatch covariance не усредняются как будто они глобальная covariance.

CLI для Stage 2:

- `--gaussian-final-weight`: вес moment matching финального L12 output; default `0.0`.
- `--gaussian-residual-weight`: общий вес среднего moment loss по уровням L1–L12; default `0.0`.
- `--gaussian-ramp-steps`: число шаги оптимизатора для линейного включения Gaussian loss; default `2000`, значение `0` включает вес сразу.
- `--stage1-checkpoint`: путь к существующему continuous Stage-1 контрольная точка; при передаче этого аргумента Stage 1 пропускается. Script проверяет наличие файла, совместимость model config и совпадение dataset metadata (если оно сохранено в контрольная точка).

Для controlled Stage-2 ablation следует использовать новый `--run-dir`, чтобы не затронуть старые контрольные точки/metrics, и один и тот же Stage-1 `best.pt` для базовый вариант и Gaussian variants. Сначала измерить loss/gradient scales и подобрать малый положительный weight; значение lambda в качестве оптимального не зафиксировано и не должно угадываться. Residual weight следует испытывать отдельно после проверки финального-output-only варианта.

**Проверки:** GitHub Actions run #73 для commit `85cd9d1510fb7e7105220fdf36354b5079fc99f7` завершился success: compileall и полный pytest прошли, включая тесты Gaussian regularizer, padding mask, accumulator, straight-through gradient path и Stage-2 smoke run с обеими Gaussian losses. После этого добавлена возможность Stage-2-only запуска с существующим Stage-1 контрольная точка; GitHub Actions run #75 для commit `fca6c87d55684a226617b53c9903c3db34d0bed7` завершился success (run #75: dependency installation, compileall и полный pytest). Полноценное обучение на GPU и оценка реальных NCM контрольные точки ещё не проводились. Успешный CPU smoke/CI не доказывает улучшение Gaussian geometry или downstream model quality.

### Реализация этапа 1 — абляции гауссовской регуляризации до квантования

Отдельная реализация Stage-1 экспериментов находится в ветке:

- Branch: dev/ncm-stage1-gaussian-ablation.
- Base: dev/ncm-stage2-gaussian-output at fca6c87d55684a226617b53c9903c3db34d0bed7.
- Current реализация commit при записи этого раздела: 82af706e39085c43fccdb79c9fc1de5cb27e3082.
- Изменены: cdlm/ncm_tokenizer/gaussian.py, scripts/train_ncm_two_stage.py, tests/test_ncm_two_stage_training.py, .github/workflows/ncm-tokenizer-checks.yml.

Эта абляция применяется **к непрерывным энкодер latents Stage 1 до residual quantization**. Она исследует, помогает ли предварительная геометрическая подготовка latent space последующей k-means calibration и Stage-2 residual VQ. Она не заменяет и не гарантирует Gaussian-распределение финального кумулятивного выхода \(Z_{12}\): для него остаётся отдельный Stage-2 loss из предыдущей реализации.

Для валидных, непаддинговых векторов \(Z_{\text{enc}}\in\mathbb{R}^{N\times D}\) реализованы три независимо взвешиваемых компонента:

- \(L_{\text{mean}}=\|\mu\|_2^2/D\) — центрирование;
- \(L_{\text{variance}}=\operatorname{mean}_j(\log(\operatorname{Var}(Z_{\text{enc}})_j+\epsilon)^2)\) — приближение variance каждого канала к единице;
- \(L_{\text{correlation}}=\operatorname{mean}_{i\ne j}(R_{ij}^2)\) — уменьшение межканальной корреляции.

Stage-1 целевая функция:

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
- --stage1-gaussian-диагностика: считать глобальные validation-статистики latent vectors даже при нулевых loss weights.
- --stage1-only: выполнить Stage 1, сохранить best/latest контрольные точки и выйти до Stage 2.

Без заданных положительных весов Stage-1 целевая функция остаётся исходным реконструкция CE. Новые поля metadata сохраняются в Stage-1 контрольная точка; структура энкодер/декодер state dict не меняется, и перенос старых/новых Stage-1 контрольные точки в Stage 2 остаётся strict по model config.

Предусмотренные controlled ablations:

1. **Базовый вариант:** все три веса равны нулю; добавить --stage1-gaussian-диагностика, чтобы записать исходную геометрию.
2. **Centering + variance:** ненулевые mean и variance weights, correlation weight равен нулю.
3. **Decorrelation:** ненулевой correlation weight, mean и variance weights равны нулю.
4. **Combined:** ненулевые все три веса.

Коэффициенты намеренно не зафиксированы как рекомендуемые или оптимальные. Сначала следует выполнить базовый вариант диагностика и сравнить масштабы CE и каждого unweighted moment component; затем начать с малых коэффициентов и ramp-up. Для всех вариантов использовать разные каталоги запусков, одинаковые data revision/split, токенизатор, Stage-1 расписание и seed. --stage1-only позволяет получить сопоставимые Stage-1 контрольные точки; затем Stage 2 запускается отдельно через существующий --stage1-контрольная точка с одинаковым Stage-2 recipe. В Stage-2 Gaussian weights оставить нулевыми, если эксперимент измеряет именно эффект Stage-1 инициализации.

Validation диагностика для Stage 1 используют глобальный accumulator по всей выбранной validation-выборке (CPU float64 sufficient statistics): mean, variance, covariance-derived correlation и count. Это не усреднение covariance minibatch.

**Проверки:** новые тесты покрывают независимое включение mean/variance/correlation components, parser defaults и Stage-1-only mode, метаданные контрольной точки, validation диагностика и CPU smoke обучение с включённым Stage-1 Gaussian loss. GitHub Actions run #76 для commit 82af706e39085c43fccdb79c9fc1de5cb27e3082 завершился success: dependency installation, compileall и полный pytest прошли. GPU обучение, k-means calibration и сравнение Stage-2 качества на реальных Stage-1 ablation контрольные точки ещё не проводились.

### Этап 0 — измерить исходные распределения

До добавления регуляризации сохранить диагностический базовый вариант на одинаковом достаточно большом наборе данных:

1. Для финального \(Z_{12}\) измерить mean по каналам, variance, covariance/correlation matrix, нормы векторов и масштабы по позициям/примерам.
2. Для каждого residual-входа \(r_1,\ldots,r_{12}\) отдельно измерить mean, variance, covariance/correlation, нормы и масштабы. Считать именно фактические тензоры, поступающие на вход соответствующего кодовая книга после понижение разрешения и вычитания предыдущих вкладов.
3. При необходимости отдельно измерить промежуточные кумулятивные префикс outputs после L1, L2, ... L11, но не путать их с residual-входами этих уровней.
4. Зафиксировать начальную k-means distortion и по уровням диагностика кодовых книг, чтобы видеть, как изменение распределений влияет на quantization.
5. Проверить, какие свойства уже обеспечиваются GroupNorm и текущей логикой quantizer.

Диагностики должны быть рассчитаны на достаточно большой и одинаковой выборке. Показатели кодовая книга usage на 512 validation sequences нельзя трактовать как полную статистику назначений на обучение corpus.

### Этап 1 — основная гауссовская регуляризация финального выхода на этапе 2

Первая проверка должна применять Gaussian-регуляризацию **к фактическому финальному \(Z_{12}\) после завершения всех 12 уровней**, то есть к тому самому тензору, который будет получать следующая модель. Не заменять его регуляризацией только Stage-1 энкодер latents или residual-входа L12.

Для матрицы валидных финальных векторов \(Z_{12}\in\mathbb{R}^{N\times D}\) определить mean \(\mu_{12}\), covariance \(C_{12}\) и correlation matrix \(R_{12}\). Начальный вариант — мягкое matching первых двух моментов:

- \(L_{\text{mean}}=\|\mu_{12}\|_2^2/D\) — центрирование;
- \(L_{\text{var}}=\operatorname{mean}_j(\log(C_{12,jj}+\epsilon)^2)\) — приближение дисперсии каналов к единице;
- \(L_{\text{corr}}=\operatorname{mean}_{i\ne j}(R_{12,ij}^2)\) — уменьшение линейной межканальной корреляции.

Кандидатный целевая функция Stage 2:

\[
L = L_{\text{реконструкция}} + L_{\text{commitment}}
+ \lambda_{\text{final}}L_{\text{Gaussian}}(Z_{12}).
\]

Это matching первых/вторых моментов, а не гарантия полного Gaussian distribution. Коэффициент \(\lambda_{\text{final}}\) должен быть слабым на старте и постепенно увеличиваться (ramp-up). До выбора коэффициента измерить масштабы loss и соответствующих gradient contributions. Не допускать, чтобы Gaussian-приоритет вытеснил реконструкция целевая функция.

### Этап 2 — приближение распределений остаточных векторов L1–L12 к гауссовским как дополнительная цель

После проверки варианта с финальным \(Z_{12}\) добавить отдельную абляцию с Gaussian-подобной регуляризацией residual-входов \(r_l\):

\[
L_{\text{residual}}=\sum_{l=1}^{12}\lambda_l L_{\text{Gaussian}}(r_l).
\]

- Статистики и регуляризатор считаются отдельно для каждого уровня, не объединять residual-векторы разных уровней в один общий batch без level-specific нормализации/параметров.
- Не предполагать, что все уровни имеют одинаковые масштаб и covariance. Для residual-входов можно сначала стремиться к центрированному Gaussian-подобному виду с level-specific scale/covariance, а не автоматически принуждать каждый уровень к \(\mathcal{N}(0,I)\).
- Сначала проверить финальную Gaussian-регуляризацию без residual-регуляризации; затем добавить residual terms с малыми \(\lambda_l\) и ramp-up.
- При конфликте целей уменьшать или отключать residual-регуляризацию раньше, чем жертвовать качеством финального \(Z_{12}\) и реконструкция.
- Измерить, какие уровни действительно выигрывают от дополнительного ограничения. Не требовать, чтобы все 12 уровней обязательно стали одинаково Gaussian.

### Этап 3 — полное согласование распределений и альтернативный адаптер

Если moment regularization заметно улучшает mean/covariance, но распределение всё ещё далеко от Gaussian по форме, отдельно рассмотреть MMD или Sliced Wasserstein Distance между эмпирическими векторами и образцами из стандартного Gaussian для \(Z_{12}\). Для residual-векторов использовать отдельные level-specific сравнения и target scales.

Отдельный Gaussianizing Adapter (например, whitening или обучаемое обратимое преобразование/Normalizing Flow) можно проверить как альтернативу изменению самого NCM. Whitening приводит первые два момента к заданным значениям, но само по себе не превращает произвольное распределение в полноценное Gaussian. Adapter должен оцениваться на том же downstream целевая функция; он не должен скрыто менять интерфейс или удалять информацию, нужную последующей модели.

Эти методы не объединять с первым тестом: сначала установить эффект финального moment matching, затем отдельно тестировать более сильные методы.

### Протокол сравнения и метрики

Для каждой выбранной конфигурации использовать одинаковые dataset revision и split, токенизатор, hierarchy, кодовая книга sizes, optimizer/расписание, calibration budget, префикс policy и общий бюджет обучения. Явно показывать token exposure и compute обеих стадий. Начальный screening можно провести на seed 42; любые выводы об устойчивом улучшении подтвердить несколькими seeds.

Обязательные группы метрик:

- **Финальный выход \(Z_{12}\):** mean, per-channel variance, covariance/correlation, vector norms и отдельная оценка близости полного эмпирического распределения к Gaussian (например, MMD или Sliced Wasserstein после начального moment-matching теста).
- **Residual-векторы \(r_1,\ldots,r_{12}\):** те же статистики по каждому уровню отдельно; не скрывать уровни усреднённой метрикой.
- **Stage 2 реконструкция:** CE и точность токенов каждого префикс, final L12 CE/точность токенов/точность совпадения всей последовательности, mean префикс CE/точность токенов.
- **Quantizer диагностика:** initial k-means distortion, по уровням assignments, used entries, perplexity и effective utilization.
- **Downstream usability:** когда следующая модель будет доступна, сравнить её validation loss, скорость/стабильность сходимости и качество при одинаковой архитектуре, compute и обучение budget на исходном и Gaussian-регуляризованном \(Z_{12}\).
- **Итоговая реконструкция:** одинаковая full chunk-level validation и на уровне статей evaluation для базовый вариант и вариантов; быстрая валидация subset использовать только для screening, не для окончательного вывода.

Кодовая книга utilization и perplexity — диагностические показатели, а не самостоятельная целевая функция. Более Gaussian-подобные распределения и более равномерные назначения не считать успехом, если они ухудшают реконструкцию или downstream performance.

### Критерий результата и открытые вопросы

Эксперимент считается полезным, если при сопоставимом token exposure/compute:
1. Финальный \(Z_{12}\) становится заметно ближе к заданному Gaussian по заранее выбранным статистическим и distribution-level метрикам.
2. Качество NCM реконструкция не ухудшается неприемлемо.
3. Дополнительная Gaussian-подобность residual-векторов L1–L12 достигается там, где это возможно, без ухудшения финального \(Z_{12}\) и реконструкции.
4. Улучшается или как минимум не ухудшается обучение следующей модели; окончательное утверждение о пользе для downstream делается только после отдельной оценки следующей модели.

Открытые вопросы:

1. Насколько далеко базовый вариант финальный \(Z_{12}\) находится от \(\mathcal{N}(0,I)\), и какие каналы/позиции вносят наибольший вклад в отклонение?
2. Улучшает ли Gaussian-moment regularization только финального \(Z_{12}\) обучение следующей модели при сохранении NCM реконструкция?
3. Можно ли дополнительно приблизить residual-векторы \(r_1,\ldots,r_{12}\) к level-appropriate Gaussian distributions без ущерба для финального выхода?
4. Какие уровни допускают Gaussian-регуляризацию, а на каких она конфликтует с их ролью в residual decomposition?
5. Достаточно ли moment matching или нужно полноценное distribution matching / отдельный Gaussianizing Adapter?
6. Сохраняются ли межпозиционные и семантические зависимости, необходимые следующей модели, после Gaussian-регуляризации отдельных векторов?

**Текущий статус:** Stage-2 Gaussian moment regularization реализован в `dev/ncm-stage2-gaussian-output`; Stage-1 continuous-latent moment ablations реализованы отдельно в `dev/ncm-stage1-gaussian-ablation`. Stage 1 формирует геометрию энкодер latents до VQ; Stage 2 отдельно формирует финальный кумулятивный выход \(Z_{12}\) и опционально residual-векторы. Stage-2 CPU CI run #75 завершился success. Stage-1 CPU CI run #76 завершился success; GPU обучение и сравнительное downstream evaluation ещё не проводились. Эмпирическое преимущество гауссовская регуляризация не установлено.


## 13.29. Согласованный план двух экспериментов по гауссовской регуляризации NCM-128-D384 (2027-01-01)

### Решение пользователя

Провести **ровно два основных controlled эксперимент runs**, оба как полное двухстадийное обучение NCM-128-D384. В обоих запусках включается Gaussian moment regularization Stage 2 для фактического финального кумулятивного выхода Z12. Различается только набор Gaussian-компонентов, включённых на Stage 1.

| Run | Stage 1 mean | Stage 1 variance | Stage 1 correlation | Stage 2 final Z12 | Stage 2 residual r_l |
|---|---:|---:|---:|---:|---:|
| **EXP-2: Centering + variance** | ON | ON | OFF | ON | OFF |
| **EXP-3: Decorrelation** | OFF | OFF | ON | ON | OFF |

Точные условия:

- **EXP-2** соответствует ранее определённому Stage-1 эксперимент 2: положительные --stage1-gaussian-mean-weight и --stage1-gaussian-variance-weight; --stage1-gaussian-correlation-weight 0.0.
- **EXP-3** соответствует ранее определённому Stage-1 эксперимент 3: --stage1-gaussian-mean-weight 0.0, --stage1-gaussian-variance-weight 0.0; положительный --stage1-gaussian-correlation-weight.
- **В обоих запусках Stage 2:** положительный --gaussian-final-weight для moment matching финального Z12; --gaussian-residual-weight 0.0. Residual regularization L1–L12 намеренно выключена, чтобы текущая серия проверяла одну и ту же Stage-2 цель и не смешивала дополнительный фактор.
- Значение --gaussian-final-weight должно быть одинаковым в EXP-2 и EXP-3. Все остальные параметры, seed, dataset revision/splits, k-means calibration, batch sizes, обучение steps, optimizer/расписаниеr и evaluation protocol должны совпадать.
- Общие параметры сохраняются из D384 recipe §13.27: context 128, embed dimension 384, 12 levels, кодовая книга size 4096 per level, batch 16, накопление градиента 2, Stage 1 15,000 шаги оптимизатора, Stage 2 30,000 шаги оптимизатора, seed 42, AdamW LR 3e-4, k-means calibration 512 batches × 16, at most 8,192 vectors and 10 iterations.
- Ramp-up по умолчанию: 2,000 шаги оптимизатора отдельно в каждой стадии (--stage1-gaussian-ramp-steps 2000, --gaussian-ramp-steps 2000).

### Коэффициенты регуляризации

**Численные lambda пока намеренно не зафиксированы.** До запуска необходимо подобрать малые положительные значения по масштабу соответствующих unweighted moment losses и реконструкция/commitment целевая функцияs. Нельзя считать 0.01, 0.1 или иное произвольное число оптимальным без измерения. В частности:

1. Для EXP-2 выбрать и записать два положительных коэффициента Stage-1 mean и variance; не включать correlation.
2. Для EXP-3 выбрать и записать положительный коэффициент Stage-1 correlation; mean и variance выключить.
3. Выбрать один положительный Stage-2 final weight и использовать его без изменения в обоих запусках.
4. Stage-2 residual weight строго равен нулю в этой серии.
5. Если для обоснованного выбора коэффициентов нужны дополнительные gradient-scale диагностика, их следует выполнить отдельным calibration step; текущая реализация автоматически не подбирает lambda и не должна считаться измеряющей независимые gradient norms всех компонентов.

Каждый run автоматически сохраняет фактические аргументы запуска в config.json, параметры гауссовская регуляризация — в метаданные контрольной точки, а train/метрики валидации — в stage1/metrics.jsonl и stage2/metrics.jsonl. Использовать разные каталоги запусков; не перезаписывать артефакты предыдущих запусков.

### Кодовая база

Оба варианта поддерживаются в ветке dev/ncm-stage1-gaussian-ablation, которая основана на dev/ncm-stage2-gaussian-output и содержит обе реализации гауссовская регуляризация. Основной entry point: scripts/train_ncm_two_stage.py. Для этой серии не требуется менять код; запускаются две конфигурации одного и того же trainer.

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

### Команда EXP-2 — среднее и дисперсия на этапе 1, гауссовская регуляризация финального представления на этапе 2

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

### Команда EXP-3 — декорреляция на этапе 1, гауссовская регуляризация финального представления на этапе 2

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

The two commands intentionally use the same Stage-2 Gaussian целевая функция and обучение recipe. The different Stage-1 контрольные точки then initialize their respective Stage-2 runs through the trainer's normal strict weight-transfer and sequential residual k-means calibration path.

### Полная оценка результатов после каждого запуска

После завершения каждого обучения запускать evaluation на полном валидационная выборка. Ниже для EXP-2; для EXP-3 заменить имя каталог запуска на ncm-gaussian-exp3-stage1-correlation-stage2-final.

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

Повторить evaluation с RUN_DIR=runs/ncm-gaussian-exp3-stage1-correlation-stage2-final. Если CUDA-устройство не поддерживает BF16, использовать --amp none. Не сравнивать быстрая валидация на 32 batches с полным validation stream: финальные выводы делать по одинаковому полному split и article stream.

### Что сравнивать

- Stage 1: validation CE, точность токенов, точность совпадения всей последовательности, val_gaussian_latents_* (mean, variance, correlation и count), train реконструкция/Gaussian component losses и фактический ramp factor.
- Stage 2: final L12 CE/точность токенов/sequence accuracy, mean префикс accuracy/CE, val_gaussian_final_* диагностика для Z12, потери привязки, кодовая книга utilization/perplexity и k-means distortion.
- Обе стадии: examples seen, valid tokens seen, шаги оптимизатора, wall-clock/compute (если фиксируется), идентичность dataset metadata, токенизатор, seed и одинаковые validation files.
- Итоговая проверка: оба полных chunk-level и на уровне статей evaluation outputs. Сохранить исходные best.pt, latest.pt, config.json, metrics.jsonl и evaluation JSON для обоих вариантов.

**Статус:** решение о двух конфигурациях зафиксировано; код уже содержит необходимые Stage-1 и Stage-2 флаги. Численные lambda остаются открытыми до калибровки. GPU-запуски этих двух конфигураций ещё не выполнены, поэтому сравнительный результат пока отсутствует.


## 13.30. Первые результаты двухэтапного NCM с гауссовской регуляризацией — EXP-2 (2027-01-01)

### Статус запуска и источники

**EXP-2 (Stage 1 centering + variance; Stage 2 final Z12 Gaussian regularization) выполнен на всех запланированных шаги оптимизатора.**

- Run directory по протоколу: `runs/ncm-gaussian-exp2-stage1-meanvar-stage2-final`.
- Stage 1: 15,000 / 15,000 шагов, фаза `continuous`.
- Stage 2: 30,000 / 30,000 шагов, фаза `quantized`.
- Validation в обоих логах: 60,154 токена и 512 последовательностей.
- Переданные пользователем логи: `metrics(20270101-010732).jsonl` (Stage 1, 616 записей) и `metrics(20270101-010736).jsonl` (Stage 2, 1,231 записей).
- Сводные результаты ниже внесены в этот канонический документ. Сами JSONL, контрольная точка-файлы и прочие run artifacts не добавлялись в Git; их следует сохранять в соответствующих локальных каталоги запусков.

### Фактические коэффициенты и целевая функция

Разложение train loss в логах согласуется со следующей фактически использованной конфигурацией:

| Компонент | Вес |
|---|---:|
| Stage 1 mean | 0.05 |
| Stage 1 variance | 0.05 |
| Stage 1 correlation | 0.0 |
| Stage 2 final cumulative output Z12 | 0.1 |
| Stage 2 остаточные векторы | 0.0 |

Ramp-up завершён к концу каждой стадии (`gaussian_ramp_factor = 1.0`). На Stage 1 correlation-компонент присутствует в диагностическом логе, но выключен из целевая функция. На Stage 2 residual Gaussian loss остаётся нулевым; регуляризуется только финальный Z12.

### Этап 1 — автоэнкодер с непрерывным представлением

Validation на последнем шаге 15,000:

| Метрика | Значение |
|---|---:|
| Validation CE | 0.0000012957 |
| Точность токенов | 100.00% |
| Exact-sequence accuracy | 100.00% (512 / 512) |
| Latent mean RMS | 0.0084623 |
| Средняя latent variance | 1.0223491 |
| Mean moment component | 0.00007161 |
| Variance moment component | 0.00056101 |
| Correlation диагностический (не включён в loss) | 0.00299770 |
| Суммарный диагностический moment loss | 0.00363032 |

За Stage 1 обработано 480,000 примеров и 56,948,556 valid tokens. По validation-метрикам Stage 1 достигает практически идеальной реконструкции на данном split; среднее латентов близко к нулю, средняя дисперсия — к target variance 1.

### Этап 2 — квантованный NCM

Сравнение последнего validation и лучшего наблюдавшегося validation-контрольная точка среди записанных проверок:

| Метрика | Step 29,000 (лучшее наблюдаемое) | Step 30,000 (последняя проверка) |
|---|---:|---:|
| Final L12 CE | **0.0669232** | 0.0695989 |
| Final L12 точность токенов | **98.5637%** | 98.5205% |
| Final L12 точность совпадения всей последовательности | **25.1953%** (129 / 512) | 20.3125% (104 / 512) |
| Mean префикс CE | 3.7906694 | **3.7765222** |
| Mean префикс точность токенов | 42.2510% | **42.2819%** |

Step 29,000 — лучший из validation steps, записанных с интервалом 1,000 шагов, по final CE и final точность совпадения всей последовательности. Это характеристика метрик в логе; фактическое наличие сохранённого контрольная точка для этого шага необходимо подтвердить по локальным artifacts. Не следует автоматически считать, что он сохранён как `best.pt`.

Gaussian диагностика на последней проверке (step 30,000):

| Метрика Z12 | Значение |
|---|---:|
| Mean RMS | 0.0328819 |
| Mean component | 0.00108122 |
| Средняя variance | 0.9536071 (target 1.0) |
| Variance component | 0.00347568 |
| Correlation component | 0.00396728 |
| Суммарный moment loss | 0.00852417 |

За Stage 2 обработано 960,000 примеров и 113,884,437 valid tokens.

### Диагностика кодовых книг при последней проверке на валидационной выборке

Размер каждого кодовая книга — 4,096 entries. Число использованных entries и доля utilization по уровням:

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

Использование кодбуков неоднородно между уровнями. Эти значения являются диагностикой, а не самостоятельной целевой метрикой; кодовая книга utilization не доказывает ни качество реконструкции, ни Gaussianity распределения.

### Промежуточный вывод и незавершённые проверки

1. Stage 1 достиг 100% token и точность совпадения всей последовательности на данном валидационная выборка.
2. Stage 2 достиг 98.52% final точность токенов на последнем шаге; точность совпадения всей последовательности составила 20.31%. Лучшие наблюдавшиеся final CE и точность совпадения всей последовательности были на step 29,000.
3. На Stage 2 средняя variance финального Z12 приблизилась к 1.0, а mean RMS составил 0.0329. Это подтверждает улучшение контролируемых моментов относительно начала обучения, но **не доказывает, что полное эмпирическое распределение стало Gaussian**.
4. Эти два лога сами по себе не доказывают преимущество над базовый вариант без Gaussian regularization и не дают downstream-оценки.

**Остаётся выполнить:** полные `evaluate_ncm_reconstruction.py` и `evaluate_ncm_articles.py` оценки на валидационная выборка для выбранного контрольная точка; проверить локальное наличие контрольная точка на step 29,000 и сравнить его с финальным контрольная точка. Результаты этих evaluation-команд пока не представлены в приложенных JSONL и не считаются выполненными.

### Обязательное продолжение фиксации — EXP-3

**Результаты EXP-3 добавлены в §13.31 на основании предоставленных пользователем Stage-1 и Stage-2 JSONL.**

При фиксации EXP-3:
- записать фактические веса, run/config metadata, число шагов, token exposure и validation sample;
- внести Stage 1 validation CE/token/точность совпадения всей последовательности и Gaussian диагностика;
- внести Stage 2 final L12 CE/token/точность совпадения всей последовательности, префикс metrics и Z12 moment диагностика;
- добавить по уровням кодовая книга utilization/perplexity;
- зафиксировать полные chunk-level и на уровне статей evaluation outputs, когда они будут доступны;
- обновить сравнительную таблицу EXP-2 vs EXP-3 и сформулировать вывод только после проверки одинаковости dataset revision/splits, seed, обучение recipe и evaluation protocol.

До получения EXP-3 не объявлять победителя между двумя вариантами и не менять задним числом зафиксированные метрики EXP-2.


## 13.31. Результаты NCM Gaussian EXP-3 — декорреляция на этапе 1 и финальный Z12 на этапе 2 (2027-01-01)

### Источники и воспроизводимость

Пользователь предоставил два обучение journal:
- Stage 1 continuous: `metrics(20270101-015700).jsonl`, 616 записей.
- Stage 2 quantized: `metrics(20270101-015704).jsonl`, 1 231 запись.

Run directory: `runs/ncm-gaussian-exp3-stage1-correlation-stage2-final/`.

Фактические журналы содержат:
- Stage 1: 15 000 / 15 000 шаги оптимизатора, 480 000 examples seen, 56 948 556 valid обучение tokens.
- Stage 2: 30 000 / 30 000 шаги оптимизатора, 960 000 examples seen, 113 884 437 valid обучение tokens.
- Validation на каждом записанном validation event: 512 sequences и 60 154 valid tokens.
- Конфигурация модели соответствует плану NCM-128-D384: context 128, embed dimension 384, 12 уровней и кодовая книга size 4096.

Разложение train loss согласуется с предусмотренной конфигурацией EXP-3: Stage-1 decorrelation weight 0.05 при выключенных mean/variance целевая функция; Stage-2 final Z12 weight 0.1 при residual weight 0.0. В частности, на последнем Stage-1 train event raw correlation component 0.00248618 даёт train Gaussian loss 0.00012431 при коэффициенте 0.05. В Stage 2 на последнем train event contribution final Gaussian loss согласуется с коэффициентом 0.1. Числа lambda следует окончательно сверить с локальным `config.json`, который не входил в переданные файлы; здесь записана проверка по loss decomposition, а не содержимое config.json.

### Этап 1 — проверка непрерывного представления

На step 15 000:
| Метрика | EXP-3 |
|---|---:|
| Validation CE | 0.00000133331 |
| Точность токенов | 100.00% |
| Exact-sequence accuracy | 100.00% (512/512) |
| Latent mean RMS | 0.0852600 |
| Средняя latent variance | 1.01650385 |
| Mean component диагностический | 0.00726927 |
| Variance component диагностический | 0.00699391 |
| Correlation component диагностический | 0.00256578 |
| Суммарный диагностический moment loss | 0.01682895 |

Mean и variance диагностика вычисляются и записываются, хотя в EXP-3 эти компоненты не являются активными Stage-1 loss terms. По сравнению с EXP-2 Stage 1 сохраняет практически идеальную реконструкцию, но latent mean RMS заметно выше; это ожидаемо при decorrelation-only целевая функция и не означает ошибку реализации.

### Этап 2 — лучшая наблюдавшаяся и последняя валидация

Лучший по final L12 CE среди 30 validation snapshots — step 27 000. На нём также наблюдается максимальная точность совпадения всей последовательности среди поздних точек обучение journal.

| Метрика | Step 27 000 (best CE) | Step 30 000 (last) |
|---|---:|---:|
| Final L12 CE ↓ | **0.06583470** | 0.06626611 |
| Final L12 точность токенов ↑ | 98.56535% | 98.56701% |
| Final L12 точность совпадения всей последовательности ↑ | **24.21875% (124/512)** | 22.46094% (115/512) |
| Mean префикс CE ↓ | 3.78386282 | **3.76976380** |
| Mean префикс точность токенов ↑ | 42.13643% | **42.29921%** |
| Z12 mean RMS | 0.03299603 | 0.03110696 |
| Z12 average variance | 0.95557313 | 0.94943726 |
| Z12 variance component | 0.00331020 | 0.00416677 |
| Z12 correlation component | 0.00408472 | 0.00386643 |
| Z12 total moment loss | 0.00848366 | 0.00900085 |

На best-CE validation sample (60 154 tokens) точность токенов соответствует приблизительно 863 ошибочным токенам. Это оценка числа ошибок, округлённая из агрегированной accuracy.

### Этап 2 — реконструкция по уровням на шаге 27 000

Все показатели ниже рассчитаны на одном подвыборка валидации: 512 sequences / 60 154 valid tokens. Ошибки по каждому уровню — округление `(1 - token_accuracy) × 60 154`.

| Уровень | CE ↓ | Точность токенов ↑ | Ошибок, примерно | Sequence accuracy |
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

### Диагностика кодовых книг — лучший результат на шаге 27 000

Размер каждого кодовая книга — 4096 entries. Validation subset — тот же набор из 512 sequences.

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

| Эксперимент | Stage-1 val CE | Stage-2 L12 CE | L12 точность токенов | Exact-sequence accuracy | Mean префикс CE |
|---|---:|---:|---:|---:|---:|
| Two-stage базовый вариант, без Gaussian | 0.000001321 | **0.065086** | не сохранена в сводке | 22.07% | 3.79129 |
| EXP-2: Stage-1 mean + variance, Stage-2 final Gaussian | 0.0000012957 | 0.0669232 (step 29k) | 98.5637% | **25.1953%** | 3.7906694 |
| EXP-3: Stage-1 decorrelation, Stage-2 final Gaussian | 0.00000133331 | 0.06583470 (step 27k) | 98.56535% | 24.21875% | **3.7838628** |

Для EXP-2 также сохранена последняя точка step 30 000: L12 CE 0.0695989, точность токенов 98.5205%, точность совпадения всей последовательности 20.3125%, mean префикс CE 3.7765222. Для EXP-3 последняя точка — значения в таблице предыдущего подраздела. Сравнение best контрольные точки использует минимальный записанный validation CE для каждого запуска, но соответствующие steps различаются (базовый вариант step не указан в сводке, EXP-2 29k, EXP-3 27k).

Предварительное наблюдение: EXP-3 улучшает mean префикс CE относительно базовый вариант и EXP-2 в их best-CE точках; EXP-2 имеет наивысшую записанную точность совпадения всей последовательности; базовый вариант имеет наименьший записанный L12 CE. Это разные критерии и не дают единственного победителя.

### Сравнение использования кодовых книг EXP-2 и EXP-3 на шаге 30 000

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

EXP-3 perplexity на step 30 000: L1–L12 = 133.90, 68.77, 157.20, 340.01, 704.60, 665.95, 612.04, 745.81, 340.63, 363.55, 389.99, 692.80. EXP-2 по уровням perplexity и базовый вариант по уровням диагностика кодовых книг в сохранённой сводке отсутствуют. Utilization — диагностическая метрика, а не самостоятельный критерий качества.

### Ограничения сравнения и необходимые продолжения

1. Для базовый вариант без Gaussian в текущей документации есть только агрегированные Stage-2 показатели; по уровням CE/accuracy и по уровням кодовая книга assignments отсутствуют.
2. Для EXP-2 имеются агрегаты Stage-1/Stage-2 и по уровням кодовая книга used/utilization, но исходный JSONL не был повторно приложен к этому сравнению; по уровням CE/accuracy и perplexity в сводке отсутствуют.
3. Поэтому не строить и не публиковать фиктивные трёхсерийные по уровням curves. Полное сравнение L1–L12 для всех трёх запусков требует исходных Stage-2 journals базовый вариант и EXP-2.
4. Полная chunk-level validation на 3 654 sequences и на уровне статей evaluation для EXP-2/EXP-3 ещё не представлены; текущие результаты относятся к subset из 512 sequences / 60 154 tokens.
5. Эти логи не доказывают, что эмпирическое распределение стало полноценным Gaussian, и не показывают downstream benefit для следующей модели.
6. Для полного закрытия сравнения запросить/сохранить исходные Stage-2 JSONL базовый вариант и EXP-2, локальные config.json всех каталоги запусков, затем выполнить одинаковые full chunk-level и на уровне статей evaluations.

**Итог:** EXP-3 обучен на полном запланированном бюджете. Результаты по уровням реконструкция и диагностика кодовых книг внесены в этот раздел. До получения отсутствующих базовый вариант/EXP-2 журналов выводы по каждому из 12 уровней для всех трёх двухстадийных экспериментов остаются неполными.


## 13.32. Сравнение одноэтапного NCM-128-D384 с двухэтапными запусками гауссовской регуляризации (2027-01-01)

### Назначение сравнения

Добавлен четвёртый вариант: исходный **one-stage NCM-128-D384**, который обучался сразу с residual VQ без отдельной continuous Stage 1. Это позволяет отдельно оценить:
1. эффект перехода от one-stage к двухстадийному continuous-to-VQ recipe;
2. эффект разных Stage-1 гауссовская регуляризация целевая функцияs внутри двухстадийной схемы.

Нельзя приписывать разницу one-stage vs two-stage только Gaussian regularization: здесь одновременно меняются обучение procedure и общее количество шаги оптимизатора / compute.

### Четыре сравниваемых варианта

| ID | Вариант | Обучение procedure | Gaussian целевая функция |
|---|---|---|---|
| A | One-stage D384 | Сразу quantized NCM, 30k steps | Нет |
| B | Two-stage базовый вариант | Continuous 15k + quantized 30k | Нет |
| C | EXP-2 | Continuous 15k + quantized 30k | Stage 1 mean + variance; Stage 2 final Z12 |
| D | EXP-3 | Continuous 15k + quantized 30k | Stage 1 decorrelation; Stage 2 final Z12 |

Вариант A взят из §13.26: run `runs/ncm-russian-tokenizer-128-d384-learned-l1-prefixce1-batch16-30k/`. Его финальный validation — 512 sequences / 60 154 valid tokens, step 30 000. Вариант B — предварительный двухстадийный базовый вариант из §13.28. Варианты C и D — EXP-2 (§13.30) и EXP-3 (§13.31).

### Сводные метрики — лучший доступный снимок валидации

| Метрика | A: one-stage D384 | B: two-stage no Gaussian | C: EXP-2 | D: EXP-3 |
|---|---:|---:|---:|---:|
| Stage 1 validation CE | — | 0.000001321 | 0.0000012957 | 0.00000133331 |
| Stage 2 L12 CE ↓ | 0.06875104 (30k) | **0.065086** (step не указан) | 0.0669232 (29k) | 0.06583470 (27k) |
| L12 точность токенов ↑ | 98.50883% | нет значения в сводке | 98.5637% | **98.56535%** |
| L12 token errors, approx. ↓ | 897 | нет значения | 864 | **863** |
| Exact-sequence accuracy ↑ | 24.60938% (126/512) | 22.07% (около 113/512) | **25.1953% (129/512)** | 24.21875% (124/512) |
| Mean префикс CE ↓ | **3.75714250** | 3.79129 | 3.7906694 | 3.78386282 |

Все метрики валидации в этой таблице относятся к одной записанной подвыборке 512 sequences / 60 154 valid tokens, насколько подтверждено имеющимися записями. Лучшие snapshots получены на разных шагах, а step для варианта B в исходной сводке не сохранён. Это best-reported сравнение, а не строгий synchronized-step benchmark.

Количество token errors для A, C и D пересчитано из опубликованной точность токенов и 60 154 tokens; это округлённые оценки. Для B точность токенов в сохранённой сводке отсутствует, поэтому число ошибок не выводится.

### Победители по отдельным параметрам

| Параметр | Лидер среди доступных результатов | Значение | Ограничение |
|---|---|---:|---|
| Final L12 CE ↓ | B: two-stage без Gaussian | 0.065086 | Step не указан; базовый вариант accuracy отсутствует |
| L12 точность токенов ↑ | D: EXP-3 | 98.56535% | Преимущество над EXP-2 — всего 0.00165 п.п. (примерно 1 token) |
| Меньше L12 token errors | D: EXP-3 | около 863 | Расчёт из округлённой accuracy |
| Exact-sequence accuracy ↑ | C: EXP-2 | 25.1953% | 129/512 |
| Mean префикс CE ↓ | A: one-stage D384 | 3.75714250 | Mean over 12 levels; не заменяет финальную метрику |
| Stage-1 latent centering | C: EXP-2 | Mean RMS 0.0084623 | У one-stage нет continuous Stage 1 |
| Stage-1 decorrelation диагностический | D: EXP-3 | 0.00256578 | Сравнивается диагностический component, не downstream utility |
| Stage-2 final total moment loss ↓ | C: EXP-2 | 0.00852417 (step 30k) | У EXP-3 0.00900085 на step 30k; для A/B диагностика нет |
| Кодовая книга utilization L1 ↑ | C: EXP-2 | 5.81% | Только максимум числа used entries, не доказательство лучшего токенизатор |
| Кодовая книга utilization L12 ↑ | A: one-stage D384 | 74.39% | У EXP-3 72.46%, EXP-2 72.07%; выше utilization не обязательно лучше |
| Кодовая книга perplexity L1 ↑ | D: EXP-3 | 133.90 | У EXP-2 perplexity отсутствует |
| Кодовая книга perplexity L12 ↑ | A: one-stage D384 | 757.89 | У EXP-2 perplexity отсутствует |

Для Stage-1 decorrelation leader используется меньшая off-diagonal correlation component: EXP-3 0.00256578 против EXP-2 0.00299770. Для Stage-1 variance component, напротив, EXP-2 ниже: 0.00056101 против EXP-3 0.00699391. Для Stage-2 финального Z12 EXP-2 имеет меньший total moment loss, variance component и variance closer to 1; EXP-3 имеет немного меньшие mean RMS и correlation component. Следовательно, Gaussian moment диагностика не дают одного победителя по всем свойствам.

### CE по уровням: одноэтапный D384 и EXP-3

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

Таким образом, среди этих двух опубликованных по уровням series one-stage D384 имеет ниже CE на L1–L11, а EXP-3 — на L12. Это не является полным четырёхсторонним по уровням сравнение: для B и C по уровням CE в доступной сводке отсутствует.

### Кодовая книга сравнение: значения, которые доступны

| Level | A: one-stage D384 used / util. | C: EXP-2 used / util. (30k) | D: EXP-3 used / util. (30k) |
|---:|---:|---:|---:|
| L1 | 200 / 4.88% | **238 / 5.81%** | 205 / 5.0049% |
| L12 | **3 047 / 74.39%** | 2 952 / 72.07% | 2 968 / 72.4609% |

Для one-stage D384 в §13.26 также сохранены perplexity: L1 102.41, L12 757.89. Для EXP-3 на step 30 000: L1 133.90, L12 692.80. EXP-2 по уровням perplexity в сводке отсутствует. Для двухстадийного базовый вариант B диагностика кодовых книг не сохранены.

Не интерпретировать максимальное utilization/perplexity как универсальную победу. Это описание распределения assignment frequencies на подвыборка валидации, а не прямая мера количества полезной информации или качества восстановления.

### Интерпретация: что дало двухэтапное обучение

Сравнение A vs B показывает:
- Two-stage базовый вариант имеет лучший записанный L12 CE: 0.065086 против 0.06875104 у one-stage D384.
- При этом one-stage D384 имеет более высокий mean-префикс quality: 3.75714 против 3.79129.
- Exact-sequence accuracy у one-stage D384 выше: 24.60938% против 22.07% у двухстадийного базовый вариант.

Значит, двухстадийный переход сам по себе не даёт однозначного улучшения: final token CE становится лучше, а exact-sequence и средняя префикс реконструкция — хуже. Кроме того, two-stage runs включают дополнительную Stage 1 с 15k шагами; их общий compute/exposure больше, поэтому нельзя считать это сопоставимый-compute сравнение.

Сравнение A vs C/D смешивает эффект two-stage procedure с эффектом гауссовская регуляризация. Для отделения этих факторов наиболее информативны B vs C и B vs D, но для полного анализа нужны одинаковые контрольная точка selection rules, синхронизированные evaluation steps и полный validation.

### Ограничения и дальнейшие действия

1. По уровням CE/accuracy для варианта B (two-stage базовый вариант) и по уровням CE/accuracy для EXP-2 в доступной сводке отсутствуют.
2. Полная 12-level кодовая книга table для one-stage D384 отсутствует: доступны endpoints L1 и L12; для EXP-2/EXP-3 utilization есть по всем уровням, но EXP-2 perplexity отсутствует.
3. По уровням точность токенов для one-stage D384 не включена в опубликованную таблицу точными значениями; доступно только сравнительное текстовое резюме относительно D256.
4. На уровне статей evaluation из §13.26 имеется для one-stage D384, но не предоставлена для EXP-2/EXP-3. Не объявлять победителя по на уровне статей quality среди всех четырёх вариантов.
5. Все краткие chunk-level сравнения относятся к subset из 512 sequences / 60 154 tokens; полный split содержит 3 654 sequences. Нужна единая полная валидация для четырёх выбранных контрольные точки.
6. Различия best CE могут отражать разные global steps и правила выбора контрольная точка; для окончательного сравнения следует сохранить все four configs/метаданные контрольной точки и оценить их одним evaluator на одном full split.

**Итог по текущим данным:** one-stage D384 лидирует по mean префикс CE и по опубликованным по уровням CE на L1–L11; two-stage базовый вариант лидирует по записанному final L12 CE; EXP-2 лидирует по точность совпадения всей последовательности и Stage-2 total moment loss; EXP-3 лидирует по минимально лучшей точечной token error rate и Stage-1 decorrelation диагностический. Эти лидеры относятся к разным критериям и не дают единственного общего победителя.


## 13.33. EXP-2: диагностика аномального L1 и роли ResidualPhi (2027-01-01)

### Назначение и статус

В этом разделе собраны все предоставленные пользователем результаты диагностики проблемы аномально большого L1 residual/кодовая книга в запуске EXP-2:

- Run: `runs/ncm-gaussian-exp2-stage1-meanvar-stage2-final`.
- Кодовая ветка эксперимента: `dev/ncm-stage1-gaussian-ablation`.
- Проверенный commit кодовой ветки: `82af706e39085c43fccdb79c9fc1de5cb27e3082`.
- Checkpoints: `best.pt` на global step 29 000 и `latest.pt` на global step 30 000.
- Полная валидация: 6 771 sequences, 802 310 valid tokens, 424 batches, batch size 16.
- Dataset: `data/ncm-wikipedia-ru-128`.
- Evaluation: CUDA, BF16 autocast.
- Исследуемая конфигурация: context 128, embed dimension 384, уровни (1, 8, 16, 24, 32, 40, 52, 64, 76, 92, 108, 128), кодовая книга size 4 096 на каждом уровне, learned L1 sampling и cascade включены, cascade base 4, ResidualPhi ratio 0.5.

**Код и контрольные точки не изменялись.** Все дополнительные проверки ниже были inference-only диагностическими вычислениями. Они не запускали optimizer, не обновляли EMA и не записывали изменения в контрольная точка.

### 13.33.1. Устройство L1-пути в текущей реализации

При hierarchy L1=1 и context=128 learned L1 cascade факторизует stride 128 на четыре стадии:

`128 -> 32 -> 8 -> 2 -> 1`.

Каждая понижение разрешения-стадия — обучаемый `Conv1d(384, 384)` с kernel size и stride, равными соответствующему фактору. Инициализация является average-pooling-подобной: диагональные kernel weights равны `1/stride`, остальные веса и bias равны нулю. После инициализации параметры обучаются совместно с остальными параметрами quantizer.

L1 использует специальный learned повышение разрешения cascade из четырёх `ConvTranspose1d` стадий. Для L2–L12 используется обычный area понижение разрешения и linear повышение разрешения. Таким образом, аномалия L1 локализуется в отдельном learned path, которого нет у остальных уровней.

L1 contribution после повышение разрешения проходит через `ResidualPhi`:

`Phi(x) = (1 - ratio) * x + ratio * Conv1d(x)`.

В EXP-2 `ratio = 0.5`. Реализация: `cdlm/ncm_tokenizer/quantizer.py`, функции `_make_learned_l1_downsample`, `_make_learned_l1_upsample`, класс `ResidualPhi` и методы `_downsample` / `_level_contribution`.

### 13.33.2. Полная валидация реконструкция: исходные контрольные точки

Оба контрольная точка оценены одним evaluator на полном валидационная выборка. Это исходная, неизменённая модель с настоящим learned L1 ResidualPhi.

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
| Final L12 точность токенов | 98.4095% | 98.4042% |
| Final L12 точность совпадения всей последовательности | 21.2229% | 20.5140% |
| Mean префикс CE | 3.85191450 | 3.83303358 |

CE для L1 высок, а точность полного совпадения последовательности на L1 равна нулю. Однако L1 не отсутствует математически: его обученный и сильно преобразованный вклад влияет на последующие накопленные префиксы. Интервенции при инференсе в §§13.33.7–13.33.8 показывают, что последующая реконструкция чувствительна к обученному преобразованию L1, несмотря на малый RMS-вклад L1.

### 13.33.3. По уровням поток остатка диагностика

Пользователь запустил `scripts/diagnose_ncm_residual_flow.py` на всех 6 771 последовательностях валидационной выборки для обеих контрольных точек, используя 8 192 выборки для оценки ранга. Скрипт измеряет входы остаточного потока и изменения, вносимые каждым уровнем.

**BEST — step 29 000**

| Level | Input residual RMS | Residual after level RMS | Delta RMS | cos(R,d) | |d|/|R| | Energy gain | Кодовая книга PPL | Used |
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

| Level | Input residual RMS | Residual after level RMS | Delta RMS | cos(R,d) | |d|/|R| | Energy gain | Кодовая книга PPL | Used |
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

Ключевой скачок локализован на L1: RMS остатка после понижения разрешения составляет примерно 2.6e5–3.2e5, тогда как входы L2–L12 находятся в диапазоне примерно 0.30–0.81. После вычитания обученного вклада остаток L1 снова имеет обычный масштаб — около 1.036 RMS. Значит, огромный вход L1 преобразуется в вклад обычного масштаба до того, как остаточный поток переходит к L2.

#### Снижение энергии по диапазонам длины

Значения показывают снижение энергии для диапазонов длины 001–032, 033–064, 065–096 и 097–128 соответственно.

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

Снижение энергии на L1 очень мало во всех диапазонах длины (а в самом длинном диапазоне контрольной точки BEST оно немного отрицательное). На остальных уровнях иерархии изменения заметно больше, особенно на L12.

### 13.33.4. Параметры обучаемого L1 и диагностика кодовых книг

Все проверенные параметры имеют конечные значения. При анализе контрольных точек были выведены RMS и максимальное абсолютное значение каждого обучаемого параметра выборки.

**Learned понижение разрешения — BEST / LATEST**

| Layer | BEST weight RMS | BEST weight max abs | BEST bias RMS | BEST bias max abs | LATEST weight RMS | LATEST weight max abs | LATEST bias RMS | LATEST bias max abs |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.272383 | 1.42015 | 0.113288 | 0.295727 | 0.291817 | 1.52225 | 0.124854 | 0.329736 |
| 1 | 0.329688 | 1.57871 | 0.0452743 | 0.139810 | 0.354806 | 1.65710 | 0.0469075 | 0.140837 |
| 2 | 0.124939 | 1.10285 | 0.0396237 | 0.101996 | 0.131441 | 1.13649 | 0.0396150 | 0.102163 |
| 3 | 0.0829941 | 1.14917 | 0.0477047 | 0.127684 | 0.0851437 | 1.14371 | 0.0475794 | 0.128110 |

**Learned повышение разрешения — BEST / LATEST**

| Layer | BEST weight RMS | BEST weight max abs | BEST bias RMS | BEST bias max abs | LATEST weight RMS | LATEST weight max abs | LATEST bias RMS | LATEST bias max abs |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.0123402 | 0.300521 | 0.0867592 | 0.200992 | 0.0119462 | 0.287481 | 0.0867335 | 0.200558 |
| 1 | 0.00379418 | 0.0665313 | 0.0527951 | 0.161971 | 0.00361749 | 0.0643340 | 0.0532595 | 0.163695 |
| 2 | 0.00277818 | 0.0558310 | 0.0404703 | 0.215473 | 0.00261059 | 0.0541303 | 0.0420631 | 0.234397 |
| 3 | 0.00192625 | 0.0727127 | 0.0181705 | 0.0589597 | 0.00175517 | 0.0577671 | 0.0180268 | 0.0685908 |

**Selected кодовая книга embeddings**

| Level | BEST embedding RMS | BEST max abs | LATEST embedding RMS | LATEST max abs |
|---:|---:|---:|---:|---:|
| L1 | 220269 | 1.43375e6 | 263830 | 1.88722e6 |
| L2 | 0.271563 | 3.02747 | 0.269041 | 2.82751 |
| L8 | 0.609390 | 7.22226 | 0.614550 | 8.99574 |
| L12 | 0.792887 | 14.4676 | 0.781012 | 9.82452 |

Диагностика назначений кодовой книги L1 на полной валидационной выборке дала следующие значения: BEST использует 577 элементов, перплексия 239.6154; LATEST — 629 элементов, перплексия 246.3917. Скрипт анализа остаточного потока сообщил соответственно 578 / 239.7098 и 629 / 246.3102. Небольшие расхождения вызваны различиями в реализации диагностик и агрегации. L1 не схлопнулся до одного назначаемого элемента, хотя масштаб его embeddings патологически отличается от остальных уровней.

**ResidualPhi parameters**

| Parameter | BEST RMS | BEST max abs | LATEST RMS | LATEST max abs |
|---|---:|---:|---:|---:|
| conv.weight | 0.0295071 | 1.00452 | 0.0294951 | 1.00492 |
| conv.bias | 0.0332720 | 0.115310 | 0.0333504 | 0.120029 |

### 13.33.5. Амплитуды промежуточных активаций L1

Пользователь добавил измерения непосредственно в фактический forward path контрольных точек BEST и LATEST и снял значения допустимых активаций после каждой операции.

**BEST — step 29 000**

| Stage | Shape for one sequence | RMS | p99 abs | Max abs |
|---|---:|---:|---:|---:|
| Энкодер residual | 128 x 384 | 1.0499 | 2.8910 | 8.4486 |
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
| Энкодер residual | 128 x 384 | 1.0499 | 2.8911 | 8.4554 |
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

**Correction to an earlier диагностический printout:** an initial ad-hoc script computed downsample/кодовая книга RMS with a denominator inconsistent with the number of valid L1 scalar values. The corrected values are those in the intermediate activation tables above and the поток остатка tables in §13.33.3: for BEST L1 downsample RMS is approximately 256 557, code-vector RMS approximately 92 318; for LATEST approximately 329 480 and 101 700. A later aggregate диагностический that averaged the one L1 vector across batch/token dimensions printed 23 568.9 / 8 524.7 and 29 465.2 / 10 698.3; those are not directly comparable because its denominator counts the original sequence token positions. Prefer the per-L1-vector RMS from the instrumented path when comparing against L2–L12.

### 13.33.6. Геометрия взаимной компенсации в ResidualPhi

Отдельная диагностика на полной валидационной выборке измерила фактический выход свёртки и его связь с увеличенными в разрешении кодовыми векторами L1.

| Metric | BEST, step 29k | LATEST, step 30k |
|---|---:|---:|
| ratio | 0.5 | 0.5 |
| Downsample output RMS (L1 positions) | 256557.2396 | 320741.1014 |
| Кодовая книга vector RMS (L1 positions) | 92318 (approximately) | 101700 (approximately) |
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

Таким образом, на наблюдавшихся валидационных активациях свёртка очень близка к `-Identity`: центральные диагональные веса примерно равны −1, внедиагональные веса и боковые коэффициенты очень малы, а выход почти полностью антикоррелирован с входом после повышения разрешения. При коэффициенте ratio 0.5 два слагаемых почти взаимно уничтожаются, оставляя примерно 5.1–5.2% RMS увеличенного в разрешении входа.

Это прямое и убедительное свидетельство того, что модель выучила взаимную компенсацию, а не просто косвенный вывод по RMS параметров. Однако само по себе оно не объясняет, почему оптимизация выбрала именно такое решение, и не доказывает, что все входы вне данной валидационной выборки ведут себя так же.

### 13.33.7. Контрфактический вариант A — отключение ResidualPhi

В тесте только на этапе инференса для L1 на всей валидационной выборке установили `phi.ratio = 0.0`, тем самым вернув кодовые векторы после повышения разрешения без изменений. Веса не изменялись и не сохранялись.

**Aggregate results**

| Metric | BEST original | BEST bypass | LATEST original | LATEST bypass |
|---|---:|---:|---:|---:|
| Final L12 CE | 0.075906 | 1.590524 | 0.074997 | 1.477091 |
| Final точность токенов | 98.4095% | 76.7370% | 98.4042% | 77.9355% |
| Final точность совпадения всей последовательности | 21.2229% | 0.2954% | 20.5140% | 0.3545% |
| Mean префикс CE | 3.851915 | 7.682382 | 3.833034 | 7.578395 |

**По уровням CE and точность токенов after bypass**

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

Отключение ResidualPhi катастрофически ухудшает не только L1, но и все накопленные префиксы, а также итоговую реконструкцию. Это опровергает упрощённое исправление «отключить ResidualPhi». Декодер и последующие уровни иерархии обучались с преобразованным вкладом L1 и не переносят такую прямую замену при инференсе.

### 13.33.8. Контрфактический вариант B — замена ResidualPhi масштабированным тождественным преобразованием

Во втором тесте только на этапе инференса на всей валидационной выборке функцию forward для ResidualPhi на L1 заменили на `scale * x`, используя наблюдавшиеся для каждой контрольной точки отношения RMS:

- BEST: scale = 0.0522775969.
- LATEST: scale = 0.0512615804.

Такая замена приблизительно сохраняет амплитуду выхода ResidualPhi, но устраняет выученную геометрию взаимной компенсации. Веса и контрольные точки не менялись. В этом тесте не выводилась точность полного совпадения для каждого уровня — сообщалась только итоговая точность полного совпадения последовательности.

**Aggregate results**

| Metric | BEST original | BEST scaled identity | LATEST original | LATEST scaled identity |
|---|---:|---:|---:|---:|
| Final L12 CE | 0.075906 | 0.075723 | 0.074997 | 0.074020 |
| Final точность токенов | 98.4095% | 98.4163% | 98.4042% | 98.4218% |
| Final точность совпадения всей последовательности | 21.2229% | 21.4001% | 20.5140% | 20.7355% |
| Mean префикс CE | 3.851915 | 4.426537 | 3.833034 | 4.375801 |
| L1 CE | 7.956155 | 12.602311 | 7.941565 | 12.451153 |
| L1 точность токенов | 4.1793% | 0.0201% | 4.2178% | 0.0130% |

**По уровням CE and точность токенов — BEST, scaled identity**

| Level | CE | Точность токенов |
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

**По уровням CE and точность токенов — LATEST, scaled identity**

| Level | CE | Точность токенов |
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

Differences versus the original контрольная точка:

| Delta (scaled identity minus original) | BEST | LATEST |
|---|---:|---:|
| Final CE | -0.00018343 | -0.00097739 |
| Final точность токенов | +0.00686 percentage points | +0.01757 percentage points |
| Final точность совпадения всей последовательности | +0.1772 percentage points | +0.2215 percentage points |
| Mean префикс CE | +0.574623 | +0.542768 |
| L1 CE | +4.646156 | +4.509587 |
| L1 точность токенов | -4.1592 percentage points | -4.2049 percentage points |

Контрфактическая замена на масштабированную единичную матрицу особенно показательна. Сохранение приблизительной амплитуды RMS при удалении выученной геометрии свёртки почти полностью разрушает реконструкцию L1 и ухудшает каждый промежуточный префикс. При этом итоговые CE и точность токенов на L12 почти не меняются (в этом сравнении только на инференсе они немного улучшаются). Следовательно, поздние уровни могут компенсировать значительное изменение грубого префикса, тогда как качество самого префикса зависит от выученной геометрии ResidualPhi.

Этот тест опровергает и второе упрощённое исправление: замену ResidualPhi скалярным ослаблением, выбранным только для совпадения RMS.

### 13.33.9. Общая интерпретация результатов

Наблюдения позволяют сделать следующие выводы; при этом важно отделять непосредственно измеренные факты от причинной интерпретации.

**Directly measured:**

1. The input to L1 learned понижение разрешения has ordinary энкодер scale (RMS approximately 1.05), but the four learned понижение разрешения layers amplify it to an L1 vector RMS of approximately 256 557 at BEST and 329 480 at LATEST.
2. The L1 кодовая книга inherits an enormous embedding scale (RMS 220 269 / 263 830), while L2, L8 and L12 кодовые книги remain at ordinary scale.
3. Learned повышение разрешения returns L1 vectors to RMS approximately 1.68 / 1.66.
4. Выход свёртки ResidualPhi почти точно направлен противоположно входу (косинусное сходство около -0.995); центральные диагональные веса близки к -1, а остальные измеренные компоненты ядра малы.
5. Итоговый выход ResidualPhi составляет лишь около 5.1–5.2% от RMS сигнала после повышения разрешения.
6. Отключение ResidualPhi разрушает реконструкцию. Замена на масштабированную скалярную единичную функцию сохраняет итоговую реконструкцию L12, но резко ухудшает реконструкцию L1 и промежуточных префиксов.

**Интерпретация:**

- Обучаемая каскадная подсистема понижения разрешения сформировала параметризацию с экстремальным усилением. Масштаб кодовой книги является следствием масштаба поступающих в неё векторов; статистика использования кодовой книги не указывает на простое схлопывание к одному элементу.
- ResidualPhi выучил преобразование, почти полностью компенсирующее вход на валидационных активациях. Нельзя считать его необязательной скалярной операцией уменьшения амплитуды: выучленное направление и геометрия важны для грубого префикса и для распределения, ожидаемого последующими уровнями.
- Похоже, модель использует большой внутренний масштаб L1, а затем специфическое сочетание повышения разрешения и взаимной компенсации, чтобы получить небольшой, но геометрически полезный вклад. Это правдоподобный выученный механизм компенсации, однако текущая диагностика не устанавливает причинную траекторию оптимизатора и не доказывает, что такое поведение является единственно оптимальным.
- Высокий CE на L1 сам по себе не доказывает, что уровень не используется. Контрфактические тесты показывают, что выученное преобразование L1 важно для накопленной иерархии, хотя RMS его вклада невелик.
- Сходное поведение BEST и LATEST указывает, что это устойчивое выученное свойство итоговых контрольных точек EXP-2, а не отдельный численный всплеск на одном шаге сохранения.

### 13.33.10. Что пока не установлено

1. We have not proved whether the cascade's extreme gain is caused primarily by the реконструкция целевая функция, commitment/straight-through gradients, EMA кодовая книга adaptation, the learned upsampler, interaction with ResidualPhi, or their combination.
2. We have not computed singular values/operator norms of each понижение разрешения layer or isolated channel-wise gains and activation distributions at every обучение контрольная точка.
3. The inference-only substitutions were not fine-tuned. Their results describe compatibility of the existing декодер with altered L1 transforms, not the converged quality of a model trained with those alternative transforms.
4. These экспериментs do not establish that the L1 scale itself harms downstream use of final Z12; no downstream model evaluation has been reported.
5. No architecture/code fix has been implemented or tested as part of this диагностический record.

### 13.33.11. Следующее направление диагностики и экспериментов

Прежде чем менять архитектуру обучения, сохраните исходные контрольные точки EXP-2 как неизменяемые опорные версии. Следующее контролируемое исследование должно отдельно проверить:

1. **Условия работы понижающего каскада:** измерить операторное/спектральное усиление каждого слоя, RMS выхода по каналам и нормы градиентов; проверить, как веса каскада меняются в ходе этапа 2.
2. **Устойчивость параметризации:** проверить минимально инвазивную параметризацию понижения разрешения с ограниченным усилением или нормализацией, не меняя остальные условия эксперимента.
3. **ResidualPhi role:** preserve the learned transform initially; do not simply set `ratio=0` or replace it with a scalar attenuation. If changing its parameterization, compare префикс реконструкция and final L12 metrics.
4. **Сопоставимый reобучение:** change one factor at a time, retain identical data, seed, calibration, optimizer, расписание and evaluation split, and report all 12 префикс metrics plus final реконструкция.
5. **Проверка в последующей модели:** оценить итоговый Z12 с предполагаемой downstream-моделью, прежде чем заключать, что уменьшение внутреннего масштаба L1 полезно.

Решение о реализации пока не принято. Имеющиеся данные поддерживают дальнейшее исследование и стабилизацию обучаемого каскада L1 с сохранением полезной геометрии ResidualPhi, а не бездумное отключение блока на этапе инференса.



## 13.34. Нормализация каскада L1 в EXP-2 — реализация для контролируемого переобучения этапа 2 (2027-01-01)

### Решение and реализация статус

После диагностики L1 в §13.33 реализовать первое контролируемое изменение архитектуры: добавить два варианта нормализации, уже присутствующие в исходном обучаемом каскаде L1 проекта HazyResearch NCM, сохранив обученные свёртки понижения и повышения разрешения, а также обученное преобразование ResidualPhi.

- Code branch: `dev/ncm-exp2-l1-cascade-norm`.
- Базовая кодовая ветка и коммит: `dev/ncm-stage1-gaussian-ablation`, `82af706e39085c43fccdb79c9fc1de5cb27e3082`.
- Реализация commit: `89756b880b3c6c069021f8af47677372792f2272`.
- CI trigger commit: `80e394057d05d771d87a68363e48ee1fd116bfdf`.
- Исходный внешний проект: `HazyResearch/ncm`, файл `models/quant.py`, исходный коммит `d1acbf2acbac25a790b6c178a9aad1a7e32580a4`.
- Использованные функции-образцы: `_cascade_norm(D) = GroupNorm(8, D, affine=False)`, `_make_cascaded_down_l1(... inter_norm, final_norm)` и `_make_cascaded_up_l1(... inter_norm)`.

### Точное устройство нормализации

Для шагов каскада `[4, 4, 4, 2]` в конфигурации D384 / context-128 / L1=1:

- **Промежуточная нормализация при понижении разрешения:** вставлять `GroupNorm(8, 384, affine=False)` перед каждым слоем понижающей `Conv1d`, начиная со второго.
- **Final downsample normalization:** insert one `GroupNorm(8, 384, affine=False)` after the last понижение разрешения Conv1d and before L1 кодовая книга assignment.
- **Промежуточная нормализация при повышении разрешения:** вставлять `GroupNorm(8, 384, affine=False)` перед каждым слоем повышающей `ConvTranspose1d`, начиная со второго.
- Перед первым слоем понижения и первым слоем повышения разрешения нормализация не вставляется.
- После последнего слоя повышения разрешения нормализация не вставляется.
- Веса свёрток сохраняют существующую инициализацию на основе усредняющего pooling / повторения и расширения.
- Оба параметра влияют только на обучаемый многоэтапный каскад. Если каскад отключён, эти слои не добавляются — в соответствии с семантикой исходной реализации.

The реализация names the settings `learned_l1_cascade_norm` and `learned_l1_cascade_norm_final`. The general `NCMTokenizerConfig` defaults both to false to preserve existing configurations; the two-stage EXP trainer defaults both to true for this new run. CLI overrides `--no-learned-l1-cascade-norm` and `--no-learned-l1-cascade-norm-final` are available.

### Совместимость

1. GroupNorm использует `affine=False`, поэтому не добавляет обучаемых параметров или сохраняемых буферов. Однако вставка GroupNorm внутрь `nn.Sequential` меняет числовые индексы последующих слоёв Conv/ConvTranspose и, следовательно, имена ключей в `state_dict` при переключении нормализации. Существующие контрольные точки Stage 2 необходимо создавать по их собственным сохранённым конфигурациям: в старых контрольных точках EXP-2 оба флага выключены, а в новом запуске с нормализацией оба включены. Нельзя загружать веса Stage 2 со строгой проверкой между этими двумя различными структурами.
2. Старые контрольные точки Stage 1 созданы до появления этих двух полей конфигурации. Проверка переноса в Stage 2 игнорирует только эти два поля нормализации, относящиеся исключительно к квантователю, и по-прежнему строго сравнивает все остальные значения конфигурации перед копированием `state_dict` энкодера и декодера. Это безопасно, поскольку Stage 1 содержит только веса энкодера и декодера, но не квантователь Stage 2.
3. The normalization flags are recorded in `config.json` and Stage-2 метаданные контрольной точки.
4. Архитектура ResidualPhi и коэффициент ratio 0.5 не меняются. Отключение блока или его замена скаляром при инференсе не используется.
5. The Stage-1 энкодер/декодер weights from EXP-2 may be reused because they are structurally identical and the new normalization affects only the Stage-2 quantizer.

### Изменённые файлы

- `cdlm/ncm_tokenizer/config.py`: два поля конфигурации и проверка размерности для GroupNorm.
- `cdlm/ncm_tokenizer/quantizer.py`: модуль нормализации каскада, совместимый с исходной реализацией, и места его вставки.
- `cdlm/ncm_tokenizer/model.py`: pass config fields into the quantizer.
- `scripts/train_ncm_tokenizer.py`: передача необязательных полей при создании конфигурации.
- `scripts/train_ncm_two_stage.py`: включение обоих флагов по умолчанию для этого обучающего скрипта, их сохранение в конфигурации и поддержка переноса старых весов этапа 1.
- `tests/test_ncm_tokenizer.py`: проверка порядка модулей, свойств нормализации, масштаба нормализованного выхода и отсутствия тензоров состояния у GroupNorm.
- `tests/test_ncm_two_stage_training.py`: check old Stage-1 перенос контрольной точки and trainer defaults/overrides.
- `.github/workflows/ncm-tokenizer-checks.yml`: добавление новой ветки в фильтры событий push и pull request.

### Тесты и проверка

Рабочий процесс GitHub Actions `NCM tokenizer checks`, задание `cpu-tests`, был запущен для коммита `80e394057d05d771d87a68363e48ee1fd116bfdf`. `compileall` прошёл, pytest сообщил 79 успешных тестов и 1 ошибку. Единственная ошибка была вызвана чрезмерно строгой проверкой, ожидавшей одинаковые имена ключей `state_dict` для последовательных структур; вставленные модули GroupNorm без параметров закономерно сдвигают числовые индексы дочерних модулей. Проверка была исправлена в последующем коммите `f1622cb16867c602ffda2641e4d04a78b51a86fc`. Следующий запуск CI для него также дал 79 успешных тестов и 1 ошибку: оставшаяся проверка использовала слишком узкий допуск для единичного RMS (`0.9999786` вместо `1.0`, допуск `1e-5`). Допуск был расширен до `5e-5` в коммите `5b32efe973cbff73e27dc4aa796ac23701616951`. Новый запуск CI (`53154862363`) на момент промежуточной записи ещё устанавливал зависимости. Впоследствии этот запуск завершился успешно для коммита `5b32efe973cbff73e27dc4aa796ac23701616951`: `compileall` прошёл, полный набор pytest сообщил **80 успешных тестов за 4.02 с** (запуск GitHub Actions №79).

No GPU обучение, k-means calibration on the user's machine, полная валидация evaluation, or на уровне статей evaluation has been run by the assistant. Those remain локальный пользовательский steps.

### Команда переобучения только этапа 2

Reuse the original EXP-2 Stage-1 best контрольная точка, create a new каталог запуска, and start Stage 2 from a fresh model / fresh кодовые книги / fresh optimizer:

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

This intentionally skips Stage 1 and reuses its контрольная точка; it does **not** resume or fine-tune the old Stage-2 контрольная точка. Stage 2 performs fresh sequential k-means initialization using the normalized L1 понижение разрешения path and then trains for 30,000 шаги оптимизатора. The new `NEW_RUN` directory must not already contain artifacts from a different run.

After обучение, evaluate `$NEW_RUN/stage2/checkpoints/best.pt` and `latest.pt` on the complete валидационная выборка (`--max-batches 0`) with `scripts/evaluate_ncm_reconstruction.py` and run `scripts/diagnose_ncm_residual_flow.py`. Compare against both original EXP-2 контрольные точки using the same full split and диагностический definitions. Keep all original EXP-2 контрольные точки immutable.

### Исправление ошибки метаданных при запуске (2027-01-01)

Первый запуск пользователя завершился ошибкой до начала работы этапов 1 и 2 при создании `config.json`: в словаре метаданных Python для поля `affine` использовался JSON-литерал в нижнем регистре `false`, что вызвало `NameError: name 'false' is not defined`. Ошибка исправлена в коммите кода `f8378204f74ac8567a92d70d850041e159cc8a5b` заменой на Python-значение `False`; функция `json.dumps` сериализует его в JSON `false` как требуется.

Execution order shows `args.run_dir.mkdir(...)` happens before config serialization, while stage загрузка контрольной точки / k-means / обучение happen after it. Since the failure happened during argument evaluation for `Path.write_text(json.dumps(...))`, `config.json` was not written and обучение did not start. The only expected residue is the newly-created empty run root. Use `rmdir` (which refuses to delete a non-empty directory) before retrying; do not recursively delete it.

Исправляющий коммит запустил проверку CI `53155849888`; на момент этой записи задание `cpu-tests` находилось в очереди или выполнялось. Предыдущий полный запуск тестов на родительском коммите кода `5b32efe973cbff73e27dc4aa796ac23701616951` завершился успешно: compileall и **80 тестов pytest**.

### Критерии успеха and интерпретация

Primary сравнениеs against original EXP-2:

- L1 downsample output and L1 кодовая книга RMS should be ordinary-scale rather than hundreds of thousands.
- L1 реконструкция CE and early-префикс реконструкция should improve relative to the original EXP-2 values.
- Final L12 CE, точность токенов and точность совпадения всей последовательности must not materially regress from approximately 0.075 / 98.4% / 20–21% on the полная валидация split.
- Inspect ResidualPhi geometry after reобучение; do not assume its current near-`-Identity` solution must remain or must disappear.
- Continue to report all 12 префикс metrics, диагностика кодовых книг and final Gaussian moments.

This is the first controlled normalization эксперимент, not yet a proven fix. If it stabilizes internal L1 scale but harms final реконструкция, investigate the down/up operator gains and ResidualPhi interaction separately rather than combining multiple architectural changes in one run.



## 13.35. Результаты обучения этапа 2 EXP-2 с нормализованным L1 (2027-01-01)

### Происхождение запуска и конфигурация

The normalized L1-cascade ablation completed successfully on the user's GPU. Stage 1 was reused from the original EXP-2 контрольная точка; only Stage 2 was trained from scratch.

- Code branch: `dev/ncm-exp2-l1-cascade-norm`.
- Ревизия кода на момент запуска: `f8378204f74ac8567a92d70d850041e159cc8a5b` (включает исправление сериализации метаданных Python `False`).
- Run directory: `runs/ncm-gaussian-exp2-l1norm-stage2-final`.
- Повторно использована лучшая контрольная точка этапа 1: `runs/ncm-gaussian-exp2-stage1-meanvar-stage2-final/stage1/checkpoints/best.pt`.
- Dataset: `data/ncm-wikipedia-ru-128`, context 128.
- Model: D384, 8 attention heads, levels `(1, 8, 16, 24, 32, 40, 52, 64, 76, 92, 108, 128)`, 12 кодовые книги, 4096 entries per book.
- Runtime: CUDA, BF16 autocast enabled.
- Seed: 42; размер пакета 16; накопление градиента 2; эффективный размер пакета 32.
- Этап 2: 30 000 шагов оптимизатора; сообщённая пиковая скорость обучения \\(3.0\\times 10^{-4}\\), конечная скорость — примерно \\(2.87\\times 10^{-4}\\).
- Гауссовская регуляризация: итоговый вес 0.1, вес остатка 0.0, плавное нарастание в течение 2 000 шагов.
- Каскад L1: обучаемое семплирование, базовый коэффициент каскада 4; параметры `learned_l1_cascade_norm=true` и `learned_l1_cascade_norm_final=true`.
- K-means initialization: 512 calibration batches, 8,192 vectors per level, кодовая книга size 4,096 (10 iterations by trainer default).
- Stage 1 was not retrained. The Stage-2 model, кодовые книги and optimizer were newly initialized; the original Stage-2 EXP-2 контрольная точка was not resumed.

### RMS после калибровки K-means

Начальные остаточные векторы, передаваемые в K-means, имели обычный масштаб на всех уровнях:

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

This is a major contrast with the original unnormalized EXP-2's trained L1 cascade / кодовая книга scales measured in the \(10^5\) range. It confirms that the normalized path starts calibration at a sensible scale. These are **initialization-time residual RMS values**, not post-обучение activation or кодовая книга RMS measurements; post-диагностика обучения remain required.

### Динамика периодической валидации

The trainer defaults to evaluating 32 validation batches every 1,000 steps. With batch size 16 and the validation loader in deterministic order, the numbers below describe the first 512 validation sequences, not the complete 6,771-sequence / 424-batch валидационная выборка used by the earlier full evaluation. Treat this table as a обучение-curve subset only.

| Step | Final CE | Final точность токенов | Mean 12-префикс точность токенов | Exact sequence accuracy |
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
- Final точность токенов on that subset: **98.6468%**.
- Mean префикс точность токенов: **43.7535%**.
- Final subset точность совпадения всей последовательности at step 30,000: **25.59%**.
- Because validation was only 32 batches, these values are not yet comparable to the prior EXP-2 полная валидация figures (BEST CE 0.0759059647 / точность токенов 98.4095% / точность совпадения всей последовательности 21.2229%; LATEST CE 0.0749973072 / 98.4042% / 20.51396%). Run полная валидация on all контрольные точки before drawing a final сравнение.

The new run wrote `stage2/checkpoints/best.pt` and `stage2/checkpoints/latest.pt`. The logged final CE is lower than every earlier 1k контрольная точка in the reported subset, so the final step 30,000 is expected to be the BEST контрольная точка; verify the saved `global_step` from the контрольные точки during evaluation rather than assuming.

### Диагностические команды после обучения

Run the following from the main repository directory on the same branch. These commands do not modify контрольные точки.

```bash
cd ~/Diffusion-LM
source .venv/bin/activate
set -o pipefail

OLD=runs/ncm-gaussian-exp2-stage1-meanvar-stage2-final
NEW=runs/ncm-gaussian-exp2-l1norm-stage2-final
DIAG="$NEW/diagnostics"
mkdir -p "$DIAG"

# Полная реконструкция на валидационной выборке: исходные EXP-2 BEST/LATEST и нормализованные BEST/LATEST.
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

# RMS остатка и вклада по уровням, уменьшение остатка, cosine и геометрия кодовой книги.
# Разные выходные каталоги предотвращают совпадение имён файлов best.pt/latest.pt между запусками.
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

# Использование назначений кодовой книги и перплексия, RMS входов и кодовых векторов по уровням.
# Для каждой контрольной точки используются один seed и одна и та же перемешанная обучающая выборка из 64 пакетов.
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

The реконструкция evaluator processes the complete валидационная выборка (`--max-batches 0`) and records контрольная точка `global_step`, final CE, all префикс metrics, точность токенов and точность совпадения всей последовательности. The поток остатка script also processes all validation batches and saves one JSON per контрольная точка. The токенизатор диагностический uses the same deterministic 64-batch shuffled обучение subset per контрольная точка and prints кодовая книга usage/perplexity, input RMS and кодовая книга geometry. The last диагностический is a representative кодовая книга sample, not the complete обучение set.

### Интерпретация на этом этапе

1. **Масштаб инициализации:** RMS остатков для K-means составляет примерно 0.48–1.00 на всех уровнях. Это указывает на то, что новая нормализация не позволяет начальному пути L1 переходить в прежний режим экстремальных масштабов.
2. **Learning curve:** the periodic 512-sequence subset improves from CE 1.69763 at step 1,000 to 0.06193 at step 30,000; точность токенов reaches 98.65%, and subset точность совпадения всей последовательности reaches 25.59%.
3. **Not yet a full success claim:** full 6,771-sequence evaluation and post-обучение кодовая книга/поток остатка диагностика have not yet been supplied. The key next checks are trained L1 input/кодовая книга RMS, кодовая книга utilization/perplexity, all 12 префикс metrics, всей выборки L12 quality, and Gaussian output moments.
4. Preserve both original EXP-2 контрольные точки and the normalized run's BEST/LATEST artifacts. Do not compare subset обучение validations against old полная валидация metrics.



## 13.36. GroupNorm в каскаде L1 — полная проверка и диагностика кодовых книг (2027-01-01)

### Происхождение и полнота данных запуска

The user completed the previously requested three диагностический groups for the original EXP-2 and the L1-normalized EXP-2 контрольные точки:

- Original run: `runs/ncm-gaussian-exp2-stage1-meanvar-stage2-final`.
- Normalized run: `runs/ncm-gaussian-exp2-l1norm-stage2-final`.
- Dataset: `data/ncm-wikipedia-ru-128`.
- Полная валидация: 424 batches, 6,771 sequences, 802,310 valid tokens, batch size 16.
- Full реконструкция: CUDA + BF16 autocast.
- Residual flow: полная валидация split, 8,192 rank samples.
- Токенизатор/кодовая книга сравнение: identical deterministic 64-batch обучение sample, seed 42, batch size 16 (1,024 sequences).
- All диагностика were inference-only. Checkpoints, состояние оптимизатора and EMA buffers were not changed.

Both normalized BEST and LATEST report global step 30,000 and the same printed реконструкция, поток остатка and токенизатор metrics. This establishes that the reported диагностика agree for both files; it does not independently establish byte-for-byte идентичность контрольной точки.

### Полная валидация реконструкция

Сравнение of original EXP-2 BEST (step 29,000) against normalized EXP-2 BEST (step 30,000), using the same evaluator and all 6,771 validation sequences:

| Metric | Original EXP-2 BEST | L1 GroupNorm BEST | Change |
|---|---:|---:|---:|
| Final L12 CE ↓ | 0.07590596 | **0.07154982** | -5.74% |
| Final L12 точность токенов ↑ | 98.4095% | **98.4776%** | +0.0682 pp |
| Final L12 точность совпадения всей последовательности ↑ | 21.2229% | **22.5816%** | +1.3587 pp |
| Mean 12-префикс CE ↓ | 3.85191450 | **3.69763199** | -4.01% |

По уровням CE also improved at every префикс:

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

The normalized run therefore improves the measured полная валидация реконструкция, not just the earlier 512-sequence обучение-time subset. The сравнение uses the best available контрольные точки at different global steps (29k vs 30k), so it is a best-контрольная точка сравнение rather than a synchronized-step ablation.

### Масштаб остатка L1 и диагностика каскада

Полная валидация поток остатка output:

| L1 metric | Original BEST, step 29k | Original LATEST, step 30k | Normalized BEST/LATEST, step 30k |
|---|---:|---:|---:|
| L1 downsample input RMS | 256,557.2396 | 320,741.1014 | **1.0000** |
| Residual after L1 RMS | 1.0359 | 1.0359 | 1.0365 |
| L1 contribution RMS | 0.0881 | 0.0853 | 0.0541 |
| Residual energy reduction | 0.0002 | 0.0010 | 0.0026 |
| L1 кодовая книга perplexity | 239.71 | 246.31 | **107.49** |
| Validation L1 codes used | 578 | 629 | **110** |

Аномалия масштаба устранена: RMS остатка после понижения разрешения на первом уровне теперь равен 1.0 вместо примерно 2.6e5–3.2e5. Остаточный поток после L1 остаётся около 1.036 RMS, как и в исходном запуске.

However, L1 кодовая книга utilization/perplexity has deteriorated substantially. On полная валидация, only 110 of 4,096 entries are selected for the normalized model, compared with 577–629 entries for the original контрольные точки. The normalized L1 assignment perplexity falls to approximately 107.5 from approximately 240–246.

### Кодовая книга на обучающей выборке и диагностика эффективного ранга

On the same deterministic 1,024-sequence обучение sample:

| L1 диагностический | Original BEST | Original LATEST | Normalized BEST/LATEST |
|---|---:|---:|---:|
| Input RMS | 258,377.80 | 323,181.57 | **1.0000** |
| Input эффективный ранг | 162.2 / 384 | 162.2 / 384 | **16.8 / 384** |
| Кодовая книга centered RMS | 220,223.05 | 263,774.13 | **0.1149** |
| Кодовая книга эффективный ранг | 173.4 / 384 | 174.4 / 384 | **14.3 / 384** |
| Used кодовая книга entries | 353 | 356 | **110** |
| Assignment perplexity | 216.71 | 198.57 | **102.49** |
| Random-normal кодовая книга used entries | 831 | 820 | 305 |
| Random-normal кодовая книга perplexity | 770.15 | 758.17 | 160.56 |

For the normalized L1 кодовая книга, the sampled embedding norm distribution reported p50 = 0.000 and maximum = 16.621. This is consistent with many entries having zero or nearly zero norm, but the EMA state itself has not yet been inspected in the reported run. The new диагностический script below explicitly reports the stored `ema_count` and `ema_sum` distributions, the number of near-zero векторы эмбеддингов, and validation assignment counts.

**Diagnostic print correction:** the previous `diagnose_ncm_tokenizer.py` printed the effective-rank denominator as `/256` even for D384 контрольные точки. The eigenvalue calculation used the configured 384-dimensional vectors; only the displayed denominator was stale. The display is corrected in code commit `011d4912595ecfd2b805318bcdf69580216a1860`. The rank values in the table above are therefore reported as /384.

### Интерпретация

The first controlled outcome is positive for реконструкция and numerical stability:

1. GroupNorm prevents the learned L1 downsampler from amplifying the энкодер residual by five orders of magnitude.
2. All 12 measured префикс CE values improve on полная валидация; final CE, точность токенов and точность совпадения всей последовательности also improve.
3. The normalized L1 кодовая книга has substantially lower assignment utilization, lower perplexity, a sharply reduced input эффективный ранг (16.8/384), and a sharply reduced кодовая книга эффективный ранг (14.3/384). The p50 code-vector norm is zero in the fixed обучение диагностический sample.

This is evidence of a separate L1 representational/кодовая книга concentration problem after scale stabilization. It is not yet proof that EMA itself caused the concentration: the available outputs do not include the stored EMA count/sum distributions, the обучение-time trajectory of кодовая книга updates, or per-channel activations at each cascade operation. The random-кодовая книга базовый вариант is a reference, not a quality target.

Не отключать ResidualPhi и не заменять его скалярным тождественным преобразованием при инференсе. Контрфактические результаты в §13.33 показывают, что такие замены несовместимы с обученной накопленной иерархией.

### Реализация следующего диагностического инструмента

A read-only script was added:

- `scripts/diagnose_ncm_l1_cascade.py`
- Code branch: `dev/ncm-exp2-l1-cascade-norm`.
- Current code HEAD at this update: `a6952a6b4cf2d475af59a89e9b3407b8d0db091a`.
- Script addition: `c8b54eba286355e191735941147b9385f08ac1a4`.
- Follow-up fixes: `52bce1654f9b444cdc198c270d63d877d03f3c85`, `5cb33eb1533ab6a17ac986e49f5513ffce7a2aeb`, `a6cbaa673a7d086cb48316581ec62f1b37532060`, `a6952a6b4cf2d475af59a89e9b3407b8d0db091a`.
- Тесты: `tests/test_ncm_l1_cascade_diagnostics.py` (границы эффективного ранга, обнаружение ранга 1, агрегация статистики активаций).

The script loads контрольные точки in evaluation/inference mode and does not update model parameters, кодовые книги, EMA state or контрольные точки. It reports:
- RMS, sampled p99 absolute activation, эффективный ранг, per-channel RMS spread and RMS gain after every Conv1d / GroupNorm / ConvTranspose1d child in the learned down/up cascades;
- RMS весов и смещений свёрток, RMS диагональных и внедиагональных весов, размеры ядер и шаги свёртки;
- L1 кодовая книга embedding norm quantiles, near-zero entry count, centered RMS and эффективный ранг;
- EMA count quantiles, low-count entry counts and EMA sum RMS;
- validation assignment counts, perplexity and zero-assignment entries;
- RMS до и после ResidualPhi, косинусное сходство входа и выхода свёртки, а также относительная норма `conv(x)+x`.

Run the диагностический against all four existing контрольные точки; separate labels create separate JSON reports:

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

This is a полная валидация, inference-only pass. It can take longer than the 64-batch токенизатор sample because the default `--max-batches 0` means all 424 validation batches. Preserve the existing каталоги запусков and all контрольные точки.

### Критерии принятия решения после следующей диагностики

Before changing architecture or starting another full запуск обучения, inspect:

1. Whether activations lose эффективный ранг abruptly at a specific GroupNorm/Conv stage, especially the final downsample GroupNorm on length-1 vectors.
2. Whether the L1 кодовая книга `ema_count` distribution contains many near-zero entries or whether embeddings are near-zero despite non-negligible EMA counts.
3. Whether кодовая книга entries are unused on validation because of geometry/nearest-neighbor assignments, or because EMA state itself collapsed.
4. Сохраняют ли каскад повышения разрешения и ResidualPhi нормализованный сигнал L1 без новой патологии взаимной компенсации или усиления.

Do not change optimizer, EMA decay, restart threshold, GroupNorm placement, ResidualPhi or кодовая книга initialization together. Use the stage-wise диагностический to select one narrowly controlled follow-up эксперимент.


## 13.37. Поэтапная диагностика каскада L1 — схлопывание ранга и признаки неработающих кодов EMA (2027-01-01)

### Входные данные и границы анализа

The user supplied all four полная валидация JSON reports generated by scripts/diagnose_ncm_l1_cascade.py:

- old-best-l1-cascade.json: original EXP-2 BEST, step 29,000.
- old-latest-l1-cascade.json: original EXP-2 LATEST, step 30,000.
- l1norm-best-l1-cascade.json: normalized EXP-2 BEST, step 30,000.
- l1norm-latest-l1-cascade.json: normalized EXP-2 LATEST, step 30,000.

All four reports cover the same валидационная выборка: 6,771 sequences, 424 batches, 802,310 valid tokens, CUDA BF16. The L1 hierarchy is context 128, embed dimension 384, levels (1, 8, 16, 24, 32, 40, 52, 64, 76, 92, 108, 128). Original контрольные точки have both cascade norm flags false; normalized контрольные точки have both flags true. All four report restart_threshold=0.0.

After removing only the label and контрольная точка-path metadata, the normalized BEST and LATEST JSON reports are identical in all measured fields. This establishes identical диагностический outputs, but not byte-for-byte идентичность контрольной точки. Original BEST and LATEST have small, expected differences.

### Выход энкодера не является источником схлопывания ранга

| Metric | Original BEST | Normalized BEST |
|---|---:|---:|
| Энкодер feature RMS | 1.035929 | 1.036527 |
| Энкодер sampled эффективный ранг | 246.23 / 384 | 241.68 / 384 |

The энкодер representations are therefore very similar in scale and эффективный ранг. The large divergence begins inside the learned L1 понижение разрешения cascade, not at the энкодер output.

### Каскад понижения разрешения: расхождение ранга начинается на второй свёртке

Объекты активаций для каждого этапа в JSON-отчётах содержат статистику, накопленную по всей выборке. В таблице ниже используются глобальные значения RMS и эффективного ранга активаций; суммарное усиление RMS вычисляется как отношение RMS текущего этапа к RMS предыдущего этапа.

**Original EXP-2 BEST — no GroupNorm**

| Operation | Output length | Activation RMS | Sampled эффективный ранг | Aggregate RMS gain |
|---|---:|---:|---:|---:|
| Энкодер output | 128 | 1.035929 | 246.23 | — |
| Conv1d | 32 | 35.723331 | 7.45 | 34.48x |
| Conv1d | 8 | 3,375.481194 | 24.88 | 94.49x |
| Conv1d | 2 | 61,438.397151 | 94.91 | 18.20x |
| Conv1d | 1 | 256,554.224113 | 175.96 | 4.18x |

**L1 GroupNorm EXP-2 BEST — inter-stage and final GroupNorm enabled**

| Operation | Output length | Activation RMS | Sampled эффективный ранг | Aggregate RMS gain |
|---|---:|---:|---:|---:|
| Энкодер output | 128 | 1.036527 | 241.68 | — |
| Conv1d | 32 | 2.647400 | 10.58 | 2.55x |
| GroupNorm | 32 | 1.038241 | 11.38 | 0.39x |
| Conv1d | 8 | 11.401094 | **3.46** | 10.98x |
| GroupNorm | 8 | 1.034404 | 3.61 | 0.09x |
| Conv1d | 2 | 13.159222 | 8.74 | 12.72x |
| GroupNorm | 2 | 1.018824 | 9.27 | 0.08x |
| Conv1d | 1 | 6.324480 | 14.88 | 6.21x |
| Final GroupNorm | 1 | 1.000000 | 16.98 | 0.16x |

The first понижение разрешения convolution already reduces эффективный ранг sharply in both runs (7.45 old vs 10.58 normalized). The critical divergence is the next operation: the original second Conv1d raises rank from 7.45 to 24.88 while greatly amplifying the activations; the normalized second Conv1d instead maps rank 11.38 to only 3.46. Later normalized stages recover some rank, but the final L1 vector reaches only 16.98 / 384, versus 175.96 / 384 in the original BEST.

Это означает, что финальная GroupNorm при длине последовательности 1 — не единственное и не самое раннее узкое место ранга: сильное ограничение уже видно на второй свёртке (длина 8), после первой межслойной GroupNorm.

Веса нормализованной понижающей Conv1d также значительно сильнее ориентированы на диагональ, чем исходные. Например, у нормализованной `down.02.Conv1d` RMS диагональных весов равен 0.2525 против 0.0320 для внедиагональных; у исходной второй Conv1d значения равны 0.7674 и 0.3278. Это полезное наблюдение о геометрии параметров, но само по себе оно не доказывает, что именно диагональное преобладание вызвало снижение ранга.

### Кодовая книга L1: непосредственно наблюдаются недостаток точности EMA и мёртвые векторы

| Metric | Original BEST | Original LATEST | Normalized BEST/LATEST |
|---|---:|---:|---:|
| Validation codes used | 578 | 629 | **110** |
| Validation perplexity | 239.92 | 246.00 | **107.49** |
| Validation entries with zero assignments | 3,518 | 3,467 | **3,986** |
| Embedding эффективный ранг | 173.35 / 384 | 174.36 / 384 | **14.28 / 384** |
| Near-zero векторы эмбеддингов (norm < 1e-6) | 0 | 0 | **3,986** |
| Embedding norm p50 | 4,583,635 | 5,494,205 | **0** |
| Embedding norm p99 | 5,640,743 | 6,858,228 | **13.86** |
| EMA count p50 | 0.0005906 | 0.0003646 | **3.503e-44** |
| EMA count entries below 0.01 | 3,641 | 3,657 | **3,986** |
| EMA count entries below 0.1 | 4,091 | 4,091 | **4,007** |
| EMA sum RMS | 1,950.78 | 2,515.90 | **0.01745** |

For the normalized кодовая книга, 3,986 entries have near-zero embedding norm, exactly matching the number of validation entries with zero assignments and the number of EMA counts below 0.01. The EMA count p0, p10, p50 and p90 quantiles all equal approximately 3.503e-44, the smallest positive subnormal-scale float32 magnitude observed in this run. Only 110 entries receive validation assignments. Since the контрольная точка uses restart_threshold=0.0, dead-code replacement is disabled.

This is strong direct evidence that the final L1 кодовая книга contains a large dead/underflowed population, rather than merely having a somewhat skewed assignment histogram. The old кодовая книга also has many low EMA counts, but none of its векторы эмбеддингов are near-zero; its selected embeddings retain an enormous scale and its sampled embedding эффективный ранг remains around 173–174.

The exact one-to-one count match (3,986 near-zero embeddings, zero validation assignments and EMA counts below 0.01) strongly associates the normalized кодовая книга's unused entries with near-underflow EMA state. The static контрольные точки do not reveal the exact обучение step at which each entry died, nor prove whether the initiating factor was the low-rank input distribution, EMA decay, кодовая книга initialization, or their interaction.

### Каскад повышения разрешения и ResidualPhi

**Normalized EXP-2 BEST**

| Operation | Output length | Activation RMS | Sampled эффективный ранг |
|---|---:|---:|---:|
| Quantized L1 input | 1 | 0.700892 | 13.94 |
| ConvTranspose1d | 2 | 2.650468 | 7.42 |
| GroupNorm | 2 | 1.003641 | 8.91 |
| ConvTranspose1d | 8 | 7.413162 | **1.47** |
| GroupNorm | 8 | 0.989090 | 1.58 |
| ConvTranspose1d | 32 | 6.273894 | **1.05** |
| GroupNorm | 32 | 0.986891 | 1.05 |
| ConvTranspose1d | 128 | 0.086208 | 18.23 |

Исходный модуль повышения разрешения BEST начинает с RMS 92 827.77 и ранга 123.88; RMS выходов его четырёх транспонированных свёрток равны 8 407.99, 674.17, 38.9187 и 1.68602, а оценённые ранги — 139.84, 147.81, 129.67 и 103.13 соответственно.

The normalized upsampler starts from a much smaller and lower-rank кодовая книга input (RMS 0.7009, rank 13.94). Its эффективный ранг drops to 1.47 at length 8 and approximately 1.05 at length 32, then the final transposed convolution returns a rank estimate of 18.23 while reducing RMS to 0.0862. This is a second concentration point downstream of the кодовая книга.

Поведение ResidualPhi также существенно меняется, хотя коэффициент ratio остаётся равным 0.5:

| Metric | Original BEST | Normalized BEST/LATEST |
|---|---:|---:|
| Upsample input RMS (mean of per-batch RMS values) | 1.68547 | 0.08631 |
| ResidualPhi convolution output RMS | 1.68497 | 0.12743 |
| ResidualPhi blended output RMS | 0.08808 | 0.05416 |
| Cosine between upsample input and convolution output | -0.99455 | -0.54378 |
| Relative RMS of conv(x) + x | 0.10439 | 1.25471 |

The original контрольные точки exhibit near-Identity cancellation in ResidualPhi. The normalized контрольные точки do not: their convolution output is only moderately anti-correlated with its input, and conv(x) + x is larger than the input RMS. Therefore, the normalized model's smaller L1 contribution is **not** explained by the old near-perfect ResidualPhi cancellation geometry. The upstream кодовая книга and повышение разрешения path are already much lower scale and much lower rank.

The ResidualPhi RMS/cosine values in the supplied JSON are arithmetic averages of per-batch metrics, not exact token-weighted global aggregates. The updated диагностический script now accumulates squared norms and dot products across all valid scalars for exact split-wide RMS/cosine/relative-error estimates. This changes aggregation precision, not the qualitative conclusion above.

### Интерпретация и следующий контролируемый эксперимент

The combined evidence gives a more precise picture:

1. Энкодер output statistics are nearly unchanged.
2. Обучаемый путь понижения разрешения не восстанавливает и не увеличивает ранг признаков после первой операции; резкое расхождение с исходным запуском появляется на второй Conv1d (длина 8).
3. The final L1 vector has эффективный ранг only 16.98 / 384.
4. The кодовая книга then has эффективный ранг 14.28 / 384 and 3,986 dead/near-zero entries, coincident with underflowed EMA counts.
5. Путь повышения разрешения дополнительно сжимает представление перед формированием итогового вклада; ResidualPhi больше не работает в прежнем режиме почти полной компенсации.

This is stronger evidence than the earlier provisional diagnosis based only on low кодовая книга perplexity. It supports the working hypothesis that the learned inter-stage normalization setup changes the residual geometry, producing a low-rank L1 distribution that is poorly served by the current 4,096-entry EMA кодовая книга with dead-code restart disabled. It does not yet isolate the causal contribution of each GroupNorm placement.

**Do not change several factors at once.** The next controlled study should separate the two independent switches already present in the реализация:

| Inter-stage GroupNorm (learned_l1_cascade_norm) | Final downsample GroupNorm (learned_l1_cascade_norm_final) | Purpose |
|---|---|---|
| false | false | Original cascade базовый вариант |
| true | false | Isolate inter-stage down/up GroupNorm |
| false | true | Isolate final L1-vector GroupNorm |
| true | true | Existing normalized EXP-2 result |

Keep the reused Stage-1 контрольная точка, data, seed, k-means calibration, optimizer, learning-rate расписание, Gaussian целевая функция and all other settings identical. First use a short pilot to inspect stage-wise rank and кодовая книга active entries, then extend only the most informative configuration. The final решение should still be based on полная валидация реконструкция and stable кодовая книга use, not rank or perplexity alone.

### Исправление отчёта диагностического скрипта

Проверка четырёх переданных JSON-файлов показала, что первая версия скрипта добавляла запись о слое понижения/повышения разрешения для каждого валидационного пакета (например, 3 392 строки для этапа понижения при 8 операциях × 424 пакетах). Вложенный объект активаций корректно накапливался по всей выборке, но повторяющиеся поля `input_rms`, `output_rms`, `rms_gain` и параметры слоя содержали значения отдельного пакета. В приведённом выше анализе операции дедуплицированы, а для расчёта общего усиления по этапам используются агрегированные по всей выборке значения `activation.rms`; усиление первой повторяющейся строки не трактуется как показатель всей выборки.

Скрипт исправлен: теперь он выводит одну строку на фактическую операцию и вычисляет `input_rms`, `output_rms` и `rms_gain` по статистике активаций всей выборки. Агрегация RMS и cosine для ResidualPhi теперь также взвешивается по всем допустимым скалярным элементам токенов, а не является невзвешенным средним метрик пакетов. Регрессионный тест проверяет дедупликацию этапов и расчёт агрегированного RMS.

Code changes:
- f6a27608c35219d318d3312ab8709fdaefba15ab — aggregate stage and ResidualPhi metrics globally.
- `ab7ecb48cdabeb7cabaef07dce74c4d4a3fb9d02` — добавлен регрессионный тест агрегации и устранения дубликатов.
- `b5b5a67735009456c84c2af6e914856868dbbcab` — исправлено ожидаемое агрегированное значение RMS в регрессионном тесте.

Последний коммит кода `b5b5a67735009456c84c2af6e914856868dbbcab` прошёл полный рабочий процесс GitHub Actions: compileall завершился успешно, все 84 теста прошли за 3.18 секунды.

