# NCM tokenizer: сравнение prefix-sampling режимов

**Дата фиксации:** 2026-12-30  
**Область:** Stage 1 — Russian multiscale residual VQ-VAE tokenizer. Сравнение не относится к CDLM H-decoder, diffusion decoder или циклической части архитектуры.

## Краткий вывод

- **Лучший L12 результат среди всех зафиксированных запусков — legacy control 100k:** 94.4986% token accuracy и CE 0.246382.
- **Mixed scratch latest 100k близок к legacy:** 94.4084% и CE 0.251542; он лучше baseline legacy 85k по обеим L12 метрикам, но ещё не превосходит legacy control 100k.
- **Mixed scratch заметно лучше Uniform scratch на L12:** +2.9617 процентного пункта accuracy, а CE ниже на 0.153404 (примерно на 37.9% относительно Uniform).
- **Uniform выигрывает среднюю prefix CE** и уровни L4–L10; **Mixed выигрывает L11–L12**, особенно L12.
- Ни одна версия не достигает целевой Stage 1 точности 99% на L12.

## Область оценки

Все строки агрегированной таблицы — full validation на одном split: **3 654 sequences, 802 310 valid tokens, 1 827 batches**. Четыре новых scratch checkpoint оценены на CUDA с BF16 autocast. Исторические legacy/resume-значения взяты из более ранних записей проекта; там, где исходная запись округляла число, в таблице сохранена опубликованная точность.

Важно различать две серии:

1. **Continuation от legacy 85k:** legacy control 100k, Uniform continuation 100k и Mixed continuation 100k используют стартовый legacy checkpoint. Состояния RNG и DataLoader shuffle из исходного checkpoint не восстанавливались; одинаковый seed не превращает их в детерминированные paired runs.
2. **Независимые scratch runs:** Uniform и Mixed обучались с нуля до 100k шагов. Архитектурные поля в `u_config.json` и `m_config.json` совпадают: vocab 16k, context 256, embedding 256, 12 levels, codebook 512 на уровень, decoder 1 layer и общие quantizer settings. `metrics.jsonl` подтверждает `uniform` и `legacy_uniform_mix` (p=0.2) стратегии соответственно.

Предоставленные scratch `config.json` содержат архитектуру, но не сохраняют strategy/seed/k-means параметры. Поэтому точное совпадение seed и k-means initialization между двумя scratch runs по этим JSON не утверждается. Оба train metrics файла содержат 1 000 train windows и 106 validation events; средний logged `selected_levels` равен **6.5092** для Uniform и **8.5074** для Mixed.

## Full-validation результаты

| Checkpoint / режим | Global step | L12 accuracy | L12 CE | Mean prefix CE | Exact sequences |
|---|---:|---:|---:|---:|---:|
| Legacy baseline 85k | 85 000 | 94.3130% | 0.257500 | 4.327800 | не зафиксировано |
| Legacy control 100k | 100 000 | **94.4986%** | **0.246382** | 4.326365 | 7 / 3 654 |
| Uniform continuation 100k | 100 000 | 93.5480% | 0.290900 | 4.320400 | не зафиксировано |
| Mixed continuation 100k (80/20) | 100 000 | 94.2532% | 0.260589 | 4.327541 | 10 / 3 654 |
| Uniform scratch best | 83 000 | 91.5888% | 0.405398 | 4.249498 | 8 / 3 654 |
| Uniform scratch latest | 100 000 | 91.4467% | 0.404946 | **4.245537** | 12 / 3 654 |
| Mixed scratch best | 73 000 | 94.4131% | 0.252199 | 4.292355 | 14 / 3 654 |
| Mixed scratch latest | 100 000 | 94.4084% | 0.251542 | 4.270193 | 24 / 3 654 |

Для exact sequence counts значение «не зафиксировано» означает именно отсутствие числа в сохранённой исторической записи, а не нулевое количество совпадений.

## Графики

![L12 token accuracy](assets/ncm_prefix_sampling_l12_accuracy.svg)

![L12 cross-entropy](assets/ncm_prefix_sampling_l12_ce.svg)

![Mean prefix cross-entropy](assets/ncm_prefix_sampling_mean_prefix_ce.svg)

![Per-level token accuracy](assets/ncm_prefix_sampling_per_level_accuracy.svg)

![Exact sequence matches](assets/ncm_prefix_sampling_exact_sequences.svg)

На per-level графике исторические ряды legacy baseline/control и Uniform continuation имеют точки только на L1 и L7–L12: значения L2–L6 не были приведены в прежней сводке, поэтому они намеренно не интерполируются. Для Mixed continuation и двух новых scratch latest checkpoints доступны все уровни.

## Интерпретация per-level trade-off

Для последних scratch checkpoints:

| Level | Uniform scratch latest | Mixed scratch latest | Кто выше |
|---:|---:|---:|---|
| L1 | 4.6163% | 4.6724% | Mixed |
| L2 | 6.2244% | 6.2886% | Mixed |
| L3 | 9.0974% | 9.1101% | Mixed |
| L4 | 12.6029% | 12.2069% | Uniform |
| L5 | 17.7899% | 16.9699% | Uniform |
| L6 | 21.6086% | 20.5160% | Uniform |
| L7 | 28.3622% | 26.9305% | Uniform |
| L8 | 44.2690% | 42.9121% | Uniform |
| L9 | 52.3730% | 51.4388% | Uniform |
| L10 | 60.9203% | 60.6878% | Uniform |
| L11 | 68.5503% | 68.9681% | Mixed |
| L12 | 91.4467% | 94.4084% | Mixed |

На L12 Mixed scratch latest использует 503/512 codewords (perplexity 190.32), Uniform scratch latest — 501/512 (perplexity 178.69). Признаков полного codebook collapse по числу используемых кодов нет.

Сравнение best/latest:
- Mixed best (73k) имеет на 0.0047 pp выше L12 accuracy, чем Mixed latest (100k), но latest имеет немного меньшую CE и больше exact matches (24 против 14).
- Uniform best (83k) имеет на 0.1421 pp выше L12 accuracy, чем Uniform latest (100k), но latest немного лучше по CE и даёт 12 exact matches против 8.
- Поэтому обе версии checkpoints следует сохранить в истории; «latest» не тождественен «лучший по каждой метрике».

## Решение на текущих данных

1. **Legacy control 100k остаётся лучшим по L12 accuracy и L12 CE.**
2. **Mixed scratch 100k — наиболее сильный из двух independent scratch вариантов по финальной реконструкции** и близок к legacy control, но не превосходит его.
3. **Uniform scratch сохраняет преимущество по mean prefix CE и L4–L10**, однако цена — существенная потеря качества L12.
4. Mixed имеет 24 exact sequence matches против 12 у Uniform scratch latest, но абсолютные количества малы; это наблюдение, не доказательство статистически надёжного превосходства.
5. Следующий полезный шаг — качественно сравнить реконструкции одних и тех же 8–16 validation examples для Mixed best/latest, Uniform best/latest и legacy control. До такого просмотра архитектуру и целевую стратегию менять преждевременно.

## Ограничения benchmark

- Текущий BPE tokenizer обучался на выборке статей до окончательного article-level split; validation articles могли влиять на merges. Это unsupervised preprocessing leakage. Результаты годятся для внутреннего сравнения текущих runs, но не являются полностью leakage-free benchmark.
- Старые legacy summaries округлены и не содержат всех per-level значений; графики показывают только те точки, которые были сохранены.
- Не все старые запуски содержат exact sequence count; пропуски не трактуются как нули.
- В Git сохраняются только агрегированные метрики, CSV/JSON и графики. Checkpoints, datasets, исходные логи и пользовательские локальные файлы не добавляются.

## Машиночитаемые результаты

- [aggregate results JSON](ncm_prefix_sampling_results.json)
- [aggregate results CSV](ncm_prefix_sampling_results.csv)
- Канонический контекст проекта дополнен записью 13.17.
