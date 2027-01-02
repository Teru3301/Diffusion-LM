# SEM v3 — промежуточная оценка best-quality

Дата: 2027-01-02  
Ветка: `dev/semantic-embedding-merger`  
Код, на котором выполнена оценка: `a49e4706fdac9fcebad06335af8eee6da778255f`  
Чекпоинт: `runs/sem-128-contextual-teacher-v3/checkpoints/best-quality.pt` (SEM step 2000)  
Teacher: `runs/sem-teacher-256-v2/checkpoints/best.pt` (trained_step 7500)  
Validation: 3,372 pairs из 825 articles; train set содержит 62,985 pairs из 15,804 articles.  
Запуск: полный eval (`--eval-only --eval-batches 0`), CUDA, BF16.

## Основные результаты

| Метрика | Значение |
|---|---:|
| Semantic cosine | 0.488277 |
| Coverage similarity | 0.295034 |
| Input mean cosine baseline | 0.208676 |
| Commitment loss | 1.906538 |
| Pair Recall@1 / @5 / @10 | 0.504% / 2.788% / 4.597% |
| Article Recall@1 / @5 / @10 | 1.987% / 8.274% / 12.960% |
| Input pair Recall@1 / @5 / @10 | 0.059% / 0.237% / 0.415% |
| Input article Recall@1 / @5 / @10 | 0.979% / 3.410% / 4.656% |
| Global contrastive loss | 7.992117 |
| Article contrastive loss | 6.099877 |
| Input article contrastive loss | 6.217374 |

SEM заметно лучше необработанного input baseline по retrieval, но абсолютный pair retrieval пока низкий: Recall@1 около 0.5%, Recall@10 около 4.6%. Article-level retrieval выше pair-level, но это более мягкая проверка (поиск любого примера того же документа), а не точное восстановление пары.

## Slot compression и коллапс

| Диагностика | SEM output | Исходные 256 Fourier slots |
|---|---:|---:|
| Teacher → memory nearest cosine | 0.294957 | 0.252750 |
| Memory → teacher nearest cosine | 0.300293 | 0.246710 |
| Mean pairwise slot cosine | 0.457702 | 0.020511 |
| PQ codebook perplexity (mean) | 6.688296 | 163.399109 |
| PQ codebook utilization (mean) | 14.014% | 99.316% |

Дополнительные показатели SEM output:
- Assignment entropy normalized per example: **0.494960**.
- Effective slot count per example: **12.435 из 128**.
- Dead-slot fraction per example: **78.531%**.
- Dataset-global effective count: **82.857**; dataset-global dead fraction: **0%**.

**Главный сигнал этого eval — выраженный коллапс слотов и PQ-кодов.** В среднем на один пример приходится около 12.4 эффективных слотов; почти 78.5% слотов не получают назначений в рамках отдельного примера. Глобальная агрегация скрывает это: если объединить назначения разных примеров, почти каждый слот выглядит использованным. Поэтому для диагностики коллапса следует смотреть на per-example метрики, а не на `val_slot_global_*`.

PQ utilization падает примерно с 99.3% на исходных Fourier slots до 14.0% на SEM output; perplexity — с 163.4 до 6.69. Это указывает, что SEM выдаёт представления, которые используют замороженный PQ codebook гораздо более узко, чем исходный encoder. Высокое nearest-neighbor coverage само по себе этого не опровергает: оно не измеряет разнообразие слотов и не доказывает сохранение текста.

## Баланс двух половин

- First-half coverage cosine: **0.295427**.
- Second-half coverage cosine: **0.294236**.
- Разница: около **0.00119**.

По этому диагностическому показателю заметного перекоса к первой или второй половине нет.

## Интерпретация и ограничения

1. SEM учится retrieval-представлению: retrieval метрики выше input baseline, semantic cosine — 0.4883.
2. Одновременно узкое использование выходных PQ-кодов, высокая попарная схожесть слотов (0.4577 против 0.0205 у источника) и низкий per-example effective slot count показывают, что bottleneck сильно схлопывает разнообразие.
3. Coverage — nearest-neighbor similarity, а не позиционное восстановление токенов. Эти результаты **не являются** доказательством качественного сжатия текста 256→128.
4. Следующий критерий качества должен проверять именно реконструкцию: заморозить SEM и обучить отдельный text readout, который восстанавливает 256 исходных токенов из 128 выходных слотов; оценивать validation token cross-entropy/perplexity (и, при необходимости, отдельно первую и вторую половины).
5. Чекпоинты и существующие runs не перезаписывались. Этот файл фиксирует только оценку; новых GPU training runs в рамках фиксации не выполнялось.

## Команда воспроизведения

```bash
python scripts/train_sem.py \
  --tokenizer-checkpoint runs/fourier-channels/stage2/checkpoints/best.pt \
  --teacher-checkpoint runs/sem-teacher-256-v2/checkpoints/best.pt \
  --tokenizer-dir data/ncm-wikipedia-ru-128 \
  --data-dir data/merge-sentences-128 \
  --eval-only \
  --checkpoint runs/sem-128-contextual-teacher-v3/checkpoints/best-quality.pt \
  --eval-batches 0 \
  --device cuda --amp bf16
```

## Полный JSON оценки

```json
{
  "event": "sem_v2_evaluation",
  "checkpoint": "runs/sem-128-contextual-teacher-v3/checkpoints/best-quality.pt",
  "device": "cuda",
  "amp_bf16": true,
  "metrics": {
    "val_loss": 4.214537925602844,
    "val_semantic_cosine": 0.48827689769429244,
    "val_coverage_similarity": 0.29503366418297744,
    "val_input_mean_cosine": 0.20867564120856893,
    "val_commitment_loss": 1.9065382424057025,
    "val_retrieval_recall@1": 0.005041518248617649,
    "val_article_retrieval_recall@1": 0.01986951380968094,
    "val_input_retrieval_recall@1": 0.000593119824770838,
    "val_input_article_retrieval_recall@1": 0.00978647731244564,
    "val_retrieval_recall@5": 0.027876630425453186,
    "val_article_retrieval_recall@5": 0.08274020999670029,
    "val_input_retrieval_recall@5": 0.002372479299083352,
    "val_input_article_retrieval_recall@5": 0.03410438820719719,
    "val_retrieval_recall@10": 0.04596678540110588,
    "val_article_retrieval_recall@10": 0.12959668040275574,
    "val_input_retrieval_recall@10": 0.004151838831603527,
    "val_input_article_retrieval_recall@10": 0.046559903770685196,
    "val_global_contrastive_loss": 7.992117404937744,
    "val_article_contrastive_loss": 6.09987735748291,
    "val_input_article_contrastive_loss": 6.217374324798584,
    "validation_articles": 825,
    "val_slot_teacher_to_memory_cosine": 0.294956773519516,
    "val_slot_first_half_coverage_cosine": 0.2954261600971222,
    "val_slot_second_half_coverage_cosine": 0.2942356765270233,
    "val_slot_memory_to_teacher_cosine": 0.30029281973838806,
    "val_slot_mean_pairwise_cosine": 0.45770198106765747,
    "val_slot_source_teacher_to_memory_cosine": 0.2527502477169037,
    "val_slot_source_memory_to_teacher_cosine": 0.24671044945716858,
    "val_slot_source_mean_pairwise_cosine": 0.020511338487267494,
    "val_slot_global_effective_count": 82.85707092285156,
    "val_slot_global_dead_fraction": 0.0,
    "val_slot_assignment_entropy_normalized_per_example": 0.49496036767959595,
    "val_slot_effective_count_per_example": 12.43503475189209,
    "val_slot_dead_fraction_per_example": 0.7853115200996399,
    "val_pq_codebook_perplexity_mean": 6.688295841217041,
    "val_pq_codebook_utilization_mean": 0.14013671875,
    "val_source_pq_codebook_perplexity_mean": 163.39910888671875,
    "val_source_pq_codebook_utilization_mean": 0.9931640625,
    "val_retrieval_accuracy": 0.005041518248617649,
    "validation_pairs": 3372
  }
}
```
