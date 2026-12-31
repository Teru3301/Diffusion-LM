from scripts.evaluate_ncm_articles import chunk_token_ids, score_text


def test_article_chunking_preserves_token_order_without_extra_boundaries():
    tokens = list(range(1, 302))
    chunks = chunk_token_ids(tokens, context_length=128)

    assert [len(chunk) for chunk in chunks] == [128, 128, 45]
    assert [token for chunk in chunks for token in chunk] == tokens
    assert chunks[0][0] == 1
    assert chunks[-1][-1] == 301


def test_article_level_text_metrics_compare_whole_text():
    exact = score_text("Пример целого текста.", "Пример целого текста.")
    changed = score_text("Пример целого текста.", "Пример нового текста.")

    assert exact["cer"] == 0.0
    assert exact["wer"] == 0.0
    assert exact["exact"] == 1
    assert changed["char_edits"] > 0
    assert changed["word_edits"] > 0
