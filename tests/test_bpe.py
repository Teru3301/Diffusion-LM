from diffusion_lm.bpe import load_bpe, train_bpe


def test_bpe_train_roundtrip(tmp_path):
    texts = [
        "Привет мир это проверка токенизатора для русской языковой модели.",
        "Диффузионные модели генерируют текст параллельно и итеративно уточняют его.",
    ] * 30
    path = tmp_path / "tok.json"
    tok = train_bpe(iter(texts), vocab_size=300, save_path=path)
    loaded = load_bpe(path)
    text = "Привет мир"
    enc = loaded.encode(text)
    assert len(enc.ids) > 0
    assert loaded.decode(enc.ids) == text
    assert tok.get_vocab_size() <= 300
