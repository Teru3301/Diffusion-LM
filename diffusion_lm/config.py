"""Конфигурация этапа 1: multiscale RVQ-токенизатор."""
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path

import yaml


@dataclass
class DataConfig:
    source: str = "wikipedia"          # wikipedia | local | synthetic
    wiki_config: str = "20231101.ru"
    local_txt: str = ""
    tokenizer_path: str = "data/tokenizer_ru.json"
    seq_len: int = 256


@dataclass
class ModelConfig:
    vocab_size: int = 16384
    d_model: int = 384
    n_heads: int = 6
    encoder_layers: int = 6
    decoder_layers: int = 6
    levels: list[int] = field(default_factory=lambda: [16, 32, 64, 256])
    num_codes: int = 1024
    dropout: float = 0.0


@dataclass
class RVQConfig:
    decay: float = 0.99
    commit_beta: float = 0.25
    restart_every: int = 500
    restart_threshold: float = 1.0


@dataclass
class TrainConfig:
    batch_size: int = 16
    grad_accum: int = 2
    lr: float = 3e-4
    weight_decay: float = 0.01
    warmup_steps: int = 1000
    max_steps: int = 100_000
    bf16: bool = True
    log_every: int = 50
    eval_every: int = 1000
    save_every: int = 5000
    out_dir: str = "checkpoints/stage1"
    seed: int = 42
    num_workers: int = 0


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    rvq: RVQConfig = field(default_factory=RVQConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Config":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        return cls(**{
            f.name: _build(f.type, raw.get(f.name, {}))
            for f in fields(cls)
        })


def _build(dc, raw: dict):
    if is_dataclass(dc) and isinstance(raw, dict):
        known = {f.name for f in fields(dc)}
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"Неизвестные поля конфига {dc.__name__}: {sorted(unknown)}")
        return dc(**raw)
    return raw
