from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path

import yaml


@dataclass
class DataConfig:
    dataset: str = "turkish-nlp-suite/InstrucTurca"
    input_field: str = "Input"
    output_field: str = "Output"
    n_train: int = 20000
    n_val: int = 500
    max_seq_len: int = 1024
    min_output_chars: int = 20
    seed: int = 42


@dataclass
class LoraConfig:
    r: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: list[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"]
    )


@dataclass
class TrainConfig:
    epochs: float = 1
    lr: float = 2e-4
    batch_size: int = 4
    grad_accum: int = 4
    warmup_ratio: float = 0.03
    weight_decay: float = 0.0
    logging_steps: int = 20
    eval_steps: int = 200
    save_steps: int = 200
    completion_only_loss: bool = True


@dataclass
class Config:
    model: str
    output_dir: str
    data: DataConfig = field(default_factory=DataConfig)
    lora: LoraConfig = field(default_factory=LoraConfig)
    train: TrainConfig = field(default_factory=TrainConfig)


def _build(cls, raw: dict | None):
    raw = raw or {}
    known = {f.name for f in fields(cls)}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"Unknown {cls.__name__} keys: {sorted(unknown)}")
    return cls(**raw)


def load_config(path: str | Path) -> Config:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return Config(
        model=raw["model"],
        output_dir=raw["output_dir"],
        data=_build(DataConfig, raw.get("data")),
        lora=_build(LoraConfig, raw.get("lora")),
        train=_build(TrainConfig, raw.get("train")),
    )
