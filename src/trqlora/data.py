"""Instruction data: cleaning, sampling and tokenization with prompt masking.

Everything here works on plain Python objects and a duck-typed tokenizer, so it
is unit-tested without downloading a model.
"""

from __future__ import annotations

import random
import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

IGNORE_INDEX = -100  # labels with this value do not contribute to the loss

_WS = re.compile(r"\s+")


class ChatTokenizer(Protocol):
    def apply_chat_template(
        self, messages, tokenize: bool = ..., add_generation_prompt: bool = ...
    ): ...

    def __call__(self, text: str, add_special_tokens: bool = ...) -> dict: ...


@dataclass(frozen=True)
class Pair:
    instruction: str
    output: str


def _norm_key(text: str) -> str:
    return _WS.sub(" ", unicodedata.normalize("NFKC", text).casefold()).strip()


def clean_pairs(
    rows: Iterable[dict],
    input_field: str,
    output_field: str,
    min_output_chars: int = 20,
    max_chars: int = 6000,
) -> list[Pair]:
    """Drop empty, too-short, too-long, echoed and duplicate examples.

    Machine-translated instruction sets (like InstrucTurca) contain a fair amount
    of such noise; a cheap filter pass measurably helps small models.
    """
    seen: set[str] = set()
    out = []
    for row in rows:
        ins = (row.get(input_field) or "").strip()
        res = (row.get(output_field) or "").strip()
        if not ins or len(res) < min_output_chars:
            continue
        if len(ins) + len(res) > max_chars:
            continue
        key = _norm_key(ins)
        if key == _norm_key(res) or key in seen:
            continue
        seen.add(key)
        out.append(Pair(ins, res))
    return out


def split_sample(
    pairs: list[Pair], n_train: int, n_val: int, seed: int = 42
) -> tuple[list[Pair], list[Pair]]:
    """Shuffle once, take validation first so it never changes when n_train grows."""
    pool = list(pairs)
    random.Random(seed).shuffle(pool)
    if n_val + 1 > len(pool):
        raise ValueError(f"Need more than {n_val} examples, got {len(pool)}")
    val = pool[:n_val]
    train = pool[n_val : n_val + n_train]
    return train, val


def build_example(
    tokenizer: ChatTokenizer,
    pair: Pair,
    max_len: int,
    completion_only: bool = True,
    system: str | None = None,
) -> dict[str, list[int]] | None:
    """Tokenize one example in the model's chat format.

    With ``completion_only`` the prompt tokens get label -100, so the model is
    trained to produce answers, not to reproduce instructions. Returns None when
    truncation would leave no answer tokens to learn from.
    """
    prompt_msgs = ([{"role": "system", "content": system}] if system else []) + [
        {"role": "user", "content": pair.instruction}
    ]
    full_msgs = prompt_msgs + [{"role": "assistant", "content": pair.output}]

    prompt_text = tokenizer.apply_chat_template(
        prompt_msgs, tokenize=False, add_generation_prompt=True
    )
    full_text = tokenizer.apply_chat_template(full_msgs, tokenize=False)
    if not full_text.startswith(prompt_text):
        # Some templates render the generation prompt differently; masking by
        # token count would then be wrong, so refuse instead of training on garbage.
        raise ValueError("Chat template prompt is not a prefix of the full conversation")

    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(full_text[len(prompt_text) :], add_special_tokens=False)["input_ids"]
    input_ids = (prompt_ids + answer_ids)[:max_len]
    n_prompt = min(len(prompt_ids), len(input_ids))
    if n_prompt >= len(input_ids):
        return None

    labels = list(input_ids)
    if completion_only:
        labels[:n_prompt] = [IGNORE_INDEX] * n_prompt
    return {"input_ids": input_ids, "attention_mask": [1] * len(input_ids), "labels": labels}


def pad_batch(features: list[dict[str, list[int]]], pad_id: int) -> dict[str, list[list[int]]]:
    """Right-pad a batch. Labels are padded with IGNORE_INDEX so padding is never learned."""
    width = max(len(f["input_ids"]) for f in features)
    batch: dict[str, list[list[int]]] = {"input_ids": [], "attention_mask": [], "labels": []}
    for f in features:
        gap = width - len(f["input_ids"])
        batch["input_ids"].append(f["input_ids"] + [pad_id] * gap)
        batch["attention_mask"].append(f["attention_mask"] + [0] * gap)
        batch["labels"].append(f["labels"] + [IGNORE_INDEX] * gap)
    return batch
