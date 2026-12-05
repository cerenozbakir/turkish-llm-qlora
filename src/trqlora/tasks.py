"""Benchmarks as multiple-choice items scored by log-likelihood.

| task           | language | what it tests                       | n   | chance |
|----------------|----------|-------------------------------------|-----|--------|
| belebele_tr    | tr       | reading comprehension (FLORES text) | 900 | 25 %   |
| belebele_en    | en       | the *same* 900 questions in English | 900 | 25 %   |
| xcopa_tr       | tr       | causal commonsense                  | 500 | 50 %   |
| turkish_mmlu   | tr       | high-school exam knowledge          | 900 | 20 %   |

belebele_en is the forgetting probe: identical content to belebele_tr, so any
drop after Turkish fine-tuning is about language, not question difficulty.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

LETTERS = "ABCDE"


@dataclass(frozen=True)
class MCItem:
    id: str
    task: str
    lang: str
    context: str
    choices: list[str]  # continuations appended to `context`
    label: int


def _options(opts: list[str]) -> str:
    return "\n".join(f"{LETTERS[i]}. {o.strip()}" for i, o in enumerate(opts))


BELEBELE_TEMPLATE = {
    "en": "Passage: {p}\nQuestion: {q}\n{opts}\nAnswer:",
    "tr": "Metin: {p}\nSoru: {q}\n{opts}\nCevap:",
}


def belebele_items(rows: Iterable[dict], lang: str) -> list[MCItem]:
    tpl = BELEBELE_TEMPLATE[lang]
    items = []
    for i, r in enumerate(rows):
        opts = [r[f"mc_answer{k}"] for k in range(1, 5)]
        ctx = tpl.format(
            p=r["flores_passage"].strip(), q=r["question"].strip(), opts=_options(opts)
        )
        items.append(
            MCItem(
                id=f"belebele_{lang}-{i}",
                task=f"belebele_{lang}",
                lang=lang,
                context=ctx,
                choices=[f" {L}" for L in LETTERS[:4]],
                label=int(r["correct_answer_num"]) - 1,
            )
        )
    return items


# Same connectives as lm-evaluation-harness uses for Turkish XCOPA.
XCOPA_TR_CONNECTIVE = {"cause": "çünkü", "effect": "bu yüzden"}


def _lower_first(s: str) -> str:
    s = s.strip()
    if not s:
        return s
    first = "ı" if s[0] == "I" else "i" if s[0] == "İ" else s[0].lower()  # Turkish dotted/dotless i
    return first + s[1:]


def xcopa_tr_items(rows: Iterable[dict]) -> list[MCItem]:
    items = []
    for i, r in enumerate(rows):
        premise = r["premise"].strip().rstrip(".")
        ctx = f"{premise} {XCOPA_TR_CONNECTIVE[r['question']]}"
        items.append(
            MCItem(
                id=f"xcopa_tr-{i}",
                task="xcopa_tr",
                lang="tr",
                context=ctx,
                choices=[" " + _lower_first(r["choice1"]), " " + _lower_first(r["choice2"])],
                label=int(r["label"]),
            )
        )
    return items


def turkish_mmlu_items(rows: Iterable[dict]) -> list[MCItem]:
    items = []
    for i, r in enumerate(rows):
        choices = list(r["choices"])
        ctx = f"Soru: {r['question'].strip()}\n{_options(choices)}\nCevap:"
        items.append(
            MCItem(
                id=f"turkish_mmlu-{i}",
                task="turkish_mmlu",
                lang="tr",
                context=ctx,
                choices=[f" {L}" for L in LETTERS[: len(choices)]],
                label=int(r["answer"]),  # 0-based (checked against the data)
            )
        )
    return items


# name -> (hf dataset, config, split, builder)
TASKS: dict[str, tuple[str, str, str, Callable[[Iterable[dict]], list[MCItem]]]] = {
    "belebele_tr": ("facebook/belebele", "tur_Latn", "test", lambda r: belebele_items(r, "tr")),
    "belebele_en": ("facebook/belebele", "eng_Latn", "test", lambda r: belebele_items(r, "en")),
    "xcopa_tr": ("cambridgeltl/xcopa", "tr", "test", xcopa_tr_items),
    "turkish_mmlu": ("AYueksel/TurkishMMLU", "All", "test", turkish_mmlu_items),
}


def load_task(name: str, limit: int | None = None) -> list[MCItem]:
    from datasets import load_dataset

    repo, config, split, build = TASKS[name]
    ds = load_dataset(repo, config, split=split)
    if limit:
        ds = ds.select(range(min(limit, len(ds))))
    return build(ds)
