import pytest

from trqlora.data import IGNORE_INDEX, Pair, build_example, clean_pairs, pad_batch, split_sample


class CharTokenizer:
    """One token per character; chat template in a ChatML-like format."""

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        text = "".join(f"<{m['role']}>{m['content']}</s>" for m in messages)
        return text + ("<assistant>" if add_generation_prompt else "")

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}


def decode(ids):
    return "".join(chr(i) for i in ids)


def test_prompt_is_masked_and_answer_is_learned():
    ex = build_example(CharTokenizer(), Pair("Merhaba?", "Selam!"), max_len=100)
    learned = decode(
        [t for t, lab in zip(ex["input_ids"], ex["labels"], strict=True) if lab != IGNORE_INDEX]
    )
    assert learned == "Selam!</s>"
    assert decode(ex["input_ids"]).startswith("<user>Merhaba?</s><assistant>")
    assert len(ex["attention_mask"]) == len(ex["input_ids"])


def test_full_loss_mode_learns_everything():
    ex = build_example(CharTokenizer(), Pair("a", "bb"), max_len=100, completion_only=False)
    assert IGNORE_INDEX not in ex["labels"]


def test_truncation_that_removes_the_answer_drops_the_example():
    assert build_example(CharTokenizer(), Pair("x" * 50, "answer"), max_len=30) is None


def test_truncation_keeps_partial_answer():
    ex = build_example(CharTokenizer(), Pair("q", "a" * 100), max_len=40)
    assert len(ex["input_ids"]) == 40 and ex["labels"][-1] != IGNORE_INDEX


def test_template_mismatch_is_rejected():
    class Weird(CharTokenizer):
        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
            return ("GEN" if add_generation_prompt else "FULL") + str(len(messages))

    with pytest.raises(ValueError):
        build_example(Weird(), Pair("q", "a"), max_len=100)


def test_clean_pairs_filters_noise():
    rows = [
        {"Input": "Soru 1", "Output": "Bu yeterince uzun bir cevaptır."},
        {"Input": "soru  1", "Output": "Kopya soru, normalize edilince aynı."},  # duplicate
        {"Input": "Kısa", "Output": "Evet."},  # output too short
        {"Input": "", "Output": "Boş talimat ama uzun cevap metni."},  # empty instruction
        {"Input": "Aynı metin burada", "Output": "aynı metin burada"},  # echo
        {"Input": None, "Output": None},
    ]
    pairs = clean_pairs(rows, "Input", "Output", min_output_chars=20)
    assert pairs == [Pair("Soru 1", "Bu yeterince uzun bir cevaptır.")]


def test_split_is_deterministic_and_val_stable():
    pairs = [Pair(str(i), "x" * 30) for i in range(100)]
    tr1, val1 = split_sample(pairs, n_train=10, n_val=5, seed=1)
    tr2, val2 = split_sample(pairs, n_train=50, n_val=5, seed=1)
    assert val1 == val2 and tr1 == tr2[:10]
    assert not set(tr2) & set(val2)


def test_pad_batch_masks_padding():
    batch = pad_batch(
        [
            {"input_ids": [1, 2, 3], "attention_mask": [1, 1, 1], "labels": [-100, 2, 3]},
            {"input_ids": [4], "attention_mask": [1], "labels": [4]},
        ],
        pad_id=0,
    )
    assert batch["input_ids"][1] == [4, 0, 0]
    assert batch["attention_mask"][1] == [1, 0, 0]
    assert batch["labels"][1] == [4, IGNORE_INDEX, IGNORE_INDEX]
