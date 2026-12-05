import json

import pytest

from trqlora.config import load_config
from trqlora.evaluate import compare, format_markdown
from trqlora.scoring import make_request, predictions
from trqlora.stats import bootstrap_ci, paired_bootstrap
from trqlora.tasks import MCItem, belebele_items, turkish_mmlu_items, xcopa_tr_items

BELEBELE_ROW = {
    "flores_passage": "Metin burada.",
    "question": "Hangisi doğru?",
    "mc_answer1": "bir",
    "mc_answer2": "iki",
    "mc_answer3": "üç",
    "mc_answer4": "dört",
    "correct_answer_num": "2",
}


def test_belebele_item():
    (item,) = belebele_items([BELEBELE_ROW], "tr")
    assert item.label == 1  # 1-based in the data
    assert item.choices == [" A", " B", " C", " D"]
    assert item.context.endswith("D. dört\nCevap:")


def test_xcopa_uses_turkish_connectives_and_casing():
    rows = [
        {
            "premise": "Ürün paketlenmişti.",
            "choice1": "Kırılgandı.",
            "choice2": "Işıklıydı.",
            "question": "cause",
            "label": "0",
        },
        {
            "premise": "Yağmur yağdı.",
            "choice1": "İslandım.",
            "choice2": "Kurudum.",
            "question": "effect",
            "label": "0",
        },
    ]
    a, b = xcopa_tr_items(rows)
    assert a.context == "Ürün paketlenmişti çünkü"
    assert a.choices == [" kırılgandı.", " ışıklıydı."]  # dotless ı, not "i"
    assert b.context.endswith("bu yüzden") and b.choices[0] == " islandım."


def test_turkish_mmlu_five_choices_zero_based():
    (item,) = turkish_mmlu_items([{"question": "S?", "choices": list("abcde"), "answer": 4}])
    assert item.choices[-1] == " E" and item.label == 4


def test_make_request_keeps_continuation_and_left_truncates():
    ids, span = make_request(list(range(10)), [100, 101], max_len=6)
    assert ids == [6, 7, 8, 9, 100, 101] and span == (4, 6)
    with pytest.raises(ValueError):
        make_request([1], [], max_len=5)


def test_predictions_raw_vs_length_normalised():
    item = MCItem("x", "t", "tr", "ctx", [" a", " much longer answer"], label=1)
    (p,) = predictions([item], [[-3.0, -6.0]])
    assert p["pred"] == 0 and not p["correct"]
    assert p["pred_norm"] == 1 and p["correct_norm"]  # -3/2 < -6/19


def test_bootstrap_ci_contains_mean():
    acc, lo, hi = bootstrap_ci([True] * 60 + [False] * 40)
    assert acc == pytest.approx(0.6) and lo < 0.6 < hi and hi - lo < 0.25


def test_paired_bootstrap_detects_clear_gain_and_no_change():
    base = [False] * 50 + [True] * 50
    gain = paired_bootstrap(base, [True] * 100)
    assert gain["delta"] == pytest.approx(0.5) and gain["p"] < 0.01 and gain["lo"] > 0
    same = paired_bootstrap(base, base)
    assert same["delta"] == 0 and same["p"] == 1.0


def _write(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")


def test_compare_pairs_items_by_id(tmp_path):
    base = [{"id": f"q{i}", "task": "belebele_tr", "correct": i < 5} for i in range(10)]
    tuned = [{"id": f"q{i}", "task": "belebele_tr", "correct": i < 8} for i in range(10)]
    _write(tmp_path / "b.jsonl", base)
    _write(tmp_path / "t.jsonl", tuned)
    res = compare(tmp_path / "b.jsonl", tmp_path / "t.jsonl")["belebele_tr"]
    assert res["base"] == 0.5 and res["tuned"] == 0.8 and res["n"] == 10
    assert "| belebele_tr | 50.0% | 80.0% | +30.0" in format_markdown({"belebele_tr": res})


def test_shipped_config_loads():
    cfg = load_config("configs/qwen2.5-1.5b.yaml")
    assert cfg.train.grad_accum * cfg.train.batch_size == 16
    assert "down_proj" in cfg.lora.target_modules


def test_config_rejects_typos(tmp_path):
    (tmp_path / "c.yaml").write_text("model: m\noutput_dir: o\ntrain:\n  learning_rate: 1\n")
    with pytest.raises(ValueError, match="learning_rate"):
        load_config(tmp_path / "c.yaml")
