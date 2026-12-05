# Turkish QLoRA 🇹🇷

**How much Turkish does a small LLM gain from a cheap QLoRA instruction-tune, and how much English does it lose?**

Fine-tune a 1.5B-parameter open model on 20k cleaned Turkish instructions on a single free Colab T4, then measure the effect with a log-likelihood benchmark suite and **paired-bootstrap confidence intervals**, so small differences are not reported as wins.

[![CI](https://github.com/cerenozbakir/turkish-llm-qlora/actions/workflows/ci.yml/badge.svg)](https://github.com/cerenozbakir/turkish-llm-qlora/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cerenozbakir/turkish-llm-qlora/blob/main/notebooks/colab_train_eval.ipynb)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

> 🚧 **Status: in progress.** Training and evaluation code is done and tested; the first training run and results are next (see [Roadmap](#roadmap)).

---

## Research questions

1. **Gain:** does QLoRA on machine-translated Turkish instructions improve Turkish reading comprehension, commonsense and exam knowledge, or mostly the *style* of answers?
2. **Forgetting:** does the English ability of the model drop? Measured on the **same** Belebele questions in English, so content is held constant and only the language changes.
3. **Is it real?** Every Δ is reported with a 95% paired-bootstrap CI and p-value.

## Setup

| | |
|---|---|
| Base model | `Qwen/Qwen2.5-1.5B-Instruct` |
| Method | QLoRA: 4-bit NF4 + double quantization, LoRA r=16, α=32 on all attention + MLP projections |
| Data | [InstrucTurca](https://huggingface.co/datasets/turkish-nlp-suite/InstrucTurca) (CC BY-SA 4.0), filtered for empty / echoed / duplicate / overlong pairs, 20k train / 500 val |
| Loss | completion-only (prompt tokens masked with −100) |
| Hardware | 1× T4 16 GB (free Colab), fp16, paged 8-bit AdamW, gradient checkpointing |

## Benchmarks

All tasks are scored zero-shot by **log-likelihood** of each answer option, so the score depends on the model's knowledge, not on whether it formats a reply correctly.

| Task | Lang | Tests | Items | Chance |
|---|---|---|---|---|
| [Belebele](https://huggingface.co/datasets/facebook/belebele) `tur_Latn` | TR | reading comprehension | 900 | 25% |
| Belebele `eng_Latn` | EN | the same 900 questions → **forgetting probe** | 900 | 25% |
| [XCOPA](https://huggingface.co/datasets/cambridgeltl/xcopa) `tr` | TR | causal commonsense | 500 | 50% |
| [TurkishMMLU](https://huggingface.co/datasets/AYueksel/TurkishMMLU) | TR | high-school exam knowledge (5 options) | 900 | 20% |

Implementation details that matter: answer options are kept whole when long contexts are truncated; sentence-style options (XCOPA) use length-normalized scores; Turkish dotted/dotless *İ/ı* casing is handled when lowercasing options.

## Results

*Coming soon: first run on Colab.*

| Task | Base | Fine-tuned | Δ (95% CI) | p |
|---|---|---|---|---|
| belebele_tr | – | – | – | – |
| belebele_en | – | – | – | – |
| xcopa_tr | – | – | – | – |
| turkish_mmlu | – | – | – | – |

## Quickstart

**Colab:** click the badge and run all cells (~1.5–2 h on a T4 including evaluation).

**Any CUDA machine:**
```bash
pip install -e ".[train]"
trqlora eval --model Qwen/Qwen2.5-1.5B-Instruct --name base
trqlora train configs/qwen2.5-1.5b.yaml
trqlora eval --model Qwen/Qwen2.5-1.5B-Instruct --adapter outputs/qwen2.5-1.5b-tr/adapter --name tuned
trqlora compare results/base.predictions.jsonl results/tuned.predictions.jsonl
```

## Project structure

```
src/trqlora/
  config.py    typed YAML config (rejects unknown keys, so typos fail loudly)
  data.py      cleaning, deterministic splits, chat-template tokenization with prompt masking
  train.py     4-bit QLoRA with plain transformers + peft (no TRL), custom collator
  tasks.py     Belebele / XCOPA / TurkishMMLU as multiple-choice items
  scoring.py   batched log-likelihood scorer
  stats.py     bootstrap CIs and paired bootstrap test
  evaluate.py  run suite, per-item predictions, paired comparison → markdown table
configs/       experiment configs
notebooks/     Colab train + eval
tests/         19 tests (masking, truncation, task builders, metrics, scorer alignment)
```

## Roadmap

- [x] Data cleaning + completion-only tokenization
- [x] QLoRA training pipeline for a T4
- [x] Log-likelihood benchmark suite (TR + EN forgetting probe) with paired bootstrap
- [x] Tests + CI
- [ ] First run: Qwen2.5-1.5B, 20k examples → results table + loss curve
- [ ] Ablation: 5k / 10k / 20k examples (does more translated data keep helping?)
- [ ] Ablation: completion-only vs. full-sequence loss
- [ ] Generative eval: LLM-judged answer quality on held-out Turkish prompts
- [ ] Publish the adapter on the Hugging Face Hub with a model card

## License

Code: MIT. The training data (InstrucTurca) is CC BY-SA 4.0; an adapter trained on it should be released under compatible terms.
