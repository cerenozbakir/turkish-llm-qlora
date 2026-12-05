"""QLoRA training: 4-bit NF4 base model + LoRA adapters, trained with the HF Trainer.

Kept deliberately close to the plain transformers/peft APIs (no TRL) so every
step is visible: quantization config, k-bit preparation, adapter config,
completion-only labels, and a custom collator.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from trqlora.config import Config
from trqlora.data import build_example, clean_pairs, pad_batch, split_sample


def load_pairs(cfg: Config):
    from datasets import load_dataset

    d = cfg.data
    # Stream a generous prefix instead of downloading all 2.5M rows.
    want = (d.n_train + d.n_val) * 3
    stream = load_dataset(d.dataset, split="train", streaming=True)
    rows = (row for _, row in zip(range(want), stream, strict=False))
    pairs = clean_pairs(rows, d.input_field, d.output_field, d.min_output_chars)
    return split_sample(pairs, d.n_train, d.n_val, d.seed)


def tokenize_all(tokenizer, pairs, cfg: Config) -> list[dict]:
    feats = [
        build_example(tokenizer, p, cfg.data.max_seq_len, cfg.train.completion_only_loss)
        for p in pairs
    ]
    return [f for f in feats if f is not None]


class Collator:
    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, features):
        import torch

        batch = pad_batch(features, self.pad_id)
        return {k: torch.tensor(v) for k, v in batch.items()}


def train(cfg: Config) -> Path:
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        Trainer,
        TrainingArguments,
    )

    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if bf16 else torch.float16  # T4 has no bf16

    tok = AutoTokenizer.from_pretrained(cfg.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        cfg.model,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        ),
        device_map="auto",
        torch_dtype=compute_dtype,
    )
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(
        model,
        LoraConfig(
            r=cfg.lora.r,
            lora_alpha=cfg.lora.alpha,
            lora_dropout=cfg.lora.dropout,
            target_modules=cfg.lora.target_modules,
            task_type="CAUSAL_LM",
        ),
    )
    model.print_trainable_parameters()

    train_pairs, val_pairs = load_pairs(cfg)
    train_ds, val_ds = tokenize_all(tok, train_pairs, cfg), tokenize_all(tok, val_pairs, cfg)
    print(f"train examples: {len(train_ds)}  val examples: {len(val_ds)}")

    t = cfg.train
    args = TrainingArguments(
        output_dir=str(out),
        num_train_epochs=t.epochs,
        learning_rate=t.lr,
        per_device_train_batch_size=t.batch_size,
        per_device_eval_batch_size=t.batch_size,
        gradient_accumulation_steps=t.grad_accum,
        warmup_ratio=t.warmup_ratio,
        weight_decay=t.weight_decay,
        lr_scheduler_type="cosine",
        logging_steps=t.logging_steps,
        eval_strategy="steps",
        eval_steps=t.eval_steps,
        save_steps=t.save_steps,
        save_total_limit=2,
        bf16=bf16,
        fp16=not bf16,
        optim="paged_adamw_8bit",
        gradient_checkpointing=True,
        group_by_length=True,  # fewer pad tokens -> faster on a T4
        report_to="none",
        remove_unused_columns=False,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=Collator(tok.pad_token_id),
    )
    start = time.time()
    trainer.train()
    adapter_dir = out / "adapter"
    model.save_pretrained(adapter_dir)
    tok.save_pretrained(adapter_dir)

    summary = {
        "model": cfg.model,
        "train_examples": len(train_ds),
        "minutes": round((time.time() - start) / 60, 1),
        "final_eval_loss": trainer.evaluate().get("eval_loss"),
        "log_history": trainer.state.log_history,
    }
    (out / "train_summary.json").write_text(json.dumps(summary, indent=2))
    return adapter_dir
