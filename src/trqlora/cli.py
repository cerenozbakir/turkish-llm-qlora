"""Command line interface.

trqlora train   configs/qwen2.5-1.5b.yaml
trqlora eval    --model Qwen/Qwen2.5-1.5B-Instruct --name base
trqlora eval    --model Qwen/Qwen2.5-1.5B-Instruct --name tuned --adapter ADAPTER_DIR
trqlora compare results/base.predictions.jsonl results/tuned.predictions.jsonl
trqlora chat    --model Qwen/Qwen2.5-1.5B-Instruct --adapter outputs/.../adapter
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from trqlora.tasks import TASKS


def cmd_train(a):
    from trqlora.config import load_config
    from trqlora.train import train

    print("adapter saved to", train(load_config(a.config)))


def cmd_eval(a):
    from trqlora.evaluate import run_suite
    from trqlora.scoring import LoglikScorer
    from trqlora.tasks import load_task

    scorer = LoglikScorer.from_pretrained(a.model, a.adapter, batch_size=a.batch_size)
    tasks = {t: load_task(t, a.limit) for t in a.tasks}
    run_suite(scorer, tasks, Path(a.out), a.name)


def cmd_compare(a):
    from trqlora.evaluate import compare, format_markdown

    cmp = compare(Path(a.base), Path(a.tuned))
    print(format_markdown(cmp))
    Path(a.out).write_text(json.dumps(cmp, indent=2))


def cmd_chat(a):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, torch_dtype=torch.float16, device_map="auto"
    )
    if a.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, a.adapter)
    for prompt in a.prompts:
        text = tok.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
        )
        ids = tok(text, return_tensors="pt").to(model.device)
        out = model.generate(**ids, max_new_tokens=256, do_sample=False)
        reply = tok.decode(out[0, ids["input_ids"].shape[1] :], skip_special_tokens=True)
        print(f"### {prompt}\n{reply}\n")


def main(argv=None):
    p = argparse.ArgumentParser(prog="trqlora")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("train")
    s.add_argument("config")
    s.set_defaults(fn=cmd_train)

    s = sub.add_parser("eval")
    s.add_argument("--model", required=True)
    s.add_argument("--adapter")
    s.add_argument("--name", required=True)
    s.add_argument("--tasks", nargs="+", default=list(TASKS), choices=list(TASKS))
    s.add_argument("--limit", type=int, help="items per task, for quick runs")
    s.add_argument("--batch-size", type=int, default=8)
    s.add_argument("--out", default="results")
    s.set_defaults(fn=cmd_eval)

    s = sub.add_parser("compare")
    s.add_argument("base")
    s.add_argument("tuned")
    s.add_argument("--out", default="results/comparison.json")
    s.set_defaults(fn=cmd_compare)

    s = sub.add_parser("chat")
    s.add_argument("--model", required=True)
    s.add_argument("--adapter")
    s.add_argument("prompts", nargs="+")
    s.set_defaults(fn=cmd_chat)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
