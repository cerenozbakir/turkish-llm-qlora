"""Run the benchmark suite and compare runs."""

from __future__ import annotations

import json
from pathlib import Path

from trqlora.scoring import predictions
from trqlora.stats import bootstrap_ci, paired_bootstrap
from trqlora.tasks import MCItem

# Which accuracy variant to report per task: letter answers -> raw, sentence answers -> normalised.
METRIC = {"belebele_tr": "correct", "belebele_en": "correct", "turkish_mmlu": "correct"}
DEFAULT_METRIC = "correct_norm"


def run_suite(scorer, tasks: dict[str, list[MCItem]], out_dir: Path, run_name: str) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    with (out_dir / f"{run_name}.predictions.jsonl").open("w", encoding="utf-8") as f:
        for name, items in tasks.items():
            preds = predictions(items, scorer.score(items))
            key = METRIC.get(name, DEFAULT_METRIC)
            acc, lo, hi = bootstrap_ci([p[key] for p in preds])
            summary[name] = {"acc": acc, "ci95": [lo, hi], "n": len(items), "metric": key}
            print(f"{run_name:>12} {name:<14} {acc:.3f}  [{lo:.3f}, {hi:.3f}]  n={len(items)}")
            for item, p in zip(items, preds, strict=True):
                f.write(json.dumps({"id": item.id, "task": name, "label": item.label, **p}) + "\n")
    (out_dir / f"{run_name}.summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def _load_preds(path: Path) -> dict[str, dict]:
    with path.open(encoding="utf-8") as f:
        return {(r := json.loads(line))["id"]: r for line in f if line.strip()}


def compare(base_path: Path, tuned_path: Path) -> dict[str, dict[str, float]]:
    """Paired comparison per task, on the items both runs share."""
    base, tuned = _load_preds(base_path), _load_preds(tuned_path)
    shared = sorted(set(base) & set(tuned))
    by_task: dict[str, list[str]] = {}
    for i in shared:
        by_task.setdefault(base[i]["task"], []).append(i)
    out = {}
    for task, ids in sorted(by_task.items()):
        key = METRIC.get(task, DEFAULT_METRIC)
        res = paired_bootstrap([base[i][key] for i in ids], [tuned[i][key] for i in ids])
        res["base"] = sum(base[i][key] for i in ids) / len(ids)
        res["tuned"] = sum(tuned[i][key] for i in ids) / len(ids)
        res["n"] = len(ids)
        out[task] = res
    return out


def format_markdown(cmp: dict[str, dict[str, float]]) -> str:
    lines = [
        "| Task | Base | Fine-tuned | Δ (95% CI) | p |",
        "|---|---|---|---|---|",
    ]
    for task, r in cmp.items():
        lines.append(
            f"| {task} | {r['base']:.1%} | {r['tuned']:.1%} | "
            f"{r['delta'] * 100:+.1f} ({r['lo'] * 100:+.1f}, {r['hi'] * 100:+.1f}) | {r['p']:.3f} |"
        )
    return "\n".join(lines)
