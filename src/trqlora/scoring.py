"""Log-likelihood scoring of multiple-choice continuations.

For each item and choice we compute  log P(choice | context)  summed over the
choice tokens, and predict the argmax. ``acc_norm`` divides by the choice's
character length so long answers are not penalised for having more tokens
(same convention as lm-evaluation-harness).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from trqlora.tasks import MCItem


@dataclass
class Request:
    item_idx: int
    choice_idx: int
    input_ids: list[int]
    span: tuple[int, int]  # positions in input_ids whose tokens belong to the continuation


def make_request(
    context_ids: Sequence[int], cont_ids: Sequence[int], max_len: int
) -> tuple[list[int], tuple[int, int]]:
    """Concatenate and left-truncate so the continuation is always kept whole."""
    if not cont_ids:
        raise ValueError("empty continuation")
    if len(cont_ids) >= max_len:
        raise ValueError("continuation longer than the context window")
    ids = list(context_ids) + list(cont_ids)
    if len(ids) > max_len:
        ids = ids[-max_len:]
    start = len(ids) - len(cont_ids)
    return ids, (start, len(ids))


def predictions(
    items: list[MCItem], loglik: list[list[float]]
) -> list[dict[str, int | bool | list[float]]]:
    """Turn per-choice log-likelihoods into per-item predictions (raw and length-normalised)."""
    out = []
    for item, scores in zip(items, loglik, strict=True):
        norm = [s / max(1, len(c)) for s, c in zip(scores, item.choices, strict=True)]
        pred = max(range(len(scores)), key=scores.__getitem__)
        pred_norm = max(range(len(norm)), key=norm.__getitem__)
        out.append(
            {
                "pred": pred,
                "pred_norm": pred_norm,
                "correct": pred == item.label,
                "correct_norm": pred_norm == item.label,
                "loglik": scores,
            }
        )
    return out


class LoglikScorer:
    """Batched scorer for a causal LM (optionally with a LoRA adapter)."""

    def __init__(self, model, tokenizer, max_len: int = 2048, batch_size: int = 8):
        self.model = model
        self.tok = tokenizer
        self.max_len = max_len
        self.batch_size = batch_size

    @classmethod
    def from_pretrained(cls, model_name: str, adapter: str | None = None, **kw) -> LoglikScorer:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(adapter or model_name)
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=dtype, device_map="auto"
        )
        if adapter:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, adapter)
        model.eval()
        return cls(model, tok, **kw)

    def _requests(self, items: list[MCItem]) -> list[Request]:
        reqs = []
        for i, item in enumerate(items):
            ctx = self.tok(item.context, add_special_tokens=True)["input_ids"]
            for j, choice in enumerate(item.choices):
                cont = self.tok(choice, add_special_tokens=False)["input_ids"]
                ids, span = make_request(ctx, cont, self.max_len)
                reqs.append(Request(i, j, ids, span))
        return reqs

    def score(self, items: list[MCItem]) -> list[list[float]]:
        import torch

        reqs = self._requests(items)
        # Longest first: stable memory use and less padding per batch.
        order = sorted(range(len(reqs)), key=lambda k: -len(reqs[k].input_ids))
        result = [[0.0] * len(it.choices) for it in items]
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else 0
        device = next(self.model.parameters()).device
        for b in range(0, len(order), self.batch_size):
            batch = [reqs[k] for k in order[b : b + self.batch_size]]
            width = max(len(r.input_ids) for r in batch)
            ids = torch.full((len(batch), width), pad, dtype=torch.long)
            mask = torch.zeros_like(ids)
            for row, r in enumerate(batch):
                ids[row, : len(r.input_ids)] = torch.tensor(r.input_ids)
                mask[row, : len(r.input_ids)] = 1
            with torch.no_grad():
                logits = self.model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits
            logprobs = torch.log_softmax(logits.float(), dim=-1)
            for row, r in enumerate(batch):
                s, e = r.span
                # token at position t is predicted by logits at position t-1
                targets = ids[row, s:e].to(device)
                lp = logprobs[row, s - 1 : e - 1].gather(-1, targets[:, None]).sum()
                result[r.item_idx][r.choice_idx] = float(lp)
        return result
