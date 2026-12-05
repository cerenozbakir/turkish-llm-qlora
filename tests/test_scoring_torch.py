"""Checks the logit/target alignment of LoglikScorer with a model whose behaviour is known.

Skipped when torch is not installed (CI installs only the light dependencies).
"""

import pytest

from trqlora.scoring import LoglikScorer
from trqlora.tasks import MCItem

torch = pytest.importorskip("torch")

VOCAB = 50


class CountingModel(torch.nn.Module):
    """Always predicts next token = current token + 1, with near-certainty."""

    def __init__(self):
        super().__init__()
        self.dummy = torch.nn.Parameter(torch.zeros(1))

    def forward(self, input_ids, attention_mask=None):
        nxt = (input_ids + 1) % VOCAB
        logits = torch.full((*input_ids.shape, VOCAB), -20.0)
        logits.scatter_(-1, nxt[..., None], 20.0)
        return type("Out", (), {"logits": logits})()


class DigitTokenizer:
    """'1 2 3' -> [1, 2, 3]."""

    pad_token_id = 0

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [int(t) for t in text.split()]}


def test_scorer_aligns_targets_with_previous_position():
    scorer = LoglikScorer(CountingModel(), DigitTokenizer(), max_len=16, batch_size=2)
    items = [
        # after "1 2 3" the model expects 4 5; " 4 5" must win, " 5 6" must lose
        MCItem("a", "t", "tr", "1 2 3", [" 5 6", " 4 5"], label=1),
        # different lengths in one batch exercise padding
        MCItem("b", "t", "tr", "7", [" 8", " 9", " 3"], label=0),
    ]
    scores = scorer.score(items)
    assert scores[0][1] == pytest.approx(0.0, abs=1e-6)
    assert scores[0][0] < -30
    assert max(range(3), key=scores[1].__getitem__) == 0
