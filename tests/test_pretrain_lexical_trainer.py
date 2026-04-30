"""Tests for lexical-anchor Trainer integration."""

from types import SimpleNamespace

import pytest

from bilingual_embeddings.lexicon import LexiconEntry
from bilingual_embeddings.pretrain.lexical_trainer import (
    combine_mlm_and_lexical_loss,
    make_lexical_mlm_trainer_class,
)
from bilingual_embeddings.pretrain.losses import build_lexical_anchor_pairs


class ToyTokenizer:
    unk_token_id = 0

    def __init__(self):
        self.vocab = {
            "[UNK]": 0,
            "घर": 1,
            "house": 2,
        }

    def convert_tokens_to_ids(self, token):
        return self.vocab.get(token, self.unk_token_id)


class ToyTrainerBase:
    def __init__(self, base_loss):
        self.base_loss = base_loss

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        outputs = {"logits": inputs.get("input_ids")}
        return (self.base_loss, outputs) if return_outputs else self.base_loss


class ToyModel:
    def __init__(self, weight):
        self._embeddings = SimpleNamespace(weight=weight)

    def get_input_embeddings(self):
        return self._embeddings


def test_combine_mlm_and_lexical_loss_adds_weighted_anchor_loss():
    torch = pytest.importorskip("torch")
    entries = [LexiconEntry("घर", "house", 1.0, "hin", "eng", "seed")]
    pairs = build_lexical_anchor_pairs(entries, ToyTokenizer())
    embeddings = torch.tensor(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    base_loss = torch.tensor(2.0)

    loss = combine_mlm_and_lexical_loss(
        base_loss,
        embeddings,
        pairs,
        lexical_loss_weight=0.5,
        lexical_loss_type="mse",
    )

    assert float(loss) == pytest.approx(2.25)


def test_lexical_trainer_preserves_outputs_and_adds_loss():
    torch = pytest.importorskip("torch")
    entries = [LexiconEntry("घर", "house", 1.0, "hin", "eng", "seed")]
    pairs = build_lexical_anchor_pairs(entries, ToyTokenizer())
    trainer_class = make_lexical_mlm_trainer_class(ToyTrainerBase)
    trainer = trainer_class(
        torch.tensor(2.0),
        lexical_anchor_pairs=pairs,
        lexical_loss_weight=0.5,
        lexical_loss_type="mse",
    )
    model = ToyModel(
        torch.tensor(
            [
                [0.0, 0.0],
                [1.0, 0.0],
                [0.0, 0.0],
            ],
            dtype=torch.float32,
        )
    )

    loss, outputs = trainer.compute_loss(
        model,
        {"input_ids": torch.tensor([1, 2])},
        return_outputs=True,
    )

    assert float(loss) == pytest.approx(2.25)
    assert outputs["logits"].tolist() == [1, 2]


def test_lexical_trainer_supports_new_trainer_kwargs():
    torch = pytest.importorskip("torch")
    trainer_class = make_lexical_mlm_trainer_class(ToyTrainerBase)
    trainer = trainer_class(
        torch.tensor(2.0),
        lexical_anchor_pairs=[],
        lexical_loss_weight=0.5,
    )
    model = ToyModel(torch.zeros((3, 2), dtype=torch.float32))

    loss = trainer.compute_loss(
        model,
        {"input_ids": torch.tensor([1, 2])},
        num_items_in_batch=torch.tensor(2),
    )

    assert float(loss) == pytest.approx(2.0)
