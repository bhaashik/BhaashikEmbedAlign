"""Tests for optional teacher distillation utilities."""

from types import SimpleNamespace

import pytest

from bilingual_embeddings.pretrain.distillation import (
    combine_mlm_and_distillation_loss,
    distillation_loss,
    make_distillation_mlm_trainer_class,
    select_distillation_layers,
    teacher_forward_inputs,
)


class ToyTrainerBase:
    def __init__(self, base_loss, student_outputs):
        self.base_loss = base_loss
        self.student_outputs = student_outputs

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        return (
            (self.base_loss, self.student_outputs)
            if return_outputs
            else self.base_loss
        )


class ToyTeacher:
    def __init__(self, outputs):
        self.outputs = outputs
        self.eval_called = False

    def eval(self):
        self.eval_called = True
        return self

    def __call__(self, **kwargs):
        return self.outputs


def test_select_distillation_layers_defaults_to_final_layer():
    assert select_distillation_layers(["emb", "layer1", "layer2"], []) == ["layer2"]
    assert select_distillation_layers(["emb", "layer1", "layer2"], [0, 2]) == [
        "emb",
        "layer2",
    ]


def test_hidden_mse_distillation_loss():
    torch = pytest.importorskip("torch")
    student = SimpleNamespace(
        hidden_states=[
            torch.tensor([[[0.0, 0.0]]]),
            torch.tensor([[[1.0, 0.0]]]),
        ]
    )
    teacher = SimpleNamespace(
        hidden_states=[
            torch.tensor([[[0.0, 0.0]]]),
            torch.tensor([[[0.0, 0.0]]]),
        ]
    )

    loss = distillation_loss(student, teacher, loss_type="hidden_mse")

    assert float(loss) == pytest.approx(0.5)


def test_hidden_cosine_distillation_loss_zero_for_equal_states():
    torch = pytest.importorskip("torch")
    state = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
    student = SimpleNamespace(hidden_states=[state])
    teacher = SimpleNamespace(hidden_states=[state.clone()])

    loss = distillation_loss(student, teacher, loss_type="hidden_cosine")

    assert float(loss) == pytest.approx(0.0)


def test_logits_kl_distillation_loss_zero_for_equal_logits():
    torch = pytest.importorskip("torch")
    logits = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
    student = SimpleNamespace(logits=logits)
    teacher = SimpleNamespace(logits=logits.clone())

    loss = distillation_loss(student, teacher, loss_type="logits_kl")

    assert float(loss) == pytest.approx(0.0, abs=1e-7)


def test_combine_mlm_and_distillation_loss_adds_weighted_loss():
    torch = pytest.importorskip("torch")
    student = SimpleNamespace(hidden_states=[torch.tensor([[[1.0, 0.0]]])])
    teacher = SimpleNamespace(hidden_states=[torch.tensor([[[0.0, 0.0]]])])
    base_loss = torch.tensor(2.0)

    loss = combine_mlm_and_distillation_loss(
        base_loss,
        student,
        teacher,
        distillation_weight=0.5,
        distillation_loss_type="hidden_mse",
    )

    assert float(loss) == pytest.approx(2.25)


def test_teacher_forward_inputs_drops_labels_and_extra_fields():
    inputs = {
        "input_ids": "ids",
        "attention_mask": "mask",
        "labels": "labels",
        "metadata": "metadata",
    }

    assert teacher_forward_inputs(inputs) == {
        "input_ids": "ids",
        "attention_mask": "mask",
    }


def test_distillation_trainer_preserves_outputs_and_adds_loss():
    torch = pytest.importorskip("torch")
    student_outputs = SimpleNamespace(
        hidden_states=[torch.tensor([[[1.0, 0.0]]])],
        logits=torch.tensor([[[1.0, 0.0]]]),
    )
    teacher_outputs = SimpleNamespace(hidden_states=[torch.tensor([[[0.0, 0.0]]])])
    trainer_class = make_distillation_mlm_trainer_class(ToyTrainerBase)
    teacher = ToyTeacher(teacher_outputs)
    trainer = trainer_class(
        torch.tensor(2.0),
        student_outputs,
        teacher_model=teacher,
        distillation_weight=0.5,
        distillation_loss_type="hidden_mse",
    )

    loss, outputs = trainer.compute_loss(
        model=None,
        inputs={
            "input_ids": torch.tensor([[1]]),
            "attention_mask": torch.tensor([[1]]),
            "labels": torch.tensor([[1]]),
        },
        return_outputs=True,
    )

    assert teacher.eval_called
    assert float(loss) == pytest.approx(2.25)
    assert outputs is student_outputs
