"""Optional teacher distillation losses for continued pretraining."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from bilingual_embeddings.pretrain.config import DistillationLossType


def _get_attr_or_key(value: Any, name: str) -> Any:
    if isinstance(value, Mapping):
        return value.get(name)
    return getattr(value, name, None)


def select_distillation_layers(hidden_states: Iterable[Any], layers: Iterable[int] | None):
    """Select hidden-state layers, defaulting to the final hidden state."""
    states = tuple(hidden_states or ())
    if not states:
        return []
    selected_layers = list(layers or [])
    if not selected_layers:
        return [states[-1]]
    return [states[index] for index in selected_layers]


def distillation_loss(
    student_outputs,
    teacher_outputs,
    *,
    loss_type: DistillationLossType = "hidden_mse",
    layers: Iterable[int] | None = None,
    temperature: float = 1.0,
):
    """Compute teacher/student distillation loss.

    Supported loss types:
    - ``hidden_mse``: MSE over selected hidden-state layers.
    - ``hidden_cosine``: mean ``1 - cosine_similarity`` over selected layers.
    - ``logits_kl``: KL divergence between softened token logits.
    """
    import torch
    import torch.nn.functional as functional

    if loss_type not in {"hidden_mse", "hidden_cosine", "logits_kl"}:
        raise ValueError(f"Unknown distillation loss type: {loss_type!r}")

    if loss_type == "logits_kl":
        student_logits = _get_attr_or_key(student_outputs, "logits")
        teacher_logits = _get_attr_or_key(teacher_outputs, "logits")
        if student_logits is None or teacher_logits is None:
            raise ValueError("logits_kl distillation requires student and teacher logits.")
        scale = max(float(temperature), 1e-6)
        student_log_probs = functional.log_softmax(student_logits / scale, dim=-1)
        teacher_probs = functional.softmax(teacher_logits.detach() / scale, dim=-1)
        return functional.kl_div(student_log_probs, teacher_probs, reduction="batchmean") * (scale * scale)

    student_hidden = select_distillation_layers(
        _get_attr_or_key(student_outputs, "hidden_states"),
        layers,
    )
    teacher_hidden = select_distillation_layers(
        _get_attr_or_key(teacher_outputs, "hidden_states"),
        layers,
    )
    if not student_hidden or not teacher_hidden:
        raise ValueError("Hidden-state distillation requires hidden_states outputs.")
    if len(student_hidden) != len(teacher_hidden):
        raise ValueError("Student and teacher selected hidden-state layer counts differ.")

    losses = []
    for student_state, teacher_state in zip(student_hidden, teacher_hidden):
        teacher_state = teacher_state.detach()
        if student_state.shape != teacher_state.shape:
            raise ValueError(
                "Student and teacher hidden-state shapes differ: "
                f"{tuple(student_state.shape)} != {tuple(teacher_state.shape)}"
            )
        if loss_type == "hidden_mse":
            losses.append(functional.mse_loss(student_state, teacher_state))
        else:
            flat_student = student_state.reshape(-1, student_state.shape[-1])
            flat_teacher = teacher_state.reshape(-1, teacher_state.shape[-1])
            losses.append(1.0 - functional.cosine_similarity(flat_student, flat_teacher, dim=-1).mean())

    return torch.stack(losses).mean()


def combine_mlm_and_distillation_loss(
    base_loss,
    student_outputs,
    teacher_outputs,
    *,
    distillation_weight: float,
    distillation_loss_type: DistillationLossType = "hidden_mse",
    layers: Iterable[int] | None = None,
    temperature: float = 1.0,
):
    """Add weighted distillation loss to a base MLM/TLM loss tensor."""
    if distillation_weight <= 0.0:
        return base_loss
    teacher_loss = distillation_loss(
        student_outputs,
        teacher_outputs,
        loss_type=distillation_loss_type,
        layers=layers,
        temperature=temperature,
    )
    return base_loss + (float(distillation_weight) * teacher_loss)


def teacher_forward_inputs(inputs: Mapping[str, Any]) -> dict[str, Any]:
    """Return the subset of Trainer inputs that teacher models should consume."""
    allowed = {"input_ids", "attention_mask", "token_type_ids", "position_ids"}
    return {key: value for key, value in inputs.items() if key in allowed}


def make_distillation_mlm_trainer_class(trainer_base):
    """Create a Trainer subclass that adds optional teacher distillation loss."""

    class DistillationMLMTrainer(trainer_base):
        def __init__(
            self,
            *args: Any,
            teacher_model,
            distillation_weight: float,
            distillation_loss_type: DistillationLossType = "hidden_mse",
            distillation_layers: Iterable[int] | None = None,
            teacher_device: str | None = None,
            **kwargs: Any,
        ) -> None:
            super().__init__(*args, **kwargs)
            self.teacher_model = teacher_model
            self.distillation_weight = float(distillation_weight)
            self.distillation_loss_type = distillation_loss_type
            self.distillation_layers = list(distillation_layers or [])
            self.teacher_device = teacher_device
            self.teacher_model.eval()

        def compute_loss(
            self,
            model,
            inputs,
            return_outputs: bool = False,
            **kwargs: Any,
        ):
            base_result = super().compute_loss(
                model,
                inputs,
                return_outputs=True,
                **kwargs,
            )
            if isinstance(base_result, tuple):
                base_loss, student_outputs = base_result
            else:
                base_loss, student_outputs = base_result, None
            if student_outputs is None:
                raise ValueError("Distillation requires student model outputs.")

            import torch

            teacher_inputs = teacher_forward_inputs(inputs)
            if self.teacher_device:
                teacher_inputs = {
                    key: value.to(self.teacher_device) if hasattr(value, "to") else value
                    for key, value in teacher_inputs.items()
                }
            with torch.no_grad():
                teacher_outputs = self.teacher_model(
                    **teacher_inputs,
                    output_hidden_states=self.distillation_loss_type != "logits_kl",
                )

            combined_loss = combine_mlm_and_distillation_loss(
                base_loss,
                student_outputs,
                teacher_outputs,
                distillation_weight=self.distillation_weight,
                distillation_loss_type=self.distillation_loss_type,
                layers=self.distillation_layers,
            )
            return (combined_loss, student_outputs) if return_outputs else combined_loss

    return DistillationMLMTrainer


__all__ = [
    "combine_mlm_and_distillation_loss",
    "distillation_loss",
    "make_distillation_mlm_trainer_class",
    "select_distillation_layers",
    "teacher_forward_inputs",
]
