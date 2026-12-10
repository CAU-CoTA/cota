"""Teacher supervision (codes + pre-quantization latent of the clean page) for recovery models
that return their student latent. Single optimizer over the model's trainable parameters."""
import torch
from training.strategy import SingleOptimizerStrategy
from evaluation.checkpoint import EvaluationSession


def forward_with_teacher(model, teacher, batch):
    with torch.no_grad():
        latent = teacher.encode(batch["clean_image"])
        _, encoded = teacher.quantizer(latent)
        batch["teacher_codes"] = encoded["indices"]
        batch["teacher_latent"] = latent
    result = model(batch["image"], batch["valid_mask"])
    if not model.training:
        with torch.no_grad():
            result["teacher_baseline"] = teacher(batch["image"])["heatmaps"]
    return result


class DistillStrategy(SingleOptimizerStrategy):
    def __init__(self, model, criterion, settings, teacher):
        if teacher is None:
            raise ValueError("This strategy needs the clean teacher (degraded stage)")
        self.teacher = teacher
        super().__init__(model, criterion, settings)

    def set_training(self, active):
        super().set_training(active)
        self.teacher.eval()

    def forward(self, batch):
        return forward_with_teacher(self.model, self.teacher, batch)


class DistillEvaluation(EvaluationSession):
    def __init__(self, model, package, criterion, teacher):
        super().__init__(model, package, criterion)
        self.teacher = teacher

    def evaluate_batch(self, batch):
        self.teacher.eval()
        with torch.inference_mode():
            result = forward_with_teacher(self.model, self.teacher, batch)
            loss, metrics = self.criterion(result, batch)
        return result, loss, metrics


def create_strategy(model, criterion, settings, context=None):
    return DistillStrategy(model, criterion, settings, (context or {}).get("teacher"))


def create_evaluation_session(model, package, criterion, context):
    return DistillEvaluation(model, package, criterion, context["teacher"])
