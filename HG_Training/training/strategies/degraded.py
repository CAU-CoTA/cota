"""Teacher supervision and recovery optimization policy for this experiment."""
import torch
from training.strategy import SingleOptimizerStrategy
from evaluation.checkpoint import EvaluationSession


def forward_with_teacher(model, teacher, batch):
    with torch.no_grad():
        _, encoded = teacher.quantizer(teacher.encode(batch["clean_image"]))
        batch["teacher_codes"] = encoded["indices"]
    result = model(batch["image"], batch["valid_mask"])
    if not model.training:
        with torch.no_grad():
            result["teacher_baseline"] = teacher(batch["image"])["heatmaps"]
    return result


class DegradedStrategy(SingleOptimizerStrategy):
    def __init__(self, model, criterion, settings, teacher):
        self.teacher = teacher
        super().__init__(model, criterion, settings)

    def set_training(self, active):
        super().set_training(active)
        self.teacher.eval()

    def forward(self, batch):
        return forward_with_teacher(self.model, self.teacher, batch)

    def before_record(self, epoch, monitored):
        if self.scheduler is not None and self.settings["scheduler"]["name"] == "plateau":
            self.scheduler.step(monitored)

    def end_epoch(self, epoch, monitored):
        if self.settings["scheduler"]["name"] != "plateau":
            super().end_epoch(epoch, monitored)


class DegradedEvaluation(EvaluationSession):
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
    return DegradedStrategy(model, criterion, settings, context["teacher"])


def create_evaluation_session(model, package, criterion, context):
    return DegradedEvaluation(model, package, criterion, context["teacher"])
