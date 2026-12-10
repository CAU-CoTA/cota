"""Replaceable optimization procedure; Trainer owns epoch orchestration only."""
from copy import deepcopy
import torch


def make_optimizer(parameters, config):
    options = deepcopy(config)
    name = options.pop("name")
    classes = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW, "sgd": torch.optim.SGD}
    return classes[name](parameters, **options)


def make_scheduler(optimizer, config):
    options = deepcopy(config)
    name = options.pop("name")
    if name == "none":
        return None
    classes = {"plateau": torch.optim.lr_scheduler.ReduceLROnPlateau,
               "cosine": torch.optim.lr_scheduler.CosineAnnealingLR,
               "cosine_restarts": torch.optim.lr_scheduler.CosineAnnealingWarmRestarts}
    return classes[name](optimizer, **options)


class SingleOptimizerStrategy:
    """Default contract for one optimizer. Custom strategies may own several."""
    def __init__(self, model, criterion, settings):
        self.model, self.criterion, self.settings = model, criterion, settings
        self.trainable = [p for module in (model, criterion) for p in module.parameters() if p.requires_grad]
        # Do not register a shared parameter twice.
        self.trainable = list({id(p): p for p in self.trainable}.values())
        self.optimizer = make_optimizer(self.trainable, settings["optimizer"])
        self.scheduler = make_scheduler(self.optimizer, settings["scheduler"])

    def set_training(self, active):
        self.model.train(active)
        self.criterion.train(active)

    def forward(self, batch):
        return self.model(batch["image"])

    def evaluate_batch(self, batch):
        with torch.no_grad():
            result = self.forward(batch)
            loss, metrics = self.criterion(result, batch)
        return result, loss, metrics

    def train_batch(self, batch, progress):
        self.optimizer.zero_grad(set_to_none=True)
        result = self.forward(batch)
        loss, metrics = self.criterion(result, batch)
        if loss.numel() != 1 or not torch.isfinite(loss):
            raise FloatingPointError("Non-finite/non-scalar loss")
        loss.backward()
        if self.settings["grad_clip_norm"] > 0:
            torch.nn.utils.clip_grad_norm_(self.trainable, self.settings["grad_clip_norm"])
        self.optimizer.step()
        if self.scheduler is not None and self.settings["scheduler"]["name"] != "plateau" and self.settings["scheduler_interval"] == "batch":
            self.scheduler.step(progress)
        return result, loss, metrics

    def end_epoch(self, epoch, monitored):
        if self.scheduler is None:
            return
        if self.settings["scheduler"]["name"] == "plateau":
            self.scheduler.step(monitored)
        elif self.settings["scheduler_interval"] == "epoch":
            self.scheduler.step(epoch + 1)

    def before_record(self, epoch, monitored):
        """Optional scheduling hook for experiments with different logging order."""
        pass

    def state_dict(self):
        return {"optimizer": self.optimizer.state_dict(),
                "scheduler": self.scheduler.state_dict() if self.scheduler is not None else None}

    def load_state_dict(self, state):
        self.optimizer.load_state_dict(state["optimizer"])
        if self.scheduler is not None:
            self.scheduler.load_state_dict(state["scheduler"])

    def learning_rate(self):
        return self.optimizer.param_groups[0]["lr"]
