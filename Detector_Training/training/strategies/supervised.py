"""One optimizer step per batch of supervised detection samples."""
from itertools import chain

import torch


class Supervised:
    def __init__(self, model, criterion, settings, device):
        self.model = model
        self.criterion = criterion
        self.device = device
        self.amp = settings["amp"]
        parameters = dict.fromkeys(p for p in chain(model.parameters(), criterion.parameters()) if p.requires_grad)
        spec = settings["optimizer"]
        self.optimizer = getattr(torch.optim, spec["type"])(parameters.keys(), **spec["parameters"])
        spec = settings.get("scheduler")
        self.scheduler = (getattr(torch.optim.lr_scheduler, spec["type"])(self.optimizer, **spec["parameters"])
                          if spec else None)
        self.scaler = torch.amp.GradScaler(device.type, enabled=self.amp)

    def train_batch(self, samples):
        self.optimizer.zero_grad(set_to_none=True)
        with torch.autocast(self.device.type, enabled=self.amp):
            loss = self.criterion(self.model(samples), samples)
        if loss.ndim != 0 or not torch.isfinite(loss.detach()):
            raise FloatingPointError("The training loss must be a finite scalar")
        self.scaler.scale(loss).backward()
        self.scaler.step(self.optimizer)
        self.scaler.update()
        return loss.detach()

    def end_epoch(self, monitored):
        if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            if monitored is not None:
                self.scheduler.step(monitored)
        elif self.scheduler is not None:
            self.scheduler.step()

    def state_dict(self):
        return dict(optimizer=self.optimizer.state_dict(), scaler=self.scaler.state_dict(),
                    scheduler=self.scheduler.state_dict() if self.scheduler else None)

    def load_state_dict(self, state):
        self.optimizer.load_state_dict(state["optimizer"])
        self.scaler.load_state_dict(state["scaler"])
        if self.scheduler:
            self.scheduler.load_state_dict(state["scheduler"])
