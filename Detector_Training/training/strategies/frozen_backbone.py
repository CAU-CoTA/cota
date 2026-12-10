"""Fine-tune detection heads and optional fusion layers with fixed backbone features."""
from .supervised import Supervised


class FrozenBackbone(Supervised):
    def __init__(self, model, criterion, settings, device, *, backbone_path):
        self.backbone = model.get_submodule(backbone_path)
        # Supervised builds the optimizer from parameters that still require gradients.
        self.backbone.requires_grad_(False)
        self.backbone.eval()
        super().__init__(model, criterion, settings, device)

    def train_batch(self, samples):
        # The runner calls model.train() at the start of every epoch.
        if self.backbone.training:
            self.backbone.eval()
        return super().train_batch(samples)
