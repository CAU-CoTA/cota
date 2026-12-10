"""Shared epoch execution; all metric semantics belong to the selected collection."""
import time
import torch


def move_batch(value, device):
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, dict):
        return {k: move_batch(v, device) for k,v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(move_batch(v, device) for v in value)
    return value


def run_epoch(strategy, loader, metrics, device, training=False, epoch=0, log_every=50):
    strategy.set_training(training)
    started = time.perf_counter()
    for index, raw in enumerate(loader, 1):
        batch = move_batch(raw, device)
        if training:
            result, loss, auxiliary = strategy.train_batch(batch, epoch+(index-1)/len(loader))
        else:
            result, loss, auxiliary = strategy.evaluate_batch(batch)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite loss")
        metrics.update(result, batch, loss.detach(), auxiliary)
        if log_every and (index==1 or index%log_every==0 or index==len(loader)):
            print(f"{'train' if training else 'val'} {index}/{len(loader)} loss={float(loss.detach()):.8f} elapsed={time.perf_counter()-started:.1f}s", flush=True)
    return metrics.compute()
