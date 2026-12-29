"""REVE's optimiser and learning-rate schedule: optimi's StableAdamW and reve_eeg's CyclicTrapezoidLR as a LambdaLR factor.
Derived from elouayas/reve_eeg (MIT): src/utils/optim.py, src/configs/{optimizer/stable_adamw,scheduler/trapezoid}.yaml.

Differences from reve_eeg: optimi's StableAdamW (foreach) for reve_eeg's copy of it; betas (0.9, 0.95) in the config, the baseline's,
not reve_eeg's (0.92, 0.999); the schedule a LambdaLR factor of the peak, equal to CyclicTrapezoidLR's rate to one rounding.
"""

import optimi
import torch


class Trapezoid:
    """CyclicTrapezoidLR's rate over `peak`, one cycle per epoch of `steps` steps: `int(warmup * steps)` steps up from
    `start` (`end` after the first cycle), the rest at `peak`, `int(cooldown * steps)` down to `end`. An object, not a
    function, so LambdaLR's state_dict carries it."""

    def __init__(self, steps, peak, warmup=0.1, cooldown=0.1, start=1e-5, end=1e-6):
        self.warmup, self.cooldown = int(warmup * steps), int(cooldown * steps)
        self.steps, self.peak, self.start, self.end = steps, peak, start, end

    def __call__(self, step):
        k, lo = step % self.steps, self.start if step < self.steps else self.end
        if k < self.warmup:
            lr = lo + (self.peak - lo) * (k / self.warmup)
        elif k < self.steps - self.cooldown:
            lr = self.peak
        else:
            lr = self.peak - (self.peak - self.end) * ((k - (self.steps - self.cooldown)) / self.cooldown)
        return lr / self.peak


def build_optimizer(model, cfg):
    """StableAdamW on all the model's parameters in one group, as reve_eeg's train.py (`mae.parameters()`)."""
    o = cfg["optimizer"]
    return optimi.StableAdamW(model.parameters(), lr=o["lr"], weight_decay=o["weight_decay"], betas=tuple(o["betas"]),
                              eps=o["eps"], foreach=True)


def build_scheduler(optimizer, cfg, steps_per_epoch):
    """LambdaLR stepped once per optimiser step; `steps_per_epoch` is the optimiser steps per epoch (reve_eeg's
    `len(sampler) // (n_gpus * n_nodes)`, one batch a step), the peak `optimizer.lr`."""
    s = cfg["scheduler"]
    return torch.optim.lr_scheduler.LambdaLR(optimizer, Trapezoid(
        steps_per_epoch, cfg["optimizer"]["lr"], s["warmup"], s["cooldown"], s["start_lr"], s["end_lr"]))
