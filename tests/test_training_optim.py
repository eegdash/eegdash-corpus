"""training/optim.py against reve_eeg's StableAdamW and CyclicTrapezoidLR, built from reve_eeg's own configs (parity E5)."""

import copy

import pytest
import torch

from training.optim import build_optimizer, build_scheduler

PEAK, N_ITER = 2.4e-4, 50
CFG = {"optimizer": {"lr": PEAK, "weight_decay": 0.01, "betas": [0.9, 0.95], "eps": 1e-9},
       "scheduler": {"warmup": 0.1, "cooldown": 0.1, "start_lr": 1e-5, "end_lr": 1e-6}}


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device"))])
def test_e5_optimizer_and_schedule_equal_reve_eeg(reve_src, device):
    """Two cycles of 50 steps on a small network (on CUDA under fp16 autocast with a GradScaler), the runs' settings:
    learning rates equal to 1e-15 relative, parameters bit-identical on CPU (1e-6 on CUDA); a fresh optimiser and
    scheduler loaded with the state_dicts saved halfway carry on unchanged."""
    from omegaconf import OmegaConf
    from utils.optim import get_lr_scheduler, get_optimizer

    def conf(name, **over):
        return OmegaConf.merge(OmegaConf.load(reve_src / "configs" / name), over)

    torch.manual_seed(0)
    nets = [torch.nn.Sequential(torch.nn.Linear(200, 64), torch.nn.GELU(), torch.nn.Linear(64, 200)).to(device)]
    nets.append(copy.deepcopy(nets[0]))
    opt_a = get_optimizer(nets[0].parameters(), conf("optimizer/stable_adamw.yaml", lr=PEAK, betas=[0.9, 0.95]))
    sched_a = get_lr_scheduler(opt_a, OmegaConf.create({"scheduler": conf("scheduler/trapezoid.yaml", peak_lr=PEAK)}), N_ITER)
    opt_b = build_optimizer(nets[1], CFG)
    sched_b = build_scheduler(opt_b, CFG, N_ITER)
    scalers = [torch.amp.GradScaler(device, enabled=device == "cuda") for _ in nets]
    g = torch.Generator().manual_seed(1)
    lr_diff = param_diff = 0.0
    for step in range(2 * N_ITER):
        x = torch.randn(32, 200, generator=g).to(device)
        for net, opt, sched, scaler in zip(nets, (opt_a, opt_b), (sched_a, sched_b), scalers):
            with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
                loss = torch.nn.functional.l1_loss(net(x), x.flip(-1))
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            opt.zero_grad()
            sched.step()
        lr_a, lr_b = opt_a.param_groups[0]["lr"], opt_b.param_groups[0]["lr"]
        lr_diff = max(lr_diff, abs(lr_a - lr_b) / lr_a)
        param_diff = max(param_diff, max((a - b).abs().max().item() for a, b in zip(nets[0].parameters(), nets[1].parameters())))
        if step == N_ITER // 2:  # resume, as Accelerate's load_state does: build both, then load
            saved = sched_b.state_dict(), opt_b.state_dict()
            opt_b = build_optimizer(nets[1], CFG)
            sched_b = build_scheduler(opt_b, CFG, N_ITER)
            sched_b.load_state_dict(saved[0])
            opt_b.load_state_dict(saved[1])
            assert sched_b.last_epoch == step + 1 and sched_b.lr_lambdas[0].steps == N_ITER
    print(f"E5 {device}: {2 * N_ITER} steps, lr max relative |diff| {lr_diff:.2e}, parameters max |diff| {param_diff:.2e}")
    assert sched_a.steps_per_cycle == N_ITER and sched_a.warmup_steps == sched_b.lr_lambdas[0].warmup
    assert lr_diff <= 1e-15 and param_diff <= (1e-6 if device == "cuda" else 0.0)
