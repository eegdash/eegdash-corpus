"""training/mae.py: ReveMAE's losses, jitter, padding, export, widths and checks (braindecode 11a227f8's tests), and E4,
its loss and gradients against reve_eeg's MAE with the same state dict."""

import json
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from braindecode.models import REVE
from braindecode.models.reve import reve_block_masks

from training.mae import ReveMAE

TEN_TWENTY = "Fp1 Fp2 F7 F3 Fz F4 F8 T7 C3 Cz C4 T8 P7 P3 Pz P4 P8 O1 O2".split()


def _reve_encoder(**kwargs):
    kwargs = dict(n_chans=5, n_times=560, sfreq=200, depth=2) | kwargs
    return REVE(n_outputs=None, embed_dim=32, heads=2, head_dim=16, **kwargs)


def _reve_mae(encoder=None, **kwargs):
    """A small ReveMAE; with fill, the weights of the reve_eeg MAE behind the
    expected losses: every parameter, in name order, N(0, 1/16) from seed 0."""
    kwargs = dict(decoder_depth=1, decoder_heads=2, decoder_head_dim=16) | kwargs
    mae = ReveMAE(_reve_encoder() if encoder is None else encoder, **kwargs)
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for _, p in sorted(mae.named_parameters()):
            p.copy_(torch.randn(p.shape, generator=g) / 4)
    g = torch.Generator().manual_seed(1)
    x = torch.randn(2, 5, 560, generator=g)  # 3 patches: 15 tokens
    pos = torch.rand(2, 5, 3, generator=g) / 10
    perm = torch.stack([torch.randperm(15, generator=g) for _ in range(2)])
    return mae, (x, pos, perm[:, :8], perm[:, 8:])


@pytest.mark.parametrize(
    "kwargs, eval_loss, train_loss, grad_norm",
    [
        ({}, 0.9696584343910217, 1.4082086086273193, 0.5546115636825562),
        (
            dict(decoder_embed_dim=16, secondary_loss_weight=0),
            0.9536175727844238,
            0.9536175727844238,
            0.3370002210140228,
        ),
    ],
)
def test_reve_mae_loss_matches_reve_eeg(kwargs, eval_loss, train_loss, grad_norm):
    """reve_eeg 06a7059's MAE (noise_ratio 0; token_avg with token_avg_lambda 0.1,
    or token_avg=False with a 16-wide decoder) loaded with strict=True into the
    same ReveMAE, same inputs: the train loss and gradient norm equal, the eval
    losses equal or 6e-8 off."""
    mae, inputs = _reve_mae(position_noise=0.0, **kwargs)
    assert mae.eval()(*inputs).item() == pytest.approx(eval_loss, abs=1e-6)
    loss = mae.train()(*inputs)
    loss.backward()
    grads = [p.grad.flatten() for _, p in sorted(mae.named_parameters())]
    assert loss.item() == pytest.approx(train_loss, abs=1e-6)
    assert torch.cat(grads).norm().item() == pytest.approx(grad_norm, abs=1e-6)
    if not kwargs:  # two tokens in neither mask: zero decoder input, as reve_eeg
        x, pos, masked, unmasked = inputs
        loss = mae.eval()(x, pos, masked, unmasked[:, :5]).item()
        assert loss == pytest.approx(0.9709963798522949, abs=1e-6)


def test_reve_mae_jitters_positions_in_training_only():
    """position_noise * randn(n_chans, 3), one draw shared by the batch."""
    mae, (x, pos, masked, unmasked) = _reve_mae(position_noise=0.05, secondary_loss_weight=0)
    torch.manual_seed(0)
    jittered = pos + 0.05 * torch.randn(5, 3)
    expected = mae.eval()(x, jittered, masked, unmasked)
    torch.manual_seed(0)
    assert torch.equal(mae.train()(x, pos, masked, unmasked), expected)
    assert not torch.equal(mae.eval()(x, pos, masked, unmasked), expected)


def test_reve_mae_pads_as_the_encoder():
    """600 samples padded to 4 patches (740 samples), as REVE.forward pads."""
    mae, (_, pos, _, _) = _reve_mae(_reve_encoder(n_times=600, on_non_divisible="pad"))
    g = torch.Generator().manual_seed(0)
    x = torch.randn(1, 5, 600, generator=g)
    perm = torch.randperm(20, generator=g)[None]
    masked, unmasked = perm[:, :11], perm[:, 11:]
    loss = mae.eval()(x, pos[:1], masked, unmasked)
    padded = F.pad(x, (0, 140))
    assert torch.equal(loss, mae(padded, pos[:1], masked, unmasked))


def test_reve_mae_trains_every_parameter_and_exports_the_encoder(tmp_path):
    mae, inputs = _reve_mae()
    mae.train()(*inputs).backward()
    for name, p in mae.named_parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0, name
    torch.optim.SGD(mae.parameters(), lr=0.1).step()
    mae.encoder.save_pretrained(tmp_path)
    loaded = REVE.from_pretrained(tmp_path)
    assert loaded.state_dict().keys() == mae.encoder.state_dict().keys()
    for key, value in loaded.state_dict().items():
        assert torch.equal(value, mae.encoder.state_dict()[key]), key


def test_reve_mae_builds_the_configured_widths_and_initialization():
    torch.manual_seed(0)
    kwargs = dict(decoder_mlp_dim_ratio=1.5, secondary_mlp_ratio=2, init_std=0.01, init_cutoff_factor=2.0)
    mae = ReveMAE(_reve_encoder(), decoder_depth=1, decoder_heads=2, decoder_head_dim=16, **kwargs)
    assert mae.decoder.layers[0][1].net[3].in_features == 48  # int(32 * 1.5)
    assert mae.cls_to_pixels[0].out_features == 64  # 2 * 32
    narrow = ReveMAE(_reve_encoder(), decoder_embed_dim=16, secondary_loss_weight=0)
    assert narrow.enc_to_dec.out_features == narrow.pos_enc_to_dec.out_features == 16
    assert not hasattr(narrow, "cls_to_pixels")

    def initialized(model):  # what the truncated normal draws
        transformers = (model.encoder.transformer, model.decoder)
        linears = [m.weight for t in transformers for m in t.modules() if isinstance(m, nn.Linear)]
        return [*linears, model.mask_token, model.cls_query_token]

    # Drawn (none left at 0), within init_cutoff_factor * init_std = 0.02.
    for weight in initialized(mae):
        assert weight.abs().min() > 0 and weight.abs().max() <= 0.02
    # With a far cutoff the values follow init_std: none beyond 10 std (seeded).
    small = dict(decoder_depth=1, decoder_heads=2, decoder_head_dim=16)
    far = ReveMAE(_reve_encoder(), init_std=0.001, init_cutoff_factor=100.0, **small)
    for weight in initialized(far):
        assert weight.abs().max() <= 0.01


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(decoder_embed_dim=0, secondary_loss_weight=0),
        dict(decoder_depth=0),
        dict(decoder_heads=0),
        dict(decoder_head_dim=0),
        dict(decoder_mlp_dim_ratio=0),
        dict(secondary_mlp_ratio=0),
        dict(init_std=0),
        dict(init_cutoff_factor=0),
        dict(secondary_loss_weight=-0.1),
        dict(position_noise=-0.1),
        dict(decoder_embed_dim=16),  # the secondary loss needs the encoder's width
    ],
)
def test_reve_mae_rejects_invalid_values(kwargs):
    with pytest.raises(ValueError, match=next(iter(kwargs))):
        ReveMAE(_reve_encoder(depth=1), **kwargs)


@pytest.mark.parametrize("kwargs", [dict(n_outputs=2), dict(n_outputs=None, attention_pooling=True)])
def test_reve_mae_rejects_an_encoder_with_a_head_or_pooling(kwargs):
    encoder = REVE(n_chans=5, n_times=560, embed_dim=32, depth=1, heads=2, head_dim=16, **kwargs)
    with pytest.raises(ValueError, match="n_outputs=None and attention_pooling=False"):
        ReveMAE(encoder)


@pytest.mark.parametrize("token_avg, decoder_dim", [(True, 64), (False, 32)])
def test_e4_reve_mae_loss_and_gradients_equal_reve_eeg(reve_src, token_avg, decoder_dim):
    """E4: reve_eeg's MAE (a small encoder; token_avg with token_avg_lambda 0.1, or token_avg=False with a narrower
    decoder) and a ReveMAE loaded from its state dict with strict=True, train mode, fp32 on CPU, a seeded batch of 4 x 19
    channels x 2,000 samples, masks from reve_block_masks, the same jittered positions: the same loss, every gradient
    within 1e-7, and every parameter gets one."""
    pytest.importorskip("einops")
    from models.mae import MAE

    tr = lambda dim, depth: NS(embed_dim=dim, depth=depth, heads=2, head_dim=32, mlp_dim_ratio=2.66, use_geglu=True)
    cfg = NS(encoder=NS(transformer=tr(64, 2), freqs=4, noise_ratio=0.0, patch_size=200, patch_overlap=20),
             decoder=NS(transformer=tr(decoder_dim, 1), masking=NS(ratio=0.55)), token_avg=token_avg,
             token_avg_lambda=0.1,
             init=dict(init_method="full_megatron", init_std=0.02, init_cutoff_factor=3.0, hidden_size=64,
                       num_hidden_layers=3))
    torch.manual_seed(0)
    ref = MAE(cfg)
    encoder = REVE(n_outputs=None, n_chans=19, n_times=2000, sfreq=200, embed_dim=64, depth=2, heads=2, head_dim=32)
    ours = ReveMAE(encoder, decoder_embed_dim=decoder_dim, decoder_depth=1, decoder_heads=2, decoder_head_dim=32,
                   secondary_loss_weight=0.1 if token_avg else 0.0, position_noise=0.0)
    ours.load_state_dict(ref.state_dict(), strict=True)

    bank = json.loads((reve_src.parent / "hf/reve-positions/positions.json").read_text())
    noise = torch.randn(19, 3, generator=torch.Generator().manual_seed(1)) * 0.0025  # one jitter, given to both
    pos = (torch.tensor([bank[n] for n in TEN_TWENTY]) + noise).expand(4, -1, -1)
    eeg = torch.randn(4, 19, 2000, generator=torch.Generator().manual_seed(0))
    rng = np.random.RandomState(0)
    masked, unmasked = map(torch.stack, zip(*(reve_block_masks(pos[0], n_patches=11, rng=rng) for _ in range(4))))
    losses = []
    for mae in (ref, ours):
        loss = mae.train()(eeg, pos, masked, unmasked)
        loss.backward()
        losses.append((loss, dict(mae.named_parameters())))
    (la, pa), (lb, pb) = losses
    assert pa.keys() == pb.keys()
    grad = max((pa[k].grad - pb[k].grad).abs().max().item() for k in pa)
    print(f"E4: loss {la.item():.6f}, |diff| {abs(la - lb).item():.2e}; gradients max |diff| {grad:.2e} over {len(pa)} tensors")
    assert la.item() == lb.item() and grad < 1e-7
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in [*pa.values(), *pb.values()])
