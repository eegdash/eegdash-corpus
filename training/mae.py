"""REVE's masked-autoencoder pretraining objective on braindecode's ``REVE`` encoder.

Derived from elouayas/reve_eeg (MIT), ``src/models/mae.py`` at 06a7059, by way of braindecode 11a227f8's ``ReveMAE``.
Deliberate differences from reve_eeg's ``MAE``, one per line:

- ``masked`` and ``unmasked`` are required (reve_eeg draws random masks without them).
- The position noise is drawn from torch's generator, not NumPy's.
- The patches follow ``encoder.on_non_divisible`` (reve_eeg crops).
"""

from functools import partial
from typing import Optional

import torch
import torch.nn.functional as F
from braindecode.functional import (
    init_weights_,
    pad_or_crop_to_patches,
)
from braindecode.models import REVE
from braindecode.models.reve import FourierEmb4D, TransformerBackbone
from torch import nn


class ReveMAE(nn.Module):
    r"""REVE's masked-autoencoder pretraining objective, from El Ouahidi et al. (2025).

    Wraps a headless :class:`~braindecode.models.REVE` encoder (``n_outputs=None``)
    with the decoder, mask token and losses REVE was pretrained with. A port of
    ``MAE`` of reve_eeg (https://github.com/elouayas/reve_eeg,
    ``src/models/mae.py``, MIT) that keeps its parameter names: a reve_eeg ``MAE``
    state dict loads with ``strict=True`` into a ``ReveMAE`` of the same sizes,
    with ``secondary_loss_weight=0`` when it was built with ``token_avg=False``.
    The encoder stays a :class:`~braindecode.models.REVE`:
    ``encoder.save_pretrained`` exports it alone. Masks come from
    :func:`braindecode.models.reve.reve_block_masks`.

    For ``x`` cut into ``n_patches`` patches per channel, ``N = n_chans * n_patches``
    tokens, ``M`` hidden (``masked``) and ``V`` visible (``unmasked``):

    1. ``encoder.to_patch_embedding`` plus the 4D positional embedding
       (``encoder.fourier4d``, ``encoder.mlp4d``, ``encoder.ln``), positions
       jittered by ``position_noise`` in training: ``(batch, N, embed_dim)``.
    2. ``encoder.transformer`` on the visible tokens: ``(batch, V, embed_dim)``,
       with its ``depth + 1`` layer outputs.
    3. Decoder input: the encoded visible tokens (``enc_to_dec``) and
       ``mask_token`` at the hidden ones, each plus its positional embedding
       (``pos_enc_to_dec``): ``(batch, N, decoder_embed_dim)``.
    4. ``decoder``, then ``to_pixels`` at the hidden tokens:
       ``(batch, M, patch_size)``.
    5. The loss, in training
       :math:`\operatorname{mean}|\hat{x}_M - x_M| + \lambda\,\operatorname{mean}|\tilde{x}_M - x_M|`,
       where :math:`\tilde{x}_M` is ``cls_to_pixels(c + p_M)``, :math:`c` the
       attention pooling of every layer output of step 2 by ``cls_query_token``,
       :math:`p_M` the positional embeddings of the hidden tokens and
       :math:`\lambda` ``secondary_loss_weight``. In eval mode, or with
       :math:`\lambda = 0`, the loss is the first term alone, as in the reference.

    ``enc_to_dec`` and ``pos_enc_to_dec`` are linear layers when
    ``decoder_embed_dim`` differs from the encoder's ``embed_dim`` and identities
    otherwise. The secondary loss adds the encoder-width context :math:`c` to
    decoder-width positions, so it needs equal widths (the reference fails there
    too).

    Parameters
    ----------
    encoder : REVE
        Headless encoder (``n_outputs=None``, without ``attention_pooling``); its
        ``patch_size`` sets the reconstruction targets. The constructor
        re-initializes ``encoder.transformer`` in place, as reve_eeg's
        ``init_mae`` does (reve_eeg always builds a fresh encoder): a truncated
        normal for every linear layer of ``encoder.transformer`` and ``decoder``,
        ``mask_token`` and ``cls_query_token``. Load pretrained weights after
        construction to continue pretraining.
    decoder_embed_dim : int, optional
        Decoder width; the encoder's ``embed_dim`` if ``None``.
    decoder_depth : int, default=4
        Decoder transformer layers.
    decoder_heads : int, default=8
        Decoder attention heads.
    decoder_head_dim : int, default=64
        Dimension per decoder attention head.
    decoder_mlp_dim_ratio : float, default=2.66
        Decoder feed-forward width ``int(decoder_embed_dim * decoder_mlp_dim_ratio)``
        (GEGLU, as reve_eeg's decoder configuration).
    secondary_loss_weight : float, default=0.1
        Weight :math:`\lambda` of the secondary loss (reference
        ``token_avg_lambda``); 0 builds no secondary head (reference
        ``token_avg=False``).
    secondary_mlp_ratio : int, default=4
        Hidden width of ``cls_to_pixels``, ``secondary_mlp_ratio * embed_dim``.
    position_noise : float, default=0.0025
        Standard deviation in meters of the Gaussian jitter of the positions in
        training, one draw per channel shared by the batch (reference
        ``noise_ratio``).
    init_std : float, default=0.02
        Standard deviation of the truncated normal initialization.
    init_cutoff_factor : float, default=3.0
        The truncation, in standard deviations.
    """

    def __init__(
        self,
        encoder: REVE,
        *,
        decoder_embed_dim: Optional[int] = None,
        decoder_depth: int = 4,
        decoder_heads: int = 8,
        decoder_head_dim: int = 64,
        decoder_mlp_dim_ratio: float = 2.66,
        secondary_loss_weight: float = 0.1,
        secondary_mlp_ratio: int = 4,
        position_noise: float = 0.0025,
        init_std: float = 0.02,
        init_cutoff_factor: float = 3.0,
    ) -> None:
        super().__init__()
        if (
            not isinstance(encoder, REVE)
            or not isinstance(encoder.final_layer, nn.Identity)
            or encoder.use_attention_pooling
        ):
            raise ValueError(
                "encoder must be a REVE built with n_outputs=None and "
                f"attention_pooling=False, got {encoder!r}."
            )
        dim = encoder.embed_dim
        decoder_dim = dim if decoder_embed_dim is None else decoder_embed_dim
        positive = dict(
            decoder_embed_dim=decoder_dim,
            decoder_depth=decoder_depth,
            decoder_heads=decoder_heads,
            decoder_head_dim=decoder_head_dim,
            decoder_mlp_dim_ratio=decoder_mlp_dim_ratio,
            secondary_mlp_ratio=secondary_mlp_ratio,
            init_std=init_std,
            init_cutoff_factor=init_cutoff_factor,
        )
        for name, value in positive.items():
            if not value > 0:
                raise ValueError(f"{name} must be positive, got {value}.")
        for name, value in dict(
            secondary_loss_weight=secondary_loss_weight, position_noise=position_noise
        ).items():
            if not value >= 0:
                raise ValueError(f"{name} must be non-negative, got {value}.")
        if secondary_loss_weight > 0 and decoder_dim != dim:
            raise ValueError(
                f"decoder_embed_dim ({decoder_dim}) must equal the encoder's "
                f"embed_dim ({dim}) when secondary_loss_weight > 0."
            )
        self.secondary_loss_weight = secondary_loss_weight
        self.position_noise = position_noise

        self.encoder = encoder
        self.decoder = TransformerBackbone(
            dim=decoder_dim,
            depth=decoder_depth,
            heads=decoder_heads,
            head_dim=decoder_head_dim,
            mlp_dim=int(decoder_dim * decoder_mlp_dim_ratio),
            geglu=True,
        )
        self.mask_token = nn.Parameter(torch.zeros(decoder_dim))
        same = decoder_dim == dim
        self.enc_to_dec = nn.Identity() if same else nn.Linear(dim, decoder_dim)
        self.pos_enc_to_dec = nn.Identity() if same else nn.Linear(dim, decoder_dim)
        self.to_pixels = nn.Linear(decoder_dim, encoder.patch_size)
        if secondary_loss_weight > 0:
            self.cls_query_token = nn.Parameter(torch.zeros(1, 1, dim))
            self.cls_to_pixels = nn.Sequential(
                nn.Linear(dim, secondary_mlp_ratio * dim, bias=False),
                nn.ReLU(),
                nn.Linear(secondary_mlp_ratio * dim, encoder.patch_size),
            )

        bound = init_cutoff_factor * init_std
        trunc = partial(nn.init.trunc_normal_, std=init_std, a=-bound, b=bound)
        for transformer in (encoder.transformer, self.decoder):
            transformer.apply(
                partial(init_weights_, weights={nn.Linear: trunc}, norms=())
            )
        trunc(self.mask_token)
        if secondary_loss_weight > 0:
            trunc(self.cls_query_token)

    def forward(
        self,
        x: torch.Tensor,
        pos: torch.Tensor,
        masked: torch.Tensor,
        unmasked: torch.Tensor,
    ) -> torch.Tensor:
        """Pretraining loss of a batch.

        Parameters
        ----------
        x : torch.Tensor
            EEG ``(batch, n_chans, n_times)``.
        pos : torch.Tensor
            Electrode positions ``(batch, n_chans, 3)`` in meters.
        masked, unmasked : torch.Tensor
            ``(batch, M)`` and ``(batch, V)`` indices of the hidden and visible
            tokens, channel ``c``, patch ``t`` at ``c * n_patches + t``: the
            results of :func:`braindecode.models.reve.reve_block_masks` stacked
            over the batch.

        Returns
        -------
        torch.Tensor
            The scalar loss.
        """
        encoder = self.encoder
        step = encoder.patch_size - encoder.patch_overlap
        # Patches as REVE.forward cuts them: (batch, n_chans, n_patches, patch_size)
        x = pad_or_crop_to_patches(
            x, encoder.patch_size, encoder.on_non_divisible, step
        )
        patches = x.unfold(dimension=2, size=encoder.patch_size, step=step)
        batch, n_chans, n_patches, _ = patches.shape
        # Tokens channel-major, as REVE.forward: (batch, N, patch_size)
        patches = patches.flatten(1, 2)
        if self.training:  # one jitter per channel, shared by the batch
            noise = torch.randn(n_chans, 3, device=pos.device, dtype=pos.dtype)
            pos = pos + self.position_noise * noise
        # 4D positional embedding: (batch, N, embed_dim)
        pos = FourierEmb4D.add_time_patch(pos, n_patches)
        pos_embed = encoder.ln(
            encoder.fourier4d(pos).to(x.dtype) + encoder.mlp4d(pos.to(x.dtype))
        )
        tokens = encoder.to_patch_embedding(patches) + pos_embed
        rows = torch.arange(batch, device=x.device)[:, None]
        # Encoder on the visible tokens: depth + 1 outputs of (batch, V, embed_dim)
        layers = encoder.transformer(tokens[rows, unmasked], True)
        # Decoder input, zero where no mask names a token: (batch, N, decoder_embed_dim)
        dec_pos = self.pos_enc_to_dec(pos_embed)
        decoder_in = torch.zeros_like(dec_pos)
        decoder_in[rows, unmasked] = (
            self.enc_to_dec(layers[-1]) + dec_pos[rows, unmasked]
        )
        decoder_in[rows, masked] = self.mask_token + dec_pos[rows, masked]
        # Reconstruction of the hidden patches: (batch, M, patch_size)
        target = patches[rows, masked]
        pred = self.to_pixels(self.decoder(decoder_in)[rows, masked])
        loss = F.l1_loss(pred, target)
        if self.training and self.secondary_loss_weight > 0:
            # Attention pooling of every layer's tokens: (batch, 1, embed_dim)
            layer_tokens = torch.cat(layers, dim=1)
            query = self.cls_query_token.expand(batch, -1, -1)
            # reve_eeg's matmul and softmax, not SDPA: autocast keeps this softmax in float32 under fp16
            scores = query @ layer_tokens.transpose(-1, -2) / encoder.embed_dim**0.5
            context = torch.softmax(scores, dim=-1) @ layer_tokens
            # The pooled context at each hidden position: (batch, M, patch_size)
            pred_cls = self.cls_to_pixels(context + dec_pos[rows, masked])
            loss = loss + self.secondary_loss_weight * F.l1_loss(pred_cls, target)
        return loss
