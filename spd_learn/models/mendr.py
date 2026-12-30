# Copyright (c) 2024-now SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause
#
# Adapted from the MIT-licensed MENDR reference implementation
# (Copyright (c) 2026 Matthew Chen, Micky C. Nnamdi, Benoit Louis Marteau,
# Shaun Qien Yeau Tan, J. Ben Tamo, May Dongmei Wang;
# https://github.com/MatthewChen37/MENDR-Manifold-Embedded-Neural-Data-Representations).
"""Manifold-Embedded Neural Data Representations (MENDR).

Implements the MENDR foundation model :cite:p:`chen2025mendr,chen2026mendr`.
"""

from __future__ import annotations

import math

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from spd_learn.functional import matrix_log, sample_covariance, sym_to_upper


FILTER_PLANS: dict[str, tuple[tuple[float, float], ...]] = {
    "canonical4": ((1.0, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0)),
    "gamma4": ((4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 45.0)),
}


class _ChannelAgnosticSpatialProj(nn.Module):
    """Cross-attention projection from arbitrary input channels to virtual electrodes.

    Maps ``(batch, n_chans, n_times)`` to ``(batch, d_spatial, n_times)`` by
    combining per-channel mean amplitudes with learned slot embeddings (and
    optional 3D Fourier coordinate encodings) and mixing raw channels with
    cross-attention weights from ``d_spatial`` virtual electrode queries.
    """

    _fourier_freqs: torch.Tensor

    def __init__(
        self,
        d_spatial: int,
        d_key: int,
        n_heads: int,
        max_channels: int,
        *,
        device: Optional[Union[torch.device, str]] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> None:
        super().__init__()
        if d_spatial < 1 or d_key < 1 or n_heads < 1 or max_channels < 1:
            raise ValueError(
                "d_spatial, d_key, n_heads, and max_channels must be positive integers."
            )
        if d_key % n_heads != 0:
            raise ValueError(
                f"ca_d_key ({d_key}) must be divisible by ca_n_heads ({n_heads})."
            )
        factory: dict[str, Any] = {"device": device, "dtype": dtype}
        self.d_spatial = d_spatial
        self.d_key = d_key
        self.max_channels = max_channels

        self.virtual_electrodes = nn.Parameter(
            torch.randn(1, d_spatial, d_key, **factory) * 0.02
        )
        self.channel_pos_embed = nn.Parameter(
            torch.randn(max_channels, d_key, **factory) * 0.02
        )
        self.channel_encoder = nn.Sequential(
            nn.Linear(1 + d_key, d_key, **factory),
            nn.GELU(),
            nn.Linear(d_key, d_key, **factory),
        )
        freqs = (2.0 ** torch.arange(4, device=device, dtype=torch.float32)) * math.pi
        if dtype is not None:
            freqs = freqs.to(dtype=dtype)
        self.register_buffer("_fourier_freqs", freqs)
        self.coord_encoder = nn.Sequential(
            nn.Linear(3 * 4 * 2, d_key, **factory),
            nn.GELU(),
            nn.Linear(d_key, d_key, **factory),
        )
        self.cross_attn = nn.MultiheadAttention(
            d_key, n_heads, batch_first=True, **factory
        )
        self.norm = nn.LayerNorm(d_key, **factory)
        self.out_norm = nn.LayerNorm(d_spatial, **factory)

    def _channel_positions(self, n_channels: int) -> torch.Tensor:
        if n_channels <= self.max_channels:
            return self.channel_pos_embed[:n_channels]
        pos = self.channel_pos_embed.unsqueeze(0).permute(0, 2, 1)
        return (
            F.interpolate(pos, size=n_channels, mode="linear", align_corners=True)
            .squeeze(0)
            .permute(1, 0)
        )

    def _encode_coords(self, coords: torch.Tensor, batch_size: int) -> torch.Tensor:
        if coords.ndim == 2:
            coords = coords.unsqueeze(0).expand(batch_size, -1, -1)
        if coords.ndim != 3 or coords.shape[-1] != 3:
            raise ValueError(
                "coords must have shape (n_chans, 3) or (batch, n_chans, 3), "
                f"got {tuple(coords.shape)}."
            )
        angles = coords.to(dtype=self._fourier_freqs.dtype).unsqueeze(
            -1
        ) * self._fourier_freqs.view(1, 1, 1, -1)
        fourier = torch.cat([angles.sin(), angles.cos()], dim=-1).flatten(start_dim=-2)
        return self.coord_encoder(fourier)

    def forward(
        self, x: torch.Tensor, coords: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        batch_size, n_channels, _ = x.shape
        ch_pos = (
            self._channel_positions(n_channels).unsqueeze(0).expand(batch_size, -1, -1)
        )
        x_with_pos = torch.cat([x.mean(dim=-1, keepdim=True), ch_pos], dim=-1)
        channel_feats = self.channel_encoder(x_with_pos)
        if coords is not None:
            if coords.shape[-2] != n_channels:
                raise ValueError(
                    f"coords channel count ({coords.shape[-2]}) does not match "
                    f"input ({n_channels})."
                )
            channel_feats = channel_feats + self._encode_coords(coords, batch_size)
        queries = self.virtual_electrodes.expand(batch_size, -1, -1)
        attn_out, _ = self.cross_attn(queries, channel_feats, channel_feats)
        attn_out = self.norm(attn_out + queries)
        mix = torch.bmm(attn_out, channel_feats.transpose(1, 2)) / math.sqrt(self.d_key)
        mix = F.softmax(mix, dim=-1)
        out = torch.bmm(mix, x)
        return self.out_norm(out.permute(0, 2, 1)).permute(0, 2, 1)


class _SincFilterBank(nn.Module):
    """Learnable Hamming-windowed SincNet bandpass filter bank."""

    window: torch.Tensor
    n_: torch.Tensor

    def __init__(
        self,
        n_filters: int,
        kernel_size: int,
        sfreq: float,
        min_freq: float,
        min_band: float,
        bands: Optional[Sequence[tuple[float, float]]],
        *,
        device: Optional[Union[torch.device, str]] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> None:
        super().__init__()
        if n_filters < 1:
            raise ValueError("n_filters must be a positive integer.")
        if kernel_size < 3 or kernel_size % 2 == 0:
            raise ValueError(
                f"filter_kernel_size must be an odd integer >= 3, got {kernel_size}."
            )
        if sfreq <= 0:
            raise ValueError(f"sfreq must be positive, got {sfreq}.")
        if min_freq <= 0 or min_band <= 0:
            raise ValueError("min_freq and min_band must be positive.")

        self.n_filters = n_filters
        self.kernel_size = kernel_size
        self.sfreq = float(sfreq)
        self.min_freq = float(min_freq)
        self.min_band = float(min_band)

        nyquist = self.sfreq / 2.0
        resolved_bands: Sequence[tuple[float, float]]
        if bands is not None:
            if len(bands) != n_filters:
                raise ValueError(f"{len(bands)} bands given for n_filters={n_filters}.")
            resolved_bands = bands
        elif n_filters == 4 and nyquist >= 30.0 - 1e-6:
            resolved_bands = FILTER_PLANS["canonical4"]
        else:
            raise ValueError(
                f"Explicit `bands` must be provided when n_filters={n_filters} "
                f"or sfreq={sfreq} Hz < 60 Hz."
            )

        for lo, hi in resolved_bands:
            if (
                lo < self.min_freq - 1e-6
                or (hi - lo) < self.min_band - 1e-6
                or hi > nyquist + 1e-6
            ):
                raise ValueError(
                    f"Band ({lo}, {hi}) Hz is not representable with "
                    f"min_freq={self.min_freq}, min_band={self.min_band}, "
                    f"and Nyquist={nyquist} Hz."
                )

        param_dtype = torch.float32 if dtype is None else dtype
        init_low = [lo - self.min_freq for lo, _ in resolved_bands]
        init_band = [(hi - lo) - self.min_band for lo, hi in resolved_bands]
        self.low_hz = nn.Parameter(
            torch.tensor(init_low, device=device, dtype=param_dtype)
        )
        self.band_hz = nn.Parameter(
            torch.tensor(init_band, device=device, dtype=param_dtype)
        )

        n = torch.arange(0, kernel_size, device=device, dtype=param_dtype)
        window = 0.54 - 0.46 * torch.cos(2.0 * math.pi * n / (kernel_size - 1))
        self.register_buffer("window", window)
        half = (kernel_size - 1) / 2.0
        grid = torch.arange(-half, half + 1.0, device=device, dtype=param_dtype)
        n_ = 2.0 * math.pi * grid / self.sfreq
        self.register_buffer("n_", n_)

    @staticmethod
    def _sinc(x: torch.Tensor) -> torch.Tensor:
        mask = x == 0
        safe = torch.where(mask, torch.ones_like(x), x)
        return torch.where(mask, torch.ones_like(x), torch.sin(safe) / safe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        low = self.min_freq + torch.abs(self.low_hz)
        high = torch.clamp(
            low + self.min_band + torch.abs(self.band_hz), max=self.sfreq / 2.0
        )
        filters = []
        for idx in range(self.n_filters):
            low_pass_hi = 2.0 * high[idx] * self._sinc(self.n_ * high[idx])
            low_pass_lo = 2.0 * low[idx] * self._sinc(self.n_ * low[idx])
            bp = (low_pass_hi - low_pass_lo) * self.window
            bp = bp / (bp.abs().sum() + 1e-8)
            filters.append(bp)
        filt = torch.stack(filters).unsqueeze(1).to(dtype=x.dtype)

        batch_size, n_channels, n_times = x.shape
        out = F.conv1d(
            x.reshape(batch_size * n_channels, 1, n_times),
            filt,
            padding=self.kernel_size // 2,
        )
        return out.reshape(batch_size, n_channels, self.n_filters, n_times).permute(
            0, 2, 1, 3
        )


class _WindowedCovarianceSPD(nn.Module):
    """Sliding-window unit-trace regularized SPD covariance estimator."""

    def __init__(
        self, window_samples: int, stride_samples: int, cov_ridge: float
    ) -> None:
        super().__init__()
        if window_samples < 1 or stride_samples < 1:
            raise ValueError("window_samples and stride_samples must be positive.")
        if cov_ridge <= 0:
            raise ValueError(f"cov_ridge must be positive, got {cov_ridge}.")
        self.window_samples = window_samples
        self.stride_samples = stride_samples
        self.cov_ridge = float(cov_ridge)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, n_channels, n_times = x.shape
        win = min(self.window_samples, n_times)
        stride = min(self.stride_samples, win)
        windows = x.unfold(2, win, stride).permute(0, 2, 1, 3)
        if win > 1:
            covs = sample_covariance(windows)
        else:
            centered = windows - windows.mean(dim=-1, keepdim=True)
            covs = centered @ centered.mT
        trace = covs.diagonal(dim1=-2, dim2=-1).sum(-1, keepdim=True).unsqueeze(-1)
        covs = covs / trace.clamp(min=1e-30)
        eye = torch.eye(n_channels, device=x.device, dtype=x.dtype).reshape(
            1, 1, n_channels, n_channels
        )
        return covs + self.cov_ridge * eye


class _LogEuclideanEmbedding(nn.Module):
    r"""Isometric Log-Euclidean SPD-to-tangent token projection.

    Applies :class:`~spd_learn.functional.matrix_log` and
    :func:`~spd_learn.functional.sym_to_upper` (with :math:`\sqrt{2}` off-diagonal
    scaling) while keeping the ``row_idx`` and ``col_idx`` upper-triangular index
    buffers of the released MENDR checkpoints for strict ``state_dict`` loading.
    """

    row_idx: torch.Tensor
    col_idx: torch.Tensor

    def __init__(
        self,
        spd_dim: int,
        *,
        device: Optional[Union[torch.device, str]] = None,
    ) -> None:
        super().__init__()
        self.spd_dim = spd_dim
        self.vec_dim = spd_dim * (spd_dim + 1) // 2
        row_idx, col_idx = torch.triu_indices(spd_dim, spd_dim, device=device)
        self.register_buffer("row_idx", row_idx)
        self.register_buffer("col_idx", col_idx)

    def forward(self, spd: torch.Tensor) -> torch.Tensor:
        log_spd = matrix_log.apply(spd)
        return sym_to_upper(log_spd, preserve_norm=True, upper=True)


class _SpatialTransformer(nn.Module):
    """Transformer encoder over Log-Euclidean SPD tokens with attention pooling."""

    def __init__(
        self,
        vec_dim: int,
        d_model: int,
        n_heads: int,
        n_layers: int,
        max_tokens: int,
        dropout: float,
        *,
        device: Optional[Union[torch.device, str]] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> None:
        super().__init__()
        if d_model < 1 or n_heads < 1 or n_layers < 1 or max_tokens < 1:
            raise ValueError(
                "d_model, n_heads, n_transformer_layers, and max_tokens "
                "must be positive."
            )
        if d_model % n_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by n_heads ({n_heads})."
            )
        factory: dict[str, Any] = {"device": device, "dtype": dtype}
        self.d_model = d_model
        self.max_tokens = max_tokens
        self.input_proj = nn.Linear(vec_dim, d_model, **factory)
        self.input_norm = nn.LayerNorm(d_model, **factory)
        self.pos_embed = nn.Parameter(
            torch.randn(1, max_tokens, d_model, **factory) * 0.02
        )
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            **factory,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.attn_pool_query = nn.Parameter(
            torch.randn(1, 1, d_model, **factory) * 0.02
        )
        self.attn_pool = nn.MultiheadAttention(
            d_model, num_heads=1, batch_first=True, **factory
        )

    def encode_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        _, n_tokens, _ = tokens.shape
        if n_tokens > self.max_tokens:
            raise ValueError(
                f"SPD token sequence length ({n_tokens}) exceeds "
                f"max_tokens ({self.max_tokens})."
            )
        projected = (
            self.input_norm(self.input_proj(tokens)) + self.pos_embed[:, :n_tokens, :]
        )
        return self.transformer(projected)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        encoded = self.encode_tokens(tokens)
        query = self.attn_pool_query.expand(encoded.shape[0], -1, -1)
        pooled, _ = self.attn_pool(query, encoded, encoded)
        return pooled.squeeze(1)


class _TemporalPath(nn.Module):
    """Temporal convolutional path (v1, used in pretraining and downstream tasks)."""

    def __init__(
        self,
        n_channels: int,
        d_temporal: int,
        kernel_size: int,
        n_layers: int,
        *,
        device: Optional[Union[torch.device, str]] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> None:
        super().__init__()
        if d_temporal < 2 or kernel_size < 1 or n_layers < 1:
            raise ValueError(
                "d_temporal >= 2, temporal_kernel >= 1, and "
                "n_temporal_layers >= 1 are required."
            )
        factory: dict[str, Any] = {"device": device, "dtype": dtype}
        self.d_temporal = d_temporal
        layers: list[nn.Module] = []
        for idx in range(n_layers):
            in_ch = n_channels if idx == 0 else d_temporal
            groups = 1 if idx == 0 else d_temporal
            layers.extend(
                [
                    nn.Conv1d(
                        in_ch,
                        d_temporal,
                        kernel_size,
                        padding=kernel_size // 2,
                        groups=groups,
                        **factory,
                    ),
                    nn.BatchNorm1d(d_temporal, **factory),
                    nn.GELU(),
                ]
            )
        self.conv = nn.Sequential(*layers)
        self.attn_weights = nn.Sequential(
            nn.Linear(d_temporal, d_temporal // 2, **factory),
            nn.Tanh(),
            nn.Linear(d_temporal // 2, 1, **factory),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat_t = self.conv(x).transpose(1, 2)
        attn = F.softmax(self.attn_weights(feat_t), dim=1)
        return (feat_t * attn).sum(dim=1)


class _TemporalPathV2(nn.Module):
    """Multi-scale segmented temporal path (v2, used on SEED-V)."""

    def __init__(
        self,
        n_channels: int,
        d_temporal: int,
        n_temporal_windows: int,
        n_heads: int,
        n_transformer_layers: int,
        dropout: float,
        *,
        device: Optional[Union[torch.device, str]] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> None:
        super().__init__()
        if d_temporal < 4 or d_temporal % 4 != 0:
            raise ValueError(
                f"d_temporal ({d_temporal}) must be divisible by 4 "
                "when temporal_version=2."
            )
        if d_temporal % n_heads != 0:
            raise ValueError(
                f"d_temporal ({d_temporal}) must be divisible by "
                f"temporal_v2_heads ({n_heads})."
            )
        if n_temporal_windows < 1 or n_transformer_layers < 1:
            raise ValueError(
                "n_temporal_windows and temporal_v2_layers must be positive."
            )
        factory: dict[str, Any] = {"device": device, "dtype": dtype}
        self.d_temporal = d_temporal
        self.n_temporal_windows = n_temporal_windows
        half = d_temporal // 2
        quarter = d_temporal // 4
        self.conv_small = nn.Sequential(
            nn.Conv1d(n_channels, half, kernel_size=7, padding=3, **factory),
            nn.BatchNorm1d(half, **factory),
            nn.GELU(),
        )
        self.conv_medium = nn.Sequential(
            nn.Conv1d(n_channels, quarter, kernel_size=31, padding=15, **factory),
            nn.BatchNorm1d(quarter, **factory),
            nn.GELU(),
        )
        self.conv_large = nn.Sequential(
            nn.Conv1d(n_channels, quarter, kernel_size=65, padding=32, **factory),
            nn.BatchNorm1d(quarter, **factory),
            nn.GELU(),
        )
        self.conv2 = nn.Sequential(
            nn.Conv1d(
                d_temporal,
                d_temporal,
                kernel_size=15,
                padding=7,
                groups=d_temporal,
                **factory,
            ),
            nn.BatchNorm1d(d_temporal, **factory),
            nn.GELU(),
            nn.Conv1d(d_temporal, d_temporal, kernel_size=1, **factory),
            nn.BatchNorm1d(d_temporal, **factory),
            nn.GELU(),
        )
        self.pos_embed = nn.Parameter(
            torch.randn(1, n_temporal_windows, d_temporal, **factory) * 0.02
        )
        layer = nn.TransformerEncoderLayer(
            d_model=d_temporal,
            nhead=n_heads,
            dim_feedforward=d_temporal * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            **factory,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=n_transformer_layers)
        self.attn_pool_query = nn.Parameter(
            torch.randn(1, 1, d_temporal, **factory) * 0.02
        )
        self.attn_pool = nn.MultiheadAttention(
            d_temporal, num_heads=1, batch_first=True, **factory
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, _, n_times = x.shape
        feat = torch.cat(
            [self.conv_small(x), self.conv_medium(x), self.conv_large(x)], dim=1
        )
        feat = self.conv2(feat)
        n_win = self.n_temporal_windows
        seg_len = n_times // n_win
        if seg_len > 0 and n_times >= n_win:
            feat_windows = (
                feat[:, :, : seg_len * n_win]
                .reshape(batch_size, self.d_temporal, n_win, seg_len)
                .mean(dim=-1)
            )
        else:
            feat_windows = F.adaptive_avg_pool1d(feat, n_win)
        feat_windows = feat_windows.transpose(1, 2) + self.pos_embed[:, :n_win, :]
        encoded = self.transformer(feat_windows)
        query = self.attn_pool_query.expand(batch_size, -1, -1)
        pooled, _ = self.attn_pool(query, encoded, encoded)
        return pooled.squeeze(1)


class MENDR(nn.Module):
    r"""Manifold-Embedded Neural Data Representations (MENDR).

    Implements the channel-agnostic SPD foundation model MENDR
    :cite:p:`chen2025mendr,chen2026mendr`, combining cross-attention spatial
    standardization, a learnable SincNet bandpass filter bank, sliding-window
    unit-trace SPD covariance tokens embedded via the isometric Log-Euclidean
    map, a spatial Transformer encoder, and a parallel convolutional temporal
    stream.

    .. figure:: /_static/models/mendr.png
        :align: center
        :alt: MENDR Architecture

    **Architecture Overview**

    Given raw multi-channel neural recordings
    :math:`X \in \mathbb{R}^{B \times C \times T}` with any channel count
    :math:`C \ge 1`:

    1. **Channel-Agnostic Spatial Projection:** ``d_spatial`` learned virtual
       electrode queries attend to the :math:`C` input channels (encoded by mean
       amplitude, slot embeddings, and optional 3D Fourier coordinates) to mix
       raw waveforms into :math:`\tilde{X} \in \mathbb{R}^{B \times D_s \times T}`.
    2. **Learnable Sinc Filter Bank:** ``n_filters`` (:math:`K`) Hamming-windowed
       bandpass filters decompose :math:`\tilde{X}` into band-limited signals
       :math:`X_k \in \mathbb{R}^{B \times D_s \times T}` for :math:`k = 1, \dots, K`.
    3. **Windowed SPD Covariance & Log-Euclidean Tokenization:** Each band is
       segmented into :math:`W` sliding windows of width ``window_samples`` and
       stride ``stride_samples``. Sample covariances
       (:func:`~spd_learn.functional.sample_covariance`) are normalized to unit
       trace and regularized on the SPD cone
       :math:`\Sigma_{k,w} = C_{k,w} / \operatorname{tr}(C_{k,w}) + \varepsilon I`,
       then mapped to isometric tangent vectors of dimension
       :math:`D_s (D_s + 1) / 2` via :class:`~spd_learn.functional.matrix_log`
       and :func:`~spd_learn.functional.sym_to_upper` (:math:`\sqrt{2}`
       off-diagonal scaling).
    4. **Spatial SPD Transformer & Parallel Temporal Path:** Concatenated SPD
       tokens :math:`(B, K W, D_s (D_s + 1) / 2)` are contextualized by an
       ``n_transformer_layers``-layer Transformer and attention-pooled to
       :math:`\mathbb{R}^{B \times d_{\text{model}}}`, while ``temporal_path``
       encodes within-band waveform dynamics averaged over the :math:`K` bands
       into :math:`\mathbb{R}^{B \times d_{\text{temporal}}}`.
    5. **Classification Head:** Concatenates spatial and temporal embeddings into
       :math:`\mathbb{R}^{B \times (d_{\text{model}} + d_{\text{temporal}})}`
       and applies ``Linear -> LayerNorm -> GELU -> Dropout -> Linear`` to output
       class logits :math:`(B, \text{n\_outputs})`.

    Parameters
    ----------
    n_chans : int, default=22
        Nominal number of input channels (stored for estimator compatibility;
        ``forward`` accepts any channel count ``C >= 1``).
    n_outputs : int, default=4
        Number of output classes.
    sfreq : float, default=200.0
        Sampling frequency in Hz (200 Hz in TUH pretraining). Must be at least
        ``60.0`` Hz when using the default 4-band ``(1-4, 4-8, 8-13, 13-30)`` Hz
        filter bank without custom ``bands``.
    d_spatial : int, default=32
        Number of virtual electrodes and SPD matrix size (:math:`32 \times 32`
        matrices yield :math:`528`-dimensional Log-Euclidean tokens).
    n_filters : int, default=4
        Number of learnable SincNet bandpass filters.
    filter_kernel_size : int, default=65
        Odd FIR kernel width of the SincNet bandpass filters.
    min_freq : float, default=1.0
        Minimum lower cutoff frequency in Hz for the SincNet filter bank.
    min_band : float, default=2.0
        Minimum passband bandwidth in Hz for the SincNet filter bank.
    bands : sequence of tuple[float, float], optional
        Explicit initial ``(low_hz, high_hz)`` passbands. Defaults to
        ``((1.0, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0))`` when
        ``n_filters=4``.
    window_samples : int, default=64
        Sliding covariance window length in samples (320 ms at 200 Hz).
    stride_samples : int, default=32
        Sliding covariance stride in samples (160 ms at 200 Hz).
    cov_ridge : float, default=1e-3
        Diagonal ridge added after unit-trace normalization.
    d_model : int, default=128
        Hidden dimension of the SPD token Transformer.
    n_heads : int, default=4
        Number of attention heads in the SPD token Transformer.
    n_transformer_layers : int, default=4
        Number of encoder layers in the SPD token Transformer.
    max_tokens : int, default=2000
        Maximum SPD token sequence length ``n_filters * n_windows``.
    d_temporal : int, default=64
        Embedding width of the parallel convolutional temporal path.
    temporal_kernel : int, default=15
        Kernel width of the 1D convolutions when ``temporal_version=1``.
    n_temporal_layers : int, default=2
        Number of convolutional blocks when ``temporal_version=1``.
    temporal_version : {1, 2}, default=1
        Temporal path variant: ``1`` (depthwise-separable Conv1d + attention
        pooling, matching ``pretrained.pth``) or ``2`` (multi-scale Conv1d +
        segmented Transformer, used on SEED-V).
    n_temporal_windows : int, default=8
        Number of temporal segments when ``temporal_version=2``.
    temporal_v2_heads : int, default=4
        Attention heads in the segmented temporal Transformer (``temporal_version=2``).
    temporal_v2_layers : int, default=2
        Encoder layers in the segmented temporal Transformer (``temporal_version=2``).
    ca_d_key : int, default=64
        Query/key dimension of the channel-agnostic spatial cross-attention.
    ca_n_heads : int, default=4
        Number of heads in the channel-agnostic spatial cross-attention.
    max_channels : int, default=128
        Number of learned channel-order slot embeddings (linearly interpolated
        when input channels exceed ``max_channels``).
    dropout : float, default=0.1
        Dropout probability in the spatial Transformer and classification head.
    device : torch.device or str, optional
        Device on which to allocate parameters and buffers.
    dtype : torch.dtype, optional
        Data type for model parameters and buffers.

    Notes
    -----
    The submodule attribute names (``spatial_proj``, ``filter_bank``,
    ``windowed_cov``, ``log_embed``, ``spatial_transformer``, ``temporal_path``,
    ``classifier``) match the official MIT-licensed MENDR release
    (``MatthewChen37/MENDR-Manifold-Embedded-Neural-Data-Representations``), so
    fine-tuned checkpoints load with ``model.load_state_dict(state, strict=True)``
    and self-supervised TUH encoder checkpoints (``pretrained.pth``) load via
    :meth:`load_pretrained_encoder`.

    See Also
    --------
    :class:`~spd_learn.models.MAtt` : Manifold attention over SPD patches.
    :class:`~spd_learn.models.SPDTransNet` : Structure-preserving SPD token Transformer.
    :class:`~spd_learn.modules.LogEig` : Matrix-logarithm tangent space layer.

    Examples
    --------
    >>> import torch
    >>> from spd_learn.models import MENDR
    >>> model = MENDR(n_chans=19, n_outputs=2, sfreq=200.0)
    >>> x = torch.randn(2, 19, 400)
    >>> logits = model(x)
    >>> logits.shape
    torch.Size([2, 2])
    >>> # Channel-agnostic inference on a 64-channel montage with the same instance
    >>> model(torch.randn(2, 64, 400)).shape
    torch.Size([2, 2])
    """

    def __init__(
        self,
        n_chans: int = 22,
        n_outputs: int = 4,
        sfreq: float = 200.0,
        *,
        d_spatial: int = 32,
        n_filters: int = 4,
        filter_kernel_size: int = 65,
        min_freq: float = 1.0,
        min_band: float = 2.0,
        bands: Optional[Sequence[tuple[float, float]]] = None,
        window_samples: int = 64,
        stride_samples: int = 32,
        cov_ridge: float = 1e-3,
        d_model: int = 128,
        n_heads: int = 4,
        n_transformer_layers: int = 4,
        max_tokens: int = 2000,
        d_temporal: int = 64,
        temporal_kernel: int = 15,
        n_temporal_layers: int = 2,
        temporal_version: int = 1,
        n_temporal_windows: int = 8,
        temporal_v2_heads: int = 4,
        temporal_v2_layers: int = 2,
        ca_d_key: int = 64,
        ca_n_heads: int = 4,
        max_channels: int = 128,
        dropout: float = 0.1,
        device: Optional[Union[torch.device, str]] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> None:
        super().__init__()
        if n_chans < 1 or n_outputs < 1:
            raise ValueError("n_chans and n_outputs must be positive integers.")
        if temporal_version not in (1, 2):
            raise ValueError(
                f"temporal_version must be 1 or 2, got {temporal_version}."
            )
        if not 0.0 <= dropout <= 1.0:
            raise ValueError(f"dropout must be in [0, 1], got {dropout}.")

        factory: dict[str, Any] = {"device": device, "dtype": dtype}
        self.n_chans = n_chans
        self.n_outputs = n_outputs
        self.sfreq = float(sfreq)
        self.d_spatial = d_spatial
        self.n_filters = n_filters
        self.d_model = d_model
        self.d_temporal = d_temporal
        self.temporal_version = temporal_version

        self.spatial_proj = _ChannelAgnosticSpatialProj(
            d_spatial=d_spatial,
            d_key=ca_d_key,
            n_heads=ca_n_heads,
            max_channels=max_channels,
            **factory,
        )
        self.filter_bank = _SincFilterBank(
            n_filters=n_filters,
            kernel_size=filter_kernel_size,
            sfreq=sfreq,
            min_freq=min_freq,
            min_band=min_band,
            bands=bands,
            **factory,
        )
        self.windowed_cov = _WindowedCovarianceSPD(
            window_samples=window_samples,
            stride_samples=stride_samples,
            cov_ridge=cov_ridge,
        )
        self.log_embed = _LogEuclideanEmbedding(d_spatial, device=device)
        self.spatial_transformer = _SpatialTransformer(
            vec_dim=self.log_embed.vec_dim,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_transformer_layers,
            max_tokens=max_tokens,
            dropout=dropout,
            **factory,
        )
        if temporal_version == 2:
            self.temporal_path: nn.Module = _TemporalPathV2(
                n_channels=d_spatial,
                d_temporal=d_temporal,
                n_temporal_windows=n_temporal_windows,
                n_heads=temporal_v2_heads,
                n_transformer_layers=temporal_v2_layers,
                dropout=dropout,
                **factory,
            )
        else:
            self.temporal_path = _TemporalPath(
                n_channels=d_spatial,
                d_temporal=d_temporal,
                kernel_size=temporal_kernel,
                n_layers=n_temporal_layers,
                **factory,
            )

        fusion_dim = d_model + d_temporal
        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim, **factory),
            nn.LayerNorm(fusion_dim, **factory),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, n_outputs, **factory),
        )

    @property
    def feature_dim(self) -> int:
        """Dimension ``d_model + d_temporal`` of :meth:`forward_features`."""
        return self.d_model + self.d_temporal

    def forward_features(
        self, x: torch.Tensor, coords: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Extract fused spatial-SPD and temporal embeddings before ``classifier``.

        Parameters
        ----------
        x : torch.Tensor
            Input signal tensor of shape ``(batch_size, n_chans, n_times)``.
        coords : torch.Tensor, optional
            Optional 3D sensor coordinates of shape ``(n_chans, 3)`` or
            ``(batch_size, n_chans, 3)``.

        Returns
        -------
        torch.Tensor
            Fused representation of shape ``(batch_size, d_model + d_temporal)``.
        """
        if x.ndim != 3:
            raise ValueError(
                "MENDR expects 3D input (batch, n_chans, n_times), "
                f"got shape {tuple(x.shape)}."
            )
        if x.shape[1] < 1 or x.shape[2] < 1:
            raise ValueError(
                "MENDR requires non-empty channel and time dimensions, "
                f"got {tuple(x.shape)}."
            )
        x_bands = self.filter_bank(self.spatial_proj(x, coords=coords))
        n_bands = x_bands.shape[1]
        tokens = torch.cat(
            [
                self.log_embed(self.windowed_cov(x_bands[:, band_idx]))
                for band_idx in range(n_bands)
            ],
            dim=1,
        )
        spatial = self.spatial_transformer(tokens)
        temporal = torch.stack(
            [self.temporal_path(x_bands[:, band_idx]) for band_idx in range(n_bands)],
            dim=1,
        ).mean(dim=1)
        return torch.cat([spatial, temporal], dim=1)

    def forward(
        self, x: torch.Tensor, coords: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Classify raw multi-channel signals.

        Parameters
        ----------
        x : torch.Tensor
            Input signal tensor of shape ``(batch_size, n_chans, n_times)``.
        coords : torch.Tensor, optional
            Optional 3D sensor coordinates of shape ``(n_chans, 3)`` or
            ``(batch_size, n_chans, 3)``.

        Returns
        -------
        torch.Tensor
            Class logits of shape ``(batch_size, n_outputs)``.
        """
        return self.classifier(self.forward_features(x, coords=coords))

    @torch.no_grad()
    def get_filter_frequencies(self) -> list[tuple[float, float]]:
        """Return realized ``(low_hz, high_hz)`` passband cutoffs of ``filter_bank``."""
        fb = self.filter_bank
        low = fb.min_freq + torch.abs(fb.low_hz)
        high = torch.clamp(
            low + fb.min_band + torch.abs(fb.band_hz), max=fb.sfreq / 2.0
        )
        return [
            (float(lo), float(hi))
            for lo, hi in zip(low.detach().cpu(), high.detach().cpu())
        ]

    @torch.no_grad()
    def set_filter_bands(
        self, plan: Union[str, Sequence[tuple[float, float]]]
    ) -> list[tuple[float, float]]:
        """Set ``filter_bank`` cutoffs to a named plan or ``(lo, hi)`` list.

        Parameters
        ----------
        plan : str or sequence of tuple[float, float]
            Named plan in :data:`FILTER_PLANS` (``"canonical4"`` or ``"gamma4"``)
            or an explicit sequence of ``(low_hz, high_hz)`` pairs.

        Returns
        -------
        list of tuple[float, float]
            Realized ``(low_hz, high_hz)`` cutoffs rounded to two decimals.
        """
        bands = FILTER_PLANS[plan] if isinstance(plan, str) else plan
        fb = self.filter_bank
        ref = _SincFilterBank(
            n_filters=fb.n_filters,
            kernel_size=fb.kernel_size,
            sfreq=fb.sfreq,
            min_freq=fb.min_freq,
            min_band=fb.min_band,
            bands=bands,
            device=fb.low_hz.device,
            dtype=fb.low_hz.dtype,
        )
        fb.low_hz.copy_(ref.low_hz)
        fb.band_hz.copy_(ref.band_hz)
        return [
            (round(lo, 2), round(hi, 2)) for lo, hi in self.get_filter_frequencies()
        ]

    def load_pretrained_encoder(
        self,
        checkpoint: Union[str, Path, Mapping[str, torch.Tensor]],
        *,
        map_location: Union[str, torch.device] = "cpu",
        skip_spatial_proj: bool = False,
    ) -> tuple[list[str], list[str], list[str]]:
        """Load an official MENDR pretrained encoder state dict or file.

        Copies matching encoder parameters into this model while keeping fixed
        FIR sampling buffers (``filter_bank.window``, ``filter_bank.n_``) at the
        target model's ``sfreq`` and ``dtype``.

        Parameters
        ----------
        checkpoint : str, pathlib.Path, or Mapping[str, torch.Tensor]
            Path to ``pretrained.pth`` (from
            ``MatthewChen37/MENDR-Manifold-Embedded-Neural-Data-Representations``)
            or an already loaded state dictionary.
        map_location : str or torch.device, default="cpu"
            Device mapping passed to :func:`torch.load` when ``checkpoint`` is a path.
        skip_spatial_proj : bool, default=False
            When ``True``, keeps ``spatial_proj`` freshly initialized (used in
            downstream protocols that re-learn the spatial projection from scratch).

        Returns
        -------
        loaded : list of str
            State-dict keys copied from ``checkpoint``.
        skipped : list of str
            Checkpoint keys skipped (fixed buffers, ``spatial_proj.*`` when
            ``skip_spatial_proj=True``, or mismatched heads).
        modules : list of str
            Sorted top-level module names that received pretrained tensors.
        """
        if isinstance(checkpoint, (str, Path)):
            raw_state = torch.load(
                checkpoint, map_location=map_location, weights_only=True
            )
        else:
            raw_state = checkpoint
        if not isinstance(raw_state, Mapping):
            raise TypeError(
                f"Expected a state_dict mapping in checkpoint, got {type(raw_state)!r}."
            )

        model_state = self.state_dict()
        skip_buffers = {"filter_bank.n_", "filter_bank.window"}
        loaded: list[str] = []
        skipped: list[str] = []

        for key, tensor in raw_state.items():
            if key in skip_buffers or (
                skip_spatial_proj and key.startswith("spatial_proj.")
            ):
                skipped.append(key)
            elif key in model_state and tensor.shape == model_state[key].shape:
                target = model_state[key]
                model_state[key] = tensor.to(device=target.device, dtype=target.dtype)
                loaded.append(key)
            elif (
                key in model_state
                and "pos_embed" in key
                and tensor.ndim == model_state[key].ndim
                and tensor.shape[1] <= model_state[key].shape[1]
                and tensor.shape[0] == model_state[key].shape[0]
                and tensor.shape[2] == model_state[key].shape[2]
            ):
                target = model_state[key].clone()
                target[:, : tensor.shape[1], :] = tensor.to(
                    device=target.device, dtype=target.dtype
                )
                model_state[key] = target
                loaded.append(key)
            else:
                skipped.append(key)

        if not loaded:
            raise RuntimeError(
                "No compatible MENDR encoder tensors found in checkpoint."
            )

        self.load_state_dict(model_state, strict=True)
        modules = sorted({k.split(".")[0] for k in loaded})
        return loaded, skipped, modules
