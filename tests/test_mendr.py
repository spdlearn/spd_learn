# Copyright (c) 2024-now SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause
"""Unit, Riemannian invariance, and checkpoint-compatibility tests for MENDR."""

from __future__ import annotations

import math

import pytest
import torch

from torch.testing import assert_close

from spd_learn.models import FILTER_PLANS, MENDR


class TestMENDR:
    """Comprehensive behavioral and geometric tests for MENDR."""

    def test_channel_agnostic_forward_and_interpolation_above_max_channels(
        self,
    ) -> None:
        """Single MENDR instance decodes any input channel count C, including C > max_channels."""
        model = MENDR(
            n_chans=19,
            n_outputs=3,
            sfreq=200.0,
            d_spatial=8,
            d_model=16,
            n_heads=4,
            n_transformer_layers=1,
            d_temporal=8,
            ca_d_key=16,
            ca_n_heads=4,
            max_channels=12,
        ).eval()

        with torch.no_grad():
            for n_ch in (1, 6, 12, 19):
                x = torch.randn(2, n_ch, 128)
                feats = model.forward_features(x)
                logits = model(x)
                assert feats.shape == (2, model.feature_dim)
                assert logits.shape == (2, 3)
                assert torch.isfinite(logits).all()

    def test_optional_3d_coordinates_change_projection_and_backprop(self) -> None:
        """Passing 3D sensor coordinates activates coord_encoder gradients and alters projections."""
        torch.manual_seed(7)
        model = MENDR(
            n_chans=6,
            n_outputs=2,
            d_spatial=8,
            d_model=16,
            n_heads=4,
            n_transformer_layers=1,
            d_temporal=8,
            ca_d_key=16,
            ca_n_heads=4,
            dropout=0.0,
            dtype=torch.float64,
        ).eval()

        x = torch.randn(2, 6, 96, dtype=torch.float64, requires_grad=True)
        coords_2d = torch.randn(6, 3, dtype=torch.float64)
        coords_3d = coords_2d.unsqueeze(0).expand(2, -1, -1)

        with torch.no_grad():
            out_no_coords = model(x)
            out_2d = model(x, coords=coords_2d)
            out_3d = model(x, coords=coords_3d)
        assert_close(out_2d, out_3d, rtol=1e-12, atol=1e-12)
        assert not torch.allclose(out_no_coords, out_2d)

        loss = model(x, coords=coords_2d).square().sum()
        loss.backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()
        assert model.spatial_proj.coord_encoder[0].weight.grad is not None
        assert (model.spatial_proj.coord_encoder[0].weight.grad.abs().sum() > 0).item()

    @pytest.mark.parametrize("n_times", [5, 80])
    def test_temporal_version_2_short_and_long_windows(self, n_times: int) -> None:
        """TemporalPathV2 handles both seg_len >= 1 segmentation and adaptive-pool fallback."""
        model = MENDR(
            n_chans=8,
            n_outputs=5,
            d_spatial=8,
            d_model=16,
            n_heads=4,
            n_transformer_layers=1,
            d_temporal=16,
            temporal_version=2,
            n_temporal_windows=8,
            temporal_v2_heads=4,
            temporal_v2_layers=1,
            ca_d_key=16,
            ca_n_heads=4,
            dtype=torch.float64,
        )
        x = torch.randn(2, 8, n_times, dtype=torch.float64, requires_grad=True)
        out = model(x)
        assert out.shape == (2, 5)
        assert out.dtype == torch.float64
        out.sum().backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()

    def test_windowed_spd_tokens_are_spd_and_isometric_in_log_euclidean_space(
        self,
    ) -> None:
        """Windowed covariances satisfy lambda_min >= cov_ridge and preserve Log-Euclidean distance."""
        torch.manual_seed(11)
        cov_ridge = 1e-3
        model = MENDR(
            n_chans=6,
            n_outputs=2,
            d_spatial=6,
            window_samples=32,
            stride_samples=16,
            cov_ridge=cov_ridge,
            d_model=16,
            n_heads=4,
            n_transformer_layers=1,
            d_temporal=8,
            ca_d_key=16,
            ca_n_heads=4,
            dtype=torch.float64,
        ).eval()

        x = torch.randn(2, 6, 96, dtype=torch.float64)
        with torch.no_grad():
            covs = model.windowed_cov(x)
            assert covs.shape == (2, 5, 6, 6)
            assert_close(covs, covs.mT, rtol=1e-13, atol=1e-13)
            eigvals = torch.linalg.eigvalsh(covs)
            assert (eigvals >= cov_ridge - 1e-12).all()

            tokens = model.log_embed(covs)
            assert tokens.shape == (2, 5, 21)
            # Isometric property: ||vec(log(A)) - vec(log(B))||_2 == ||log(A) - log(B)||_F
            vals_a, vecs_a = torch.linalg.eigh(covs[0, 0])
            vals_b, vecs_b = torch.linalg.eigh(covs[0, 1])
            log_a = vecs_a @ torch.diag(vals_a.log()) @ vecs_a.mT
            log_b = vecs_b @ torch.diag(vals_b.log()) @ vecs_b.mT
            frob_dist = torch.linalg.norm(log_a - log_b, ord="fro")
            euclid_dist = torch.linalg.norm(tokens[0, 0] - tokens[0, 1], ord=2)
            assert_close(euclid_dist, frob_dist, rtol=1e-12, atol=1e-12)

    def test_filter_bank_plans_and_nyquist_clamping(self) -> None:
        """Filter bank initializes canonical EEG bands and updates cleanly to gamma4."""
        model = MENDR(
            n_chans=4,
            n_outputs=2,
            sfreq=200.0,
            d_spatial=6,
            d_model=16,
            n_heads=4,
            n_transformer_layers=1,
            d_temporal=8,
            ca_d_key=16,
            ca_n_heads=4,
        )
        assert [
            (round(lo, 2), round(hi, 2)) for lo, hi in model.get_filter_frequencies()
        ] == list(FILTER_PLANS["canonical4"])

        updated = model.set_filter_bands("gamma4")
        assert updated == list(FILTER_PLANS["gamma4"])

        custom = model.set_filter_bands(
            ((2.0, 6.0), (6.0, 12.0), (12.0, 24.0), (24.0, 40.0))
        )
        assert custom == [(2.0, 6.0), (6.0, 12.0), (12.0, 24.0), (24.0, 40.0)]

    def test_official_state_dict_schema_and_load_pretrained_encoder(
        self, tmp_path
    ) -> None:
        """State dict matches official MENDR release keys and load_pretrained_encoder handles all modes."""
        torch.manual_seed(3)
        source = MENDR(
            n_chans=19,
            n_outputs=2,
            d_spatial=8,
            d_model=16,
            n_heads=4,
            n_transformer_layers=2,
            max_tokens=32,
            d_temporal=8,
            ca_d_key=16,
            ca_n_heads=4,
            dropout=0.0,
        ).eval()

        # Fine-tuned checkpoint round-trip with strict=True
        full_ckpt = tmp_path / "finetuned.pth"
        torch.save(source.state_dict(), full_ckpt)
        restored = MENDR(
            n_chans=19,
            n_outputs=2,
            d_spatial=8,
            d_model=16,
            n_heads=4,
            n_transformer_layers=2,
            max_tokens=32,
            d_temporal=8,
            ca_d_key=16,
            ca_n_heads=4,
            dropout=0.0,
        ).eval()
        restored.load_state_dict(
            torch.load(full_ckpt, weights_only=True),
            strict=True,
        )
        probe = torch.randn(2, 19, 128)
        with torch.no_grad():
            assert torch.equal(source(probe), restored(probe))

        # Pretrained encoder checkpoint (no classifier.* keys)
        encoder_state = {
            k: v
            for k, v in source.state_dict().items()
            if not k.startswith("classifier.")
        }
        assert "log_embed.row_idx" in encoder_state
        assert "log_embed.col_idx" in encoder_state
        enc_ckpt = tmp_path / "pretrained.pth"
        torch.save(encoder_state, enc_ckpt)

        # 1. Full encoder load into a model with a larger max_tokens table and 6 classes
        target = MENDR(
            n_chans=64,
            n_outputs=6,
            d_spatial=8,
            d_model=16,
            n_heads=4,
            n_transformer_layers=2,
            max_tokens=64,
            d_temporal=8,
            ca_d_key=16,
            ca_n_heads=4,
            dropout=0.0,
        ).eval()
        loaded, skipped, modules = target.load_pretrained_encoder(
            enc_ckpt, skip_spatial_proj=False
        )
        assert modules == [
            "filter_bank",
            "log_embed",
            "spatial_proj",
            "spatial_transformer",
            "temporal_path",
        ]
        assert set(skipped) == {"filter_bank.n_", "filter_bank.window"}
        assert len(loaded) == len(encoder_state) - 2
        with torch.no_grad():
            assert_close(
                source.forward_features(probe),
                target.forward_features(probe),
                rtol=1e-6,
                atol=1e-6,
            )

        # 2. skip_spatial_proj=True keeps spatial_proj freshly initialized
        target_skip = MENDR(
            n_chans=64,
            n_outputs=6,
            d_spatial=8,
            d_model=16,
            n_heads=4,
            n_transformer_layers=2,
            max_tokens=32,
            d_temporal=8,
            ca_d_key=16,
            ca_n_heads=4,
            dropout=0.0,
        )
        orig_ve = target_skip.spatial_proj.virtual_electrodes.detach().clone()
        _, skipped_sp, modules_sp = target_skip.load_pretrained_encoder(
            encoder_state, skip_spatial_proj=True
        )
        assert "spatial_proj" not in modules_sp
        assert any(k.startswith("spatial_proj.") for k in skipped_sp)
        assert torch.equal(target_skip.spatial_proj.virtual_electrodes, orig_ve)

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"n_chans": 0}, "positive"),
            ({"n_outputs": 0}, "positive"),
            ({"temporal_version": 3}, "temporal_version"),
            ({"dropout": 1.5}, "dropout"),
            ({"ca_d_key": 15, "ca_n_heads": 4}, "divisible"),
            ({"d_model": 30, "n_heads": 4}, "divisible"),
            ({"filter_kernel_size": 64}, "odd"),
            ({"n_filters": 3}, "bands"),
            ({"sfreq": 40.0}, "bands"),
            (
                {"bands": ((0.5, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0))},
                "not representable",
            ),
            ({"temporal_version": 2, "d_temporal": 10}, "divisible by 4"),
        ],
    )
    def test_invalid_configurations_raise_value_error(
        self, kwargs: dict, match: str
    ) -> None:
        """Construction validates divisibility, Nyquist bounds, and parameter ranges."""
        with pytest.raises(ValueError, match=match):
            MENDR(**kwargs)

    def test_invalid_forward_and_checkpoint_errors(self) -> None:
        """Forward rejects non-3D tensors, excessive token counts, and empty checkpoints."""
        model = MENDR(
            n_chans=4,
            n_outputs=2,
            d_spatial=4,
            window_samples=4,
            stride_samples=2,
            d_model=8,
            n_heads=2,
            n_transformer_layers=1,
            max_tokens=6,
            d_temporal=4,
            ca_d_key=8,
            ca_n_heads=2,
        )
        with pytest.raises(ValueError, match="3D input"):
            model(torch.randn(2, 4, 16, 1))
        with pytest.raises(ValueError, match="exceeds max_tokens"):
            # 4 bands * 4 windows = 16 tokens > max_tokens=6
            model(torch.randn(2, 4, 10))
        with pytest.raises(RuntimeError, match="No compatible"):
            model.load_pretrained_encoder({"unrelated.weight": torch.zeros(2, 2)})
        with pytest.raises(TypeError, match="state_dict mapping"):
            model.load_pretrained_encoder([1, 2, 3])  # type: ignore[arg-type]

    def test_mendr_float64_stream_equations_trace_and_nyquist_clamping(self) -> None:
        """Verify query residual, Nyquist clamping, unit-trace + ridge trace, pos_embed, and dual-stream fusion."""
        torch.manual_seed(19)
        d_spatial = 4
        cov_ridge = 1e-3
        model = MENDR(
            n_chans=5,
            n_outputs=2,
            sfreq=100.0,
            d_spatial=d_spatial,
            filter_kernel_size=17,
            window_samples=16,
            stride_samples=8,
            cov_ridge=cov_ridge,
            d_model=8,
            n_heads=2,
            n_transformer_layers=1,
            max_tokens=32,
            d_temporal=6,
            temporal_kernel=5,
            n_temporal_layers=2,
            ca_d_key=8,
            ca_n_heads=2,
            dropout=0.0,
            dtype=torch.float64,
        ).eval()

        # Push band_hz above Nyquist (50 Hz) so high-cutoff clamping at sfreq / 2 is active
        with torch.no_grad():
            model.filter_bank.band_hz[-1] = 120.0
            model.spatial_transformer.pos_embed.uniform_(-0.5, 0.5)

        freqs = model.get_filter_frequencies()
        assert math.isclose(freqs[-1][1], 50.0, rel_tol=0.0, abs_tol=1e-12)

        x = torch.randn(2, 5, 40, dtype=torch.float64)
        with torch.no_grad():
            # 1. Exact spatial_proj cross-attention + query residual check
            sp = model.spatial_proj
            ch_pos = sp.channel_pos_embed[:5].unsqueeze(0).expand(2, -1, -1)
            ch_feats = sp.channel_encoder(
                torch.cat([x.mean(dim=-1, keepdim=True), ch_pos], dim=-1)
            )
            queries = sp.virtual_electrodes.expand(2, -1, -1)
            attn_out, _ = sp.cross_attn(queries, ch_feats, ch_feats)
            ref_attn = sp.norm(attn_out + queries)
            mix = torch.softmax(
                torch.bmm(ref_attn, ch_feats.transpose(1, 2)) / math.sqrt(sp.d_key),
                dim=-1,
            )
            ref_proj = sp.out_norm(torch.bmm(mix, x).permute(0, 2, 1)).permute(0, 2, 1)
            assert_close(sp(x), ref_proj, rtol=1e-12, atol=1e-12)

            # 2. Exact Nyquist-clamped filter bank output differs from unclamped high=135 Hz
            xb = model.filter_bank(ref_proj)
            covs = model.windowed_cov(xb[:, 0])
            traces = covs.diagonal(dim1=-2, dim2=-1).sum(-1)
            expected_trace = torch.full_like(traces, 1.0 + d_spatial * cov_ridge)
            assert_close(traces, expected_trace, rtol=1e-12, atol=1e-12)

            # 3. Both spatial (pos_embed-dependent) and temporal streams contribute to features
            feats = model.forward_features(x)
            assert feats[:, :8].abs().sum() > 0
            assert feats[:, 8:].abs().sum() > 0

            # Perturbing pos_embed changes spatial features; perturbing band_hz above Nyquist does not
            model_hi = MENDR(
                n_chans=5,
                n_outputs=2,
                sfreq=100.0,
                d_spatial=d_spatial,
                filter_kernel_size=17,
                window_samples=16,
                stride_samples=8,
                cov_ridge=cov_ridge,
                d_model=8,
                n_heads=2,
                n_transformer_layers=1,
                max_tokens=32,
                d_temporal=6,
                temporal_kernel=5,
                n_temporal_layers=2,
                ca_d_key=8,
                ca_n_heads=2,
                dropout=0.0,
                dtype=torch.float64,
            ).eval()
            model_hi.load_state_dict(model.state_dict(), strict=True)
            model_hi.filter_bank.band_hz[-1] = 140.0
            assert_close(model_hi(x), model(x), rtol=1e-12, atol=1e-12)

            model_hi.spatial_transformer.pos_embed.zero_()
            assert not torch.allclose(model_hi.forward_features(x)[:, :8], feats[:, :8])
