# Copyright (c) 2024-now SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause
"""Tests for spectral-ratio / Hilbert distances and MSA (Cayco-Gajic & Pellegrino, 2026).

The oracle is the paper itself: Definition 2.1 (spectral ratio),
Definition 2.3 (MSA), Theorems 2.2/2.4 (pseudodistance), Propositions
2.5/2.6 (rotation and coordinate invariance), Appendix A1.2 (conformal
invariance) and Appendix A3.1 (arc-length Swiss roll has ``G = I``).
"""

import math

from pathlib import Path

import pytest
import torch

from pyriemann.datasets import make_matrices
from pyriemann.geometry.distance import distance_logeuclid, distance_riemann
from pyriemann.geometry.tangentspace import upper

from spd_learn.functional import (
    hilbert_distance,
    metric_similarity_analysis,
    msa_distance,
    msa_similarity,
    pullback_metric,
    spectral_ratio_distance,
    spectral_ratio_similarity,
)
from spd_learn.models import SPDNet


def _spd(n, seed, dtype=torch.float64):
    arr = make_matrices(1, n, "spd", rs=seed, evals_low=0.5, evals_high=6.0)[0]
    return torch.from_numpy(arr).to(dtype=dtype)


def test_spectral_ratio_identity_symmetry_bounds():
    G, Gp = _spd(4, 0), _spd(4, 1)
    assert spectral_ratio_distance(G, G).item() < 1e-12
    d = spectral_ratio_distance(G, Gp).item()
    assert 0.0 <= d <= 1.0
    assert abs(d - spectral_ratio_distance(Gp, G).item()) < 1e-12
    assert abs(spectral_ratio_similarity(G, Gp).item() - (1.0 - d)) < 1e-12


def test_spectral_ratio_scale_and_congruence_invariance():
    G, Gp = _spd(3, 2), _spd(3, 3)
    d = spectral_ratio_distance(G, Gp).item()
    assert abs(spectral_ratio_distance(7.0 * G, Gp).item() - d) < 1e-12
    torch.manual_seed(0)
    X = torch.randn(3, 3, dtype=torch.float64) + 3.0 * torch.eye(3, dtype=torch.float64)
    d_congr = spectral_ratio_distance(X.mT @ G @ X, X.mT @ Gp @ X).item()
    assert abs(d_congr - d) < 1e-10


def test_spectral_ratio_matches_hilbert_reparametrization():
    G, Gp = _spd(5, 4), _spd(5, 5)
    d_sr = spectral_ratio_distance(G, Gp).item()
    d_h = hilbert_distance(G, Gp).item()
    assert d_h >= 0.0
    assert abs(d_sr - (1.0 - math.exp(-d_h / 2.0))) < 1e-12


def test_spectral_ratio_batched_and_scalar_case():
    Gs = torch.stack([_spd(3, s) for s in (6, 7, 8)])
    Gps = torch.stack([_spd(3, s) for s in (9, 10, 11)])
    d = spectral_ratio_distance(Gs, Gps)
    assert d.shape == (3,)
    # m = 1: conformal quotient leaves nothing, distance is identically 0.
    one = spectral_ratio_distance(
        torch.tensor([[2.0]], dtype=torch.float64),
        torch.tensor([[9.0]], dtype=torch.float64),
    )
    assert one.item() == 0.0


def _swiss_roll(theta):
    """Arc-length Swiss roll embedding R^2 -> R^3 with G = I (App. A3.1, simplified).

    Uses an isometric roll: (cos t, s, sin t) scaled so the pullback is I.
    """
    t, s = theta[..., 0], theta[..., 1]
    return torch.stack([torch.cos(t), s, torch.sin(t)], dim=-1)


def _plane(theta):
    return torch.stack(
        [theta[..., 0], theta[..., 1], torch.zeros_like(theta[..., 0])], dim=-1
    )


def test_pullback_metric_is_spd_and_isometric_for_roll():
    pts = torch.tensor([[0.3, -0.5], [1.2, 0.4], [-0.8, 0.9]], dtype=torch.float64)
    G = pullback_metric(_swiss_roll, pts)
    assert G.shape == (3, 2, 2)
    eye = torch.eye(2, dtype=torch.float64)
    assert (G - eye).abs().max().item() < 1e-10


def test_msa_identical_maps_and_conformal_invariance():
    g = torch.Generator().manual_seed(0)
    pts = torch.rand(25, 2, generator=g, dtype=torch.float64) * 2 - 1
    assert metric_similarity_analysis(_plane, _plane, pts).item() < 1e-10
    # Plane vs isometric roll: same intrinsic geometry, MSA ~ 0.
    assert metric_similarity_analysis(_plane, _swiss_roll, pts).item() < 1e-10

    G1 = pullback_metric(_plane, pts)
    G2 = pullback_metric(lambda th: 2.0 * _swiss_roll(th), pts)
    # Uniform conformal rescaling of the embedding scales G by 4: MSA unchanged.
    assert msa_distance(G1, G2).item() < 1e-10
    assert abs(msa_similarity(G1, G2).item() - 1.0) < 1e-10


def test_msa_weights_and_pluggable_distance():
    g = torch.Generator().manual_seed(1)
    pts = torch.rand(16, 2, generator=g, dtype=torch.float64) * 2 - 1

    def warped(theta):
        base = _plane(theta)
        return torch.stack(
            [base[..., 0] * (1.0 + base[..., 1] ** 2), base[..., 1], base[..., 2]],
            dim=-1,
        )

    d_sr = metric_similarity_analysis(_plane, warped, pts).item()
    assert 0.0 < d_sr <= 1.0
    d_airm = metric_similarity_analysis(_plane, warped, pts, distance="airm").item()
    assert d_airm > 0.0
    a, b = pullback_metric(_plane, pts), pullback_metric(warped, pts)
    for name, fn in (("airm", distance_riemann), ("log_euclidean", distance_logeuclid)):
        torch.testing.assert_close(
            msa_distance(a, b, distance=fn), msa_distance(a, b, distance=name)
        )
    w = torch.rand(16, generator=g, dtype=torch.float64)
    d_w = metric_similarity_analysis(_plane, warped, pts, weights=w).item()
    assert 0.0 < d_w <= 1.0


def test_spdnet_sensor_powers_and_full_covariance():
    points = torch.tensor([[-0.4, 0.4], [0.0, 0.0], [0.7, -0.2]], dtype=torch.float64)
    model = SPDNet(input_type="cov", n_chans=2, subspacedim=2, n_outputs=2).double()
    model.bimap.weight = points.new_tensor([[[2, -1], [1, 2]]]) / math.sqrt(5)

    def output(p):
        return model.bimap(torch.diag(p.exp())).squeeze(0)

    # Each output power is a weighted sum of the two input powers.
    power_terms = points.exp()[:, None, :] * points.new_tensor([[4, 1], [1, 4]]) / 5
    jac = power_terms / power_terms.sum(-1, keepdim=True)
    torch.testing.assert_close(
        pullback_metric(lambda p: output(p).diag().log(), points), jac.mT @ jac
    )
    torch.testing.assert_close(
        pullback_metric(lambda p: upper(output(p)), points),
        torch.diag_embed((2 * points).exp()),
    )


def test_msa_rotations_pointwise_scaling_and_triangle():
    # A tall orthogonal embedding preserves every dot product, even across widths.
    points = torch.tensor([[-0.7, 0.2], [0.1, 0.5], [0.8, -0.4]], dtype=torch.float64)
    weights = points.new_tensor([1, 3, 2])
    rotation, _ = torch.linalg.qr(points.new_tensor([[1, 1], [2, -1], [1, 0]]))
    plane = pullback_metric(lambda p: p, points)
    rotated = pullback_metric(lambda p: rotation @ p, points)
    torch.testing.assert_close(rotated, plane)

    fields = torch.stack([_spd(2, s) for s in range(9)]).reshape(3, 3, 2, 2)
    a, b, c = fields
    d_ab = msa_distance(a, b, weights=weights)
    scaled = (1 + points[:, 0].square())[:, None, None] * a
    torch.testing.assert_close(msa_distance(scaled, b, weights=weights), d_ab)
    assert torch.all(
        spectral_ratio_distance(a, c)
        <= spectral_ratio_distance(a, b) + spectral_ratio_distance(b, c) + 1e-12
    )
    assert (
        msa_distance(a, c, weights=weights)
        <= d_ab + msa_distance(b, c, weights=weights) + 1e-12
    )
    torch.testing.assert_close(
        d_ab, weights @ spectral_ratio_distance(a, b) / weights.sum()
    )


def test_fisher_distance_depends_on_scale_correspondence():
    scales = torch.tensor([0.5, 1.0, 2.0], dtype=torch.float64)
    factor = scales[:, None, None].pow(-2)
    gaussian = factor * torch.diag(scales.new_tensor([1, 2]))
    laplace_native = factor * torch.eye(2, dtype=scales.dtype)
    laplace_equal_sd = factor * torch.diag(scales.new_tensor([2, 1]))
    for other, distance, hilbert in (
        (laplace_native, 1 - 2**-0.5, math.log(2)),
        (laplace_equal_sd, 0.5, math.log(4)),
    ):
        torch.testing.assert_close(
            spectral_ratio_distance(gaussian, other), torch.full_like(scales, distance)
        )
        torch.testing.assert_close(
            hilbert_distance(gaussian, other), torch.full_like(scales, hilbert)
        )


def test_tutorial_geodesics_map_to_straight_lines(monkeypatch):
    pytest.importorskip("matplotlib")
    monkeypatch.syspath_prepend(
        str(Path(__file__).parents[1] / "examples" / "paper_reproductions")
    )
    from msa_tutorial_utils import geodesic_mesh

    # An invertible two-output map pulls straight Euclidean paths back to geodesics.
    weight = torch.tensor([[1.4, 0.65], [-0.3, 1.2]], dtype=torch.float64)
    bias = weight.new_tensor([0.15, -0.2])
    paths = geodesic_mesh(weight, bias)
    assert len(paths) == 6
    for path in paths:
        torch.testing.assert_close(path[[0, -1]].abs().amax(1), weight.new_ones(2))
        hidden = (path @ weight.mT + bias).tanh()
        spread = torch.linalg.svdvals(hidden - hidden.mean(0))
        assert spread[0] > 1
        assert spread[1] < 1e-6
