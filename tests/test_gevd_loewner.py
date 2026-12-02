# Copyright (c) 2024-now SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause
"""Minimal accuracy, identity, and gradcheck tests for Loewner and GEVD rules.

Follows Congedo, Bhatia & Bouchard (TMLR 12/2026) and ChainRulesSPD.jl.
"""

import mpmath
import numpy as np
import pytest
import torch

from torch.autograd import gradcheck

from spd_learn.functional import (
    airm_distance,
    airm_geodesic,
    airm_geometric_mean,
    exp_map_airm,
    gevd_phi,
    gevd_psi,
    loewner_exp,
    loewner_generic,
    loewner_inv_sqrt,
    loewner_log,
    loewner_power,
    loewner_sqrt,
    log_map_airm,
    matrix_exp,
    matrix_inv_sqrt,
    matrix_log,
    matrix_power,
    matrix_sqrt,
    matrix_sqrt_inv,
    parallel_transport_airm,
)
from spd_learn.functional.gevd import _gevd


def _make_spd(n, batch=(), dtype=torch.float64, seed=0):
    g = torch.Generator().manual_seed(seed)
    A = torch.randn(*batch, n, n, generator=g, dtype=dtype)
    return A @ A.mT + 0.5 * torch.eye(n, dtype=dtype)


def _make_sym(n, batch=(), dtype=torch.float64, seed=1):
    g = torch.Generator().manual_seed(seed)
    A = torch.randn(*batch, n, n, generator=g, dtype=dtype)
    return 0.5 * (A + A.mT)


def _sample_pairs(kind, lo, hi, n_pairs, seed):
    rng = np.random.default_rng(seed)
    if kind == "pos":
        a = np.power(10.0, lo + (hi - lo) * rng.random(n_pairs))
        b_near = a * (
            1.0
            + np.where(rng.random(n_pairs) < 0.5, 1.0, -1.0)
            * np.power(10.0, -15.0 * rng.random(n_pairs))
        )
        b_ind = np.power(10.0, lo + (hi - lo) * rng.random(n_pairs))
    else:
        a = hi * (2.0 * rng.random(n_pairs) - 1.0)
        b_near = a + np.where(rng.random(n_pairs) < 0.5, 1.0, -1.0) * np.power(
            10.0, -15.0 * rng.random(n_pairs)
        ) * np.maximum(np.abs(a), 1e-3)
        b_ind = hi * (2.0 * rng.random(n_pairs) - 1.0)
    b = np.where(rng.random(n_pairs) < 0.5, b_near, b_ind)
    keep = a != b
    return a[keep], b[keep]


def _worst_rel_error(loewner_fn, mp_fn, a_arr, b_arr, dtype):
    s = torch.stack(
        [torch.tensor(a_arr, dtype=dtype), torch.tensor(b_arr, dtype=dtype)], dim=-1
    )
    K = loewner_fn(s)
    assert torch.equal(K[:, 0, 1], K[:, 1, 0])  # exact bitwise symmetry
    worst = 0.0
    with mpmath.workprec(256):
        for av, bv, kv in zip(
            s[:, 0].double().numpy(),
            s[:, 1].double().numpy(),
            K[:, 1, 0].double().numpy(),
        ):
            if av == bv:
                continue
            ma, mb = mpmath.mpf(float(av)), mpmath.mpf(float(bv))
            kref = (mp_fn(ma) - mp_fn(mb)) / (ma - mb)
            worst = max(worst, float(abs((mpmath.mpf(float(kv)) - kref) / kref)))
    return worst


# ---------------------------------------------------------------------------
# 1. Loewner matrix accuracy, boundaries, and EVD near-degenerate gradcheck
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name,fn,mp_fn,kind,lo,hi,tol",
    [
        ("log", loewner_log, mpmath.log, "pos", -14, 14, 1e-14),
        ("exp", loewner_exp, mpmath.exp, "sym", -100, 100, 1e-14),
        ("sqrt", loewner_sqrt, mpmath.sqrt, "pos", -14, 14, 1e-14),
        (
            "inv_sqrt",
            loewner_inv_sqrt,
            lambda x: 1 / mpmath.sqrt(x),
            "pos",
            -14,
            14,
            1e-14,
        ),
        (
            "pow_0.001",
            lambda s: loewner_power(s, 0.001),
            lambda x: mpmath.power(x, mpmath.mpf(0.001)),
            "pos",
            -8,
            8,
            1e-13,
        ),
        (
            "pow_0.5",
            lambda s: loewner_power(s, 0.5),
            lambda x: mpmath.power(x, mpmath.mpf(0.5)),
            "pos",
            -8,
            8,
            1e-13,
        ),
        (
            "pow_-2",
            lambda s: loewner_power(s, -2.0),
            lambda x: mpmath.power(x, mpmath.mpf(-2.0)),
            "pos",
            -8,
            8,
            1e-13,
        ),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_loewner_accuracy_vs_mpmath(name, fn, mp_fn, kind, lo, hi, tol, dtype):
    if dtype == torch.float32:
        lo, hi = (max(lo, -6), min(hi, 6)) if kind == "pos" else (-20, 20)
        tol *= torch.finfo(torch.float32).eps / torch.finfo(torch.float64).eps
        if name.startswith("pow_"):
            p_f32 = float(torch.tensor(float(name.split("_")[1]), dtype=torch.float32))
            mp_fn = lambda x, p=mpmath.mpf(p_f32): mpmath.power(x, p)  # noqa: E731
    a, b = _sample_pairs(kind, lo, hi, 400, seed=42)
    assert _worst_rel_error(fn, mp_fn, a, b, dtype) < tol


def test_loewner_limits_clamping_overflow_and_nan():
    # Equal eigenvalue limits (positive, zero, negative) and p=0
    x = torch.tensor([0.37, 0.37], dtype=torch.float64)
    torch.testing.assert_close(loewner_log(x)[0, 1], 1.0 / x[0])
    torch.testing.assert_close(loewner_sqrt(x)[0, 1], 0.5 / x[0].sqrt())
    torch.testing.assert_close(loewner_inv_sqrt(x)[0, 1], -0.5 * x[0].pow(-1.5))
    torch.testing.assert_close(loewner_power(x, -2.0)[0, 1], -2.0 * x[0].pow(-3.0))
    torch.testing.assert_close(
        loewner_power(x, 0.0), torch.zeros(2, 2, dtype=torch.float64)
    )
    for v in (-1.3, 0.0):
        xe = torch.tensor([v, v], dtype=torch.float64)
        torch.testing.assert_close(loewner_exp(xe)[0, 1], xe[0].exp())
        torch.testing.assert_close(
            loewner_generic(xe, xe.sin(), xe.cos())[0, 1], xe[0].cos()
        )

    # Float32 overflow fallback for extreme power ratio
    K_ovf = loewner_power(torch.tensor([1e-10, 1e10], dtype=torch.float32), 2.0)
    assert torch.isfinite(K_ovf).all()

    # Exact clamped-boundary divided difference & NaN propagation
    tau = 0.5
    s = torch.tensor([0.2, 0.5, 0.5 + 1e-10, 2.0], dtype=torch.float64)
    for lfn, sfn in [
        (lambda t: loewner_log(t, tau), lambda t: t.clamp(min=tau).log()),
        (lambda t: loewner_sqrt(t, tau), lambda t: t.clamp(min=tau).sqrt()),
        (lambda t: loewner_inv_sqrt(t, tau), lambda t: t.clamp(min=tau).rsqrt()),
        (lambda t: loewner_power(t, 0.3, tau), lambda t: t.clamp(min=tau).pow(0.3)),
    ]:
        K = lfn(s)
        assert torch.equal(K, K.mT) and K[0, 0] == 0.0 and K[0, 1] == 0.0
        torch.testing.assert_close(K[0, 3], (sfn(s[3]) - sfn(s[0])) / (s[3] - s[0]))

    s_nan = torch.tensor([float("nan"), 1.0, 2.0], dtype=torch.float64)
    for K in (
        loewner_exp(s_nan),
        loewner_log(s_nan, 0.5),
        loewner_sqrt(s_nan, 0.5),
        loewner_inv_sqrt(s_nan, 0.5),
        loewner_power(s_nan, 0.5, 0.5),
    ):
        assert torch.isnan(K[0, :]).all() and torch.isfinite(K[1:, 1:]).all()


def test_evd_ops_gradcheck_near_equal_eigenvalues():
    Q, _ = torch.linalg.qr(torch.randn(4, 4, dtype=torch.float64))
    X = (
        Q
        @ torch.diag(
            torch.tensor([1.0, 1.0 + 1e-10, 2.0, 2.0 + 1e-11], dtype=torch.float64)
        )
        @ Q.mT
    ).requires_grad_(True)
    for op in (
        lambda x: matrix_log.apply(0.5 * (x + x.mT)),
        lambda x: matrix_exp.apply(0.5 * (x + x.mT)),
        lambda x: matrix_sqrt.apply(0.5 * (x + x.mT)),
        lambda x: matrix_inv_sqrt.apply(0.5 * (x + x.mT)),
        lambda x: matrix_power.apply(0.5 * (x + x.mT), 0.35),
        lambda x: sum(matrix_sqrt_inv.apply(0.5 * (x + x.mT))),
    ):
        assert gradcheck(op, (X,))


# ---------------------------------------------------------------------------
# 2. GEVD forward identities, preconditioning, and gradcheck
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("precond", [False, True])
def test_gevd_and_airm_identities(precond):
    n = 5
    P, Q, V = (
        _make_spd(n, (2, 3), seed=10),
        _make_spd(n, (2, 3), seed=11),
        _make_sym(n, (2, 3), seed=12),
    )
    lam, A, B = _gevd(P, Q, precond=precond)
    eye = torch.eye(n, dtype=P.dtype).expand_as(P)
    torch.testing.assert_close(A.mT @ A, P)
    torch.testing.assert_close(A.mT @ (lam.unsqueeze(-1) * A), Q)
    torch.testing.assert_close(A @ B, eye)
    torch.testing.assert_close(B.mT @ P @ B, eye)

    # Geodesic, geometric mean (Riccati), log/exp roundtrip, distance, transport
    gm = airm_geometric_mean(P, Q, precond=precond)
    torch.testing.assert_close(airm_geodesic(P, Q, 0.0, precond=precond), P)
    torch.testing.assert_close(airm_geodesic(P, Q, 1.0, precond=precond), Q)
    torch.testing.assert_close(airm_geodesic(P, Q, 0.5, precond=precond), gm)
    torch.testing.assert_close(gm, airm_geometric_mean(Q, P, precond=precond))
    torch.testing.assert_close(gm @ torch.linalg.solve(P, gm), Q)

    xi = log_map_airm(P, Q, precond=precond)
    torch.testing.assert_close(exp_map_airm(P, xi, precond=precond), Q)
    torch.testing.assert_close(
        airm_distance(P, Q, precond=precond), lam.log().square().sum(-1).sqrt()
    )

    E = gevd_psi(P, Q, torch.sqrt, precond=precond)
    torch.testing.assert_close(
        parallel_transport_airm(V, P, Q, precond=precond),
        0.5 * (E.mT @ V @ E + (E.mT @ V @ E).mT),
    )


@pytest.mark.parametrize("precond", [False, True])
def test_gevd_gradcheck_all_airm_ops(precond):
    P = _make_spd(4, (2,), seed=100).requires_grad_(True)
    Q = _make_spd(4, (2,), seed=101).requires_grad_(True)
    V = (0.3 * _make_sym(4, (2,), seed=102)).requires_grad_(True)
    t_s = torch.tensor(0.35, dtype=torch.float64, requires_grad=True)
    t_b = torch.tensor([0.2, 0.8], dtype=torch.float64, requires_grad=True)

    assert gradcheck(lambda p, q: airm_distance(p, q, precond=precond), (P, Q))
    assert gradcheck(lambda p, q: log_map_airm(p, q, precond=precond), (P, Q))
    assert gradcheck(
        lambda p, v, s: exp_map_airm(p, v, s, precond=precond), (P, V, t_s)
    )
    assert gradcheck(lambda p, q: airm_geometric_mean(p, q, precond=precond), (P, Q))
    assert gradcheck(
        lambda p, q, t: airm_geodesic(p, q, t, precond=precond), (P, Q, t_b)
    )
    assert gradcheck(
        lambda v, p, q: parallel_transport_airm(v, p, q, precond=precond), (V, P, Q)
    )


def test_gevd_generic_degenerate_broadcast_and_mixed_precision():
    P = _make_spd(4, seed=120)
    Q_deg = (2.0 * P).clone().requires_grad_(True)
    P_in = P.clone().requires_grad_(True)
    S = _make_sym(4, seed=121).requires_grad_(True)
    t = torch.tensor(0.3, dtype=torch.float64, requires_grad=True)

    # Generic phi/psi + missing-deriv guard
    def sq(x):
        return x.pow(2) + x

    def dsq(x):
        return 2.0 * x + 1.0

    assert gradcheck(lambda p, q: gevd_phi(p, q, sq, dsq), (P_in, Q_deg))
    assert gradcheck(lambda p, q: gevd_psi(p, q, sq, dsq), (P_in, Q_deg))
    with pytest.raises(ValueError, match="deriv"):
        gevd_phi(P_in, P, torch.log)

    # Repeated generalized eigenvalues (Q = 2P and P = Q)
    assert gradcheck(airm_distance, (P_in, Q_deg))
    assert gradcheck(log_map_airm, (P_in, Q_deg))
    assert gradcheck(exp_map_airm, (P_in, (0.5 * P).requires_grad_(True)))
    assert gradcheck(airm_geometric_mean, (P_in, Q_deg))
    assert gradcheck(airm_geodesic, (P_in, Q_deg, t))
    assert gradcheck(parallel_transport_airm, (S, P_in, Q_deg))
    assert gradcheck(parallel_transport_airm, (S, P_in, P.clone().requires_grad_(True)))

    # Broadcasting: single P with batched Q / V / t
    P1 = _make_spd(3, (), seed=130).requires_grad_(True)
    Qb = _make_spd(3, (3,), seed=131).requires_grad_(True)
    Vb = _make_sym(3, (3,), seed=132).requires_grad_(True)
    tb = torch.tensor([0.2, 0.5, 0.8], dtype=torch.float64, requires_grad=True)
    assert gradcheck(airm_distance, (P1, Qb))
    assert gradcheck(
        airm_geodesic, (P1, _make_spd(3, (), seed=133).requires_grad_(True), tb)
    )
    assert gradcheck(
        parallel_transport_airm,
        (Vb, P1, _make_spd(3, (), seed=133).requires_grad_(True)),
    )

    # Inference-only no_grad + bfloat16 cotangent (autocast boundary)
    Pf = _make_spd(3, (2,), dtype=torch.float32, seed=150)
    Qf = _make_spd(3, (2,), dtype=torch.float32, seed=151)
    Vf = _make_sym(3, (2,), dtype=torch.float32, seed=152)
    with torch.no_grad():
        assert torch.isfinite(airm_distance(Pf, Qf)).all()
        assert torch.isfinite(log_map_airm(Pf, Qf)).all()
    cot = torch.randn(2, 3, 3, dtype=torch.bfloat16)
    for fn, args in [
        (log_map_airm, (Pf, Qf)),
        (exp_map_airm, (Pf, 0.2 * Vf)),
        (airm_geometric_mean, (Pf, Qf)),
        (parallel_transport_airm, (Vf, Pf, Qf)),
    ]:
        cloned = [a.clone().requires_grad_(True) for a in args]
        fn(*cloned).backward(cot)
        assert all(
            a.grad is not None
            and a.grad.dtype == torch.float32
            and torch.isfinite(a.grad).all()
            for a in cloned
        )


def test_gevd_torch_compile_eager():
    Pf = _make_spd(4, (2,), dtype=torch.float32, seed=160).requires_grad_(True)
    Qf = _make_spd(4, (2,), dtype=torch.float32, seed=161).requires_grad_(True)
    Vf = (0.2 * _make_sym(4, (2,), dtype=torch.float32, seed=162)).requires_grad_(True)

    @torch.compile(backend="eager")
    def step(p, q, v):
        return (
            airm_distance(p, q).sum()
            + airm_geometric_mean(p, q).sum()
            + log_map_airm(p, q).sum()
            + exp_map_airm(p, v).sum()
            + parallel_transport_airm(v, p, q).sum()
        )

    step(Pf, Qf, Vf).backward()
    assert all(
        x.grad is not None and torch.isfinite(x.grad).all() for x in (Pf, Qf, Vf)
    )


@pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="MPS backend not available"
)
def test_gevd_mps_parity_with_cpu():
    Pf = _make_spd(6, (3,), dtype=torch.float32, seed=170)
    Qf = _make_spd(6, (3,), dtype=torch.float32, seed=171)
    Vf = 0.2 * _make_sym(6, (3,), dtype=torch.float32, seed=172)
    for fn, args in [
        (airm_distance, (Pf, Qf)),
        (airm_geometric_mean, (Pf, Qf)),
        (lambda p, q: airm_geodesic(p, q, 0.3), (Pf, Qf)),
        (log_map_airm, (Pf, Qf)),
        (exp_map_airm, (Pf, Vf)),
        (parallel_transport_airm, (Vf, Pf, Qf)),
    ]:
        xs_c = [x.clone().requires_grad_(True) for x in args]
        yc = fn(*xs_c)
        yc.square().sum().backward()
        xs_m = [x.to("mps").detach().requires_grad_(True) for x in args]
        ym = fn(*xs_m)
        ym.square().sum().backward()
        torch.testing.assert_close(ym.cpu(), yc, rtol=1e-4, atol=1e-4)
        for xc, xm in zip(xs_c, xs_m):
            torch.testing.assert_close(xm.grad.cpu(), xc.grad, rtol=1e-3, atol=1e-3)
