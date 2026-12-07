# Copyright (c) 2024-now SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause
"""Compact accuracy, identity, config, and gradcheck tests for Loewner & GEVD rules.

Follows Congedo, Bhatia & Bouchard (TMLR 12/2026) and ChainRulesSPD.jl.
"""

from decimal import Decimal, getcontext

import numpy as np
import pytest
import torch

from pyriemann.datasets import make_matrices
from torch.autograd import gradcheck

from spd_learn.functional import (
    NumericalContext,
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
    transport_tangent_vector,
)
from spd_learn.functional.gevd import _cholesky_reduce, _gevd
from spd_learn.functional.numerical import get_epsilon


getcontext().prec = 50


def _mats(n, batch=(), kind="spd", dtype=torch.float64, seed=0):
    count = int(np.prod(batch)) if batch else 1
    arr = make_matrices(count, n, kind, rs=seed, evals_low=0.5, evals_high=4.0)
    t = torch.from_numpy(arr).to(dtype=dtype)
    return t.reshape(*batch, n, n) if batch else t[0]


def _dec_ref(name, a_val, b_val):
    a, b = Decimal.from_float(float(a_val)), Decimal.from_float(float(b_val))
    if name == "log":
        return (a.ln() - b.ln()) / (a - b)
    if name == "exp":
        return (a.exp() - b.exp()) / (a - b)
    if name == "sqrt":
        return (a.sqrt() - b.sqrt()) / (a - b)
    if name == "inv_sqrt":
        return (Decimal(1) / a.sqrt() - Decimal(1) / b.sqrt()) / (a - b)
    p = Decimal.from_float(float(name.split("_")[1]))
    return ((p * a.ln()).exp() - (p * b.ln()).exp()) / (a - b)


# ---------------------------------------------------------------------------
# 1. Loewner accuracy, limits, clamping, and NumericalContext opt-in flag
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name,fn,kind,lo,hi,tol",
    [
        ("log", loewner_log, "pos", -14, 14, 1e-14),
        ("exp", loewner_exp, "sym", -100, 100, 1e-14),
        ("sqrt", loewner_sqrt, "pos", -14, 14, 1e-14),
        ("inv_sqrt", loewner_inv_sqrt, "pos", -14, 14, 1e-14),
        ("pow_0.001", lambda s: loewner_power(s, 0.001), "pos", -8, 8, 1e-13),
        ("pow_0.5", lambda s: loewner_power(s, 0.5), "pos", -8, 8, 1e-13),
        ("pow_-2.0", lambda s: loewner_power(s, -2.0), "pos", -8, 8, 1e-13),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_loewner_accuracy_vs_decimal(name, fn, kind, lo, hi, tol, dtype):
    rng = np.random.default_rng(42)
    if dtype == torch.float32:
        lo, hi = (max(lo, -6), min(hi, 6)) if kind == "pos" else (-20, 20)
        tol *= torch.finfo(torch.float32).eps / torch.finfo(torch.float64).eps
        if name.startswith("pow_"):
            p32 = float(torch.tensor(float(name.split("_")[1]), dtype=torch.float32))
            name = f"pow_{p32}"

    n_pairs = 200
    if kind == "pos":
        a = np.power(10.0, lo + (hi - lo) * rng.random(n_pairs))
        b_near = a * (
            1.0
            + rng.choice([-1.0, 1.0], n_pairs) * 10.0 ** (-15.0 * rng.random(n_pairs))
        )
        b = np.where(
            rng.random(n_pairs) < 0.6,
            b_near,
            10.0 ** (lo + (hi - lo) * rng.random(n_pairs)),
        )
    else:
        a = hi * (2.0 * rng.random(n_pairs) - 1.0)
        b_near = a + rng.choice([-1.0, 1.0], n_pairs) * 10.0 ** (
            -15.0 * rng.random(n_pairs)
        ) * np.maximum(np.abs(a), 1e-3)
        b = np.where(
            rng.random(n_pairs) < 0.6, b_near, hi * (2.0 * rng.random(n_pairs) - 1.0)
        )

    s = torch.stack(
        [torch.tensor(a, dtype=dtype), torch.tensor(b, dtype=dtype)], dim=-1
    )
    K = fn(s)
    assert torch.equal(K[:, 0, 1], K[:, 1, 0])  # exact bitwise symmetry
    worst = max(
        float(abs((Decimal.from_float(float(kv)) - ref) / ref))
        for av, bv, kv in zip(
            s[:, 0].double().tolist(),
            s[:, 1].double().tolist(),
            K[:, 1, 0].double().tolist(),
        )
        if av != bv and (ref := _dec_ref(name, av, bv)) != 0
    )
    assert worst < tol


def test_loewner_limits_clamping_and_numerical_context():
    # Equal limits, p=0, overflow fallback, named threshold integration, and NaN propagation
    x = torch.tensor([0.37, 0.37], dtype=torch.float64)
    torch.testing.assert_close(loewner_log(x, threshold="eigval_log")[0, 1], 1.0 / x[0])
    torch.testing.assert_close(
        loewner_sqrt(x, threshold="eigval_sqrt")[0, 1], 0.5 / x[0].sqrt()
    )
    torch.testing.assert_close(
        loewner_inv_sqrt(x, threshold="eigval_inv_sqrt")[0, 1], -0.5 * x[0].pow(-1.5)
    )
    torch.testing.assert_close(
        loewner_power(x, 0.0), torch.zeros(2, 2, dtype=torch.float64)
    )
    torch.testing.assert_close(
        loewner_exp(torch.zeros(2, dtype=torch.float64))[0, 1],
        torch.tensor(1.0, dtype=torch.float64),
    )
    assert torch.isfinite(
        loewner_power(torch.tensor([1e-10, 1e10], dtype=torch.float32), 2.0)
    ).all()
    # Wide float32 spectrum where lo^p underflows to 0 must not return 0 off-diagonal
    K_wide = loewner_power(torch.tensor([1e-24, 1e-12], dtype=torch.float32), 2.0)
    torch.testing.assert_close(
        K_wide[0, 1], torch.tensor(1e-12, dtype=torch.float32), rtol=1e-5, atol=0.0
    )
    with pytest.raises(ValueError, match="trailing dimension 1"):
        loewner_power(torch.tensor([1.0, 2.0]), torch.ones(2, 3))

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
        loewner_power(s_nan, 0.5, 0.5),
    ):
        assert torch.isnan(K[0, :]).all() and torch.isfinite(K[1:, 1:]).all()

    # NumericalContext opt-in: default (False) on well-separated/equal spectra
    # vs cancellation-free (True) on near-degenerate 1e-11 gaps
    gen = torch.Generator().manual_seed(0)
    Q, _ = torch.linalg.qr(torch.randn(4, 4, generator=gen, dtype=torch.float64))
    X_default = (
        Q @ torch.diag(torch.tensor([1.0, 1.0, 2.0, 3.0], dtype=torch.float64)) @ Q.mT
    ).requires_grad_(True)
    X_near = (
        Q
        @ torch.diag(
            torch.tensor([1.0, 1.0 + 1e-10, 2.0, 2.0 + 1e-11], dtype=torch.float64)
        )
        @ Q.mT
    ).requires_grad_(True)
    for opt_in, X_in in ((False, X_default), (True, X_near)):
        with NumericalContext(loewner_cancellation_free=opt_in):
            for op in (
                lambda x: matrix_log.apply(0.5 * (x + x.mT)),
                lambda x: matrix_exp.apply(0.5 * (x + x.mT)),
                lambda x: matrix_sqrt.apply(0.5 * (x + x.mT)),
                lambda x: matrix_inv_sqrt.apply(0.5 * (x + x.mT)),
                lambda x: matrix_power.apply(0.5 * (x + x.mT), 0.35),
                lambda x: sum(matrix_sqrt_inv.apply(0.5 * (x + x.mT))),
            ):
                assert gradcheck(op, (X_in,))

    # loewner_generic switches cutoff strategy based on loewner_cancellation_free
    s_close = torch.tensor([1.0, 1.0 + 1e-9], dtype=torch.float64)
    with NumericalContext(loewner_cancellation_free=False):
        k_default = loewner_generic(s_close, s_close.sin(), s_close.cos())[0, 1]
    with NumericalContext(loewner_cancellation_free=True):
        k_exact = loewner_generic(s_close, s_close.sin(), s_close.cos())[0, 1]
    torch.testing.assert_close(k_exact, 0.5 * (s_close[0].cos() + s_close[1].cos()))
    assert torch.isfinite(k_default)

    # Forward snapshots loewner_cancellation_free so backward outside context matches
    x1 = X_near.detach().clone().requires_grad_(True)
    with NumericalContext(loewner_cancellation_free=True):
        y1 = matrix_log.apply(0.5 * (x1 + x1.mT))
    y1.square().sum().backward()
    x2 = X_near.detach().clone().requires_grad_(True)
    with NumericalContext(loewner_cancellation_free=True):
        y2 = matrix_log.apply(0.5 * (x2 + x2.mT))
        y2.square().sum().backward()
    torch.testing.assert_close(x1.grad, x2.grad, rtol=0.0, atol=0.0)


# ---------------------------------------------------------------------------
# 2. GEVD forward identities, preconditioning, gradcheck, compile, and MPS
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("precond", [False, True])
def test_gevd_identities_and_gradcheck(precond):
    P = _mats(4, (2,), "spd", seed=10).requires_grad_(True)
    Q = _mats(4, (2,), "spd", seed=11).requires_grad_(True)
    V = (0.3 * _mats(4, (2,), "sym", seed=12)).requires_grad_(True)
    t_s = torch.tensor(0.35, dtype=torch.float64, requires_grad=True)
    t_b = torch.tensor([0.2, 0.8], dtype=torch.float64, requires_grad=True)

    # Forward joint-diagonalization & manifold identities
    lam, A, B = _gevd(P.detach(), Q.detach(), precond=precond)
    eye = torch.eye(4, dtype=P.dtype).expand_as(P)
    torch.testing.assert_close(A.mT @ A, P.detach())
    torch.testing.assert_close(A.mT @ (lam.unsqueeze(-1) * A), Q.detach())
    torch.testing.assert_close(A @ B, eye)
    gm = airm_geometric_mean(P.detach(), Q.detach(), precond=precond)
    torch.testing.assert_close(
        airm_geodesic(P.detach(), Q.detach(), 0.5, precond=precond), gm
    )
    torch.testing.assert_close(gm @ torch.linalg.solve(P.detach(), gm), Q.detach())
    torch.testing.assert_close(
        exp_map_airm(
            P.detach(),
            log_map_airm(P.detach(), Q.detach(), precond=precond),
            precond=precond,
        ),
        Q.detach(),
    )
    torch.testing.assert_close(
        airm_distance(P.detach(), Q.detach(), precond=precond),
        lam.log().square().sum(-1).sqrt(),
    )

    # All 6 AIRM gradchecks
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


def test_gevd_edge_cases_compile_and_mixed_precision():
    P = _mats(4, (), "spd", seed=20)
    P_in = P.clone().requires_grad_(True)
    Q_deg = (2.0 * P).clone().requires_grad_(True)
    S = _mats(4, (), "sym", seed=21).requires_grad_(True)
    t = torch.tensor(0.3, dtype=torch.float64, requires_grad=True)

    # Generic phi/psi + missing-deriv guard + degenerate spectra (Q = 2P, P = Q)
    assert gradcheck(
        lambda p, q: gevd_phi(p, q, lambda x: x.pow(2) + x, lambda x: 2 * x + 1),
        (P_in, Q_deg),
    )
    assert gradcheck(
        lambda p, q: gevd_psi(p, q, lambda x: x.pow(2) + x, lambda x: 2 * x + 1),
        (P_in, Q_deg),
    )
    with pytest.raises(ValueError, match="deriv"):
        gevd_phi(P_in, P, torch.log)
    with torch.no_grad():
        assert torch.isfinite(gevd_phi(P_in, Q_deg, torch.log)).all()
        assert torch.isfinite(gevd_psi(P_in, Q_deg, torch.sqrt)).all()
    with pytest.raises(ValueError, match="square"):
        airm_distance(torch.eye(3, 4), torch.eye(3, 4))

    # Clamped exponent gradient follows subgradient-0 policy (consistent with matrix_power)
    tau = get_epsilon(torch.float64, "eigval_power")
    t_val = torch.tensor(-0.5, dtype=torch.float64, requires_grad=True)
    p1 = torch.ones(1, 1, dtype=torch.float64)
    q_tiny = torch.tensor([[tau * 0.1]], dtype=torch.float64)
    airm_geodesic(p1, q_tiny, t_val).sum().backward()
    torch.testing.assert_close(t_val.grad, torch.zeros_like(t_val))

    # Geodesic at t=1 has exact zero grad_P (no cancellation), and 0.5 == tensor(0.5)
    P_t1 = P.clone().requires_grad_(True)
    Q_t1 = _mats(4, (), "spd", seed=22).requires_grad_(True)
    airm_geodesic(P_t1, Q_t1, 1.0).square().sum().backward()
    torch.testing.assert_close(P_t1.grad, torch.zeros_like(P_t1), atol=1e-14, rtol=0.0)
    assert gradcheck(lambda p, q: airm_geodesic(p, q, 1.0 - 1e-7), (P_in, Q_t1))
    P_f, Q_f = (
        P.clone().requires_grad_(True),
        Q_t1.detach().clone().requires_grad_(True),
    )
    P_t, Q_t = (
        P.clone().requires_grad_(True),
        Q_t1.detach().clone().requires_grad_(True),
    )
    y_f = airm_geodesic(P_f, Q_f, 0.5)
    y_t = airm_geodesic(P_t, Q_t, torch.tensor(0.5, dtype=torch.float64))
    y_f.square().sum().backward()
    y_t.square().sum().backward()
    torch.testing.assert_close(y_f, y_t, rtol=0.0, atol=0.0)
    torch.testing.assert_close(P_f.grad, P_t.grad, rtol=0.0, atol=0.0)
    torch.testing.assert_close(Q_f.grad, Q_t.grad, rtol=0.0, atol=0.0)

    # Batch t in exp_map_airm when batch size == matrix dim, and transport kwargs compat
    P_eq = _mats(3, (3,), "spd", seed=24)
    V_eq = 0.1 * _mats(3, (3,), "sym", seed=25)
    t_eq = torch.tensor([0.2, 0.5, 0.9], dtype=torch.float64)
    torch.testing.assert_close(
        exp_map_airm(P_eq, V_eq, t_eq),
        torch.stack([exp_map_airm(P_eq[i], V_eq[i], float(t_eq[i])) for i in range(3)]),
    )
    torch.testing.assert_close(
        transport_tangent_vector(S, P, Q_t1.detach(), metric="airm", n_steps=5),
        parallel_transport_airm(S, P, Q_t1.detach()),
    )

    for fn, args in [
        (airm_distance, (P_in, Q_deg)),
        (log_map_airm, (P_in, Q_deg)),
        (exp_map_airm, (P_in, (0.5 * P).requires_grad_(True))),
        (airm_geometric_mean, (P_in, Q_deg)),
        (airm_geodesic, (P_in, Q_deg, t)),
        (parallel_transport_airm, (S, P_in, Q_deg)),
        (parallel_transport_airm, (S, P_in, P.clone().requires_grad_(True))),
    ]:
        assert gradcheck(fn, args)

    # Broadcasting + bfloat16 cotangent + torch.compile(backend="eager")
    P1 = _mats(3, (), "spd", seed=30).requires_grad_(True)
    Qb = _mats(3, (3,), "spd", seed=31).requires_grad_(True)
    Vb = _mats(3, (3,), "sym", seed=32).requires_grad_(True)
    assert gradcheck(airm_distance, (P1, Qb))
    assert gradcheck(
        parallel_transport_airm,
        (Vb, P1, _mats(3, (), "spd", seed=33).requires_grad_(True)),
    )

    Pf = _mats(4, (2,), "spd", dtype=torch.float32, seed=40)
    Qf = _mats(4, (2,), "spd", dtype=torch.float32, seed=41)
    Vf = 0.2 * _mats(4, (2,), "sym", dtype=torch.float32, seed=42)
    cot = torch.randn(2, 4, 4, dtype=torch.bfloat16)
    for fn, args in [(log_map_airm, (Pf, Qf)), (parallel_transport_airm, (Vf, Pf, Qf))]:
        cloned = [a.clone().requires_grad_(True) for a in args]
        fn(*cloned).backward(cot)
        assert all(
            a.grad is not None
            and a.grad.dtype == torch.float32
            and torch.isfinite(a.grad).all()
            for a in cloned
        )

    # Autocast forward + outside-autocast backward (standard AMP pattern)
    for fn, args in [
        (airm_distance, (Pf, Qf)),
        (airm_geometric_mean, (Pf, Qf)),
        (lambda p, q: airm_geodesic(p, q, 0.3), (Pf, Qf)),
        (log_map_airm, (Pf, Qf)),
        (exp_map_airm, (Pf, Vf)),
        (parallel_transport_airm, (Vf, Pf, Qf)),
    ]:
        cloned = [a.clone().requires_grad_(True) for a in args]
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            loss = fn(*cloned).square().sum()
        loss.backward()
        assert all(
            a.grad is not None
            and a.grad.dtype == torch.float32
            and torch.isfinite(a.grad).all()
            for a in cloned
        )

    @torch.compile(backend="eager")
    def step(p, q, v):
        return (
            airm_distance(p, q).sum()
            + airm_geometric_mean(p, q).sum()
            + log_map_airm(p, q).sum()
            + exp_map_airm(p, v).sum()
            + parallel_transport_airm(v, p, q).sum()
        )

    xs = [x.clone().requires_grad_(True) for x in (Pf, Qf, Vf)]
    step(*xs).backward()
    assert all(x.grad is not None and torch.isfinite(x.grad).all() for x in xs)


@pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="MPS backend not available"
)
def test_gevd_mps_parity_with_cpu():
    Pf = _mats(6, (3,), "spd", dtype=torch.float32, seed=50)
    Qf = _mats(6, (3,), "spd", dtype=torch.float32, seed=51)
    Vf = 0.2 * _mats(6, (3,), "sym", dtype=torch.float32, seed=52)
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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA graphs")
def test_cholesky_reduce_capture_handles_failed_batch_member():
    Q = torch.eye(3, device="cuda").repeat(2, 1, 1)
    P = Q.clone()
    _cholesky_reduce(P, Q)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        L, C, _, _ = _cholesky_reduce(P, Q)

    P[0, 0, 0] = -1
    with pytest.raises(torch.linalg.LinAlgError):
        _cholesky_reduce(P, Q)
    graph.replay()
    assert L[0].isnan().all()
    torch.testing.assert_close(C[1], Q[1])

    P.copy_(4 * Q)
    graph.replay()
    torch.testing.assert_close(L, 2 * Q)
    torch.testing.assert_close(C, Q / 4)
