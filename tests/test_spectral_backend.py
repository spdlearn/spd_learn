# Copyright (c) 2024-now SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause
"""Tests for pluggable spectral backends and automatic ``torch.linalg.eigh_ex``."""

from __future__ import annotations

import threading
import warnings

import pytest
import torch

from torch.autograd import gradcheck
from torch.testing import assert_close

from spd_learn.functional import (
    abs_eigvals,
    airm_distance,
    clamp_eigvals,
    ensure_sym,
    get_spectral_backend,
    matrix_exp,
    matrix_inv_softplus,
    matrix_inv_sqrt,
    matrix_log,
    matrix_power,
    matrix_softplus,
    matrix_sqrt,
    matrix_sqrt_inv,
    set_spectral_backend,
    spd_to_log_tokens,
    spectral_backend,
    sym_to_upper,
)
from spd_learn.functional.autograd import matrix_log_func
from spd_learn.functional.backend import _eigh, _eigvalsh
from spd_learn.models import AdaptiveLogEuclidean, SPDResBlock
from spd_learn.models.deepgeocca import GeodesicCCALoss
from spd_learn.modules import ExpEig, LogEig, ReEig


def _make_spd(
    *batch: int,
    n: int = 4,
    dtype: torch.dtype = torch.float64,
    device: str | torch.device = "cpu",
    eps: float = 0.5,
    seed: int = 0,
) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    A = torch.randn(*batch, n, n, dtype=dtype, generator=gen).to(device)
    eye = torch.eye(n, dtype=dtype, device=device)
    return A @ A.mT + eps * eye


def _sync_free_eigh_ex_2x2(
    X: torch.Tensor, UPLO: str = "L"
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact, differentiable, sync-free 2x2 symmetric eigendecomposition.

    Uses only pure PyTorch elementwise ops (no LAPACK/cuSOLVER host sync),
    matching ``torch.linalg.eigh``'s forward ``UPLO`` triangle selection and
    symmetrized autograd backward (``eigh_backward`` distributes off-diagonal
    gradients ``0.5 * dX_ij`` across both triangles).
    """
    X_sym = 0.5 * (X + X.mT)
    X_tri = X.tril() if UPLO == "L" else X.triu()
    X_uplo = X_tri + X_tri.mT - torch.diag_embed(X.diagonal(dim1=-2, dim2=-1))
    # Forward uses the UPLO-selected triangle; backward matches eigh_backward's
    # symmetrized derivative.
    X_eff = X_sym + (X_uplo - X_sym).detach()
    a = X_eff[..., 0, 0]
    b = 0.5 * (X_eff[..., 0, 1] + X_eff[..., 1, 0])
    c = X_eff[..., 1, 1]
    m = 0.5 * (a + c)
    d = 0.5 * (a - c)
    r = torch.hypot(d, b)
    s = torch.stack([m - r, m + r], dim=-1)
    theta = 0.5 * torch.atan2(2.0 * b, a - c)
    ct = torch.cos(theta)
    st = torch.sin(theta)
    U = torch.stack(
        [torch.stack([-st, ct], dim=-1), torch.stack([ct, st], dim=-1)], dim=-2
    )
    info = torch.zeros(X.shape[:-2], dtype=torch.int32, device=X.device)
    return s, U, info


# =============================================================================
# 1. Default Behavior Unchanged
# =============================================================================


def test_spectral_ops_not_instantiable():
    with pytest.raises(RuntimeError, match="Cannot instantiate matrix_log"):
        matrix_log()


@pytest.mark.parametrize(
    "op, extra_args",
    [
        (matrix_log, ()),
        (matrix_exp, ()),
        (clamp_eigvals, (1e-3,)),
        (abs_eigvals, ()),
        (matrix_power, (0.75,)),
        (matrix_sqrt, ()),
        (matrix_inv_sqrt, ()),
        (matrix_softplus, ()),
        (matrix_inv_softplus, ()),
    ],
)
def test_default_spectral_ops_gradcheck(op, extra_args):
    X = _make_spd(2, n=3, dtype=torch.float64, eps=1.5, seed=7).requires_grad_(True)

    def fn(mat):
        return op.apply(ensure_sym(mat), *extra_args)

    assert gradcheck(fn, (X,), eps=1e-6, atol=1e-4, rtol=1e-3)


def test_default_matrix_sqrt_inv_gradcheck():
    X = _make_spd(2, n=3, dtype=torch.float64, eps=1.5, seed=11).requires_grad_(True)

    def fn(mat):
        s, inv_s = matrix_sqrt_inv.apply(ensure_sym(mat))
        return s + inv_s

    assert gradcheck(fn, (X,), eps=1e-6, atol=1e-4, rtol=1e-3)


def test_default_spectral_ops_torch_compile_fullgraph():
    X = _make_spd(3, n=4, dtype=torch.float32, seed=3).requires_grad_(True)

    def pipeline(mat):
        y = clamp_eigvals.apply(mat, 1e-3)
        y = matrix_exp.apply(matrix_log.apply(y))
        s, inv_s = matrix_sqrt_inv.apply(y)
        return sym_to_upper(s @ inv_s)

    compiled = torch.compile(pipeline, fullgraph=True)
    ref = pipeline(X)
    out = compiled(X)
    assert_close(out, ref, atol=1e-5, rtol=1e-5)

    (g_ref,) = torch.autograd.grad(ref.sum(), X, retain_graph=True)
    (g_out,) = torch.autograd.grad(out.sum(), X)
    assert_close(g_out, g_ref, atol=1e-5, rtol=1e-5)


def test_reeig_threshold_cached_and_updated_on_load_state_dict():
    layer = ReEig(threshold=1e-2)
    other = ReEig(threshold=0.5)
    dynamic = ReEig()

    assert layer._get_threshold_value(torch.eye(2)) == pytest.approx(1e-2)
    layer.load_state_dict(other.state_dict())
    assert not layer._use_dynamic_threshold
    assert layer._get_threshold_value(torch.eye(2)) == pytest.approx(0.5)

    X = torch.diag(torch.tensor([0.01, 2.0]))
    out = layer(X)
    assert_close(torch.linalg.eigvalsh(out), torch.tensor([0.5, 2.0]))

    # Cross-loading between dynamic (threshold=None -> 0.0) and explicit ReEig
    layer.load_state_dict(dynamic.state_dict())
    assert layer._use_dynamic_threshold
    assert layer._get_threshold_value(X) > 0.0

    dynamic.load_state_dict(other.state_dict())
    assert not dynamic._use_dynamic_threshold
    assert dynamic._get_threshold_value(X) == pytest.approx(0.5)

    # Pre/post load_state_dict and .to(dtype=...) threshold consistency
    r16 = ReEig(threshold=0.1, dtype=torch.float16)
    r16_copy = ReEig(threshold=0.2, dtype=torch.float16)
    pre_val = r16._get_threshold_value(torch.eye(2, dtype=torch.float64))
    r16_copy.load_state_dict(r16.state_dict())
    assert r16_copy._get_threshold_value(torch.eye(2, dtype=torch.float64)) == pre_val

    r_cast = ReEig(threshold=0.1, dtype=torch.float64).to(dtype=torch.float16)
    assert r_cast._get_threshold_value(torch.eye(2, dtype=torch.float64)) == pre_val

    # Tensor threshold construction emits no copy-construct warning
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        r_ten = ReEig(threshold=torch.tensor(0.25))
        assert r_ten._get_threshold_value(X) == pytest.approx(0.25)


def test_eigh_and_eigvalsh_uplo_dispatch_and_validation():
    M = torch.tensor([[3.0, 0.2], [0.9, 4.0]], dtype=torch.float64)
    s_l, U_l = _eigh(M, UPLO="L")
    s_u, U_u = _eigh(M, UPLO="U")
    s_l_ref, U_l_ref = torch.linalg.eigh(M, UPLO="L")
    s_u_ref, U_u_ref = torch.linalg.eigh(M, UPLO="U")
    assert_close(s_l, s_l_ref)
    assert_close(U_l, U_l_ref)
    assert_close(s_u, s_u_ref)
    assert_close(U_u, U_u_ref)
    assert_close(_eigvalsh(M, UPLO="L"), torch.linalg.eigvalsh(M, UPLO="L"))
    assert_close(_eigvalsh(M, UPLO="U"), torch.linalg.eigvalsh(M, UPLO="U"))

    with pytest.raises(ValueError, match="UPLO"):
        _eigh(M, UPLO="X")
    with pytest.raises(ValueError, match="UPLO"):
        _eigvalsh(M, UPLO="X")

    uplo_seen: list[str] = []

    class UploBackend:
        def eigh(self, X, UPLO="L"):
            uplo_seen.append(UPLO)
            return torch.linalg.eigh(X, UPLO=UPLO)

    class SingleArgBackend:
        """Minimal single-arg eigh hook: serves UPLO='L', falls back on 'U'."""

        def __init__(self):
            self.calls = 0

        def eigh(self, X):
            self.calls += 1
            return torch.linalg.eigh(X, UPLO="L")

    with spectral_backend(UploBackend()):
        assert_close(_eigh(M, UPLO="U")[0], s_u_ref)
        assert_close(_eigvalsh(M, UPLO="U"), s_u_ref)
    assert uplo_seen == ["U", "U"]

    single = SingleArgBackend()
    with spectral_backend(single):
        assert_close(_eigh(M, UPLO="L")[0], s_l_ref)
        assert_close(_eigh(M, UPLO="U")[0], s_u_ref)
    assert single.calls == 1


# =============================================================================
# 2. Global & Context Manager Scoping
# =============================================================================


def test_backend_validation():
    assert get_spectral_backend() is None
    with pytest.raises(TypeError):
        set_spectral_backend("not_a_backend_object")
    with pytest.raises(TypeError):
        with spectral_backend("not_a_backend_object"):
            pass


def test_global_and_scoped_backend_precedence_and_exception_restoration():
    class TagBackend:
        def __init__(self, tag: str):
            self.tag = tag

    b_global = TagBackend("global")
    b_outer = TagBackend("outer")
    b_inner = TagBackend("inner")

    try:
        assert set_spectral_backend(b_global) is b_global
        assert get_spectral_backend() is b_global

        with spectral_backend(b_outer) as active:
            assert active is b_outer
            assert get_spectral_backend() is b_outer

            with spectral_backend(None) as default_active:
                assert default_active is None
                assert get_spectral_backend() is None

            assert get_spectral_backend() is b_outer

            with pytest.raises(RuntimeError, match="boom"):
                with spectral_backend(b_inner):
                    assert get_spectral_backend() is b_inner
                    raise RuntimeError("boom")

            assert get_spectral_backend() is b_outer

        assert get_spectral_backend() is b_global
    finally:
        set_spectral_backend(None)
    assert get_spectral_backend() is None


def test_spectral_backend_thread_isolation():
    class TagBackend:
        def __init__(self, tag: str):
            self.tag = tag

    b1 = TagBackend("t1")
    b2 = TagBackend("t2")
    barrier = threading.Barrier(2)
    observed: dict[str, str | None] = {}

    def worker(key: str, backend: TagBackend):
        with spectral_backend(backend):
            barrier.wait()
            active = get_spectral_backend()
            observed[key] = active.tag if active is not None else None
            barrier.wait()

    t1 = threading.Thread(target=worker, args=("t1", b1))
    t2 = threading.Thread(target=worker, args=("t2", b2))
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    assert observed == {"t1": "t1", "t2": "t2"}
    assert get_spectral_backend() is None


# =============================================================================
# 3. Partial Backends, NotImplemented Fallback, and Fused Hooks
# =============================================================================


def test_partial_duck_typed_backend_and_selective_fallback():
    calls: list[tuple[str, int, torch.dtype]] = []

    class PartialBackend:
        """Duck-typed backend (does not inherit SpectralBackend)."""

        def matrix_log(self, X: torch.Tensor):
            if X.is_complex() or X.dtype != torch.float32 or X.shape[-1] > 4:
                return NotImplemented
            calls.append(("matrix_log", X.shape[-1], X.dtype))
            # Differentiable reference computation
            s, U = torch.linalg.eigh(X)
            return (U * s.clamp(min=1e-5).log().unsqueeze(-2)) @ U.mT

        def clamp_eigvals(self, X: torch.Tensor, threshold):
            if X.is_complex() or X.shape[-1] > 4:
                return NotImplemented
            assert isinstance(threshold, float)
            calls.append(("clamp_eigvals", X.shape[-1], X.dtype))
            s, U = torch.linalg.eigh(X)
            return (U * s.clamp(min=threshold).unsqueeze(-2)) @ U.mT

    X_small_f32 = _make_spd(2, n=4, dtype=torch.float32, seed=1).requires_grad_(True)
    X_large_f32 = _make_spd(2, n=6, dtype=torch.float32, seed=2).requires_grad_(True)
    X_small_f64 = _make_spd(2, n=4, dtype=torch.float64, seed=3).requires_grad_(True)

    ref_small = matrix_log.apply(X_small_f32).detach()
    ref_large = matrix_log.apply(X_large_f32).detach()
    ref_f64 = matrix_log.apply(X_small_f64).detach()

    reeig_dyn = ReEig()
    reeig_exp = ReEig(threshold=0.25)

    with spectral_backend(PartialBackend()):
        out_small = matrix_log.apply(X_small_f32)
        out_large = matrix_log.apply(X_large_f32)
        out_f64 = matrix_log.apply(X_small_f64)
        # Unimplemented op falls back seamlessly
        out_exp = matrix_exp.apply(X_small_f32)
        # ReEig passes float thresholds (both dynamic and explicit)
        out_re_dyn = reeig_dyn(X_small_f32)
        out_re_exp = reeig_exp(X_small_f32)
        # Complex input falls back cleanly to default clamp_eigvals
        A_c = torch.randn(2, 3, 3, dtype=torch.complex64)
        X_c = A_c @ A_c.mH + torch.eye(3, dtype=torch.complex64)
        out_c = clamp_eigvals.apply(X_c, 0.1)

        out_small.sum().backward()
        assert X_small_f32.grad is not None and torch.isfinite(X_small_f32.grad).all()

    assert_close(out_small, ref_small, atol=1e-5, rtol=1e-5)
    assert_close(out_large, ref_large, atol=1e-5, rtol=1e-5)
    assert_close(out_f64, ref_f64, atol=1e-12, rtol=1e-12)
    assert torch.isfinite(out_exp).all()
    assert torch.isfinite(out_re_dyn).all()
    assert torch.isfinite(out_re_exp).all()
    assert out_c.is_complex() and torch.isfinite(out_c).all()

    # Only supported (n<=4, float32) matrix_log and clamp_eigvals calls hit the backend
    assert calls == [
        ("matrix_log", 4, torch.float32),
        ("clamp_eigvals", 4, torch.float32),
        ("clamp_eigvals", 4, torch.float32),
    ]


def test_all_fused_hooks_and_matrix_power_tensor_exponent():
    called: list[str] = []

    class TrackingBackend:
        def _record(self, name: str):
            called.append(name)

        def matrix_log(self, X):
            self._record("matrix_log")
            s, U = torch.linalg.eigh(X)
            return (U * s.log().unsqueeze(-2)) @ U.mT

        def matrix_exp(self, X):
            self._record("matrix_exp")
            s, U = torch.linalg.eigh(X)
            return (U * s.exp().unsqueeze(-2)) @ U.mT

        def clamp_eigvals(self, X, threshold):
            self._record("clamp_eigvals")
            s, U = torch.linalg.eigh(X)
            return (U * s.clamp(min=threshold).unsqueeze(-2)) @ U.mT

        def abs_eigvals(self, X):
            self._record("abs_eigvals")
            s, U = torch.linalg.eigh(X)
            return (U * s.abs().unsqueeze(-2)) @ U.mT

        def matrix_power(self, X, exponent):
            self._record("matrix_power")
            s, U = torch.linalg.eigh(X)
            return (U * s.pow(exponent).unsqueeze(-2)) @ U.mT

        def matrix_sqrt(self, X):
            self._record("matrix_sqrt")
            s, U = torch.linalg.eigh(X)
            return (U * s.sqrt().unsqueeze(-2)) @ U.mT

        def matrix_inv_sqrt(self, X):
            self._record("matrix_inv_sqrt")
            s, U = torch.linalg.eigh(X)
            return (U * s.rsqrt().unsqueeze(-2)) @ U.mT

        def matrix_sqrt_inv(self, X):
            self._record("matrix_sqrt_inv")
            s, U = torch.linalg.eigh(X)
            return (
                (U * s.sqrt().unsqueeze(-2)) @ U.mT,
                (U * s.rsqrt().unsqueeze(-2)) @ U.mT,
            )

        def matrix_softplus(self, X):
            self._record("matrix_softplus")
            s, U = torch.linalg.eigh(X)
            return (U * torch.log2(1.0 + torch.pow(2.0, s)).unsqueeze(-2)) @ U.mT

        def matrix_inv_softplus(self, X):
            self._record("matrix_inv_softplus")
            s, U = torch.linalg.eigh(X)
            return (U * torch.log2(torch.pow(2.0, s) - 1.0).unsqueeze(-2)) @ U.mT

    X = _make_spd(2, n=3, dtype=torch.float64, eps=1.5, seed=5).requires_grad_(True)
    p = torch.tensor(0.6, dtype=torch.float64, requires_grad=True)

    ref_pow = matrix_power.apply(X, p)
    gX_ref, gp_ref = torch.autograd.grad(ref_pow.sum(), (X, p))

    with spectral_backend(TrackingBackend()):
        matrix_log.apply(X)
        matrix_exp.apply(X)
        clamp_eigvals.apply(X, 1e-3)
        abs_eigvals.apply(X)
        out_pow = matrix_power.apply(X, p)
        gX, gp = torch.autograd.grad(out_pow.sum(), (X, p))
        matrix_sqrt.apply(X)
        matrix_inv_sqrt.apply(X)
        matrix_sqrt_inv.apply(X)
        matrix_softplus.apply(X)
        matrix_inv_softplus.apply(X)

    assert_close(out_pow, ref_pow)
    assert_close(gX, gX_ref)
    assert_close(gp, gp_ref)
    assert called == [
        "matrix_log",
        "matrix_exp",
        "clamp_eigvals",
        "abs_eigvals",
        "matrix_power",
        "matrix_sqrt",
        "matrix_inv_sqrt",
        "matrix_sqrt_inv",
        "matrix_softplus",
        "matrix_inv_softplus",
    ]


def test_logeig_and_spd_to_log_tokens_matrix_log_upper_hook():
    called: list[tuple[str, bool, bool]] = []

    class FusedLogUpperBackend:
        def matrix_log(self, X):
            called.append(("matrix_log", False, False))
            s, U = torch.linalg.eigh(X)
            return (U * s.log().unsqueeze(-2)) @ U.mT

        def matrix_log_upper(self, X, *, preserve_norm=True, upper=True):
            if X.shape[-1] > 4:
                return NotImplemented
            called.append(("matrix_log_upper", preserve_norm, upper))
            s, U = torch.linalg.eigh(X)
            Y = (U * s.log().unsqueeze(-2)) @ U.mT
            return sym_to_upper(Y, preserve_norm=preserve_norm, upper=upper)

    X_small = _make_spd(2, n=4, dtype=torch.float64, seed=9).requires_grad_(True)
    X_large = _make_spd(2, n=5, dtype=torch.float64, seed=10).requires_grad_(True)

    logeig_upper = LogEig(upper=True)
    logeig_full = LogEig(upper=False, flatten=False)
    logeig_ag = LogEig(upper=True, autograd=True)

    ref_upper = logeig_upper(X_small).detach()
    ref_tokens = spd_to_log_tokens(X_small, preserve_norm=False).detach()

    with spectral_backend(FusedLogUpperBackend()):
        out_upper = logeig_upper(X_small)
        (g_upper,) = torch.autograd.grad(out_upper.sum(), X_small)
        assert torch.isfinite(g_upper).all()

        # Fallback to matrix_log when matrix_log_upper returns NotImplemented
        logeig_upper(X_large)

        # upper=False calls matrix_log, not matrix_log_upper
        logeig_full(X_small)

        # autograd=True uses matrix_log_func -> eigh (neither matrix_log nor matrix_log_upper)
        logeig_ag(X_small)

        # spd_to_log_tokens forwards preserve_norm
        out_tokens = spd_to_log_tokens(X_small, preserve_norm=False)

    assert_close(out_upper, ref_upper)
    assert_close(out_tokens, ref_tokens)
    assert called == [
        ("matrix_log_upper", True, True),
        ("matrix_log", False, False),
        ("matrix_log", False, False),
        ("matrix_log_upper", False, True),
    ]


def test_eigh_backend_covers_modeig_spdresnet_and_eigvalsh():
    calls: list[str] = []

    class EighOnlyBackend:
        def eigh(self, X):
            calls.append("eigh")
            return torch.linalg.eigh(X)

    X = _make_spd(2, n=4, dtype=torch.float32, seed=4).requires_grad_(True)
    Y = _make_spd(2, n=4, dtype=torch.float32, seed=5)
    block = SPDResBlock(num_features=4)
    alem = AdaptiveLogEuclidean(num_features=4, return_spd=True)
    cca_loss = GeodesicCCALoss(outdim_size=3)

    with spectral_backend(EighOnlyBackend()):
        matrix_log.apply(X)  # modeig_forward via Function
        matrix_log_func(X)  # modeig_forward via autograd=True
        block(X)  # SPDResBlock
        alem(X)  # AdaptiveLogEuclidean
        airm_distance(X, Y)  # matrix_inv_sqrt + eigvalsh -> eigh
        cca_loss(X, Y)  # matrix_log + matrix_inv_sqrt + eigvalsh -> eigh

    assert len(calls) >= 8


def test_torch_compile_fullgraph_with_backend_switching():
    X = _make_spd(2, n=3, dtype=torch.float32, seed=6)
    expeig = ExpEig()

    class ScaledExpBackend:
        def matrix_exp(self, mat):
            s, U = torch.linalg.eigh(mat)
            return (U * (s.exp() + 1.0).unsqueeze(-2)) @ U.mT

    compiled = torch.compile(expeig, fullgraph=True)
    ref_default = expeig(X)
    assert_close(compiled(X), ref_default, atol=1e-5, rtol=1e-5)

    with spectral_backend(ScaledExpBackend()):
        out_custom = compiled(X)
        assert_close(out_custom, ref_default + torch.eye(3), atol=1e-5, rtol=1e-5)

    assert_close(compiled(X), ref_default, atol=1e-5, rtol=1e-5)


# =============================================================================
# 4. Automatic torch.linalg.eigh_ex / eigvalsh_ex Dispatch
# =============================================================================


def test_eigh_ex_not_used_on_cpu(monkeypatch):
    called = False

    def fake_eigh_ex(X):
        nonlocal called
        called = True
        return _sync_free_eigh_ex_2x2(X)

    monkeypatch.setattr(torch.linalg, "eigh_ex", fake_eigh_ex, raising=False)
    X = _make_spd(2, n=2, dtype=torch.float64, device="cpu", seed=1)
    s, U = _eigh(X)
    assert not called
    s_ref, U_ref = torch.linalg.eigh(X)
    assert_close(s, s_ref)
    assert_close(U, U_ref)


@pytest.mark.gpu
def test_mocked_eigh_ex_cuda_autograd_sync_free_compile_and_cudagraph(
    monkeypatch, cuda_device
):
    """Verify automatic ``torch.linalg.eigh_ex`` pickup on CUDA.

    With a sync-free differentiable ``eigh_ex`` mocked onto ``torch.linalg``,
    ``spd_learn`` spectral ops, ``SPDResBlock``, ``AdaptiveLogEuclidean``,
    ``airm_distance``, and ``GeodesicCCALoss`` all execute with zero CUDA host
    synchronizations, trace cleanly under ``torch.compile(fullgraph=True)``,
    and can be captured in a ``torch.cuda.CUDAGraph``.
    """
    call_count = 0

    def fake_eigh_ex(X, *, UPLO="L"):
        nonlocal call_count
        call_count += 1
        return _sync_free_eigh_ex_2x2(X, UPLO=UPLO)

    X = _make_spd(4, n=2, dtype=torch.float64, device=cuda_device, seed=13)
    Y = _make_spd(4, n=2, dtype=torch.float64, device=cuda_device, seed=14)

    block = SPDResBlock(num_features=2, hidden_channels=4).to(
        device=cuda_device, dtype=torch.float64
    )
    alem = AdaptiveLogEuclidean(num_features=2, return_spd=True).to(
        device=cuda_device, dtype=torch.float64
    )
    reeig = ReEig(threshold=0.1).to(device=cuda_device, dtype=torch.float64)
    logeig = LogEig(upper=True).to(device=cuda_device, dtype=torch.float64)
    logeig_ag = LogEig(upper=True, autograd=True).to(
        device=cuda_device, dtype=torch.float64
    )

    def forward_all(mat_x, mat_y):
        a = logeig(reeig(mat_x))
        b = logeig_ag(mat_x)
        c = block(mat_x)
        d = alem(mat_x)
        tokens = spd_to_log_tokens(mat_x, preserve_norm=True)
        dist = airm_distance(mat_x, mat_y)
        return a.sum() + b.sum() + c.sum() + d.sum() + tokens.sum() + dist.sum()

    # Reference outputs & gradients using standard torch.linalg.eigh
    X_ref = X.clone().requires_grad_(True)
    loss_ref_t = forward_all(X_ref, Y)
    (gX_ref,) = torch.autograd.grad(loss_ref_t, X_ref)
    loss_ref = loss_ref_t.detach().clone()
    del loss_ref_t, X_ref

    monkeypatch.setattr(torch.linalg, "eigh_ex", fake_eigh_ex, raising=False)

    # 1. Eager under sync_debug_mode("error")
    X_ex = X.clone().requires_grad_(True)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        loss_ex = forward_all(X_ex, Y)
        (gX_ex,) = torch.autograd.grad(loss_ex, X_ex)
    finally:
        torch.cuda.set_sync_debug_mode("default")

    assert call_count >= 6
    assert_close(loss_ex, loss_ref, atol=1e-10, rtol=1e-10)
    assert_close(gX_ex, gX_ref, atol=1e-9, rtol=1e-9)
    del loss_ex, gX_ex, X_ex

    # 2. torch.compile(fullgraph=True) under sync_debug_mode("error")
    compiled_fn = torch.compile(forward_all, fullgraph=True)
    # Warmup / compile outside strict mode (Inductor may sync during compilation)
    X_warm = X.clone().requires_grad_(True)
    loss_warm = compiled_fn(X_warm, Y)
    (gX_warm,) = torch.autograd.grad(loss_warm, X_warm)
    assert_close(loss_warm, loss_ref, atol=1e-10, rtol=1e-10)
    assert_close(gX_warm, gX_ref, atol=1e-9, rtol=1e-9)
    del loss_warm, gX_warm, X_warm

    X_comp = X.clone().requires_grad_(True)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        loss_comp = compiled_fn(X_comp, Y)
        (gX_comp,) = torch.autograd.grad(loss_comp, X_comp)
    finally:
        torch.cuda.set_sync_debug_mode("default")

    assert_close(loss_comp, loss_ref, atol=1e-10, rtol=1e-10)
    assert_close(gX_comp, gX_ref, atol=1e-9, rtol=1e-9)
    del loss_comp, gX_comp, X_comp

    # 3. CUDA Graph capture (forward + backward)
    s_stream = torch.cuda.Stream()
    s_stream.wait_stream(torch.cuda.current_stream())
    static_X = X.clone().requires_grad_(True)
    static_Y = Y.clone()
    with torch.cuda.stream(s_stream):
        # Warmup on the capture stream
        for _ in range(2):
            block.zero_grad(set_to_none=True)
            alem.zero_grad(set_to_none=True)
            static_X.grad = None
            out = forward_all(static_X, static_Y)
            out.backward()
            del out
    torch.cuda.current_stream().wait_stream(s_stream)

    graph = torch.cuda.CUDAGraph()
    block.zero_grad(set_to_none=True)
    alem.zero_grad(set_to_none=True)
    static_X.grad = None
    with torch.cuda.graph(graph, stream=s_stream):
        static_loss = forward_all(static_X, static_Y)
        static_loss.backward()

    graph.replay()
    torch.cuda.synchronize()
    assert_close(static_loss, loss_ref, atol=1e-10, rtol=1e-10)
    assert_close(static_X.grad, gX_ref, atol=1e-9, rtol=1e-9)


@pytest.mark.gpu
def test_mocked_eigvalsh_ex_priority_on_cuda(monkeypatch, cuda_device):
    called: list[str] = []

    def fake_eigvalsh_ex(X, *, UPLO="L"):
        called.append(f"eigvalsh_ex:{UPLO}")
        s, _, info = _sync_free_eigh_ex_2x2(X, UPLO=UPLO)
        return s, info

    def fake_eigh_ex(X, *, UPLO="L"):
        called.append(f"eigh_ex:{UPLO}")
        return _sync_free_eigh_ex_2x2(X, UPLO=UPLO)

    monkeypatch.setattr(torch.linalg, "eigvalsh_ex", fake_eigvalsh_ex, raising=False)
    monkeypatch.setattr(torch.linalg, "eigh_ex", fake_eigh_ex, raising=False)

    X = _make_spd(3, n=2, dtype=torch.float64, device=cuda_device, seed=21)
    s_ref = torch.linalg.eigvalsh(X, UPLO="U")

    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        s = _eigvalsh(X, UPLO="U")
    finally:
        torch.cuda.set_sync_debug_mode("default")

    assert called == ["eigvalsh_ex:U"]
    assert_close(s, s_ref)


def test_fused_reeig_logeig_keeps_one_argument_matrix_log_hooks():
    """``LogEig(clamp_min=...)`` must not pass the floor to a ``matrix_log(X)`` hook."""
    calls: list[str] = []

    class Backend:
        def matrix_log(self, X):
            calls.append("matrix_log")
            s, U = torch.linalg.eigh(X)
            return (U * s.clamp(min=1e-5).log().unsqueeze(-2)) @ U.mT

        def eigh(self, X, UPLO="L"):
            calls.append("eigh")
            return torch.linalg.eigh(X, UPLO=UPLO)

    X = _make_spd(3, n=5, dtype=torch.float64, seed=7)
    reeig, logeig = ReEig(), LogEig(upper=False, flatten=False)
    threshold = reeig._get_threshold(X)
    reference = logeig(reeig(X))
    with spectral_backend(Backend()):
        fused = logeig(X, clamp_min=threshold)
        assert calls and "matrix_log" not in calls  # floor -> default path, eigh hook
        calls.clear()
        unfused = matrix_log.apply(X)
        assert calls == ["matrix_log"]
    assert_close(fused, reference)
    assert_close(unfused, matrix_log_func(X))
