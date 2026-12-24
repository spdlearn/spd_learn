# Copyright (c) 2024-now SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause
"""Tests for Hugging Face ``kernels`` layer hooks and spectral backend dispatch."""

from __future__ import annotations

import sys
import threading

from contextvars import copy_context

import pytest
import torch

from torch.autograd import gradcheck
from torch.testing import assert_close

import spd_learn.functional.backend as backend_mod

from spd_learn.functional import (
    abs_eigvals,
    airm_distance,
    clamp_eigvals,
    dispatch_spectral,
    eigh,
    eigvalsh,
    ensure_sym,
    get_spectral_backend,
    log_tokens_to_spd,
    matrix_exp,
    matrix_inv_softplus,
    matrix_inv_sqrt,
    matrix_log,
    matrix_polar,
    matrix_power,
    matrix_softplus,
    matrix_sqrt,
    matrix_sqrt_inv,
    set_spectral_backend,
    spd_to_log_tokens,
    spectral_backend,
    sym_to_upper,
    use_kernel_forward_from_hub,
    vec_to_sym,
)
from spd_learn.models import AdaptiveLogEuclidean, SPDResBlock
from spd_learn.models.deepgeocca import GeodesicCCALoss
from spd_learn.modules import (
    BiMap,
    ExpEig,
    LogEig,
    ReEig,
    SPDBatchNormMean,
    SPDBatchNormMeanVar,
    Vech,
)


def make_spd(
    *batch: int, n: int = 3, dtype: torch.dtype = torch.float64, seed: int = 0
):
    gen = torch.Generator().manual_seed(seed)
    a = torch.randn(*batch, n, n, dtype=dtype, generator=gen)
    return a @ a.mT + 1.5 * torch.eye(n, dtype=dtype)


def test_hf_kernels_layer_decorators_and_hub_delegation(monkeypatch):
    expected = {
        ReEig: "ReEig",
        LogEig: "LogEig",
        ExpEig: "ExpEig",
        BiMap: "BiMap",
        SPDBatchNormMean: "SPDBatchNormMean",
        SPDBatchNormMeanVar: "SPDBatchNormMeanVar",
    }
    for cls, name in expected.items():
        assert getattr(cls, "kernel_layer_name", None) == name

    seen = []
    monkeypatch.setattr(
        backend_mod,
        "_hf_use_kernel_forward",
        lambda name: (
            lambda cls: (seen.append(name), setattr(cls, "_hub", name), cls)[-1]
        ),
    )

    @use_kernel_forward_from_hub("CustomSPD")
    class DummyLayer(torch.nn.Module):
        pass

    assert seen == ["CustomSPD"] and DummyLayer._hub == "CustomSPD"

    monkeypatch.setenv("USE_HUB_KERNELS", "0")

    @use_kernel_forward_from_hub("DisabledHub")
    class FallbackLayer(torch.nn.Module):
        pass

    assert FallbackLayer.kernel_layer_name == "DisabledHub"


def test_backend_context_global_and_threads():
    assert get_spectral_backend() is None
    assert dispatch_spectral("matrix_log", torch.eye(2)) is NotImplemented

    with pytest.raises(TypeError, match="Expected a backend object"):
        set_spectral_backend("bad")
    with pytest.raises(TypeError, match="Expected a backend object"):
        with spectral_backend(b"bad"):
            pass

    g, c = object(), object()
    try:
        assert set_spectral_backend(g) is g
        assert get_spectral_backend() is g
        with spectral_backend(c) as active:
            assert active is c and get_spectral_backend() is c
            with spectral_backend(None):
                assert get_spectral_backend() is None
            assert get_spectral_backend() is c

        observed = []
        t = threading.Thread(target=lambda: observed.append(get_spectral_backend()))
        with spectral_backend(c):
            t.start()
            t.join()
        assert observed == [g]
    finally:
        set_spectral_backend(None)
    assert get_spectral_backend() is None


@pytest.mark.parametrize(
    "op, args",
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
        (matrix_polar, ()),
    ],
)
def test_spectral_ops_gradcheck_and_backend_override(op, args):
    x = make_spd(2, n=3, seed=5).requires_grad_(True)
    assert gradcheck(
        lambda m: op.apply(ensure_sym(m), *args), (x,), eps=1e-6, atol=1e-4
    )

    calls = []

    class HookBackend:
        def __getattr__(self, name):
            if name != op.__name__:
                raise AttributeError(name)
            return lambda *a: (calls.append(name), NotImplemented)[-1]

    with spectral_backend(HookBackend()):
        out = op.apply(x.detach(), *args)
    assert calls == [op.__name__]
    assert_close(out, op.apply(x.detach(), *args))


def test_eigh_eigvalsh_and_fused_upper_hooks():
    x = make_spd(2, n=3, seed=9)
    calls = []

    class EighOnlyBackend:
        def eigh(self, mat, UPLO="L"):
            calls.append(("eigh", UPLO))
            return torch.linalg.eigh(mat, UPLO=UPLO)

        def matrix_log_upper(self, mat, *, preserve_norm=True, upper=True):
            calls.append(("matrix_log_upper", preserve_norm, upper))
            return sym_to_upper(matrix_log.apply(mat), preserve_norm=preserve_norm)

    expected_distance = airm_distance(x[0], x[1])
    with spectral_backend(EighOnlyBackend()):
        assert_close(airm_distance(x[0], x[1]), expected_distance)
        assert calls == [("eigh", "L")]
        assert_close(eigvalsh(x), torch.linalg.eigvalsh(x))
        assert_close(LogEig(upper=True)(x), sym_to_upper(matrix_log.apply(x)))
        assert_close(
            LogEig(upper=False, flatten=True)(x), matrix_log.apply(x).flatten(-2)
        )
        assert_close(
            matrix_log.apply(x, torch.tensor(1e-4, dtype=x.dtype)),
            matrix_log.apply(x, torch.tensor(1e-4, dtype=x.dtype)),
        )
        toks = spd_to_log_tokens(x, preserve_norm=True, check_spd=False)
        assert_close(log_tokens_to_spd(toks, preserve_norm=True, check_spd=False), x)
        assert spd_to_log_tokens(x, check_spd=True).shape == toks.shape
        assert SPDResBlock(3)(x.float()).shape == (2, 3, 3)
        assert AdaptiveLogEuclidean(3)(x.float()).shape == (2, 3, 3)
        assert GeodesicCCALoss(outdim_size=2)(x.float(), x.float()).ndim == 0

    assert ("eigh", "L") in calls
    assert ("matrix_log_upper", True, True) in calls

    class EigvalshBackend:
        def eigvalsh(self, mat, UPLO="L"):
            return torch.linalg.eigvalsh(mat, UPLO=UPLO)

    with spectral_backend(EigvalshBackend()):
        assert_close(eigvalsh(x), torch.linalg.eigvalsh(x))
        assert_close(eigh(x)[0], torch.linalg.eigvalsh(x))


def test_reeig_thresholds_and_torch_compile_fullgraph():
    x = make_spd(2, n=3, dtype=torch.float32, seed=3).requires_grad_(True)
    r_dyn = ReEig()
    r_ten = ReEig(threshold=torch.tensor(1e-3))
    assert_close(
        r_dyn._get_threshold(x),
        torch.tensor(r_dyn._get_threshold(x).item(), dtype=x.dtype),
    )
    assert r_ten(x).shape == x.shape

    class ScaleLogBackend:
        def matrix_log(self, mat):
            s, u = torch.linalg.eigh(mat)
            return (u * (2.0 * s.clamp_min(1e-5).log()).unsqueeze(-2)) @ u.mT

    compiled = torch.compile(
        lambda m: sym_to_upper(matrix_exp.apply(matrix_log.apply(r_dyn(m)))),
        backend="aot_eager" if sys.platform == "win32" else "inductor",
        fullgraph=True,
    )
    ref_default = sym_to_upper(matrix_exp.apply(matrix_log.apply(r_dyn(x))))
    assert_close(compiled(x), ref_default, atol=1e-5, rtol=1e-5)

    default_context = copy_context()
    with spectral_backend(ScaleLogBackend()):
        out_custom = compiled(x)
        s, u = torch.linalg.eigh(r_dyn(x))
        ref_custom = sym_to_upper(
            matrix_exp.apply((u * (2.0 * s.clamp_min(1e-5).log()).unsqueeze(-2)) @ u.mT)
        )
        assert_close(out_custom, ref_custom, atol=1e-5, rtol=1e-5)
        assert_close(
            default_context.run(compiled, x), ref_default, atol=1e-5, rtol=1e-5
        )

    assert_close(compiled(x), ref_default, atol=1e-5, rtol=1e-5)
    assert matrix_sqrt_inv.apply(x)[0].shape == x.shape


def test_packing_backend_hooks():
    x = make_spd(2, n=3, seed=11)
    v_ref = sym_to_upper(x, preserve_norm=False, upper=False)
    m_ref = vec_to_sym(v_ref, preserve_norm=False, upper=False)
    calls = []

    class PackingBackend:
        def sym_to_upper(self, mat, preserve_norm=True, upper=True):
            calls.append(("sym_to_upper", preserve_norm, upper))
            if not preserve_norm and not upper:
                return NotImplemented
            return mat.new_full(
                (*mat.shape[:-2], mat.shape[-1] * (mat.shape[-1] + 1) // 2), 7.0
            )

        def vec_to_sym(self, vec, preserve_norm=True, upper=True):
            calls.append(("vec_to_sym", preserve_norm, upper))
            if not preserve_norm and not upper:
                return NotImplemented
            n = int((1 + 8 * vec.shape[-1]) ** 0.5 - 1) // 2
            return vec.new_full((*vec.shape[:-1], n, n), 3.0)

    vech = Vech(preserve_norm=True, upper=False)
    with spectral_backend(PackingBackend()):
        assert_close(sym_to_upper(x, preserve_norm=False, upper=False), v_ref)
        assert_close(vec_to_sym(v_ref, preserve_norm=False, upper=False), m_ref)

        out_v = vech(x)
        assert_close(out_v, torch.full_like(out_v, 7.0))
        out_m = vech.inverse_transform(out_v)
        assert_close(out_m, torch.full_like(out_m, 3.0))
        assert_close(LogEig(upper=True)(x), torch.full_like(out_v, 7.0))
        assert_close(ExpEig(upper=True)(out_v), ExpEig()(out_m))

    assert calls == [
        ("sym_to_upper", False, False),
        ("vec_to_sym", False, False),
        ("sym_to_upper", True, False),
        ("vec_to_sym", True, False),
        ("sym_to_upper", True, True),
        ("vec_to_sym", True, True),
    ]
