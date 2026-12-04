# Copyright (c) 2024-now SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause
"""Hugging Face ``kernels`` layer hooks and minimal spectral backend dispatch."""

from __future__ import annotations

import os

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

import torch


try:
    from kernels import use_kernel_forward_from_hub as _hf_use_kernel_forward
except ImportError:
    _hf_use_kernel_forward = None

_UNSET: Any = object()
_global_backend: Any = None
_compiled_backend: Any = None
_context_backend: ContextVar[Any] = ContextVar(
    "spd_learn_spectral_backend", default=_UNSET
)


def use_kernel_forward_from_hub(layer_name: str):
    """Mark an :class:`torch.nn.Module` as extensible by ``kernels.kernelize``.

    Follows the Hugging Face ``kernels`` integration convention: delegates to
    ``kernels.use_kernel_forward_from_hub(layer_name)`` when ``kernels`` is
    installed (unless ``USE_HUB_KERNELS=0``), and otherwise records
    ``cls.kernel_layer_name = layer_name`` with zero runtime overhead.
    """
    if (
        _hf_use_kernel_forward is not None
        and os.environ.get("USE_HUB_KERNELS", "1") != "0"
    ):
        return _hf_use_kernel_forward(layer_name)

    def decorator(cls):
        cls.kernel_layer_name = layer_name
        return cls

    return decorator


def set_spectral_backend(backend: Any | None) -> Any:
    """Set the process-wide spectral backend (or ``None`` for PyTorch default)."""
    if isinstance(backend, (str, bytes)):
        raise TypeError(
            f"Expected a backend object or None, got {type(backend).__name__}."
        )
    global _global_backend, _compiled_backend
    _global_backend = backend
    if _context_backend.get() is _UNSET:
        _compiled_backend = backend
    return backend


def get_spectral_backend() -> Any:
    """Return the active spectral backend for the current context (or ``None``)."""
    if torch.compiler.is_compiling():
        return _compiled_backend
    val = _context_backend.get()
    return _global_backend if val is _UNSET else val


@contextmanager
def spectral_backend(backend: Any | None) -> Iterator[Any]:
    """Temporarily activate ``backend`` (or ``None`` for PyTorch default)."""
    if isinstance(backend, (str, bytes)):
        raise TypeError(
            f"Expected a backend object or None, got {type(backend).__name__}."
        )
    global _compiled_backend
    prev_compiled = _compiled_backend
    token = _context_backend.set(backend)
    _compiled_backend = backend
    try:
        yield backend
    finally:
        _context_backend.reset(token)
        _compiled_backend = prev_compiled


def dispatch_spectral(op_name: str, *args: Any, **kwargs: Any) -> Any:
    """Invoke ``op_name`` on the active backend, or return ``NotImplemented``."""
    fn = getattr(get_spectral_backend(), op_name, None)
    return NotImplemented if fn is None else fn(*args, **kwargs)


def eigh(X: torch.Tensor, UPLO: str = "L") -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric eigendecomposition routed through the active spectral backend."""
    res = dispatch_spectral("eigh", X, UPLO=UPLO)
    return torch.linalg.eigh(X, UPLO=UPLO) if res is NotImplemented else res


def eigvalsh(X: torch.Tensor, UPLO: str = "L") -> torch.Tensor:
    """Symmetric eigenvalues routed through the active spectral backend."""
    res = dispatch_spectral("eigvalsh", X, UPLO=UPLO)
    if res is not NotImplemented:
        return res
    res = dispatch_spectral("eigh", X, UPLO=UPLO)
    return torch.linalg.eigvalsh(X, UPLO=UPLO) if res is NotImplemented else res[0]


__all__ = [
    "dispatch_spectral",
    "eigh",
    "eigvalsh",
    "get_spectral_backend",
    "set_spectral_backend",
    "spectral_backend",
    "use_kernel_forward_from_hub",
]
