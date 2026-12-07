# Copyright (c) 2024-now SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause
"""Hugging Face ``kernels`` layer hooks and minimal spectral backend dispatch."""

from __future__ import annotations

import os

from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from types import ModuleType
from typing import Any

import torch


try:
    from kernels import use_kernel_forward_from_hub as _hf_use_kernel_forward
except ImportError:
    _hf_use_kernel_forward = None


class _BackendState(ModuleType):
    # Dynamo can guard a module attribute on versions that cannot trace ContextVar.get.
    default: Any = None
    override: ContextVar[Any] = ContextVar("spd_learn_spectral_backend")

    @property
    def active(self) -> Any:
        return self.override.get(self.default)

    @property
    def __dict__(self):
        # PyTorch 2.3 reads module attributes through __dict__ when tracing.
        return {**super().__dict__, "active": self.active}


_state = _BackendState("spd_learn_spectral_backend")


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
    _state.default = backend
    return backend


def get_spectral_backend() -> Any:
    """Return the active spectral backend for the current context (or ``None``)."""
    return _state.active


@contextmanager
def spectral_backend(backend: Any | None) -> Generator[Any, None, None]:
    """Temporarily activate ``backend`` (or ``None`` for PyTorch default)."""
    if isinstance(backend, (str, bytes)):
        raise TypeError(
            f"Expected a backend object or None, got {type(backend).__name__}."
        )
    token = _state.override.set(backend)
    try:
        yield backend
    finally:
        _state.override.reset(token)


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
