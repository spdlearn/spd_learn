# Copyright (c) 2024-now SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause
"""Minimal pluggable spectral backend and central eigendecomposition dispatch.

This module provides:

1. **Minimal backend hooks** (:func:`set_spectral_backend`,
   :func:`get_spectral_backend`, and :func:`spectral_backend`) so optional
   accelerator packages (such as ``spdlearn_kernel``) can plug fused CUDA
   spectral kernels or sync-free eigensolvers into ``spd_learn`` without
   monkey-patching internals. Any backend method may be omitted or return
   :data:`NotImplemented` to fall back transparently to ``spd_learn``'s default
   PyTorch implementation.
2. **Internal ``_eigh`` / ``_eigvalsh`` dispatch** that routes through the
   active backend's ``eigh`` / ``eigvalsh`` hooks when set and otherwise uses
   :func:`torch.linalg.eigh_ex` / :func:`torch.linalg.eigvalsh_ex` on non-CPU
   accelerators when available in PyTorch (falling back to
   :func:`torch.linalg.eigh` / :func:`torch.linalg.eigvalsh`).

Supported duck-typed backend hooks (all optional; return :data:`NotImplemented`
to fall back):

- ``eigh(X, UPLO="L")`` (or ``eigh(X)``) -> ``(eigenvalues, eigenvectors)``
- ``eigvalsh(X, UPLO="L")`` (or ``eigvalsh(X)``) -> ``eigenvalues``
- ``matrix_log(X)``, ``matrix_log_upper(X, *, preserve_norm=True, upper=True)``
- ``matrix_exp(X)``, ``clamp_eigvals(X, threshold)``, ``abs_eigvals(X)``
- ``matrix_power(X, exponent)``, ``matrix_sqrt(X)``, ``matrix_inv_sqrt(X)``,
  ``matrix_sqrt_inv(X)``
- ``matrix_softplus(X)``, ``matrix_inv_softplus(X)``

Fused hooks should query :func:`~spd_learn.functional.numerical.get_epsilon`
and :func:`~spd_learn.functional.numerical.get_loewner_threshold` so numerical
thresholds track :data:`~spd_learn.functional.numerical.numerical_config`, and
must preserve autograd semantics whenever ``torch.is_grad_enabled()`` and an
input requires gradients.

Examples
--------
>>> import torch
>>> from spd_learn.functional import (
...     get_spectral_backend,
...     matrix_log,
...     spectral_backend,
... )
>>> class MyBackend:
...     def matrix_log(self, X):
...         if not X.is_cuda:
...             return NotImplemented
...         s, U = torch.linalg.eigh(X)
...         return (U * s.clamp_min(1e-5).log().unsqueeze(-2)) @ U.mT
>>> with spectral_backend(MyBackend()) as active:
...     assert get_spectral_backend() is active
...     out = matrix_log.apply(torch.eye(3))
"""

from __future__ import annotations

import inspect

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

import torch


_UNSET: Any = object()
_global_backend: Any = None
_active_overrides: int = 0
_single_context_backend: Any = _UNSET
_backend_epoch: int = 0
_context_backend: ContextVar[Any] = ContextVar(
    "spd_learn_spectral_backend", default=_UNSET
)


def _validate_backend(backend: Any) -> Any:
    if backend is not None and isinstance(backend, (str, bytes)):
        raise TypeError(
            "Spectral backend must be a backend object implementing spectral hooks "
            f"or None to restore the default PyTorch backend, got {type(backend).__name__}."
        )
    return backend


def set_spectral_backend(backend: Any | None) -> Any:
    """Set the process-wide spectral backend (or ``None`` for default PyTorch).

    Parameters
    ----------
    backend : object or None
        A duck-typed backend object implementing one or more spectral hooks
        (such as ``eigh``, ``matrix_log``, ``matrix_log_upper``,
        ``clamp_eigvals``, etc.), or ``None`` to restore ``spd_learn``'s
        built-in PyTorch implementation.

    Returns
    -------
    Any
        The active global backend object (or ``None``).

    Notes
    -----
    Scoped overrides created with :func:`spectral_backend` take precedence over
    the global backend within their thread or async context.
    """
    global _global_backend, _backend_epoch
    _global_backend = _validate_backend(backend)
    _backend_epoch += 1
    return _global_backend


def get_spectral_backend() -> Any:
    """Return the active spectral backend for the current execution context.

    Returns
    -------
    Any
        The active backend object, or ``None`` when using the built-in PyTorch
        implementation.
    """
    _ = _backend_epoch
    if _active_overrides == 0:
        return _global_backend
    if _active_overrides == 1 and _single_context_backend is not _UNSET:
        return _single_context_backend
    backend = _context_backend.get()
    if backend is _UNSET:
        return _global_backend
    return backend


@contextmanager
def spectral_backend(backend: Any | None) -> Iterator[Any]:
    """Temporarily activate a spectral backend in the current context.

    Thread-safe and async-safe via :class:`contextvars.ContextVar`. Passing
    ``None`` temporarily reverts to the built-in PyTorch implementation even
    when a global backend is set via :func:`set_spectral_backend`.

    Parameters
    ----------
    backend : object or None
        Duck-typed backend object implementing spectral hooks, or ``None`` for
        the built-in PyTorch implementation.

    Yields
    ------
    Any
        The active backend object (or ``None``).

    Examples
    --------
    >>> with spectral_backend(None):
    ...     assert get_spectral_backend() is None
    """
    global _active_overrides, _single_context_backend, _backend_epoch
    resolved = _validate_backend(backend)
    token = _context_backend.set(resolved)
    prev_single = _single_context_backend
    _active_overrides += 1
    _single_context_backend = resolved if _active_overrides == 1 else _UNSET
    _backend_epoch += 1
    try:
        yield resolved
    finally:
        _active_overrides -= 1
        _single_context_backend = prev_single if _active_overrides == 1 else _UNSET
        _backend_epoch += 1
        _context_backend.reset(token)


def _try_backend(op_name: str, *args: Any, **kwargs: Any) -> Any:
    """Invoke ``op_name`` on the active spectral backend if present."""
    backend = get_spectral_backend()
    if backend is None:
        return NotImplemented
    fn = getattr(backend, op_name, None)
    if fn is None:
        return NotImplemented
    return fn(*args, **kwargs)


def _hook_accepts_uplo(fn: Any) -> bool:
    """Return True if ``fn`` accepts ``(X, UPLO=...)`` rather than only ``(X)``."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return True
    params = list(sig.parameters.values())
    if any(
        p.kind in (inspect.Parameter.VAR_KEYWORD, inspect.Parameter.VAR_POSITIONAL)
        or p.name == "UPLO"
        for p in params
    ):
        return True
    positional = [
        p
        for p in params
        if p.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
    ]
    return len(positional) >= 2


def _call_eigh_hook(fn: Any, X: torch.Tensor, UPLO: str) -> Any:
    """Invoke an ``eigh``/``eigvalsh`` backend hook with graceful ``UPLO`` handling."""
    try:
        return fn(X, UPLO=UPLO)
    except TypeError:
        if _hook_accepts_uplo(fn):
            raise
        if UPLO == "L":
            return fn(X)
        return NotImplemented


def _try_eigh_backend(op_name: str, X: torch.Tensor, UPLO: str) -> Any:
    """Invoke ``eigh`` or ``eigvalsh`` on the active spectral backend if present."""
    backend = get_spectral_backend()
    if backend is None:
        return NotImplemented
    fn = getattr(backend, op_name, None)
    if fn is None:
        return NotImplemented
    return _call_eigh_hook(fn, X, UPLO)


def _default_eigh(
    X: torch.Tensor, UPLO: str = "L"
) -> tuple[torch.Tensor, torch.Tensor]:
    """Default PyTorch symmetric eigendecomposition with ``eigh_ex`` support."""
    if X.device.type != "cpu":
        eigh_ex = getattr(torch.linalg, "eigh_ex", None)
        if eigh_ex is not None:
            s, U = _call_eigh_hook(eigh_ex, X, UPLO)[:2]
            return s, U
    return torch.linalg.eigh(X, UPLO=UPLO)


def _default_eigvalsh(X: torch.Tensor, UPLO: str = "L") -> torch.Tensor:
    """Default PyTorch symmetric eigenvalues with ``eigvalsh_ex``/``eigh_ex`` support."""
    if X.device.type != "cpu":
        eigvalsh_ex = getattr(torch.linalg, "eigvalsh_ex", None)
        if eigvalsh_ex is not None:
            res = _call_eigh_hook(eigvalsh_ex, X, UPLO)
            if res is not NotImplemented:
                return res[0]
        eigh_ex = getattr(torch.linalg, "eigh_ex", None)
        if eigh_ex is not None:
            res = _call_eigh_hook(eigh_ex, X, UPLO)
            if res is not NotImplemented:
                return res[0]
    return torch.linalg.eigvalsh(X, UPLO=UPLO)


def _eigh(X: torch.Tensor, UPLO: str = "L") -> tuple[torch.Tensor, torch.Tensor]:
    """Internal symmetric/Hermitian eigendecomposition with backend and ``eigh_ex`` dispatch."""
    if UPLO not in ("L", "U"):
        raise ValueError(f"Expected UPLO to be 'L' or 'U', but got {UPLO!r}.")
    result = _try_eigh_backend("eigh", X, UPLO)
    if result is not NotImplemented:
        return result
    return _default_eigh(X, UPLO=UPLO)


def _eigvalsh(X: torch.Tensor, UPLO: str = "L") -> torch.Tensor:
    """Internal symmetric/Hermitian eigenvalues with backend and ``eigvalsh_ex`` dispatch."""
    if UPLO not in ("L", "U"):
        raise ValueError(f"Expected UPLO to be 'L' or 'U', but got {UPLO!r}.")
    result = _try_eigh_backend("eigvalsh", X, UPLO)
    if result is not NotImplemented:
        return result
    eigh_result = _try_eigh_backend("eigh", X, UPLO)
    if eigh_result is not NotImplemented:
        return eigh_result[0]
    return _default_eigvalsh(X, UPLO=UPLO)


__all__ = [
    "get_spectral_backend",
    "set_spectral_backend",
    "spectral_backend",
]
