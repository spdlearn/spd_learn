# Copyright (c) 2024-now SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause
r"""Cancellation-free Loewner (Daleckii-Krein) divided-difference matrices.

Implements Appendix E.1 of :cite:p:`congedo2026newlook` and
``ChainRulesSPD.jl`` :cite:p:`congedo2026chainrulesspd`, integrated with
:data:`~spd_learn.functional.numerical_config`.

For ``exp``, ``log``, ``sqrt``, ``inv_sqrt``, and ``power``, off-diagonal
entries :math:`K_{ij} = (f(\lambda_i) - f(\lambda_j)) / (\lambda_i - \lambda_j)`
use exact, cutoff-free, bitwise-symmetric reformulations that avoid catastrophic
cancellation near :math:`\lambda_i = \lambda_j`. Arbitrary functions fall back
to :func:`~spd_learn.functional.loewner_generic`, which respects
:data:`~spd_learn.functional.numerical_config` (using
:func:`~spd_learn.functional.get_loewner_threshold` by default, or the
pairwise :math:`\varepsilon_{\text{mach}}^{1/3}\max(|\lambda_i|,|\lambda_j|)`
cutoff when ``loewner_cancellation_free=True``).
"""

from typing import NamedTuple, Optional, Tuple, Union

import torch

from .numerical import (
    ThresholdName,
    get_epsilon,
    get_loewner_threshold,
    numerical_config,
)


ThresholdArg = Optional[Union[float, torch.Tensor, ThresholdName]]


def _resolve_threshold(
    dtype: torch.dtype, threshold: ThresholdArg
) -> Optional[Union[float, torch.Tensor]]:
    if isinstance(threshold, str):
        return get_epsilon(dtype, threshold)
    return threshold


def _ordered_pairs(
    s: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return bitwise-symmetric ``(hi, lo, hi - lo)`` for spectrum ``s``."""
    a, b = s.unsqueeze(-1), s.unsqueeze(-2)
    hi, lo = torch.maximum(a, b), torch.minimum(a, b)
    return hi, lo, hi - lo


def _needs_clamp_check(
    s: torch.Tensor, threshold: Optional[Union[float, torch.Tensor]]
) -> bool:
    """Skip O(n^2) clamp masks on CPU when all eigenvalues exceed ``threshold``."""
    if threshold is None:
        return False
    if s.device.type == "cpu" and not torch.compiler.is_compiling():
        return not bool((s > threshold).all())
    return True


class _ClampedPairs(NamedTuple):
    """Ordered eigenvalue pairs with optional threshold clamping."""

    clamp: bool
    thresh: Optional[Union[float, torch.Tensor]]
    hi: torch.Tensor
    is_eq: torch.Tensor
    safe_diff: torch.Tensor
    s_c: torch.Tensor
    lo_c: torch.Tensor
    diff_c: torch.Tensor


def _clamped_pairs(s: torch.Tensor, threshold: ThresholdArg) -> _ClampedPairs:
    """Resolve ``threshold``, order pairs, and clamp spectrum when needed."""
    thresh = _resolve_threshold(s.dtype, threshold)
    clamp = _needs_clamp_check(s, thresh)
    hi, lo, diff = _ordered_pairs(s)
    is_eq = diff == 0
    safe_diff = torch.where(is_eq, 1.0, diff)
    if clamp:
        assert thresh is not None
        s_c = s.clamp(min=thresh)
        lo_c = lo.clamp(min=thresh)
        diff_c = hi.clamp(min=thresh) - lo_c
    else:
        s_c, lo_c, diff_c = s, lo, diff
    return _ClampedPairs(clamp, thresh, hi, is_eq, safe_diff, s_c, lo_c, diff_c)


def _apply_clamp_scale(
    base: torch.Tensor,
    s: torch.Tensor,
    threshold: Union[float, torch.Tensor],
) -> torch.Tensor:
    """Scale rationalized Loewner ``base`` by ``(hi_c - lo_c) / (hi - lo)``."""
    hi, lo, diff = _ordered_pairs(s)
    safe_diff = torch.where(diff == 0, 1.0, diff)
    scale = (hi.clamp(min=threshold) - lo.clamp(min=threshold)) / safe_diff
    scale = torch.where(lo > threshold, 1.0, scale)
    scale = torch.where(hi <= threshold, 0.0, scale)
    return base * scale


def loewner_exp(s: torch.Tensor) -> torch.Tensor:
    r"""Cancellation-free Loewner matrix for :math:`f(\lambda) = \exp(\lambda)` (Eq. 54)."""
    hi, lo, _ = _ordered_pairs(s)
    d = lo - hi  # <= 0; avoids overflow beyond exp(hi)
    is_zero = d == 0
    safe_d = torch.where(is_zero, 1.0, d)
    ratio = torch.where(is_zero, 1.0, torch.expm1(safe_d) / safe_d)
    exp_s = torch.exp(s)
    exp_hi = torch.maximum(exp_s.unsqueeze(-1), exp_s.unsqueeze(-2))
    return exp_hi * ratio


def loewner_log(s: torch.Tensor, threshold: ThresholdArg = None) -> torch.Tensor:
    r"""Cancellation-free Loewner matrix for :math:`f(\lambda) = \log(\lambda)` (Eq. 55)."""
    cp = _clamped_pairs(s, threshold)
    w = cp.diff_c / cp.lo_c
    use_log1p = torch.isfinite(w)
    log_s = cp.s_c.log()
    num = torch.where(
        use_log1p,
        torch.log1p(torch.where(use_log1p, w, 0.0)),
        (log_s.unsqueeze(-1) - log_s.unsqueeze(-2)).abs(),
    )
    K = torch.where(cp.is_eq, cp.s_c.reciprocal().unsqueeze(-1), num / cp.safe_diff)
    if cp.clamp:
        assert cp.thresh is not None
        K = torch.where(cp.hi <= cp.thresh, 0.0, K)
    return K


def loewner_sqrt(s: torch.Tensor, threshold: ThresholdArg = None) -> torch.Tensor:
    r"""Cancellation-free Loewner matrix for :math:`f(\lambda) = \sqrt{\lambda}` (Eq. 52)."""
    thresh = _resolve_threshold(s.dtype, threshold)
    clamp = _needs_clamp_check(s, thresh)
    rt = (s.clamp(min=thresh) if clamp and thresh is not None else s).sqrt()
    base = (rt.unsqueeze(-1) + rt.unsqueeze(-2)).reciprocal()
    if clamp and thresh is not None:
        return _apply_clamp_scale(base, s, thresh)
    return base


def loewner_inv_sqrt(s: torch.Tensor, threshold: ThresholdArg = None) -> torch.Tensor:
    r"""Cancellation-free Loewner matrix for :math:`f(\lambda) = \lambda^{-1/2}` (Eq. 53)."""
    thresh = _resolve_threshold(s.dtype, threshold)
    clamp = _needs_clamp_check(s, thresh)
    rt = (s.clamp(min=thresh) if clamp and thresh is not None else s).sqrt()
    rt_i, rt_j = rt.unsqueeze(-1), rt.unsqueeze(-2)
    base = -1.0 / (rt_i * rt_j * (rt_i + rt_j))
    if clamp and thresh is not None:
        return _apply_clamp_scale(base, s, thresh)
    return base


def loewner_power(
    s: torch.Tensor,
    exponent: Union[float, torch.Tensor],
    threshold: ThresholdArg = None,
) -> torch.Tensor:
    r"""Cancellation-free Loewner matrix for :math:`f(\lambda) = \lambda^p` (Eq. 56)."""
    p_raw = torch.as_tensor(exponent, dtype=s.dtype, device=s.device)
    if p_raw.ndim > 0:
        p_1d = p_raw if p_raw.shape[-1] == 1 else p_raw.unsqueeze(-1)
        p = p_1d.unsqueeze(-1)
    else:
        p_1d = p = p_raw

    cp = _clamped_pairs(s, threshold)

    s_pow = cp.s_c.pow(p_1d)
    sp_a, sp_b = s_pow.unsqueeze(-1), s_pow.unsqueeze(-2)
    a_ge_b = s.unsqueeze(-1) >= s.unsqueeze(-2)
    lo_pow = torch.where(a_ge_b, sp_b, sp_a)
    hi_pow = torch.where(a_ge_b, sp_a, sp_b)

    w = cp.diff_c / cp.lo_c
    safe_w = torch.where(torch.isfinite(w), w, 0.0)
    stable_off = (lo_pow * torch.expm1(p * torch.log1p(safe_w))) / cp.safe_diff
    fallback_off = (hi_pow - lo_pow) / cp.safe_diff
    off_diag = torch.where(
        torch.isfinite(w) & torch.isfinite(stable_off), stable_off, fallback_off
    )

    diag_val = (p_1d * cp.s_c.pow(p_1d - 1.0)).unsqueeze(-1)
    K = torch.where(cp.is_eq, diag_val, off_diag)
    if cp.clamp:
        assert cp.thresh is not None
        K = torch.where(cp.hi <= cp.thresh, 0.0, K)
    return torch.where((p == 0) & ~torch.isnan(cp.hi), 0.0, K)


def loewner_generic(
    s: torch.Tensor,
    s_modified: torch.Tensor,
    s_derivative: torch.Tensor,
    *,
    epsilon: Optional[float] = None,
) -> torch.Tensor:
    r"""Generic Loewner matrix integrated with :data:`~spd_learn.functional.numerical_config`.

    When ``epsilon`` is ``None``:

    - If ``numerical_config.loewner_cancellation_free`` is ``False`` (default),
      detects equal eigenvalues with
      :func:`~spd_learn.functional.get_loewner_threshold`.
    - If ``numerical_config.loewner_cancellation_free`` is ``True``, uses the
      error-balancing pairwise cutoff
      :math:`\varepsilon_{\text{mach}}^{1/3}\max(|\lambda_i|, |\lambda_j|)` for
      arbitrary scalar functions.
    """
    a, b = s.unsqueeze(-1), s.unsqueeze(-2)
    den = a - b
    if epsilon is not None:
        is_eq = den.abs() <= epsilon * torch.maximum(a.abs(), b.abs())
    elif numerical_config.loewner_cancellation_free:
        real_dtype = s.real.dtype if s.is_complex() else s.dtype
        eps = torch.finfo(real_dtype).eps ** (1.0 / 3.0)
        is_eq = den.abs() <= eps * torch.maximum(a.abs(), b.abs())
    else:
        is_eq = den.abs() < get_loewner_threshold(s)

    num = s_modified.unsqueeze(-1) - s_modified.unsqueeze(-2)
    avg_deriv = 0.5 * (s_derivative.unsqueeze(-1) + s_derivative.unsqueeze(-2))
    safe_den = torch.where(is_eq, 1.0, den)
    return torch.where(is_eq, avg_deriv, num / safe_den)


__all__ = [
    "loewner_exp",
    "loewner_generic",
    "loewner_inv_sqrt",
    "loewner_log",
    "loewner_power",
    "loewner_sqrt",
]
