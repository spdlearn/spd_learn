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

from typing import Optional, Tuple, Union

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

    w = diff_c / lo_c
    use_log1p = torch.isfinite(w)
    log_s = s_c.log()
    num = torch.where(
        use_log1p,
        torch.log1p(torch.where(use_log1p, w, 0.0)),
        (log_s.unsqueeze(-1) - log_s.unsqueeze(-2)).abs(),
    )
    K = torch.where(is_eq, s_c.reciprocal().unsqueeze(-1), num / safe_diff)
    if clamp:
        assert thresh is not None
        K = torch.where(hi <= thresh, 0.0, K)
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
    r"""Cancellation-free Loewner matrix for :math:`f(\lambda) = \lambda^p` (Eq. 56).

    Supports scalar exponents or tensors with trailing dimension ``1``
    (one exponent per matrix). Anchors the divided difference on
    :math:`\lambda_{\max}^p` for :math:`p > 0` and :math:`\lambda_{\min}^p`
    for :math:`p < 0` so the ``expm1`` argument stays nonpositive, preventing
    both intermediate overflow and premature underflow to zero.
    """
    p_raw = torch.as_tensor(exponent, dtype=s.dtype, device=s.device)
    if p_raw.ndim > 0:
        if p_raw.shape[-1] != 1:
            raise ValueError(
                "loewner_power expects a scalar exponent or a tensor with "
                f"trailing dimension 1, got shape {tuple(p_raw.shape)}."
            )
        p_1d = p_raw
        p = p_1d.unsqueeze(-1)
    else:
        p_1d = p = p_raw

    thresh = _resolve_threshold(s.dtype, threshold)
    clamp = _needs_clamp_check(s, thresh)
    hi, lo, diff = _ordered_pairs(s)
    is_eq = diff == 0
    safe_diff = torch.where(is_eq, 1.0, diff)
    if clamp:
        assert thresh is not None
        s_c = s.clamp(min=thresh)
        hi_c = hi.clamp(min=thresh)
        lo_c = lo.clamp(min=thresh)
        diff_c = hi_c - lo_c
    else:
        s_c, hi_c, lo_c, diff_c = s, hi, lo, diff

    s_pow = s_c.pow(p_1d)
    sp_a, sp_b = s_pow.unsqueeze(-1), s_pow.unsqueeze(-2)
    a_ge_b = s.unsqueeze(-1) >= s.unsqueeze(-2)
    hi_pow = torch.where(a_ge_b, sp_a, sp_b)
    lo_pow = torch.where(a_ge_b, sp_b, sp_a)

    # Exact log-ratio u = log(lo_c / hi_c) <= 0 without cancellation or rounding to -inf:
    # use log1p(-diff_c / hi_c) when close (lo_c > 0.5 * hi_c), else log(lo_c) - log(hi_c).
    log_s = s_c.log()
    log_a, log_b = log_s.unsqueeze(-1), log_s.unsqueeze(-2)
    log_hi = torch.where(a_ge_b, log_a, log_b)
    log_lo = torch.where(a_ge_b, log_b, log_a)
    is_close = diff_c < 0.5 * hi_c
    u_close = torch.log1p(torch.where(is_close, -diff_c / hi_c, 0.0))
    u = torch.where(is_close, u_close, log_lo - log_hi)

    # For p > 0: (hi^p - lo^p) / diff = -hi^p * expm1( p * u) / diff   (p * u <= 0)
    # For p < 0: (hi^p - lo^p) / diff =  lo^p * expm1(-p * u) / diff   (-p * u <= 0)
    p_pos = torch.where(p > 0, p, 1.0)
    p_neg = torch.where(p < 0, p, -1.0)
    off_pos = -hi_pow * torch.expm1(p_pos * u) / safe_diff
    off_neg = lo_pow * torch.expm1(-p_neg * u) / safe_diff
    off_diag = torch.where(p > 0, off_pos, off_neg)

    diag_val = (p_1d * s_c.pow(p_1d - 1.0)).unsqueeze(-1)
    K = torch.where(is_eq, diag_val, off_diag)
    if clamp:
        assert thresh is not None
        K = torch.where(hi <= thresh, 0.0, K)
    return torch.where((p == 0) & ~torch.isnan(hi), 0.0, K)


def loewner_generic(
    s: torch.Tensor,
    s_modified: torch.Tensor,
    s_derivative: torch.Tensor,
    *,
    epsilon: Optional[float] = None,
    cancellation_free: Optional[bool] = None,
) -> torch.Tensor:
    r"""Generic Loewner matrix integrated with :data:`~spd_learn.functional.numerical_config`.

    When ``epsilon`` is ``None``:

    - If ``cancellation_free`` (defaulting to
      ``numerical_config.loewner_cancellation_free``) is ``False``, detects
      equal eigenvalues with :func:`~spd_learn.functional.get_loewner_threshold`.
    - If ``True``, uses the error-balancing pairwise cutoff
      :math:`\varepsilon_{\text{mach}}^{1/3}\max(|\lambda_i|, |\lambda_j|)` for
      arbitrary scalar functions.
    """
    use_cf = (
        numerical_config.loewner_cancellation_free
        if cancellation_free is None
        else cancellation_free
    )
    a, b = s.unsqueeze(-1), s.unsqueeze(-2)
    den = a - b
    if epsilon is not None:
        is_eq = den.abs() <= epsilon * torch.maximum(a.abs(), b.abs())
    elif use_cf:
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
