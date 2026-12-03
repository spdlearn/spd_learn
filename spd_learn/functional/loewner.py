# Copyright (c) 2024-now SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause
r"""Cancellation-free Loewner (Daleckii-Krein) divided-difference matrices.

Implements Appendix E.1 of :cite:p:`congedo2026newlook` and
``ChainRulesSPD.jl`` :cite:p:`congedo2026chainrulesspd`.

For ``exp``, ``log``, ``sqrt``, ``inv_sqrt``, and ``power``, off-diagonal
entries :math:`K_{ij} = (f(\lambda_i) - f(\lambda_j)) / (\lambda_i - \lambda_j)`
use exact, cutoff-free, bitwise-symmetric reformulations that avoid catastrophic
cancellation near :math:`\lambda_i = \lambda_j`. Univariate transcendentals
(:math:`\exp, \log, \lambda^p`) are evaluated in :math:`O(n)` on the 1-D
spectrum rather than :math:`O(n^2)` on pairwise grids. Arbitrary functions fall
back to :func:`loewner_generic` with pairwise cutoff
:math:`\varepsilon_{\text{mach}}^{1/3}\max(|\lambda_i|, |\lambda_j|)`.
"""

from typing import Optional, Tuple, Union

import torch


def _ordered_pairs(
    s: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return bitwise-symmetric ``(hi, lo, hi - lo)`` for spectrum ``s``."""
    a = s.unsqueeze(-1)
    b = s.unsqueeze(-2)
    hi = torch.maximum(a, b)
    lo = torch.minimum(a, b)
    return hi, lo, hi - lo


def _needs_clamp_check(
    s: torch.Tensor, threshold: Optional[Union[float, torch.Tensor]]
) -> bool:
    """Return True if clamping math must run; skips O(n^2) masks on CPU when all s > threshold."""
    if threshold is None:
        return False
    # Zero host sync on accelerators/compile; L1-resident O(n) check on CPU.
    if s.device.type == "cpu" and not torch.compiler.is_compiling():
        return not bool((s > threshold).all())
    return True


def _clamped_pairs(
    s: torch.Tensor,
    threshold: Optional[Union[float, torch.Tensor]],
) -> Tuple[
    bool,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Return ordered pairs and (when needed) clamped spectrum/differences."""
    clamp = _needs_clamp_check(s, threshold)
    hi, lo, diff = _ordered_pairs(s)
    is_eq = diff == 0
    safe_diff = torch.where(is_eq, 1.0, diff)
    if clamp:
        assert threshold is not None
        s_c = s.clamp(min=threshold)
        lo_c = lo.clamp(min=threshold)
        diff_c = hi.clamp(min=threshold) - lo_c
    else:
        s_c, lo_c, diff_c = s, lo, diff
    return clamp, hi, is_eq, safe_diff, s_c, lo_c, diff_c


def _apply_clamp_scale(
    base: torch.Tensor,
    s: torch.Tensor,
    threshold: Union[float, torch.Tensor],
) -> torch.Tensor:
    """Scale rationalized Loewner ``base`` by ``(hi_c - lo_c) / (hi - lo)``."""
    hi, lo, diff = _ordered_pairs(s)
    hi_c = hi.clamp(min=threshold)
    lo_c = lo.clamp(min=threshold)
    safe_diff = torch.where(diff == 0, 1.0, diff)
    scale = (hi_c - lo_c) / safe_diff
    scale = torch.where(lo > threshold, 1.0, scale)
    scale = torch.where(hi <= threshold, 0.0, scale)
    return base * scale


def loewner_exp(s: torch.Tensor) -> torch.Tensor:
    r"""Cancellation-free Loewner matrix for :math:`f(\lambda) = \exp(\lambda)`.

    Uses :math:`K_{ij} = e^{\mathrm{hi}}\,\operatorname{expm1}(\mathrm{lo} - \mathrm{hi}) / (\mathrm{lo} - \mathrm{hi})`
    with exact limit :math:`e^{\mathrm{hi}}` at :math:`\mathrm{lo} = \mathrm{hi}`
    (Eq. (54) of :cite:p:`congedo2026newlook`, :cite:p:`congedo2026chainrulesspd`).
    """
    hi, lo, _ = _ordered_pairs(s)
    d = lo - hi  # <= 0; avoids overflow beyond exp(hi)
    is_zero = d == 0
    safe_d = torch.where(is_zero, 1.0, d)
    ratio = torch.where(is_zero, 1.0, torch.expm1(safe_d) / safe_d)
    # exp is monotone: exp(max(a, b)) == max(exp(a), exp(b)), O(n) exp calls.
    exp_s = torch.exp(s)
    exp_hi = torch.maximum(exp_s.unsqueeze(-1), exp_s.unsqueeze(-2))
    return exp_hi * ratio


def loewner_log(
    s: torch.Tensor,
    threshold: Optional[Union[float, torch.Tensor]] = None,
) -> torch.Tensor:
    r"""Cancellation-free Loewner matrix for :math:`f(\lambda) = \log(\lambda)`.

    Uses :math:`K_{ij} = \operatorname{log1p}(w) / (\mathrm{hi} - \mathrm{lo})`
    with :math:`w = (\mathrm{hi} - \mathrm{lo}) / \mathrm{lo}` and exact limit
    :math:`1/\mathrm{hi}` at :math:`\mathrm{hi} = \mathrm{lo}` (Eq. (55) of
    :cite:p:`congedo2026newlook`, :cite:p:`congedo2026chainrulesspd`). When
    ``threshold`` is set, evaluates the exact divided difference of
    :math:`\log(\max(\lambda, \tau))` with subgradient ``0`` for
    :math:`\lambda \le \tau`.
    """
    clamp, hi, is_eq, safe_diff, s_c, lo_c, diff_c = _clamped_pairs(s, threshold)

    w = diff_c / lo_c
    use_log1p = torch.isfinite(w)
    safe_w = torch.where(use_log1p, w, 0.0)
    # O(n) log fallback when hi/lo overflows floatmax; O(n) reciprocal for diagonal.
    log_s = s_c.log()
    num_fallback = (log_s.unsqueeze(-1) - log_s.unsqueeze(-2)).abs()
    num = torch.where(use_log1p, torch.log1p(safe_w), num_fallback)
    K = torch.where(is_eq, s_c.reciprocal().unsqueeze(-1), num / safe_diff)
    if clamp:
        assert threshold is not None
        K = torch.where(hi <= threshold, 0.0, K)
    return K


def loewner_sqrt(
    s: torch.Tensor,
    threshold: Optional[Union[float, torch.Tensor]] = None,
) -> torch.Tensor:
    r"""Cancellation-free Loewner matrix for :math:`f(\lambda) = \sqrt{\lambda}`.

    Uses :math:`K_{ij} = (\sqrt{\lambda_i} + \sqrt{\lambda_j})^{-1}`
    (Eq. (52) of :cite:p:`congedo2026newlook`, :cite:p:`congedo2026chainrulesspd`).
    When ``threshold`` is set, evaluates the exact divided difference of
    :math:`\sqrt{\max(\lambda, \tau)}`.
    """
    clamp = _needs_clamp_check(s, threshold)
    if clamp:
        assert threshold is not None
        rt = s.clamp(min=threshold).sqrt()
    else:
        rt = s.sqrt()
    base = (rt.unsqueeze(-1) + rt.unsqueeze(-2)).reciprocal()
    if not clamp:
        return base
    assert threshold is not None
    return _apply_clamp_scale(base, s, threshold)


def loewner_inv_sqrt(
    s: torch.Tensor,
    threshold: Optional[Union[float, torch.Tensor]] = None,
) -> torch.Tensor:
    r"""Cancellation-free Loewner matrix for :math:`f(\lambda) = \lambda^{-1/2}`.

    Uses :math:`K_{ij} = -(\sqrt{\lambda_i}\sqrt{\lambda_j}(\sqrt{\lambda_i} + \sqrt{\lambda_j}))^{-1}`
    (Eq. (53) of :cite:p:`congedo2026newlook`, :cite:p:`congedo2026chainrulesspd`).
    When ``threshold`` is set, evaluates the exact divided difference of
    :math:`\max(\lambda, \tau)^{-1/2}`.
    """
    clamp = _needs_clamp_check(s, threshold)
    if clamp:
        assert threshold is not None
        rt = s.clamp(min=threshold).sqrt()
    else:
        rt = s.sqrt()
    rt_i = rt.unsqueeze(-1)
    rt_j = rt.unsqueeze(-2)
    base = -1.0 / (rt_i * rt_j * (rt_i + rt_j))
    if not clamp:
        return base
    assert threshold is not None
    return _apply_clamp_scale(base, s, threshold)


def loewner_power(
    s: torch.Tensor,
    exponent: Union[float, torch.Tensor],
    threshold: Optional[Union[float, torch.Tensor]] = None,
) -> torch.Tensor:
    r"""Cancellation-free Loewner matrix for :math:`f(\lambda) = \lambda^p`.

    Uses :math:`K_{ij} = \mathrm{lo}^p \operatorname{expm1}(p\operatorname{log1p}(w)) / (\mathrm{hi} - \mathrm{lo})`
    with :math:`w = (\mathrm{hi} - \mathrm{lo}) / \mathrm{lo}`, textbook
    overflow fallback, and exact limits at :math:`\mathrm{hi} = \mathrm{lo}` and
    :math:`p = 0` (Eq. (56) of :cite:p:`congedo2026newlook`,
    :cite:p:`congedo2026chainrulesspd`).
    """
    p_raw = torch.as_tensor(exponent, dtype=s.dtype, device=s.device)
    if p_raw.ndim > 0:
        p_1d = p_raw if p_raw.shape[-1] == 1 else p_raw.unsqueeze(-1)
        p = p_1d.unsqueeze(-1)  # (..., 1, 1)
    else:
        p_1d = p_raw
        p = p_raw

    clamp, hi, is_eq, safe_diff, s_c, lo_c, diff_c = _clamped_pairs(s, threshold)

    # Evaluate s_c^p and p*s_c^(p-1) in O(n) on the 1-D spectrum.
    s_pow = s_c.pow(p_1d)
    sp_a = s_pow.unsqueeze(-1)
    sp_b = s_pow.unsqueeze(-2)
    a_ge_b = s.unsqueeze(-1) >= s.unsqueeze(-2)
    lo_pow = torch.where(a_ge_b, sp_b, sp_a)
    hi_pow = torch.where(a_ge_b, sp_a, sp_b)

    w = diff_c / lo_c
    safe_w = torch.where(torch.isfinite(w), w, 0.0)
    stable_off = (lo_pow * torch.expm1(p * torch.log1p(safe_w))) / safe_diff
    fallback_off = (hi_pow - lo_pow) / safe_diff
    off_diag = torch.where(
        torch.isfinite(w) & torch.isfinite(stable_off), stable_off, fallback_off
    )

    diag_val = (p_1d * s_c.pow(p_1d - 1.0)).unsqueeze(-1)
    K = torch.where(is_eq, diag_val, off_diag)
    if clamp:
        assert threshold is not None
        K = torch.where(hi <= threshold, 0.0, K)
    return torch.where((p == 0) & ~torch.isnan(hi), 0.0, K)


def loewner_generic(
    s: torch.Tensor,
    s_modified: torch.Tensor,
    s_derivative: torch.Tensor,
    *,
    epsilon: Optional[float] = None,
) -> torch.Tensor:
    r"""Generic Loewner matrix with pairwise :math:`\varepsilon^{1/3}` cutoff.

    Switches to :math:`\frac{1}{2}(f'(\lambda_i) + f'(\lambda_j))` when
    :math:`|\lambda_i - \lambda_j| \le \epsilon \max(|\lambda_i|, |\lambda_j|)`
    with default :math:`\epsilon = \varepsilon_{\text{mach}}^{1/3}`
    (Appendix E.1 of :cite:p:`congedo2026newlook`, :cite:p:`congedo2026chainrulesspd`).
    """
    real_dtype = s.real.dtype if s.is_complex() else s.dtype
    eps = torch.finfo(real_dtype).eps ** (1.0 / 3.0) if epsilon is None else epsilon

    a = s.unsqueeze(-1)
    b = s.unsqueeze(-2)
    den = a - b
    is_eq = den.abs() <= eps * torch.maximum(a.abs(), b.abs())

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
