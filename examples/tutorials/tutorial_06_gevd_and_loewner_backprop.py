# Copyright (c) 2024-now SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause

r"""
.. _tutorial-gevd-loewner:

Unified GEVD Backpropagation, Cancellation-Free Loewner Matrices, and ``spd-ops``
=================================================================================

Classical implementations of Affine-Invariant Riemannian Metric (AIRM) maps
on the manifold of Symmetric Positive Definite (SPD) matrices :math:`\spd`
typically evaluate two or three eigendecompositions (EVDs) per forward pass
(:math:`P^{1/2}`, :math:`P^{-1/2}`, and an inner EVD of
:math:`P^{-1/2} Q P^{-1/2}`) and suffer from catastrophic cancellation in
their Loewner (Daleckii-Krein) divided-difference matrices whenever two
eigenvalues approach one another.

:cite:t:`congedo2026newlook` (with companion Julia reference
``ChainRulesSPD.jl`` :cite:p:`congedo2026chainrulesspd`) introduced a unified
formulation based on a **single Generalized Eigendecomposition (GEVD)** and
**cutoff-free, cancellation-free Loewner matrices**. ``spd_learn`` implements
this entire framework in pure, portable PyTorch across CPU, CUDA, MPS, and
HPU, and pairs optionally with the companion accelerator package
`spd-ops <https://github.com/spdlearn/spd-ops>`_ for fused C++/OpenMP,
Apple Metal (MPS), and CUDA/ROCm Triton kernels.

.. contents:: This tutorial covers:
   :local:
   :depth: 2

We walk through seven hands-on parts matching the structure of
:cite:t:`congedo2026newlook`:

1. **Unified GEVD View of AIRM** (:math:`\varphi` and :math:`\psi`, Cholesky
   reduction, Corollaries D.7a/b) and visualizing SPD geodesics.
2. **Unified Backpropagation Rules** (Propositions 2 & 3, Remark 1 / Eq. 16)
   verified with ``torch.autograd.gradcheck``.
3. **Cancellation-Free Loewner Matrices** (Appendix E.1, Eqs. 52–56) audited
   against 50-digit arbitrary-precision arithmetic.
4. **Degenerate Spectra and Jacobi Congruence Preconditioning** (Appendix E.2,
   ``precond=True``) on ill-conditioned SPD matrices.
5. **Custom Differentiable Generalized Spectral Maps** via
   :func:`~spd_learn.functional.gevd_phi` and
   :func:`~spd_learn.functional.gevd_psi`.
6. **Speedup Benchmarks and Optional Native Acceleration with spd-ops**
   comparing legacy multi-EVD, pure-PyTorch GEVD, and fused ``spd-ops``
   kernels.
7. **Practical Summary and Recommendations**.

**Estimated runtime**: < 15 seconds on CPU.
"""

######################################################################
# Setup and Imports
# -----------------
#
# All computations in this tutorial run purely on synthetic SPD matrices so
# it executes cleanly offline on CPU, Apple Silicon (MPS), or CUDA without
# external dataset downloads. For arbitrary-precision ground truth in the
# Loewner cancellation audit, we use Python's built-in :mod:`decimal` module
# at 50 decimal digits.

import time

from decimal import Decimal, getcontext

import matplotlib.pyplot as plt
import numpy as np
import torch

from spd_learn.functional import (
    airm_distance,
    airm_geodesic,
    airm_geometric_mean,
    exp_map_airm,
    gevd_phi,
    gevd_psi,
    loewner_exp,
    loewner_log,
    loewner_power,
    loewner_sqrt,
    log_map_airm,
    matrix_exp,
    matrix_log,
    matrix_power,
    matrix_sqrt_inv,
    parallel_transport_airm,
)
from spd_learn.functional.gevd import _gevd, gevd_airm_distance


# Optional companion accelerator package (pure-PyTorch fallback if absent)
try:
    import spd_ops

    HAS_SPD_OPS = True
except ImportError:
    spd_ops = None  # type: ignore[assignment]
    HAS_SPD_OPS = False

torch.manual_seed(42)
np.random.seed(42)

# Colorblind-safe Okabe-Ito palette for consistent figures
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_GRAY = "#595959"

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "legend.frameon": False,
    }
)


def make_spd(*shape, cond=10.0, dtype=torch.float64, seed=0):
    """Generate random SPD matrices with prescribed condition number."""
    gen = torch.Generator().manual_seed(seed)
    n = shape[-1]
    A = torch.randn(*shape, generator=gen, dtype=torch.float64)
    Q, _ = torch.linalg.qr(A)
    eigs = torch.logspace(0.0, np.log10(cond), n, dtype=torch.float64)
    M = (Q * eigs.unsqueeze(-2)) @ Q.mT
    return (0.5 * (M + M.mT)).to(dtype=dtype)


def make_sym(*shape, dtype=torch.float64, seed=1):
    """Generate random symmetric matrices."""
    gen = torch.Generator().manual_seed(seed)
    A = torch.randn(*shape, generator=gen, dtype=dtype)
    return 0.5 * (A + A.mT)


print(f"PyTorch: {torch.__version__} | spd-ops installed: {HAS_SPD_OPS}")


######################################################################
# 1. The Unified GEVD View of AIRM (:math:`\varphi` and :math:`\psi`)
# -------------------------------------------------------------------
#
# Given a reference SPD matrix :math:`P \in \spd` and a symmetric matrix
# :math:`Q \in \syms`, the classical AIRM definition conjugates :math:`Q`
# by :math:`P^{-1/2}`:
#
# .. math::
#
#    \Log{P}(Q) = P^{1/2} \log\!\bigl(P^{-1/2} Q P^{-1/2}\bigr) P^{1/2}, \qquad
#    P \#_t Q = P^{1/2} \bigl(P^{-1/2} Q P^{-1/2}\bigr)^t P^{1/2}.
#
# Evaluating this directly requires **two full symmetric EVDs** (one for
# :math:`P` to form :math:`P^{\pm 1/2}`, and a second for
# :math:`P^{-1/2} Q P^{-1/2}`).
#
# :cite:t:`congedo2026newlook` observes that **every** core AIRM operation
# depends only on the generalized eigenproblem :math:`Q B = P B \Lambda`.
# Using Cholesky reduction (Corollaries D.7a/b of :cite:p:`congedo2026newlook`):
#
# .. math::
#
#    P = L L^\top, \qquad
#    C = L^{-1} Q L^{-\top} = U \Lambda U^\top, \qquad
#    A = (L U)^\top, \qquad
#    B = L^{-\top} U = A^{-1},
#
# the pair :math:`(A, B)` simultaneously diagonalizes :math:`(P, Q)` without
# explicit matrix inversion:
#
# .. math::
#
#    P = A^\top A, \qquad Q = A^\top \Lambda A, \qquad P^{-1} Q = B \Lambda A.
#
# Consequently, **one Cholesky factorization plus one symmetric EVD** suffices
# for all AIRM primitives through just two generalized spectral functions:
#
# .. math::
#
#    \varphi(f, P, Q) = P f(P^{-1} Q) = A^\top f(\Lambda) A
#    \qquad\text{and}\qquad
#    \psi(f, P, Q) = f(P^{-1} Q) = B f(\Lambda) A.
#
# .. list-table:: Unified AIRM operations in :mod:`spd_learn.functional`
#    :header-rows: 1
#    :widths: 26 24 22 28
#
#    * - AIRM Operation
#      - Scalar Function :math:`f(\lambda)`
#      - Master Operator
#      - ``spd_learn`` API
#    * - Logarithmic map :math:`\Log{P}(Q)`
#      - :math:`\log(\lambda)`
#      - :math:`\varphi(\log, P, Q)`
#      - :func:`~spd_learn.functional.log_map_airm`
#    * - Exponential map :math:`\Exp{P}(V)`
#      - :math:`\exp(\lambda)`
#      - :math:`\varphi(\exp, P, V)`
#      - :func:`~spd_learn.functional.exp_map_airm`
#    * - Geodesic :math:`P \#_t Q`
#      - :math:`\lambda^t`
#      - :math:`\varphi(\lambda^t, P, Q)`
#      - :func:`~spd_learn.functional.airm_geodesic`
#    * - Geometric mean :math:`P \# Q`
#      - :math:`\sqrt{\lambda}`
#      - :math:`\varphi(\sqrt{\cdot}, P, Q)`
#      - :func:`~spd_learn.functional.airm_geometric_mean`
#    * - Parallel transport :math:`\Gamma_{P\to Q}(V)`
#      - :math:`\sqrt{\lambda}`
#      - :math:`\operatorname{sym}(E^\top V E),\; E=\psi(\sqrt{\cdot},P,Q)`
#      - :func:`~spd_learn.functional.parallel_transport_airm`
#    * - Geodesic distance :math:`\dairm{P}{Q}`
#      - :math:`\log(\lambda)`
#      - :math:`\|\log(\Lambda)\|_2` (Remark 1)
#      - :func:`~spd_learn.functional.airm_distance`

P = make_spd(6, 6, cond=15.0, seed=10)
Q = make_spd(6, 6, cond=15.0, seed=11)
V = make_sym(6, 6, seed=12)

lam, A, B = _gevd(P, Q, compute_B=True)
assert B is not None

print("Simultaneous diagonalization residuals (fp64):")
print(f"  ||A^T A - P||_F        = {(A.mT @ A - P).norm().item():.2e}")
print(
    f"  ||A^T diag(lam) A - Q||= {(A.mT @ (lam.unsqueeze(-1) * A) - Q).norm().item():.2e}"
)
print(
    f"  ||B @ A - I||_F        = {(B @ A - torch.eye(6, dtype=torch.float64)).norm().item():.2e}"
)

# Verify exact parity between GEVD and legacy multi-EVD formulas
P_sqrt, P_inv_sqrt = matrix_sqrt_inv.apply(P)
log_evd = P_sqrt @ matrix_log.apply(P_inv_sqrt @ Q @ P_inv_sqrt) @ P_sqrt
log_gevd = log_map_airm(P, Q)
geo_evd = P_sqrt @ matrix_power.apply(P_inv_sqrt @ Q @ P_inv_sqrt, 0.5) @ P_sqrt
geo_gevd = airm_geometric_mean(P, Q)

print("\nParity vs classical multi-EVD:")
print(f"  log_map_airm max diff        = {(log_gevd - log_evd).abs().max().item():.2e}")
print(f"  airm_geometric_mean max diff = {(geo_gevd - geo_evd).abs().max().item():.2e}")
print(
    f"  Exp_P(Log_P(Q)) - Q max diff = {(exp_map_airm(P, log_gevd) - Q).abs().max().item():.2e}"
)

######################################################################
# Visualizing the GEVD Geodesic and Parallel Transport
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
#
# In :math:`2 \times 2`, every SPD matrix corresponds to an ellipse
# :math:`\{x \in \reals^2 : x^\top M^{-1} x = 1\}`. Along the AIRM geodesic
# :math:`\gamma(t) = \varphi(\lambda^t, P, Q) = A^\top \Lambda^t A`, the
# congruence basis :math:`A` stays **completely fixed** while only the
# generalized eigenvalues evolve smoothly as :math:`\lambda_k^t`.

P2 = torch.tensor([[2.6, 0.8], [0.8, 0.65]], dtype=torch.float64)
Q2 = torch.tensor([[0.7, -0.55], [-0.55, 2.5]], dtype=torch.float64)
lam2, _, _ = _gevd(P2, Q2, compute_B=False)

ts = np.linspace(0.0, 1.0, 7)
theta = np.linspace(0.0, 2.0 * np.pi, 200)
circle = np.stack([np.cos(theta), np.sin(theta)], axis=0)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), constrained_layout=True)

cmap = plt.cm.viridis
for t_val in ts:
    M_t = airm_geodesic(P2, Q2, float(t_val)).numpy()
    evals, evecs = np.linalg.eigh(M_t)
    ell = evecs @ np.diag(np.sqrt(evals)) @ circle
    lw = 2.6 if t_val in (0.0, 0.5, 1.0) else 1.2
    ls = "--" if t_val == 0.5 else "-"
    lbl = (
        r"$P$ ($t=0$)"
        if t_val == 0.0
        else (
            r"$P \# Q = \varphi(\sqrt{\cdot},P,Q)$ ($t=0.5$)"
            if t_val == 0.5
            else (r"$Q$ ($t=1$)" if t_val == 1.0 else None)
        )
    )
    ax1.plot(ell[0], ell[1], color=cmap(t_val), lw=lw, ls=ls, label=lbl)

ax1.set_aspect("equal")
ax1.set_xlim(-1.85, 1.85)
ax1.set_ylim(-1.75, 2.45)
ax1.set_title(r"(a) AIRM Geodesic $\gamma(t) = A^\top \Lambda^t A$")
ax1.set_xlabel(r"$x_1$")
ax1.set_ylabel(r"$x_2$")
ax1.legend(loc="upper center", fontsize=8.5)

t_dense = np.linspace(0.0, 1.0, 100)
for idx, (col, lbl) in enumerate(
    [(C_BLUE, r"$\lambda_1^t$"), (C_ORANGE, r"$\lambda_2^t$")]
):
    vals = lam2[idx].item() ** t_dense
    ax2.plot(
        t_dense,
        vals,
        color=col,
        lw=2.2,
        label=f"{lbl} (at t=1: {lam2[idx].item():.2f})",
    )
ax2.axvline(0.5, color=C_GRAY, ls=":", lw=1.2, label="Geometric mean ($t=0.5$)")
ax2.set_xlabel(r"Geodesic parameter $t$")
ax2.set_ylabel(r"Generalized eigenvalue power $\lambda_k^t$")
ax2.set_title(r"(b) Spectral Evolution in Fixed Congruence Basis $A$")
ax2.legend(fontsize=8.5)
plt.show()


######################################################################
# 2. Propositions 2 & 3 and Remark 1: Unified Backpropagation Rules
# -----------------------------------------------------------------
#
# Differentiating through classical multi-EVD AIRM ops requires backpropagating
# through two chained EVD pullbacks. In contrast, :cite:t:`congedo2026newlook`
# derives exact, closed-form reverse-mode rules directly from the saved GEVD
# factors :math:`(\Lambda, A, B, f(\Lambda))`:
#
# - **Proposition 2** (pullback of :math:`Y = \varphi(f, P, Q) = A^\top f(\Lambda) A`):
#
#   .. math::
#
#      J = \operatorname{sym}(A \bar{Y} A^\top), \qquad
#      \bar{Q} = B (K \odot J) B^\top, \qquad
#      \bar{P} = B (Z \odot J) B^\top,
#
#   where :math:`K_{ij} = \frac{f(\lambda_i) - f(\lambda_j)}{\lambda_i - \lambda_j}`
#   is the Loewner matrix of :math:`f` at :math:`\Lambda`, and
#
#   .. math::
#
#      Z_{ij} = \tfrac{1}{2}\bigl((f(\lambda_i) + f(\lambda_j))
#               - (\lambda_i + \lambda_j) K_{ij}\bigr).
#
#   For the geometric mean :math:`f(\lambda) = \sqrt{\lambda}`,
#   :math:`Z_{ij}` simplifies algebraically to the cancellation-free form
#   :math:`Z_{ij} = \sqrt{\lambda_i \lambda_j}\, K_{ij}` (saving precision
#   when eigenvalues span many orders of magnitude).
#
# - **Proposition 3** (pullback of :math:`Y = \psi(f, P, Q) = B f(\Lambda) A`,
#   used by :func:`~spd_learn.functional.parallel_transport_airm`):
#
#   .. math::
#
#      J = A \bar{Y}^\top B, \qquad
#      H = K \odot \operatorname{sym}(J), \qquad
#      \bar{Q} = B H B^\top, \qquad
#      \bar{P} = B W B^\top,
#
#   where
#   :math:`W_{ij} = \frac{1}{4}(J_{ij} - J_{ji})(f(\lambda_j) - f(\lambda_i)) - \frac{1}{2} H_{ij}(\lambda_i + \lambda_j)`.
#
# - **Remark 1 / Eq. (16)** (pullback of :math:`\delta = \|\log(\Lambda)\|_2`):
#   Because the AIRM distance depends only on the eigenvalues :math:`\Lambda`,
#   its gradients need **no Loewner matrix at all**:
#
#   .. math::
#
#      \bar{P} = -\frac{\bar{\delta}}{\delta} B \operatorname{diag}(\log \Lambda) B^\top,
#      \qquad
#      \bar{Q} = \frac{\bar{\delta}}{\delta} B \operatorname{diag}(\Lambda^{-1}\log \Lambda) B^\top.
#
# Let us verify all six AIRM operations (including a learnable geodesic
# exponent :math:`t`) with ``torch.autograd.gradcheck``.

P_g = make_spd(2, 4, 4, cond=8.0, seed=20).requires_grad_(True)
Q_g = make_spd(2, 4, 4, cond=8.0, seed=21).requires_grad_(True)
V_g = make_sym(2, 4, 4, seed=22).requires_grad_(True)
t_g = torch.tensor([0.25, 0.75], dtype=torch.float64, requires_grad=True)

checks = [
    ("airm_distance (Remark 1)", airm_distance, (P_g, Q_g)),
    ("log_map_airm (Prop. 2, log)", log_map_airm, (P_g, Q_g)),
    ("exp_map_airm (Prop. 2, exp)", exp_map_airm, (P_g, V_g)),
    ("airm_geometric_mean (Prop. 2, sqrt)", airm_geometric_mean, (P_g, Q_g)),
    ("airm_geodesic (Prop. 2, learnable t)", airm_geodesic, (P_g, Q_g, t_g)),
    ("parallel_transport_airm (Prop. 3)", parallel_transport_airm, (V_g, P_g, Q_g)),
]
for label, fn, inputs in checks:
    ok = torch.autograd.gradcheck(fn, inputs)
    print(f"  gradcheck {label:38s}: {'PASS' if ok else 'FAIL'}")


######################################################################
# 3. Appendix E.1: Cancellation-Free Loewner Matrices
# ---------------------------------------------------
#
# Both single-matrix spectral pullbacks (:class:`~spd_learn.functional.matrix_log`,
# :class:`~spd_learn.functional.matrix_exp`, :class:`~spd_learn.functional.matrix_sqrt`,
# :class:`~spd_learn.functional.matrix_power`) and GEVD pullbacks rely on the
# Loewner divided-difference matrix
# :math:`K_{ij} = (f(\lambda_i) - f(\lambda_j))/(\lambda_i - \lambda_j)`.
#
# Evaluating that ratio naively suffers **catastrophic cancellation** whenever
# :math:`\delta = |\lambda_i - \lambda_j|/\lambda_i` is small, and introducing
# an ad-hoc cutoff threshold creates a discontinuity where precision drops to
# :math:`O(\varepsilon_{\text{mach}}^{1/2})`.
#
# Appendix E.1 of :cite:t:`congedo2026newlook` (and ``ChainRulesSPD.jl``
# :cite:p:`congedo2026chainrulesspd`) replaces naive division with **exact,
# cutoff-free, bitwise-symmetric** formulas using ordered pairs
# :math:`\mathrm{hi} = \max(\lambda_i, \lambda_j)`,
# :math:`\mathrm{lo} = \min(\lambda_i, \lambda_j)`, and
# :math:`w = (\mathrm{hi} - \mathrm{lo}) / \mathrm{lo}`:
#
# - **Square root** (Eq. 52):
#   :math:`K_{ij} = (\sqrt{\lambda_i} + \sqrt{\lambda_j})^{-1}`
# - **Inverse square root** (Eq. 53):
#   :math:`K_{ij} = -\bigl(\sqrt{\lambda_i}\sqrt{\lambda_j}(\sqrt{\lambda_i} + \sqrt{\lambda_j})\bigr)^{-1}`
# - **Exponential** (Eq. 54):
#   :math:`K_{ij} = e^{\mathrm{hi}}\,\operatorname{expm1}(\mathrm{lo} - \mathrm{hi}) / (\mathrm{lo} - \mathrm{hi})`
# - **Logarithm** (Eq. 55):
#   :math:`K_{ij} = \operatorname{log1p}(w) / (\mathrm{hi} - \mathrm{lo})`
# - **Power** :math:`\lambda^p` (Eq. 56):
#   :math:`K_{ij} = \mathrm{lo}^p \operatorname{expm1}(p \operatorname{log1p}(w)) / (\mathrm{hi} - \mathrm{lo})`
#
# Notice two further implementation details in :mod:`spd_learn.functional.loewner`:
#
# 1. Ordering :math:`(\mathrm{hi}, \mathrm{lo})` makes every entry **bitwise
#    symmetric** (:math:`K_{ij} \equiv K_{ji}` in IEEE-754).
# 2. Univariate transcendentals (:math:`e^\lambda, \log\lambda, \lambda^p`)
#    are evaluated once in :math:`O(n)` on the 1-D spectrum rather than
#    :math:`O(n^2)` on pairwise grids.
#
# Let us audit naive divided differences vs. ``spd_learn``'s cancellation-free
# Loewner functions against 50-digit :mod:`decimal` ground truth across
# eigenvalue gaps :math:`\delta = 10^{-1}, \dots, 10^{-15}`.

getcontext().prec = 50


def decimal_pow(x: Decimal, p: Decimal) -> Decimal:
    return (x.ln() * p).exp()


deltas = [10.0 ** (-k) for k in range(1, 16)]
loewner_audit = [
    ("exp", loewner_exp, torch.exp, lambda x: x.exp(), C_BLUE),
    ("log", loewner_log, torch.log, lambda x: x.ln(), C_ORANGE),
    ("sqrt", loewner_sqrt, torch.sqrt, lambda x: x.sqrt(), C_GREEN),
    (
        "pow (p=0.37)",
        lambda s: loewner_power(s, 0.37),
        lambda s: s.pow(0.37),
        lambda x: decimal_pow(x, Decimal("0.37")),
        C_PURPLE,
    ),
]

err_naive = {name: [] for name, *_ in loewner_audit}
err_exact = {name: [] for name, *_ in loewner_audit}

for name, exact_fn, pt_fn, dec_fn, _ in loewner_audit:
    for d in deltas:
        l1 = 3.0  # non-power-of-two avoids accidental bit cancellation in log
        l2 = l1 * (1.0 + d)
        s = torch.tensor([l1, l2], dtype=torch.float64)
        a_dec, b_dec = Decimal.from_float(float(s[0])), Decimal.from_float(float(s[1]))
        ref = float((dec_fn(b_dec) - dec_fn(a_dec)) / (b_dec - a_dec))

        K_ex = exact_fn(s)
        assert torch.equal(K_ex, K_ex.mT), f"{name} is not bitwise symmetric!"
        val_ex = float(K_ex[0, 1])

        fs = pt_fn(s)
        val_nv = float((fs[1] - fs[0]) / (s[1] - s[0]))

        err_exact[name].append(max(abs(val_ex - ref) / abs(ref), 1e-17))
        err_naive[name].append(max(abs(val_nv - ref) / abs(ref), 1e-17))

print("Max relative error at delta = 1e-15 (fp64, vs 50-digit Decimal):")
for name, *_ in loewner_audit:
    print(
        f"  {name:14s}: naive = {err_naive[name][-1]:.2e}  |  spd_learn = {err_exact[name][-1]:.2e}"
    )

# Plot cancellation curves + a realistic clustered EEG Loewner matrix
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.1), constrained_layout=True)

for name, _, _, _, col in loewner_audit:
    ax1.loglog(
        deltas,
        err_naive[name],
        "--o",
        color=col,
        alpha=0.55,
        ms=3.5,
        label=f"{name} (naive)",
    )
    ax1.loglog(
        deltas,
        err_exact[name],
        "-s",
        color=col,
        lw=1.8,
        ms=3.5,
        label=f"{name} (App. E.1)",
    )

ax1.invert_xaxis()
ax1.axhline(torch.finfo(torch.float64).eps, color=C_GRAY, ls=":", lw=1.0)
ax1.text(
    1e-2, 4e-16, r"$\varepsilon_{\mathrm{mach}}$ (fp64)", fontsize=8.5, color=C_GRAY
)
ax1.set_xlabel(r"Relative eigenvalue gap $\delta = (\lambda_2 - \lambda_1)/\lambda_1$")
ax1.set_ylabel("Relative error vs. 50-digit Decimal")
ax1.set_title("(a) Catastrophic Cancellation vs. Appendix E.1")
ax1.set_ylim(5e-18, 2.0)
ax1.legend(ncol=2, fontsize=7.5, loc="upper left")

# Clustered eigenvalue spectrum typical of multichannel EEG covariances
s_eeg = torch.tensor(
    [0.05, 0.05 + 1e-12, 0.12, 0.35, 0.35 + 1e-10, 0.35 + 2e-10, 1.2, 2.8, 6.5, 14.0],
    dtype=torch.float64,
)
K_eeg = loewner_log(s_eeg).numpy()
im = ax2.imshow(np.log10(np.abs(K_eeg)), cmap="magma", aspect="equal")
cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
cbar.set_label(r"$\log_{10} K_{ij}$")
ax2.set_title(r"(b) Exact $K_{\log}(\Lambda)$ on Clustered Spectrum")
ax2.set_xlabel("Eigenvalue index $j$")
ax2.set_ylabel("Eigenvalue index $i$")
plt.show()


######################################################################
# 4. Degenerate Spectra and Appendix E.2 Congruence Preconditioning
# -----------------------------------------------------------------
#
# Two real-world failure modes frequently break Riemannian neural networks:
#
# 1. **Degenerate spectra** (e.g., initialization at :math:`P = I, Q = 2I`,
#    where all generalized eigenvalues coincide with multiplicity :math:`n`):
#    Because our Loewner matrices and Proposition 2/3 pullbacks are smooth
#    everywhere on the diagonal, gradients remain finite and exact.
# 2. **Ill-conditioned SPD matrices** (e.g., EEG channels with disparate
#    impedances or scaling spanning many decades): Appendix E.2 of
#    :cite:t:`congedo2026newlook` recommends **Jacobi diagonal congruence
#    preconditioning** :math:`D = \operatorname{diag}(P)^{-1/2}`, replacing
#    :math:`(P, Q)` by :math:`(\tilde{P}, \tilde{Q}) = (D P D, D Q D)`.
#    Congruence leaves generalized eigenvalues :math:`\Lambda` invariant while
#    forcing :math:`\operatorname{diag}(\tilde{P}) = \mathbf{1}` before the
#    Cholesky factorization. Enable it with ``precond=True``.

# 4a. Degenerate spectrum gradient check (P = I, Q = 2I)
I4 = torch.eye(4, dtype=torch.float64, requires_grad=True)
two_I4 = (2.0 * torch.eye(4, dtype=torch.float64)).detach().requires_grad_(True)
V4 = make_sym(4, 4, seed=30).requires_grad_(True)

for label, fn, inputs in [
    ("log_map_airm(I, 2I)", log_map_airm, (I4, two_I4)),
    ("airm_geometric_mean(I, 2I)", airm_geometric_mean, (I4, two_I4)),
    ("parallel_transport_airm(V, I, 2I)", parallel_transport_airm, (V4, I4, two_I4)),
]:
    ok = torch.autograd.gradcheck(fn, inputs)
    print(f"  Degenerate gradcheck {label:34s}: {'PASS' if ok else 'FAIL'}")

# 4b. Ill-conditioned diagonal scaling sweep (kappa(P) = 10^1 .. 10^11)
conds = [1e1, 1e3, 1e6, 1e9, 1e11]
err_evd_c, err_raw_c, err_pre_c = [], [], []

P_base = make_spd(12, 12, cond=10.0, seed=40)
Q_base = make_spd(12, 12, cond=10.0, seed=41)
ref_dist = float(gevd_airm_distance(P_base, Q_base, precond=True))

for kappa in conds:
    scale = torch.logspace(0.0, np.log10(kappa) / 2.0, 12, dtype=torch.float64)
    D = torch.diag(scale)
    P_ill = D @ P_base @ D
    Q_ill = D @ Q_base @ D

    _, Pi = matrix_sqrt_inv.apply(P_ill)
    d_evd = float(torch.linalg.norm(matrix_log.apply(Pi @ Q_ill @ Pi), ord="fro"))
    d_raw = float(gevd_airm_distance(P_ill, Q_ill, precond=False))
    d_pre = float(gevd_airm_distance(P_ill, Q_ill, precond=True))

    err_evd_c.append(max(abs(d_evd - ref_dist) / ref_dist, 1e-17))
    err_raw_c.append(max(abs(d_raw - ref_dist) / ref_dist, 1e-17))
    err_pre_c.append(max(abs(d_pre - ref_dist) / ref_dist, 1e-17))

fig, ax = plt.subplots(figsize=(6.8, 3.8), constrained_layout=True)
ax.loglog(conds, err_evd_c, "--^", color=C_ORANGE, lw=1.8, label="Legacy multi-EVD")
ax.loglog(conds, err_raw_c, "-o", color=C_BLUE, lw=1.8, label="GEVD (precond=False)")
ax.loglog(
    conds,
    err_pre_c,
    "-s",
    color=C_GREEN,
    lw=2.2,
    label="GEVD + Jacobi precond (precond=True)",
)
ax.set_xlabel(r"Diagonal scaling condition number $\kappa(P)$")
ax.set_ylabel("Relative error in AIRM distance")
ax.set_title("Ill-Conditioned SPD Matrices: Multi-EVD vs. GEVD (Appendix E.2)")
ax.legend(fontsize=9)
plt.show()


######################################################################
# 5. Custom Differentiable Generalized Spectral Maps
# --------------------------------------------------
#
# Beyond the built-in AIRM functions, ``spd_learn`` exposes
# :func:`~spd_learn.functional.gevd_phi` and
# :func:`~spd_learn.functional.gevd_psi` directly. Supplying any smooth scalar
# function :math:`f(\lambda)` and its derivative :math:`f'(\lambda)` (or a
# custom ``loewner_fn``) immediately yields a differentiable generalized
# spectral layer backed by Propositions 2 & 3 and the pairwise
# :math:`\varepsilon_{\text{mach}}^{1/3} \max(|\lambda_i|, |\lambda_j|)`
# generic Loewner fallback (:func:`~spd_learn.functional.loewner_generic`).

# Example 1: phi(lambda -> log(1 + lambda), P, Q) = P log(I + P^{-1} Q)
Y_custom_phi = gevd_phi(
    P_g,
    Q_g,
    fn=torch.log1p,
    deriv=lambda lam: 1.0 / (1.0 + lam),
)

# Example 2: psi(lambda -> lambda^(1/3), P, Q) = (P^{-1} Q)^(1/3)
Y_custom_psi = gevd_psi(
    P_g,
    Q_g,
    fn=lambda lam: lam.pow(1.0 / 3.0),
    loewner_fn=lambda lam: loewner_power(lam, 1.0 / 3.0),
)

ok_phi = torch.autograd.gradcheck(
    lambda p, q: gevd_phi(p, q, fn=torch.log1p, deriv=lambda lam: 1.0 / (1.0 + lam)),
    (P_g, Q_g),
)
ok_psi = torch.autograd.gradcheck(
    lambda p, q: gevd_psi(
        p,
        q,
        fn=lambda lam: lam.pow(1.0 / 3.0),
        loewner_fn=lambda lam: loewner_power(lam, 1.0 / 3.0),
    ),
    (P_g, Q_g),
)
print(
    f"Custom gevd_phi(log1p) shape={tuple(Y_custom_phi.shape)} | gradcheck={'PASS' if ok_phi else 'FAIL'}"
)
print(
    f"Custom gevd_psi(cbrt)  shape={tuple(Y_custom_psi.shape)} | gradcheck={'PASS' if ok_psi else 'FAIL'}"
)


######################################################################
# 6. Benchmarking Legacy Multi-EVD vs. GEVD and Optional ``spd-ops``
# ------------------------------------------------------------------
#
# Replacing two EVDs with one Cholesky reduction + one EVD gives an immediate
# **~2x end-to-end speedup** in pure PyTorch across CPU, CUDA, and Apple MPS.
#
# When even lower latency is needed (e.g., fusing the Loewner + Proposition
# 2/3 Hadamard pullbacks into a single pass without materializing :math:`K`
# or :math:`Z`, eliminating triangular-index allocations in ``LogEig``, or
# removing OpenMP dispatch overhead on small CPU matrices), the optional
# companion package `spd-ops <https://github.com/spdlearn/spd-ops>`_ plugs
# directly into ``spd_learn`` via a reversible runtime hook while keeping
# ``spd_learn`` itself 100% pure PyTorch:
#
# .. code-block:: python
#
#    # pip install git+https://github.com/spdlearn/spd-ops.git
#    import spd_ops
#
#    with spd_ops.enabled():
#        # CPU: C++/OpenMP | Apple Silicon: native Metal | CUDA/ROCm: Triton
#        Y = log_map_airm(P, Q)
#        Y.sum().backward()
#
# Let us benchmark forward + backward latency for batched :math:`32 \times 32`
# SPD matrices (typical of multichannel EEG) comparing Legacy multi-EVD,
# pure-PyTorch GEVD, and (when installed) GEVD + ``spd-ops``.


def _evd_log_map(P_in, Q_in):
    Ps, Pi = matrix_sqrt_inv.apply(P_in)
    return Ps @ matrix_log.apply(Pi @ Q_in @ Pi) @ Ps


def _evd_exp_map(P_in, V_in):
    Ps, Pi = matrix_sqrt_inv.apply(P_in)
    return Ps @ matrix_exp.apply(Pi @ V_in @ Pi) @ Ps


def _evd_geodesic(P_in, Q_in):
    Ps, Pi = matrix_sqrt_inv.apply(P_in)
    return Ps @ matrix_power.apply(Pi @ Q_in @ Pi, 0.35) @ Ps


def _evd_transport(V_in, P_in, Q_in):
    Ps, Pi = matrix_sqrt_inv.apply(P_in)
    E = Ps @ matrix_power.apply(Pi @ Q_in @ Pi, 0.5) @ Pi
    return E @ V_in @ E.mT


def _bench_fwd_bwd(op_fn, P_in, Q_in, warmup=3, iters=10):
    def step():
        p = P_in.detach().clone().requires_grad_(True)
        q = Q_in.detach().clone().requires_grad_(True)
        op_fn(p, q).sum().backward()

    for _ in range(warmup):
        step()
    t0 = time.perf_counter()
    for _ in range(iters):
        step()
    return (time.perf_counter() - t0) * 1000.0 / iters


P_b = make_spd(16, 32, 32, cond=10.0, dtype=torch.float32, seed=50)
Q_b = make_spd(16, 32, 32, cond=10.0, dtype=torch.float32, seed=51)
V_b = make_sym(16, 32, 32, dtype=torch.float32, seed=52)

bench_ops = [
    ("log_map", _evd_log_map, log_map_airm),
    ("exp_map", lambda p, q: _evd_exp_map(p, V_b), lambda p, q: exp_map_airm(p, V_b)),
    ("geodesic", _evd_geodesic, lambda p, q: airm_geodesic(p, q, 0.35)),
    (
        "transport",
        lambda p, q: _evd_transport(V_b, p, q),
        lambda p, q: parallel_transport_airm(V_b, p, q),
    ),
]

evd_times, gevd_times, ops_times = [], [], []
op_names = [name for name, _, _ in bench_ops]

for name, fn_evd, fn_gevd in bench_ops:
    if HAS_SPD_OPS:
        spd_ops.disable()
    t_evd = _bench_fwd_bwd(fn_evd, P_b, Q_b)
    t_gevd = _bench_fwd_bwd(fn_gevd, P_b, Q_b)
    evd_times.append(t_evd)
    gevd_times.append(t_gevd)
    if HAS_SPD_OPS:
        with spd_ops.enabled():
            t_ops = _bench_fwd_bwd(fn_gevd, P_b, Q_b)
        ops_times.append(t_ops)
        print(
            f"  {name:10s}: EVD={t_evd:6.2f} ms | GEVD={t_gevd:6.2f} ms ({t_evd / t_gevd:.2f}x) "
            f"| +spd-ops={t_ops:6.2f} ms ({t_evd / t_ops:.2f}x)"
        )
    else:
        print(
            f"  {name:10s}: EVD={t_evd:6.2f} ms | GEVD={t_gevd:6.2f} ms ({t_evd / t_gevd:.2f}x)"
        )

if not HAS_SPD_OPS:
    print(
        "\nTip: install optional fused kernels with "
        "`pip install git+https://github.com/spdlearn/spd-ops.git` "
        "to enable C++/Metal/Triton acceleration."
    )

fig, ax = plt.subplots(figsize=(8.0, 4.0), constrained_layout=True)
x = np.arange(len(op_names))
if HAS_SPD_OPS:
    w = 0.26
    ax.bar(x - w, evd_times, w, label="Legacy multi-EVD", color=C_GRAY, alpha=0.75)
    ax.bar(x, gevd_times, w, label="Unified GEVD (PyTorch)", color=C_BLUE)
    ax.bar(x + w, ops_times, w, label="Unified GEVD + spd-ops", color=C_ORANGE)
    for i, (te, to) in enumerate(zip(evd_times, ops_times)):
        ax.text(
            x[i] + w,
            to + 0.04 * max(evd_times),
            f"{te / to:.2f}x",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color=C_ORANGE,
        )
else:
    w = 0.34
    ax.bar(x - w / 2, evd_times, w, label="Legacy multi-EVD", color=C_GRAY, alpha=0.75)
    ax.bar(x + w / 2, gevd_times, w, label="Unified GEVD (PyTorch)", color=C_BLUE)
    for i, (te, tg) in enumerate(zip(evd_times, gevd_times)):
        ax.text(
            x[i] + w / 2,
            tg + 0.04 * max(evd_times),
            f"{te / tg:.2f}x",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color=C_BLUE,
        )

ax.set_xticks(x)
ax.set_xticklabels(op_names)
ax.set_ylabel("Forward + Backward latency (ms)")
ax.set_title("AIRM Forward + Backward Latency — Batch (16, 32, 32), float32")
ax.set_ylim(0, max(evd_times) * 1.18)
ax.legend(fontsize=9)
plt.show()


######################################################################
# 7. Summary and Practical Recommendations
# ----------------------------------------
#
# - **Drop-in gains**: :func:`~spd_learn.functional.airm_distance`,
#   :func:`~spd_learn.functional.log_map_airm`,
#   :func:`~spd_learn.functional.exp_map_airm`,
#   :func:`~spd_learn.functional.airm_geodesic`,
#   :func:`~spd_learn.functional.airm_geometric_mean`, and
#   :func:`~spd_learn.functional.parallel_transport_airm` automatically use
#   unified GEVD forward/backward rules and cancellation-free Loewner
#   matrices (:cite:p:`congedo2026newlook`, :cite:p:`congedo2026chainrulesspd`).
# - **Ill-conditioned covariances**: Pass ``precond=True`` to the lower-level
#   GEVD wrappers in :mod:`spd_learn.functional.gevd` when channel variances
#   span several orders of magnitude (Appendix E.2).
# - **Custom Riemannian operators**: Build new generalized spectral maps
#   with :func:`~spd_learn.functional.gevd_phi` and
#   :func:`~spd_learn.functional.gevd_psi` without deriving custom matrix
#   pullbacks by hand.
# - **Optional kernel fusion**: Install
#   `spd-ops <https://github.com/spdlearn/spd-ops>`_ and call
#   ``spd_ops.enable()`` for fused C++/OpenMP (CPU), Metal (Apple Silicon),
#   and Triton (CUDA/ROCm) Loewner, Hadamard, and ``LogEig`` kernels with
#   zero changes to model code.
#
# .. seealso::
#
#    - :ref:`spd-concepts-tutorial` -- Introduction to SPD matrices and AIRM geometry
#    - :ref:`tutorial-numerical-precision` -- Choosing float32 vs float64 and stability thresholds
#    - :ref:`numerical_stability` -- Numerical stability reference guide
#    - :ref:`geometric_concepts` -- Mathematical foundations of Riemannian metrics
#    - `spd-ops <https://github.com/spdlearn/spd-ops>`_ -- Optional fused C++/Metal/Triton kernels
#
# References
# ----------
#
# .. bibliography::
#    :filter: docname in docnames
#
