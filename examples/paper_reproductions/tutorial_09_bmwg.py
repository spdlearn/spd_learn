# Copyright (c) 2024-now SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause

r"""
.. _tutorial-bmwg:

BMWG: Bayesian Matrix-Weighted Graphs on the SPD Cone
=====================================================

Two coupled modules can keep the same trace, determinant, and eigenvalues while
their coupling axis rotates—a shift invisible to scalar weights. **Bayesian
Matrix-Weighted Graphs** (BMWG) place an SPD matrix :math:`W_e \in \mathcal{S}_{++}^d`
on each edge :cite:p:`dey2027bmwg`, combining affine-invariant geometry with
projection-free ConeMALA sampling.

.. card::
   :class-card: sd-border-1 sd-shadow-sm sd-mb-4

   **ICLR 2027** · **Papri Dey** ·
   `OpenReview <https://openreview.net/forum?id=RhBMJ6DiHi>`__ ·
   `arXiv <https://arxiv.org/abs/2609.08055>`__ ·
   `Code (MIT) <https://github.com/papridey/bayesian-matrix-weighted-graphs>`__ ·
   :func:`~spd_learn.functional.airm_distance` · :func:`~spd_learn.functional.vec_to_sym`

.. meta::
   :description: Reproduce Bayesian Matrix-Weighted Graphs (ICLR 2027) in PyTorch with SPD Learn using product-AIRM ConeMALA sampling.

1. Block precision, congruence invariance, and isospectral rotation
-------------------------------------------------------------------

With incidence blocks :math:`B_e \in \mathbb{R}^{md \times d}` placing
:math:`\pm I_d` on :math:`(i, j)`, :math:`Q(W) = \rho I_{md} + \sum_e B_e W_e B_e^\top \succ 0`
is SPD, and congruence :math:`W_e \mapsto A^{-\top} W_e A^{-1}` preserves
:func:`~spd_learn.functional.airm_distance`.
"""

import gevd_tutorial_utils as g
import matplotlib.pyplot as plt
import numpy as np
import torch

from scipy.optimize import minimize

import spd_learn.functional as spd


g.enable_style()
dtype = torch.float64
EDGES = ((0, 1), (1, 2), (2, 3), (3, 0), (0, 2))
LABELS = ("M0-M1", "M1-M2", "M2-M3", "M3-M0", "M0-M2*")
M, D, E, CH, RHO, NU, D_STAR = 4, 2, 5, 4, 0.5, 4.0, 1.5
EYE = torch.eye(D, dtype=dtype)
B = torch.zeros((E, M * D, D), dtype=dtype)
for _e, (_i, _j) in enumerate(EDGES):
    B[_e, _i * D : (_i + 1) * D], B[_e, _j * D : (_j + 1) * D] = EYE, -EYE

# Closed-form diagonal W0 whose pi/4 rotation has exact AIRM distance D_STAR
r = float(np.exp(np.arccosh(np.sqrt(np.cosh(D_STAR / np.sqrt(2.0))))))
W0 = torch.diag(torch.tensor([r, 1.0 / r], dtype=dtype))
R45 = torch.tensor([[1.0, -1.0], [1.0, 1.0]], dtype=dtype) / np.sqrt(2.0)
W_rot = R45 @ W0 @ R45.mT
W_scale = torch.diag(torch.tensor([r * np.exp(D_STAR), 1.0 / r], dtype=dtype))
W_BASE = EYE.repeat(E, 1, 1)
W_BASE[CH] = W0

A = torch.linalg.inv(torch.tensor([[1.8, 0.4], [-0.3, 0.7]], dtype=dtype)).mT
d0 = spd.airm_distance(EYE, W0).item()
dc = spd.airm_distance(A @ A.mT, A @ W0 @ A.mT).item()
assert abs(d0 - dc) < 1e-13 and abs(float((W_rot.trace() - W0.trace()).item())) < 1e-12
assert abs(spd.airm_distance(W0, W_rot).item() - D_STAR) < 1e-13
assert abs(spd.airm_distance(W0, W_scale).item() - D_STAR) < 1e-13

######################################################################
# 2. Wishart AIRM potential, ConeMALA, and Experiment A
# -----------------------------------------------------
#
# Under :math:`W_e \sim \mathcal{W}_d(\nu, \nu^{-1} I_d)`, the AIRM potential is
# :math:`\Phi(W) = \frac{n}{2}[\operatorname{tr}(SQ(W)) - \log\det Q(W)] - \frac{\nu}{2}\sum_e \log\det W_e + \frac{\nu}{2}\sum_e \operatorname{tr}(W_e)`.
# In ConeMALA, :math:`(W')^{-1/2} W (W')^{-1/2} \sim e^{-T}`, so forward and
# reverse :math:`\operatorname{Exp}` volume Jacobians cancel identically. We
# compare ConeMALA against exact **Lebesgue MAP** (:math:`\nu - d - 1`) and
# **Isotropic BMWG** (:math:`W_e = w_e I_d`, :math:`\mathrm{Gamma}(\nu/2, 2/\nu)`).


def precision(W):
    lap = torch.einsum("eab,ebf,ecf->ac", B, W, B)
    return spd.ensure_sym(lap) + RHO * torch.eye(M * D, dtype=W.dtype)


def phi(W, S, n, nu_eff=NU, psi=NU):
    Q = precision(W)
    ldW = torch.linalg.slogdet(W).logabsdet.sum()
    ldQ = torch.linalg.slogdet(Q).logabsdet
    trW = torch.diagonal(W, dim1=-2, dim2=-1).sum()
    return 0.5 * (n * ((S * Q).sum() - ldQ) - nu_eff * ldW + psi * trW)


def fit_map(S, n, iso=False):
    ti, tj = torch.tril_indices(D, D)

    def to_W(x):
        if iso:
            return x.exp()[..., None] * EYE
        L = torch.zeros(E, D, D, dtype=dtype)
        L[:, ti, tj] = torch.where(ti == tj, x.exp(), x)
        return L @ L.mT

    def obj(x_np):
        x = torch.tensor(x_np, dtype=dtype).reshape(E, -1).requires_grad_(True)
        v = phi(to_W(x), S, n, NU / D if iso else NU - D - 1.0, NU / D if iso else NU)
        return v.item(), torch.autograd.grad(v, x)[0].reshape(-1).numpy()

    res = minimize(obj, np.zeros(E if iso else E * 3), jac=True, method="BFGS")
    assert res.success and float(np.max(np.abs(res.jac))) < 1e-3
    return to_W(torch.from_numpy(res.x).reshape(E, -1))


def run_conemala(S, n, W_init, burn=120, keep=220, thin=2, h=0.0045, seed=0):
    gen, q, s2h = torch.Generator().manual_seed(seed), D * (D + 1) // 2, np.sqrt(2 * h)

    def fg(W):
        Wr = W.detach().requires_grad_(True)
        p = phi(Wr, S, n)
        return p.item(), spd.ensure_sym(torch.autograd.grad(p, Wr)[0])

    W, (pv, gr), out, acc = W_init.clone(), fg(W_init), [], 0
    for t in range(burn + keep * thin):
        rt, _ = spd.matrix_sqrt_inv.apply(W)
        mf = spd.ensure_sym(-h * (rt @ gr @ rt))
        tf = mf + s2h * spd.vec_to_sym(torch.randn(E, q, dtype=dtype, generator=gen))
        te, tv = torch.linalg.eigh(tf)
        Wp = spd.ensure_sym(rt @ (tv @ torch.diag_embed(te.exp()) @ tv.mT) @ rt)
        pp, gp = fg(Wp)
        rtp, irtp = spd.matrix_sqrt_inv.apply(Wp)
        re, rv = torch.linalg.eigh(spd.ensure_sym(irtp @ W @ irtp))
        lre = re.log()
        assert torch.allclose(te, -lre.flip(-1), atol=1e-11)  # exact Jacobian cancel
        tr = rv @ torch.diag_embed(lre) @ rv.mT
        mr = spd.ensure_sym(-h * (rtp @ gp @ rtp))
        lq = (((tr - mr) ** 2).sum() - ((tf - mf) ** 2).sum()).item() / (-4.0 * h)
        if np.log(float(torch.rand((), generator=gen))) < min(0.0, (-pp + pv) + lq):
            W, pv, gr, acc = Wp, pp, gp, acc + int(t >= burn)
        if t >= burn and (t - burn + 1) % thin == 0:
            out.append(W.clone())
    return torch.stack(out), acc / (keep * thin)


def sim_cov(W, n, seed):
    Lq = np.linalg.cholesky(precision(W).numpy())
    y = np.linalg.solve(Lq.T, np.random.default_rng(seed).standard_normal((M * D, n))).T
    return torch.from_numpy((y.T @ y) / n).to(dtype)


N_OBS = 600
W_sp, W_rt = W_BASE.clone(), W_BASE.clone()
W_sp[CH], W_rt[CH] = W_scale, W_rot
Ss = [sim_cov(W, N_OBS, 201 + k) for k, W in enumerate((W_BASE, W_BASE, W_sp, W_rt))]
maps = [fit_map(S, N_OBS) for S in Ss]
isos = [fit_map(Ss[k], N_OBS, iso=True) for k in (0, 2, 3)]
(ch0, a0), (chn, _), (chsp, asp), (chrt, art) = [
    run_conemala(S, N_OBS, W0, seed=11 + k) for k, (S, W0) in enumerate(zip(Ss, maps))
]

rng = np.random.default_rng(77)
i0, i1 = rng.choice(len(ch0), 600), rng.choice(len(chn), 600)
d_null = spd.airm_distance(ch0[i0], chn[i1])
d_rot = spd.airm_distance(ch0[i0], chrt[i1])
r_rot = (d_rot > d_null).double().mean(0).numpy()
assert r_rot[CH] > 0.95 and max(r_rot[e] for e in range(E) if e != CH) < 0.85


def rel(a, b, wt):
    dw = wt[CH] - W0
    return float((b[CH] - a[CH] - dw).norm() / dw.norm())


est = ((ch0.mean(0), chsp.mean(0), chrt.mean(0)), (maps[0], maps[2], maps[3]), isos)
errs = [[rel(a, b1, W_sp), rel(a, b2, W_rt)] for a, b1, b2 in est]
assert errs[0][0] < errs[2][0] and errs[0][1] < errs[2][1]
print(f"ConeMALA acc: {a0:.2f}/{asp:.2f}/{art:.2f} | Rot R_e*={r_rot[CH]:.3f}")

_, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.2), layout="constrained")
x, m = np.arange(E), d_rot.median(0).values.numpy()
q05, q95 = (torch.quantile(d_rot, q, dim=0).numpy() for q in (0.05, 0.95))
qn = torch.quantile(d_null, 0.95, dim=0).numpy()
ye = np.vstack([m - q05, q95 - m])
ax1.hlines(qn, x - 0.28, x + 0.28, colors=g.SPD_GREY, ls="--", label=r"Null $q_{0.95}$")
kw = dict(fmt="o", capsize=3.5)
ax1.errorbar(x[:-1], m[:-1], ye[:, :-1], color=g.SPD_GREY, label="Unchanged", **kw)
ax1.errorbar(x[CH], m[CH], ye[:, CH : CH + 1], color=g.SPD_BLUE, label="Changed", **kw)
for e in range(E):
    ax1.text(x[e], max(q95[e], qn[e]) + 0.08, f"R={r_rot[e]:.2f}", ha="center")
ax1.plot(CH, D_STAR, "*", ms=10, color=g.SPD_ORANGE, label=rf"$D^*={D_STAR:g}$")
ax1.set(title=r"Orientation ($\Delta\mathrm{tr}=0$)", xticks=x, ylabel=r"AIRM $D_e$")
ax1.set(ylim=(0, max(q95) * 1.2), xticklabels=LABELS)
ax1.legend(loc="upper left", frameon=False, fontsize=8)
cols = (g.SPD_BLUE, g.SPD_PURPLE, g.SPD_ORANGE)
for k, (lb, c) in enumerate(zip(("BMWG", "Lebesgue MAP", "Isotropic"), cols)):
    ax2.bar(np.arange(2) + (k - 1) * 0.25, errs[k], 0.23, color=c, label=lb)
ax2.set(title="Changed-edge recovery", xticks=[0, 1], ylabel=r"Rel. $\Delta W$ err")
ax2.set(xticklabels=["One-direction", "Orientation"], ylim=(0, 1.35))
ax2.legend(loc="upper left", frameon=False, fontsize=8)
g.style_axes((ax1, ax2), panel_letters=("a", "b"))
plt.show()

######################################################################
# Full 5-module paper benchmark (:math:`d=3, E=6, D^*=1.0, n=1000`): ConeMALA
# error ``0.121`` / ``0.270`` vs. Isotropic BMWG ``0.900`` / ``1.014``.
#
# References
# ----------
#
# .. bibliography::
#    :filter: docname in docnames
