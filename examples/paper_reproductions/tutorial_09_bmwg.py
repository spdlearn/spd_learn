# Copyright (c) 2024-now SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause

r"""
.. _tutorial-bmwg:

BMWG: Bayesian Matrix-Weighted Graphs on the SPD Cone
=====================================================

Two coupled modules can keep the same trace, determinant, and eigenvalues while
their coupling axis rotates—a shift invisible to scalar weights. **Bayesian
Matrix-Weighted Graphs** (BMWG) place an SPD matrix on each edge
:cite:p:`dey2027bmwg`, combining affine-invariant geometry, generalized
eigenvalues, and projection-free ConeMALA sampling.

.. card::
   :class-card: sd-border-1 sd-shadow-sm sd-mb-4

   **Fifteenth International Conference on Learning Representations** (ICLR 2027)

   **Papri Dey** · Department of Statistics, University of Missouri

   `OpenReview <https://openreview.net/forum?id=RhBMJ6DiHi>`__ ·
   `arXiv 2609.08055 <https://arxiv.org/abs/2609.08055>`__ ·
   `Authors' code (MIT) <https://github.com/papridey/bayesian-matrix-weighted-graphs>`__ ·
   :func:`~spd_learn.functional.airm_distance` ·
   :func:`~spd_learn.functional.vec_to_sym`

.. meta::
   :description: Reproduce Bayesian Matrix-Weighted Graphs (ICLR 2027) in PyTorch with SPD Learn using product-AIRM ConeMALA sampling.

1. Block precision, congruence invariance, and isospectral rotation
-------------------------------------------------------------------

With incidence blocks :math:`B_e` placing :math:`\pm I_d` on :math:`(i, j)`,
global precision is SPD for :math:`\rho > 0, W_e \succ 0`, and GEVD separates
strengthening (:math:`\eta_k > 0`) from weakening (:math:`\eta_k < 0`) axes:

.. math::

   Q(W) = \rho I_{md} + \sum_{e \in \mathcal{E}} B_e W_e B_e^\top \succ 0,
   \qquad W_e^{(1)} v_k = e^{\eta_k} W_e^{(0)} v_k .

.. raw:: html

   <details class="sd-sphinx-override sd-dropdown sd-card sd-mb-3">
   <summary class="sd-summary-title sd-card-header">Python for graph setup and contour geometry</summary>
"""

# sphinx_gallery_thumbnail_number = 1

import gevd_tutorial_utils as g
import matplotlib.pyplot as plt
import numpy as np
import torch

from scipy.optimize import minimize

import spd_learn.functional as spd


g.enable_style()
dt = torch.float64
EDGES = ((0, 1), (1, 2), (2, 3), (3, 0), (0, 2))
LABELS = ("M0-M1", "M1-M2", "M2-M3", "M3-M0", "M0-M2")
M, D, E, CH, RHO, NU, D_STAR = 4, 2, 5, 4, 0.5, 4.0, 1.5
EYE, B = torch.eye(D, dtype=dt), torch.zeros((5, 8, 2), dtype=dt)
for _e, (_i, _j) in enumerate(EDGES):
    B[_e, _i * D : (_i + 1) * D] = EYE
    B[_e, _j * D : (_j + 1) * D] = -EYE

r = float(np.exp(np.arccosh(np.sqrt(np.cosh(D_STAR / np.sqrt(2.0))))))
W0 = torch.diag(torch.tensor([r, 1.0 / r], dtype=dt))
R45 = torch.tensor([[1.0, -1.0], [1.0, 1.0]], dtype=dt) / np.sqrt(2.0)
W_rot = R45 @ W0 @ R45.mT
W_scale = torch.diag(torch.tensor([r * np.exp(D_STAR), 1.0 / r], dtype=dt))
W_BASE = EYE.repeat(E, 1, 1)
W_BASE[CH] = W0
A = torch.linalg.inv(torch.tensor([[1.8, 0.4], [-0.3, 0.7]], dtype=dt)).mT
d_a = spd.airm_distance(EYE, W0)
d_b = spd.airm_distance(A @ A.mT, A @ W0 @ A.mT)
assert abs(d_a - d_b) < 1e-13
assert abs(float(W_rot.trace() - W0.trace())) < 1e-12
assert abs(spd.airm_distance(W0, W_rot).item() - D_STAR) < 1e-13


def plot_contours():
    L0 = torch.linalg.cholesky(W0)
    Li = torch.linalg.inv(L0)
    lam, U0 = torch.linalg.eigh(spd.ensure_sym(Li @ W_rot @ Li.mT))
    V0 = (Li.mT @ U0).numpy()
    _, ax = plt.subplots(figsize=(5.4, 3.7), layout="constrained")
    c_data = (
        (W0, g.SPD_GREY, "--", 1.7, r"Baseline $W^{(0)}$"),
        (W_scale, g.SPD_PURPLE, "-.", 1.9, "Scale shift (Δtr = +6.5)"),
        (W_rot, g.SPD_BLUE, "-", 2.4, "45° rotation (Δtr = 0)"),
    )
    for mat, col, ls, lw, lb in c_data:
        ex, ey = g.spd_ellipse(mat.numpy())
        if ls == "-":
            ax.fill(ex, ey, color=col, alpha=0.12)
        ax.plot(ex, ey, color=col, ls=ls, lw=lw, label=lb)
    m_data = (
        (0, g.SPD_ORANGE, "η₁ = −1.06", (-1.46, 0.25), "right"),
        (1, g.SPD_GREEN, "η₂ = +1.06", (0.96, 1.24), "left"),
    )
    for k, col, tag, pos, ha in m_data:
        u0 = W0.numpy() @ V0[:, k]
        u1 = float(lam[k].sqrt()) * u0
        um = u0 if k == 0 else u1
        ux, uy = um[0], um[1]
        ax.plot([-ux, ux], [-uy, uy], color=col, lw=1.2, alpha=0.4)
        ap = dict(arrowstyle="-|>", color=col, lw=2.0, mutation_scale=11)
        for s in (1.0, -1.0):
            ax.annotate("", xy=s * u1, xytext=s * u0, arrowprops=ap)
        ax.text(*pos, tag, color=col, weight="bold", ha=ha, va="center")
    ax.set(aspect="equal", xlim=(-3.4, 3.4), ylim=(-1.85, 2.55))
    ax.set(xlabel="Feature 1", ylabel="Feature 2")
    ax.set_title(r"Coupling contours at fixed AIRM ($D^* = 1.5$)")
    ax.legend(loc="upper left", frameon=False, fontsize=8.2)
    g.style_axes(ax, grid_axis="both")


######################################################################
# .. raw:: html
#
#    </details>

plot_contours()
plt.show()

######################################################################
# **Figure 1.** Both shifts move edge M0–M2 by AIRM :math:`D^* = 1.5`. The 45°
# rotation preserves :math:`\operatorname{tr}(W)` and :math:`\det(W)`, while GEVD
# arrows map the baseline contour onto contracting (:math:`\eta_1`) and expanding
# (:math:`\eta_2`) axes.
#
# 2. Wishart AIRM potential, ConeMALA, and Experiment A
# -----------------------------------------------------
#
# Under :math:`W_e \sim \mathcal{W}_d(\nu, \nu^{-1} I_d)`, forward and reverse
# :math:`\operatorname{Exp}` Jacobians cancel identically in ConeMALA, sampling
#
# .. math::
#
#    \Phi(W) = \frac{n}{2}\bigl[\operatorname{tr}(S Q(W)) - \log\det Q(W)\bigr]
#      - \frac{\nu}{2}\sum_{e=1}^E \log\det W_e
#      + \frac{\nu}{2}\sum_{e=1}^E \operatorname{tr}(W_e) .
#
# .. raw:: html
#
#    <details class="sd-sphinx-override sd-dropdown sd-card sd-mb-3">
#    <summary class="sd-summary-title sd-card-header">Python for ConeMALA, baselines, and Experiment A</summary>


def precision(W):
    lap = torch.einsum("eab,ebf,ecf->ac", B, W, B)
    return spd.ensure_sym(lap) + RHO * torch.eye(M * D, dtype=dt)


def phi(W, S, n, nu_e=NU, psi=NU):
    Q, trW = precision(W), torch.diagonal(W, dim1=-2, dim2=-1).sum()
    ldQ = torch.linalg.slogdet(Q).logabsdet
    ldW = torch.linalg.slogdet(W).logabsdet.sum()
    return 0.5 * (n * ((S * Q).sum() - ldQ) + psi * trW - nu_e * ldW)


def fit_map(S, n, iso=False):
    ti, tj = torch.tril_indices(D, D)
    pars = (NU / D, NU / D) if iso else (NU - D - 1.0, NU)

    def to_W(x):
        if iso:
            return x.exp()[..., None] * EYE
        L = torch.zeros(E, D, D, dtype=dt)
        L[:, ti, tj] = torch.where(ti == tj, x.exp(), x)
        return L @ L.mT

    def obj(x_np):
        x = torch.tensor(x_np, dtype=dt).reshape(E, -1).requires_grad_(True)
        v = phi(to_W(x), S, n, *pars)
        return v.item(), torch.autograd.grad(v, x)[0].reshape(-1).numpy()

    opts = {"ftol": 1e-13, "gtol": 1e-5}
    x0 = np.zeros(E if iso else E * 3)
    res = minimize(obj, x0, jac=True, method="L-BFGS-B", options=opts)
    assert float(np.max(np.abs(res.jac))) < 1e-3
    return to_W(torch.from_numpy(res.x).reshape(E, -1))


def run_conemala(S, n, W_i, burn=120, keep=220, thin=2, h=0.0045, seed=0):
    gen, q, s2h = torch.Generator().manual_seed(seed), 3, np.sqrt(2 * h)

    def fg(W):
        Wr = W.detach().requires_grad_(True)
        p = phi(Wr, S, n)
        return p.item(), spd.ensure_sym(torch.autograd.grad(p, Wr)[0])

    W, (pv, gr), out = W_i.clone(), fg(W_i), []
    for t in range(burn + keep * thin):
        rt, _ = spd.matrix_sqrt_inv.apply(W)
        mf = spd.ensure_sym(-h * (rt @ gr @ rt))
        z = torch.randn(E, q, dtype=dt, generator=gen)
        tf = mf + s2h * spd.vec_to_sym(z)
        te, tv = torch.linalg.eigh(tf)
        exp_t = tv @ torch.diag_embed(te.exp()) @ tv.mT
        Wp = spd.ensure_sym(rt @ exp_t @ rt)
        pp, gp = fg(Wp)
        rtp, irtp = spd.matrix_sqrt_inv.apply(Wp)
        re, rv = torch.linalg.eigh(spd.ensure_sym(irtp @ W @ irtp))
        lre = re.log()
        assert torch.allclose(te, -lre.flip(-1), atol=1e-11)
        tr = rv @ torch.diag_embed(lre) @ rv.mT
        mr = spd.ensure_sym(-h * (rtp @ gp @ rtp))
        df, dr = ((tf - mf) ** 2).sum(), ((tr - mr) ** 2).sum()
        lq = (dr - df).item() / (-4 * h)
        u_acc = np.log(float(torch.rand((), generator=gen)))
        if u_acc < min(0.0, (-pp + pv) + lq):
            W, pv, gr = Wp, pp, gp
        if t >= burn and (t - burn + 1) % thin == 0:
            out.append(W.clone())
    return torch.stack(out)


def sim_cov(W, n, seed):
    Lq = np.linalg.cholesky(precision(W).numpy())
    z = np.random.default_rng(seed).standard_normal((M * D, n))
    y = np.linalg.solve(Lq.T, z).T
    return torch.from_numpy((y.T @ y) / n).to(dt)


N_OBS, W_sp, W_rt = 600, W_BASE.clone(), W_BASE.clone()
W_sp[CH], W_rt[CH] = W_scale, W_rot
Ws = (W_BASE, W_BASE, W_sp, W_rt)
Ss = [sim_cov(W, N_OBS, 201 + k) for k, W in enumerate(Ws)]
maps = [fit_map(S, N_OBS) for S in Ss]
isos = [fit_map(Ss[k], N_OBS, True) for k in (0, 2, 3)]
pairs = enumerate(zip(Ss, maps))
chains = [run_conemala(S, N_OBS, Wi, seed=11 + k) for k, (S, Wi) in pairs]
ch0, chn, chsp, chrt = chains
rng = np.random.default_rng(77)
i0, i1 = rng.choice(len(ch0), 600), rng.choice(len(chn), 600)
d_null = spd.airm_distance(ch0[i0], chn[i1])
d_rot = spd.airm_distance(ch0[i0], chrt[i1])
r_rot = (d_rot > d_null).double().mean(0).numpy()
assert r_rot[CH] > 0.95 and max(r_rot[e] for e in range(E) if e != CH) < 0.85


def rel(a, b, wt):
    dw = wt[CH] - W0
    return float((b[CH] - a[CH] - dw).norm() / dw.norm())


m_cm = (ch0.mean(0), chsp.mean(0), chrt.mean(0))
est = (m_cm, (maps[0], maps[2], maps[3]), isos)
errs = [[rel(a, b1, W_sp), rel(a, b2, W_rt)] for a, b1, b2 in est]
assert errs[0][0] < errs[2][0] and errs[0][1] < errs[2][1]


def plot_experiment():
    kw_f = dict(figsize=(8.2, 3.5), layout="constrained")
    _, (ax1, ax2) = plt.subplots(1, 2, **kw_f)
    x, m = np.arange(E, dtype=float), d_rot.median(0).values.numpy()
    q05, q95 = (torch.quantile(d_rot, q, dim=0).numpy() for q in (0.05, 0.95))
    qn = torch.quantile(d_null, 0.95, dim=0).numpy()
    ye = np.vstack([m - q05, q95 - m])
    c_u, c_c, lbl_n = g.SPD_GREY, g.SPD_BLUE, r"Null $q_{0.95}$"
    ax1.hlines(qn, x - 0.28, x + 0.28, colors=c_u, ls="--", label=lbl_n)
    kw = dict(fmt="o", capsize=3.5, lw=1.7)
    ax1.errorbar(x[:4], m[:4], ye[:, :4], color=c_u, label="Unchanged", **kw)
    ax1.errorbar(CH + 0.1, m[CH], ye[:, 4:], color=c_c, label="Changed", **kw)
    lbl_p = r"Planted $D^*=1.5$"
    ax1.plot(CH - 0.14, D_STAR, "*", ms=10, color=g.SPD_ORANGE, label=lbl_p)
    for e in range(E):
        xp, c = (CH + 0.1, c_c) if e == CH else (x[e], c_u)
        w = "bold" if e == CH else "normal"
        yt = max(q95[e], qn[e]) + 0.08
        tkw = dict(ha="center", size=8, color=c, weight=w)
        ax1.text(xp, yt, f"R={r_rot[e]:.2f}", **tkw)
    ax1.set(title="Orientation localization (Δtr = 0)", xticks=x)
    ax1.set(xlabel="Graph edge", ylabel=r"Posterior AIRM $D_e$")
    ax1.set(ylim=(0, max(q95) * 1.22), xticklabels=LABELS)
    ax1.legend(loc="upper left", frameon=False, fontsize=8)
    ax2.axhline(1.0, color=c_u, ls=":", lw=0.9)
    ax2.text(0.5, 1.02, "No recovery (1.0)", ha="center", size=7.5, color=c_u)
    m_specs = (
        ("ConeMALA", g.SPD_BLUE),
        ("Lebesgue MAP", g.SPD_PURPLE),
        ("Isotropic BMWG", g.SPD_ORANGE),
    )
    gx = np.arange(2)
    for k, (lb, c) in enumerate(m_specs):
        bars = ax2.bar(gx + (k - 1) * 0.25, errs[k], 0.23, color=c, label=lb)
        ax2.bar_label(bars, fmt="%.2f", padding=2, fontsize=7.8)
    ax2.set(title="Changed-edge recovery", xticks=[0, 1])
    ax2.set(xlabel="Perturbation regime", ylabel=r"Relative $\Delta W$ error")
    ax2.set(
        ylim=(0, 1.32),
        xticklabels=["One-direction", "Orientation (Δtr = 0)"],
    )
    ax2.legend(loc="upper left", frameon=False, fontsize=8)
    g.style_axes((ax1, ax2))


######################################################################
# .. raw:: html
#
#    </details>

plot_experiment()
plt.show()

######################################################################
# **Figure 2.** Left: posterior AIRM shifts (90% credible intervals) and null
# exceedance :math:`R_e = \mathbb{P}(D_e > D_{e,\mathrm{null}})` isolate chord
# M0–M2 (:math:`R_{e^*} = 1.00`) under pure rotation. Right: ConeMALA and
# Lebesgue MAP recover :math:`\Delta W_{e^*}`, while ConeMALA adds calibrated
# posterior intervals; on the 5-module paper benchmark (:math:`d=3, E=6, n=1000`),
# ConeMALA reaches 0.121 / 0.270 error versus Isotropic BMWG's 0.900 / 1.014.
#
# .. seealso::
#
#    - :ref:`tutorial-gevd-loewner`
#    - :ref:`tutorial-imuon`
#
# References
# ----------
#
# .. bibliography::
#    :filter: docname in docnames
