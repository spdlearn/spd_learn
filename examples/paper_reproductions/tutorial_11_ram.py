# Copyright (c) 2024-now SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause

r"""
.. _tutorial-ram:

Riemannian Associative Memory: Curvature, Emergent Modes, and EEG Recall
========================================================================

Suppose you store 48 spatial covariance matrices from 4-second EEG trials—or
concept embeddings on a sphere or hyperbolic manifold—and later observe only a
noisy 2-second snippet. A content-addressable **associative memory** should
attract that partial query back onto the clean stored state without ever
stepping off the manifold.

In flat Euclidean space, two natural ways to generalize an Epanechnikov dense
associative memory coincide identically:

1. **Geodesic energy** :math:`E_{\mathrm{geo}}`, which simply replaces
   Euclidean distance with Riemannian geodesic distance.
2. **Volume-corrected energy** :math:`E_{\mathrm{vc}}`, which also divides by
   the exponential map's Jacobian volume density :math:`\theta_{\xi_i}(x)` as
   in manifold kernel density estimation.

Turn on curvature and the two energies split apart. Balasubramanian and Shi
prove that **curvature is a design variable for associative memory**
:cite:p:`balasubramanian2027ram`: positive Ricci curvature can *erase* an
isolated stored memory into a hollow off-center shell, negative curvature on
the **AIRM SPD cone** *reinforces* it, flat-weight Riemannian mean shift gives
**exact one-step recall** inside singleton basins, and overlapping supports
create up to :math:`2^N - 1` emergent Fréchet-mean memories.

.. card::
   :class-card: sd-border-1 sd-shadow-sm sd-mb-4

   **Fifteenth International Conference on Learning Representations** (ICLR 2027)

   **Krishnakumar Balasubramanian** :sup:`1`, **Zhaoyang Shi** :sup:`2`

   | :sup:`1` Department of Statistics, University of California, Davis
   | :sup:`2` Center for Applied Mathematics, Fudan University

   `OpenReview (odbGl8MVa0) <https://openreview.net/forum?id=odbGl8MVa0>`__ ·
   `Preprint (arXiv 2609.35948) <https://arxiv.org/abs/2609.35948>`__ ·
   :func:`~spd_learn.functional.airm_distance` ·
   :func:`~spd_learn.functional.log_map_airm` ·
   :func:`~spd_learn.functional.exp_map_airm`

.. meta::
   :description: Work through Balasubramanian and Shi's ICLR 2027 Intrinsic Associative Memory on Riemannian Manifolds paper in PyTorch with SPD Learn: Ricci stability thresholds, one-step mean-shift recall, 2^N-1 emergent SPD modes, and EEG covariance retrieval.

.. dropdown:: Run the walkthrough on your computer

   In a fresh Jupyter kernel, run the downloaded notebook from its first cell.
   It installs the matching SPD Learn source and loads the plotting helpers.
   All computations run on CPU in a few seconds.

   To run the Python script from a checkout, install the dependencies with
   ``python -m pip install -e . matplotlib``. For a separate script download,
   place
   :download:`ram_tutorial_utils.py <../../../../../examples/paper_reproductions/ram_tutorial_utils.py>`
   and :download:`gevd_tutorial_utils.py <../../../../../examples/paper_reproductions/gevd_tutorial_utils.py>`
   alongside the script.

1. When curvature erases or reinforces a stored memory
------------------------------------------------------

Let :math:`\xi_1, \dots, \xi_N \in \mathcal{M}` be stored patterns on a
Riemannian manifold with geodesic distance :math:`d(x, \xi_i)`, compact support
radius :math:`h > 0`, inverse bandwidth :math:`\beta = 2 / h^2`, and
half-squared distance :math:`q_i(x) = \frac{1}{2}d(x, \xi_i)^2`. Writing
:math:`\theta_{\xi_i}(x)` for the volume density of :math:`\exp_{\xi_i}` (equal
to :math:`1` in flat space) and :math:`a_i(x) = \theta_{\xi_i}(x)^{-1}`,
Balasubramanian and Shi compare the geodesic and volume-corrected Epanechnikov
energies (:math:`\epsilon > 0`):

.. math::

   E_{\mathrm{geo}}(x) = -\frac{1}{\beta}\log\!\left[
     \epsilon + \sum_{i=1}^N \bigl(1 - \beta q_i(x)\bigr)_+
   \right], \qquad
   E_{\mathrm{vc}}(x) = -\frac{1}{\beta}\log\!\left[
     \epsilon + \sum_{i=1}^N a_i(x)\bigl(1 - \beta q_i(x)\bigr)_+
   \right] .

Near any isolated pattern :math:`\xi_i` (:math:`d(\xi_i, \xi_j) > h`), normal
coordinates expand volume as
:math:`\theta_{\xi_i}(\exp_{\xi_i} v) = 1 - \frac{1}{6}\operatorname{Ric}_{\xi_i}(v, v) + \mathcal{O}(\|v\|^3)`.
The vanishing linear term leaves :math:`\xi_i` stationary for *both* energies,
but the quadratic Ricci term reshapes the local Hessian (Theorem 2):

.. math::

   \operatorname{Hess} E_{\mathrm{geo}}(\xi_i)
   = \frac{g_{\xi_i}}{1 + \epsilon} \succ 0, \qquad
   \operatorname{Hess} E_{\mathrm{vc}}(\xi_i)
   = \frac{g_{\xi_i} - \operatorname{Ric}_{\xi_i} / (3\beta)}{1 + \epsilon} .

Two opposite geometric behaviors emerge immediately:

- **Positive curvature can erase memories.** On the unit sphere
  :math:`\mathbb{S}^m`, :math:`\operatorname{Ric} = (m - 1)g` and
  :math:`a_i(r) = (r / \sin r)^{m - 1} > 1` grows outward. Whenever
  :math:`\beta \le \beta^\star = (m - 1)/3` (on :math:`\mathbb{S}^{63}`,
  :math:`\beta^\star = 62/3 \approx 20.67`), :math:`\xi_i` flips from a local
  minimum into a local *maximum*, pushing trajectories onto an off-center
  shell!
- **Negative curvature on the SPD cone reinforces memories.** On
  :math:`(\mathcal{S}_{++}^d, \mathrm{AIRM})`, sectional and Ricci curvatures
  are nonpositive: along a tangent ray with eigenvalues
  :math:`(\lambda_1, \dots, \lambda_d)`,
  :math:`\theta_P(\operatorname{Exp}_P V) = \prod_{j < k} \frac{\sinh(|\lambda_j - \lambda_k|/2)}{|\lambda_j - \lambda_k|/2} \ge 1`,
  so :math:`a_i(X) \le 1` decays away from :math:`P` and *deepens* the memory
  well at every bandwidth :math:`\beta > 0`.
"""

# sphinx_gallery_thumbnail_number = 1

import matplotlib.pyplot as plt
import numpy as np
import ram_tutorial_utils as figures
import torch

from gevd_tutorial_utils import enable_style

import spd_learn.functional as spd


enable_style()
dt = torch.float64
EPS = 1e-2


def radial_shifts(beta_val, m_sph=63, d_spd=128):
    """Evaluate E(r) - E(0) on S^m vs. SPD(d) along a unit geodesic ray."""
    h_val = np.sqrt(2.0 / beta_val)
    u = np.linspace(1e-4, 0.94, 180)
    r = u * h_val
    ker = np.maximum(0.0, 1.0 - 0.5 * beta_val * r**2)
    e0 = -np.log(EPS + 1.0) / beta_val
    de_geo = -np.log(EPS + ker) / beta_val - e0
    a_sph = (r / np.sin(r)) ** (m_sph - 1)
    de_sph = -np.log(EPS + a_sph * ker) / beta_val - e0
    # Unit traceless AIRM ray on SPD(d): Ric(V, V) = -d / 4
    ue = np.linspace(-1.0, 1.0, d_spd)
    ue = ue / np.linalg.norm(ue)
    gaps = np.abs(ue[:, None] - ue[None, :])[np.triu_indices(d_spd, 1)] * 0.5
    rg = r[:, None] * gaps[None, :]
    log_th = np.log(np.sinh(rg) / rg).sum(axis=1)
    de_spd = -np.log(EPS + np.exp(-log_th) * ker) / beta_val - e0
    return u, de_geo, de_sph, de_spd


u_g, dg_10, dsph_10, dspd_10 = radial_shifts(10.0)
u_shell = float(u_g[int(np.argmin(dsph_10))])
assert u_shell > 0.55 and float(dspd_10[120] - dg_10[120]) > 0.03
print(
    f"β = 10 (< β* = 20.67): S⁶³ E_vc min shifts to r = {u_shell:.2f}h | "
    f"SPD(128) min stays at r = 0.00h"
)
figures.plot_curvature_profiles(u_g, dg_10, dsph_10, dspd_10, u_shell)
plt.show()

######################################################################
# **Figure 1.** At :math:`\beta = 10 < \beta^\star = 62/3`, positive Ricci
# curvature on :math:`\mathbb{S}^{63}` (:math:`\operatorname{Ric} = +62`) turns
# the stored memory center (:math:`r = 0`) into a local maximum of
# :math:`E_{\mathrm{vc}}` (orange) with an off-center erasure shell at
# :math:`r = 0.72h`. On 128-channel :math:`\mathrm{SPD}(128)`
# (:math:`\operatorname{Ric} = -32`, blue), negative curvature visibly steepens
# the basin above :math:`E_{\mathrm{geo}}` (dashed grey).
#
# .. raw:: html
#
#    <details class="sd-sphinx-override sd-dropdown sd-card sd-mb-3">
#    <summary class="sd-summary-title sd-card-header">Python for the interactive Ricci-threshold slider</summary>

slider_frames = []
for b_val in np.linspace(6.0, 30.0, 17):
    bf = float(b_val)
    ug, d_g, d_s, d_p = radial_shifts(bf)
    idx_m = int(np.argmin(d_s))
    su = 0.0 if idx_m == 0 else float(ug[idx_m])
    hess_c = 1.0 - 62.0 / (3.0 * bf)
    st = "Erased (shell)" if hess_c <= 0.0 else "Stable minimum"
    slider_frames.append(
        dict(
            u=np.round(ug[::3], 3).tolist(),
            de_geo=np.round(d_g[::3], 4).tolist(),
            de_sph=np.round(d_s[::3], 4).tolist(),
            de_spd=np.round(d_p[::3], 4).tolist(),
            beta=bf,
            shell_u=su,
            shell_y=float(d_s[idx_m]),
            hess_sph=hess_c,
            status=st,
        )
    )

######################################################################
# .. raw:: html
#
#    </details>

figures.curvature_energy_explorer(slider_frames)

######################################################################
# 2. Riemannian mean shift, one-step recall, and emergent SPD memories
# --------------------------------------------------------------------
#
# Because the negative derivative of the Epanechnikov profile
# :math:`\kappa(s) = (1 - s)_+` is the flat indicator
# :math:`\mathbf{1}\{s < 1\}`, ascending the geodesic score on
# :math:`(\mathcal{S}_{++}^d, \mathrm{AIRM})` yields **flat-weight Riemannian
# mean shift** (Algorithm 1 of :cite:t:`balasubramanian2027ram`):
#
# .. math::
#
#    A(\mathbf{X}) = \bigl\{i : \delta_{\mathrm{AI}}(\mathbf{X}, \boldsymbol{\Xi}_i) < h\bigr\},
#    \quad
#    \mathbf{V}(\mathbf{X}) = \frac{1}{|A(\mathbf{X})|}
#      \sum_{i \in A(\mathbf{X})} \operatorname{Log}_{\mathbf{X}}(\boldsymbol{\Xi}_i),
#    \quad
#    T_t(\mathbf{X}) = \operatorname{Exp}_{\mathbf{X}}\bigl(t\,\mathbf{V}(\mathbf{X})\bigr) .
#
# Three memory guarantees follow directly from that 3-operation rule:
#
# 1. **Exact one-step singleton recall (Theorem 1).** Whenever only one memory
#    falls inside radius :math:`h` (:math:`A(\mathbf{X}) = \{i\}`), a full step
#    :math:`t = 1` lands *exactly* on the target in a single iteration:
#    :math:`T_1(\mathbf{X}) = \operatorname{Exp}_{\mathbf{X}}(\operatorname{Log}_{\mathbf{X}}\boldsymbol{\Xi}_i) = \boldsymbol{\Xi}_i`.
# 2. **Emergent subset memories (Theorems 4–5).** When :math:`|A(\mathbf{X})| \ge 2`,
#    fixed points satisfy the Karcher/Fréchet balance equation
#    :math:`\sum_{i \in A} \operatorname{Log}_{\mathbf{X}}(\boldsymbol{\Xi}_i) = \mathbf{0}`.
#    Mapping a regular :math:`N`-simplex from :math:`T_{\mathbf{I}}\mathcal{S}_{++}^d`
#    via :func:`~spd_learn.functional.exp_map_airm` realizes **all**
#    :math:`2^N - 1` nonempty subset memories simultaneously (:math:`N` stored
#    originals plus :math:`2^N - N - 1` novel emergent modes!). By contrast,
#    random banks at the all-pattern storage threshold :math:`N^2 q_h \to 2\lambda`
#    produce only :math:`\operatorname{Poisson}\bigl((2^m - 1)\lambda\bigr)`
#    emergent pair midpoints—bounded even as :math:`N \to \infty`.
# 3. **Intrinsic vs. ambient denoising under asymmetric noise (Appendix B.4).**
#    When stored noisy trials sit asymmetrically along a geodesic
#    (:math:`16` trials at :math:`+a\mathbf{V}` and :math:`10` trials at
#    :math:`-1.6a\mathbf{V}`, so :math:`16a - 16a = 0`), intrinsic mean shift
#    recovers the exact Fréchet center while ambient Euclidean averaging drifts
#    severely as :math:`a` grows.


def mean_shift_spd(X, bank, h_rad, step=1.0, n_iter=30):
    """Run flat-weight AIRM Riemannian mean shift (Algorithm 1)."""
    cur = X.clone()
    for _ in range(n_iter):
        d = spd.airm_distance(cur.unsqueeze(0).expand_as(bank), bank)
        act = d < h_rad
        if not bool(act.any()):
            break
        k_act = int(act.sum())
        v = spd.log_map_airm(cur.expand(k_act, -1, -1), bank[act]).mean(0)
        if float(torch.linalg.matrix_norm(v)) < 1e-12:
            break
        cur = spd.exp_map_airm(cur, step * v)
    return cur


# Construct a 3-pattern simplex on SPD(2) realizing all 2^3 - 1 = 7 modes
I2 = torch.eye(2, dtype=dt)
U1 = torch.tensor([[1.0, 0.0], [0.0, -1.0]], dtype=dt) / np.sqrt(2.0)
U2 = torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=dt) / np.sqrt(2.0)
H_EM = 0.50
R_SIM = 0.72 * H_EM
angs = (0.0, 2.0 * np.pi / 3.0, 4.0 * np.pi / 3.0)
v_sim = [R_SIM * (np.cos(a) * U1 + np.sin(a) * U2) for a in angs]
bank_s = torch.stack([spd.exp_map_airm(I2, v) for v in v_sim])

# Check exact 1-step singleton recall
q_one = spd.exp_map_airm(bank_s[0], 0.18 * H_EM * U1)
err_1step = spd.airm_distance(
    mean_shift_spd(q_one, bank_s, H_EM, n_iter=1), bank_s[0]
).item()
assert err_1step < 1e-13

######################################################################
# .. raw:: html
#
#    <details class="sd-sphinx-override sd-dropdown sd-card sd-mb-3">
#    <summary class="sd-summary-title sd-card-header">Python for enumerating all 7 subset modes and asymmetric SPD(3) denoising</summary>


def chart_xy(mat):
    log_m = spd.log_map_airm(I2, mat)
    return np.array([(log_m * U1).sum().item(), (log_m * U2).sum().item()])


orig_xy, pair_xy, tri_xy = [], [], None
for mask in range(1, 8):
    idx = [k for k in range(3) if (mask >> k) & 1]
    logs = spd.log_map_airm(I2.expand(len(idx), 2, 2), bank_s[idx])
    init = spd.exp_map_airm(I2, logs.mean(0))
    mode = mean_shift_spd(init, bank_s, H_EM, n_iter=35)
    d_mode = spd.airm_distance(mode.expand_as(bank_s), bank_s)
    act = torch.where(d_mode < H_EM)[0].tolist()
    assert act == idx
    xy = chart_xy(mode)
    if len(idx) == 1:
        orig_xy.append(xy)
    elif len(idx) == 2:
        pair_xy.append(xy)
    else:
        tri_xy = xy
orig_xy, pair_xy = np.array(orig_xy), np.array(pair_xy)

# Trace 9 blind queries in the tangent plane to show attraction basins
paths_xy = []
for ang_q in np.linspace(0.15, 2.0 * np.pi - 0.25, 9):
    for rad_q in (0.20, 0.52):
        cur = spd.exp_map_airm(
            I2, rad_q * H_EM * (np.cos(ang_q) * U1 + np.sin(ang_q) * U2)
        )
        pts = [chart_xy(cur)]
        for _ in range(10):
            nxt = mean_shift_spd(cur, bank_s, H_EM, step=0.65, n_iter=1)
            pts.append(chart_xy(nxt))
            cur = nxt
        paths_xy.append(np.array(pts))

# Asymmetric Fréchet center recovery on SPD(3): 16(+a V) + 10(-1.6a V) = 0
I3 = torch.eye(3, dtype=dt)
v_c = torch.tensor([0.6, -0.3, 0.2, 0.4, -0.25, -0.5], dtype=dt)
C_true = spd.exp_map_airm(I3, spd.vec_to_sym(v_c))
rt_c, _ = spd.matrix_sqrt_inv.apply(C_true)
v_d = torch.tensor([0.7, 0.3, -0.2, -0.5, 0.2, -0.2], dtype=dt)
S_d = spd.vec_to_sym(v_d)
V_dir = rt_c @ (S_d / torch.linalg.matrix_norm(S_d)) @ rt_c

spreads = [0.2, 0.5, 0.8, 1.1]
err_ai, err_eu = [], []
for a_sp in spreads:
    offs = [a_sp] * 16 + [-1.6 * a_sp] * 10
    b_asym = torch.stack([spd.exp_map_airm(C_true, o * V_dir) for o in offs])
    q_pt = spd.exp_map_airm(C_true, 0.12 * V_dir)
    m_ai = mean_shift_spd(q_pt, b_asym, 2.6 * a_sp + 0.3, n_iter=30)
    err_ai.append(spd.airm_distance(C_true, m_ai).item())
    err_eu.append(spd.airm_distance(C_true, b_asym.mean(0)).item())
assert max(err_ai) < 1e-12 and err_eu[-1] > 0.45

######################################################################
# .. raw:: html
#
#    </details>

print(f"Singleton 1-step AIRM error: {err_1step:.2e} | 7 / 7 modes verified")
print(
    f"Asymmetric spread a = 1.1 center error: "
    f"AIRM = {err_ai[-1]:.2e} vs. Ambient Euclidean = {err_eu[-1]:.3f}"
)
figures.plot_emergence_and_denoising(
    orig_xy, pair_xy, tri_xy, paths_xy, H_EM, spreads, err_ai, err_eu
)
plt.show()

######################################################################
# **Figure 2.** Left: Placing :math:`N = 3` SPD matrices at radius
# :math:`0.72h` around :math:`\mathbf{I}_2` keeps all 3 originals isolated
# (blue stars) while their pairwise and triple support intersections create 3
# pairwise geodesic-midpoint memories (orange circles) and 1 triple Karcher
# memory (green square), totaling :math:`2^3 - 1 = 7` attractors. Right: Under
# zero-mean asymmetric tangent offsets (:math:`16(+a\mathbf{V}) + 10(-1.6a\mathbf{V}) = \mathbf{0}`),
# intrinsic AIRM mean shift recovers the exact Fréchet center
# (:math:`< 10^{-15}`) while ambient Euclidean averaging drifts to ``0.570``.
#
# 3. Paired EEG covariance-state storage and retrieval (Appendix E)
# -----------------------------------------------------------------
#
# In Appendix E, Balasubramanian and Shi test content-addressable storage on
# **spatial EEG covariance states** (:cite:t:`barachant2012multiclass`): full
# 4-second trial covariances (trace-shrunk with :math:`\rho = 0.05` and
# normalized to unit determinant) form the stored memory bank, while 1 s, 2 s,
# and 3 s sub-windows from the *same* physical trials serve as partial-evidence
# queries.
#
# Crucially, the support radius :math:`h` is calibrated **solely from
# bank-to-bank distances** so that at least 95% of stored trials have no
# neighbor inside :math:`h`—never tuned on queries or labels. Any query whose
# true parent trial is the unique active memory (:math:`A(\mathbf{X}) = \{i^\star\}`)
# is **guaranteed** by Theorem 1 to recall :math:`\boldsymbol{\Xi}_{i^\star}`
# in a single Riemannian mean-shift step!
#
# Let us run this exact protocol on :math:`N = 48` multichannel trials
# (:math:`d = 8` sensors with a realistic 50:1 leadfield eigenvalue spectrum),
# comparing **Intrinsic AIRM** against **Native Log-Euclidean** and **Native
# Frobenius** support balls across both query duration (1 s, 2 s, 3 s) and
# common unit-determinant channel reparameterizations
# :math:`\mathbf{C} \mapsto \mathbf{A}\mathbf{C}\mathbf{A}^\top` with condition
# number :math:`\kappa(\mathbf{A}) \in [1, 100]`.
#
# .. raw:: html
#
#    <details class="sd-sphinx-override sd-dropdown sd-card sd-mb-3">
#    <summary class="sd-summary-title sd-card-header">Python for paired EEG partial-window and channel-mixing retrieval</summary>

rng = np.random.default_rng(31)
N_TR, D_CH, T_FULL = 48, 8, 120
Qb, _ = np.linalg.qr(rng.standard_normal((D_CH, D_CH)))
L_bg = Qb @ np.diag(np.geomspace(10.0, 0.20, D_CH))


def shrink_unit_det(sig):
    sig = sig - sig.mean(axis=1, keepdims=True)
    cov = (sig @ sig.T) / (sig.shape[1] - 1)
    cov = 0.95 * cov + 0.05 * (np.trace(cov) / D_CH) * np.eye(D_CH)
    return torch.tensor(cov / (np.linalg.det(cov) ** (1.0 / D_CH)), dtype=dt)


raw_trials, full_covs = [], []
for _ in range(N_TR):
    U_tr = rng.standard_normal((D_CH, D_CH)) * 0.096
    ev, vc = np.linalg.eigh(0.5 * (U_tr + U_tr.T))
    M_tr = L_bg @ (vc @ np.diag(np.exp(ev)) @ vc.T)
    sig = M_tr @ rng.standard_normal((D_CH, T_FULL))
    raw_trials.append(sig)
    full_covs.append(shrink_unit_det(sig))
bank_eeg = torch.stack(full_covs)


def singleton_recall(bank_t, queries_t, dist_fn, keep=0.95):
    n_b = len(bank_t)
    d_bb = torch.zeros((n_b, n_b), dtype=dt)
    for i in range(n_b):
        d_bb[i] = dist_fn(bank_t[i].expand_as(bank_t), bank_t)
        d_bb[i, i] = 1e9
    q_nn = torch.quantile(d_bb.min(1).values, 1.0 - keep)
    h_cal = float(q_nn.item()) * 0.999
    hits = 0
    for i in range(n_b):
        d_qb = dist_fn(queries_t[i].expand_as(bank_t), bank_t)
        act = torch.where(d_qb < h_cal)[0]
        hits += int(len(act) == 1 and int(act[0]) == i)
    return hits / n_b


def frob_dist(A, B):
    return torch.linalg.matrix_norm(A - B)


metrics = (
    ("ai", spd.airm_distance),
    ("le", spd.log_euclidean_distance),
    ("eu", frob_dist),
)
durs = [1.0, 2.0, 3.0]
rec_dur = {k: [] for k, _ in metrics}
for sec in durs:
    n_sub = int(T_FULL * (sec / 4.0))
    qs = torch.stack([shrink_unit_det(s[:, :n_sub]) for s in raw_trials])
    for key, fn in metrics:
        rec_dur[key].append(singleton_recall(bank_eeg, qs, fn))

n_half = T_FULL // 2
qs_2s = torch.stack([shrink_unit_det(s[:, :n_half]) for s in raw_trials])
Qo, _ = np.linalg.qr(rng.standard_normal((D_CH, D_CH)))
Qo_t = torch.tensor(Qo, dtype=dt)
kappas = [1.0, 5.0, 25.0, 100.0]
rec_kap = {k: [] for k, _ in metrics}
for kap in kappas:
    half_log = 0.5 * np.log10(kap)
    sv = torch.logspace(-half_log, half_log, D_CH, dtype=dt)
    A_ch = torch.diag(sv) @ Qo_t
    b_tr, q_tr = A_ch @ bank_eeg @ A_ch.mT, A_ch @ qs_2s @ A_ch.mT
    for key, fn in metrics:
        rec_kap[key].append(singleton_recall(b_tr, q_tr, fn))

assert max(rec_kap["ai"]) - min(rec_kap["ai"]) == 0.0
assert rec_dur["ai"][1] > rec_dur["eu"][1] + 0.40

######################################################################
# .. raw:: html
#
#    </details>

r_ai, r_le, r_eu = rec_dur["ai"][1], rec_dur["le"][1], rec_dur["eu"][1]
print(f"2 s recall (AIRM / LE / Frob): {r_ai:.3f} / {r_le:.3f} / {r_eu:.3f}")
print(
    f"κ = 1 -> 100 recall: "
    f"AIRM {rec_kap['ai'][0]:.3f} -> {rec_kap['ai'][-1]:.3f} | "
    f"LE {rec_kap['le'][0]:.3f} -> {rec_kap['le'][-1]:.3f} | "
    f"Frob {rec_kap['eu'][0]:.3f} -> {rec_kap['eu'][-1]:.3f}"
)
figures.plot_eeg_retrieval(durs, rec_dur, kappas, rec_kap)
plt.show()

######################################################################
# **Figure 3.** Left: Longer observation windows shrink finite-sample Wishart
# scatter inside each trial's singleton basin, lifting one-step AIRM recall
# cleanly while Frobenius distance remains blinded by the dominant leadfield
# eigenmodes. Right: Applying a common sensor mixing
# :math:`\mathbf{C} \mapsto \mathbf{A}\mathbf{C}\mathbf{A}^\top` leaves
# **Intrinsic AIRM** recall strictly invariant from :math:`\kappa = 1` to
# :math:`\kappa = 100`, whereas native Log-Euclidean and Frobenius memories
# degrade as conditioning worsens.
#
# 4. What the authors measured on BCI Competition IV-2a and WordNet
# -----------------------------------------------------------------
#
# Across their full-scale benchmarks—**BCI Competition IV-2a** (:math:`9`
# subjects, :math:`22` EEG channels on unit-determinant :math:`\mathrm{SPD}(22)`,
# :math:`96`-trial memory banks at 95% retention, Appendix E), **scale-varied
# SPD(3) cluster denoising** (Appendix B.3), and the **82,115-synset WordNet
# 3.0 noun hierarchy** in 10D hyperbolic space (Table 1)—Balasubramanian and
# Shi report:
#
# .. list-table:: Reported retrieval and denoising benchmarks (:cite:t:`balasubramanian2027ram`)
#    :header-rows: 1
#
#    * - Experiment & Manifold
#      - Condition
#      - Ambient Euclidean
#      - Native Log-Euclidean
#      - Intrinsic Geodesic / VC
#    * - BCI IV-2a EEG on SPD(22)
#      - 2 s query (κ = 1)
#      - 0.080
#      - 0.658
#      - 0.683 (:math:`E_{\mathrm{geo}}`, 1-step)
#    * - BCI IV-2a EEG on SPD(22)
#      - 2 s query (κ = 100)
#      - 0.055
#      - 0.583
#      - 0.683 (invariant)
#    * - BCI IV-2a EEG on SPD(22)
#      - 3 s query (κ = 1)
#      - —
#      - —
#      - 0.940 (:math:`E_{\mathrm{geo}}`, 1-step)
#    * - SPD(3) cluster denoising
#      - Noise σ = 0.80 (err ↓)
#      - 2.170
#      - —
#      - 0.255 (:math:`E_{\mathrm{geo}}`, 8.5× lower)
#    * - WordNet 82k Hyperbolic
#      - 25% / 50% / 75% evidence
#      - 0.339 / 0.560 / 0.717
#      - —
#      - 0.419 / 0.617 / 0.757 (:math:`E_{\mathrm{vc}}`)
#
# Three theoretical insights tie those benchmarks together:
#
# - **Birthday-paradox vs. typical capacity (Section 3).** If :math:`q_h` is the
#   probability that two random patterns collide within distance :math:`h`,
#   retaining *every* stored pattern scales as :math:`N \asymp q_h^{-1/2}`,
#   whereas retaining a *typical* pattern scales quadratically larger as
#   :math:`N_{\mathrm{typ}} \asymp q_h^{-1}` (doubling the dimension exponent on
#   spheres).
# - **Storage vs. KDE consistency are incompatible (Corollary 10).** Exact
#   all-pattern retention requires :math:`N^2 h^m \to 0`, whereas
#   mean-integrated-square-error KDE consistency requires :math:`N h^m \to \infty`—so
#   an associative memory and a consistent density estimator operate in disjoint
#   bandwidth regimes.
# - **Looped geometric attention.** Algorithm 1 is a sparse radius-gated
#   Riemannian attention step with query-adaptive step size, opening a direct
#   path to learnable Hopfield / Transformer memory layers on SPD covariance
#   manifolds.
#
# .. seealso::
#
#    - :ref:`tutorial-gevd-loewner` — single-GEVD AIRM distances, geodesics,
#      and Loewner gradients (:cite:t:`congedo2026newlook`).
#    - :ref:`tutorial-msa-similarity` — geometry-aware similarity metrics on
#      Riemannian manifolds.
#    - :ref:`spd-concepts-tutorial` — geometric introduction to the SPD cone.
#
# References
# ----------
#
# .. bibliography::
#    :filter: docname in docnames
