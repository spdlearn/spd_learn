# Copyright (c) 2024-now SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause

r"""
.. _tutorial-ram:

Riemannian Associative Memory: Curvature, Emergent Modes, and Covariance Recall
===============================================================================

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
hold up to :math:`2^N - 1` memories: the :math:`N` stored ones plus
:math:`2^N - N - 1` emergent Fréchet means.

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
   :description: Work through Balasubramanian and Shi's ICLR 2027 Intrinsic Associative Memory on Riemannian Manifolds paper in PyTorch with SPD Learn: Ricci stability thresholds, one-step mean-shift recall, 2^N-1 SPD subset modes, and retrieval of synthetic EEG-like covariances.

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

   \begin{aligned}
   E_{\mathrm{geo}}(x) &= -\frac{1}{\beta}\log\!\left[
     \epsilon + \sum_{i=1}^N \bigl(1 - \beta q_i(x)\bigr)_+
   \right], \\
   E_{\mathrm{vc}}(x) &= -\frac{1}{\beta}\log\!\left[
     \epsilon + \sum_{i=1}^N a_i(x)\bigl(1 - \beta q_i(x)\bigr)_+
   \right] .
   \end{aligned}

Near any isolated pattern :math:`\xi_i` (:math:`d(\xi_i, \xi_j) > h` for all
:math:`j \ne i`, with :math:`h` below the injectivity radius), normal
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
  :math:`\beta < \beta^\star = (m - 1)/3` (on :math:`\mathbb{S}^{63}`,
  :math:`\beta^\star = 62/3 \approx 20.67`), :math:`\xi_i` flips from a local
  minimum into a local *maximum*, pushing trajectories onto an off-center
  shell! The complete shell is a single-kernel result (Appendix I): if another
  support reaches it, only the local maximum at :math:`\xi_i` is guaranteed.
  At :math:`\beta = \beta^\star` the Hessian vanishes: the center is
  degenerate, so it does not count as a memory either, but it is not erased.
- **Negative curvature on the SPD cone reinforces memories.** On
  :math:`(\mathcal{S}_{++}^d, \mathrm{AIRM})`, sectional and Ricci curvatures
  are nonpositive. Let :math:`(\lambda_1, \dots, \lambda_d)` be the eigenvalues
  of the whitened tangent :math:`P^{-1/2} V P^{-1/2}`. Then
  :math:`\theta_P(\operatorname{Exp}_P V) = \prod_{j < k} \frac{\sinh(|\lambda_j - \lambda_k|/2)}{|\lambda_j - \lambda_k|/2} \ge 1`
  (a factor is :math:`1` when two eigenvalues coincide), so
  :math:`a_i(X) \le 1` and the memory stays stable at every bandwidth
  :math:`\beta > 0`. The well gets strictly steeper in every direction except
  the scaling direction :math:`V \propto P`, which is flat. This product
  formula is a standard one that we add here; the paper only uses the sign of
  the Ricci curvature.
"""

# sphinx_gallery_thumbnail_number = 1

import matplotlib.pyplot as plt
import numpy as np
import ram_tutorial_utils as figures
import torch

from gevd_tutorial_utils import enable_style

import spd_learn.functional as spd


enable_style()
torch.set_default_dtype(torch.float64)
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
    ray_eigenvalues = np.linspace(-1.0, 1.0, d_spd)
    ray_eigenvalues = ray_eigenvalues / np.linalg.norm(ray_eigenvalues)
    j, k = np.triu_indices(d_spd, 1)
    half_gaps = np.outer(r, ray_eigenvalues[k] - ray_eigenvalues[j]) / 2.0
    log_volume_density = np.log(np.sinh(half_gaps) / half_gaps).sum(axis=1)
    de_spd = -np.log(EPS + np.exp(-log_volume_density) * ker) / beta_val - e0
    return u, de_geo, de_sph, de_spd


profiles = radial_shifts(10.0)
u, energy_shift_geo, energy_shift_sphere, energy_shift_spd = profiles
u_shell = u[np.argmin(energy_shift_sphere)]
# Theorem 2 below β*: the S^63 minimum leaves the center, SPD(128) keeps it
assert u_shell > u[0] and np.argmin(energy_shift_spd) == 0
assert np.all(energy_shift_spd >= energy_shift_geo)
print(
    f"β = 10 (< β* = 20.67): S⁶³ E_vc min shifts to r = {u_shell:.2f}h\n"
    f"  SPD(128) min stays at r = 0.00h"
)
figures.plot_curvature_profiles(*profiles, u_shell)
plt.show()

######################################################################
# **Figure 1.** At :math:`\beta = 10 < \beta^\star = 62/3`, positive Ricci
# curvature on :math:`\mathbb{S}^{63}` (:math:`\operatorname{Ric} = +62`) turns
# the stored memory center (:math:`r = 0`) into a local maximum of
# :math:`E_{\mathrm{vc}}` (orange) with an off-center erasure shell at
# :math:`r = 0.72h`. On :math:`\mathrm{SPD}(128)` (blue), along a unit traceless
# direction where :math:`\operatorname{Ric} = -32`, negative curvature visibly
# steepens the basin above :math:`E_{\mathrm{geo}}` (dashed grey). We use
# :math:`\epsilon = 0.01`, while the paper's own Figure 1 shows only the sphere
# with :math:`\epsilon = 1`; :math:`\epsilon` rescales the energies but moves
# neither the threshold nor the shell.
#
# .. raw:: html
#
#    <details class="sd-sphinx-override sd-dropdown sd-card sd-mb-3">
#    <summary class="sd-summary-title sd-card-header">Python for the interactive Ricci-threshold slider</summary>

slider_frames = []
B_STAR = 62.0 / 3.0
for b_val in np.sort(np.append(np.linspace(6.0, 30.0, 17), B_STAR)):
    bf = float(b_val)
    ug, d_g, d_s, d_p = radial_shifts(bf)
    idx_m = int(np.argmin(d_s))
    su = 0.0 if idx_m == 0 else float(ug[idx_m])
    hess_c = (1.0 - B_STAR / bf) / (1.0 + EPS)
    if bf == B_STAR:
        st = "Degenerate (Hess = 0)"
    else:
        st = "Erased (shell)" if bf < B_STAR else "Stable minimum"
    assert (su > 0.0) == (bf < B_STAR)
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
#    \begin{aligned}
#    A(\mathbf{X}) &= \bigl\{i : \delta_{\mathrm{AI}}(\mathbf{X}, \boldsymbol{\Xi}_i) < h\bigr\}, \\
#    \mathbf{V}(\mathbf{X}) &= \frac{1}{|A(\mathbf{X})|}
#      \sum_{i \in A(\mathbf{X})} \operatorname{Log}_{\mathbf{X}}(\boldsymbol{\Xi}_i), \\
#    T_t(\mathbf{X}) &= \operatorname{Exp}_{\mathbf{X}}\bigl(t\,\mathbf{V}(\mathbf{X})\bigr) .
#    \end{aligned}
#
# Three memory properties follow from that 3-operation rule:
#
# 1. **Exact one-step singleton recall (Theorem 1).** Whenever only one memory
#    falls inside radius :math:`h` (:math:`A(\mathbf{X}) = \{i\}`), a full step
#    :math:`t = 1` lands *exactly* on the target in a single iteration:
#    :math:`T_1(\mathbf{X}) = \operatorname{Exp}_{\mathbf{X}}(\operatorname{Log}_{\mathbf{X}}\boldsymbol{\Xi}_i) = \boldsymbol{\Xi}_i`.
# 2. **Emergent subset memories (Theorems 3–4).** When :math:`|A(\mathbf{X})| \ge 2`,
#    fixed points satisfy the Karcher/Fréchet balance equation
#    :math:`\sum_{i \in A} \operatorname{Log}_{\mathbf{X}}(\boldsymbol{\Xi}_i) = \mathbf{0}`
#    (Eq. 18, for :math:`E_{\mathrm{geo}}`; :math:`E_{\mathrm{vc}}` adds a
#    volume force, Eq. 19). Under the local convexity conditions of Section 4.1
#    (strongly convex supports, uniformly convex :math:`q_i`, and, for
#    :math:`E_{\mathrm{vc}}`, strongly concave corrected kernels), each subset
#    :math:`A` gives at most one memory, and only if exactly the patterns in
#    :math:`A` are active there. Mapping the :math:`N` vertices of a regular
#    simplex with edge :math:`\sqrt{2}h`, centered at the origin of
#    :math:`T_{\mathbf{I}}\mathcal{S}_{++}^d`, via
#    :func:`~spd_learn.functional.exp_map_airm` realizes **all**
#    :math:`2^N - 1` nonempty subset memories simultaneously (:math:`N` stored
#    originals plus :math:`2^N - N - 1` novel emergent modes!). This needs
#    :math:`2 \le N \le m + 1` on an :math:`m`-dimensional manifold and
#    :math:`h \le c_\tau / \sqrt{N}`, where novel means at least
#    :math:`\tau h` away from every original, :math:`0 < \tau < 1/\sqrt{2}`.
#    By contrast, take independent patterns from a continuous density on a fixed
#    *compact* manifold (so not directly the SPD cone), with :math:`h \to 0` at
#    the all-pattern storage threshold
#    :math:`N^2 q_h \to 2\lambda \in (0, \infty)` (:math:`q_h` is the
#    probability that two patterns are closer than :math:`h`). Given that every
#    original is retained, the number of novel modes converges in distribution
#    to :math:`\operatorname{Poisson}\bigl((2^m - 1)\lambda\bigr)` for
#    :math:`0 < \tau \le 1/2` (Eq. 22)—it stays bounded in probability even as
#    :math:`N \to \infty`.
# 3. **Intrinsic vs. ambient centers under asymmetric noise (after Appendix B.4).**
#    When stored trials sit asymmetrically along a geodesic
#    (:math:`16` trials at :math:`+a\mathbf{V}` and :math:`10` trials at
#    :math:`-1.6a\mathbf{V}`, so :math:`16a - 16a = 0`), the intrinsic mean is
#    the center by construction, while the ambient Euclidean average moves away
#    from it as :math:`a` grows. The paper runs this on :math:`\mathbb{S}^2` and
#    :math:`\mathrm{SO}(3)` with tangent jitter; we adapt it to
#    :math:`\mathrm{SPD}(3)` without jitter, so exact recovery is expected here.
#
# The helper below repeats Algorithm 1 with a fixed step. The paper proves local
# convergence near a memory for small enough steps, not convergence from any
# start, so we check the balance equation at each mode we report.


def mean_shift_spd(X, bank, h_rad, step=1.0, n_iter=30):
    """Iterate flat-weight AIRM Riemannian mean shift (Algorithm 1)."""
    cur = X.clone()
    for _ in range(n_iter):
        d = spd.airm_distance(cur.unsqueeze(0).expand_as(bank), bank)
        act = d < h_rad
        if not bool(act.any()):
            break
        k_act = int(act.sum())
        v = spd.log_map_airm(cur.expand(k_act, -1, -1), bank[act]).mean(0)
        prev, cur = cur, spd.exp_map_airm(cur, step * v)
        # AIRM step length: unlike ||v||_F, it ignores the units of X
        if float(spd.airm_distance(prev, cur)) < 1e-12:
            break
    return cur


# Construct a 3-pattern simplex on SPD(2) realizing all 2^3 - 1 = 7 modes.
# The proof of Theorem 4 uses radius sqrt(2/3) h = 0.82 h; 0.72 h also works.
I2 = torch.eye(2)
U1 = torch.tensor([[1.0, 0.0], [0.0, -1.0]]) / np.sqrt(2.0)
U2 = torch.tensor([[0.0, 1.0], [1.0, 0.0]]) / np.sqrt(2.0)
SUPPORT_RADIUS = 0.50  # h
SIMPLEX_RADIUS = 0.72 * SUPPORT_RADIUS
angs = (0.0, 2.0 * np.pi / 3.0, 4.0 * np.pi / 3.0)
v_sim = [SIMPLEX_RADIUS * (np.cos(a) * U1 + np.sin(a) * U2) for a in angs]
bank_s = torch.stack([spd.exp_map_airm(I2, v) for v in v_sim])

# Check exact 1-step singleton recall
q_one = spd.exp_map_airm(bank_s[0], 0.18 * SUPPORT_RADIUS * U1)
err_1step = spd.airm_distance(
    mean_shift_spd(q_one, bank_s, SUPPORT_RADIUS, n_iter=1), bank_s[0]
).item()
# The same recall holds after a change of units (µV² to V²)
err_units = spd.airm_distance(
    mean_shift_spd(1e-12 * q_one, 1e-12 * bank_s, SUPPORT_RADIUS, n_iter=1),
    1e-12 * bank_s[0],
).item()
assert max(err_1step, err_units) < 1e-12

######################################################################
# .. raw:: html
#
#    <details class="sd-sphinx-override sd-dropdown sd-card sd-mb-3">
#    <summary class="sd-summary-title sd-card-header">Python for enumerating all 7 subset modes and asymmetric SPD(3) denoising</summary>


def chart_xy(mat):
    log_m = spd.log_map_airm(I2, mat)
    return np.array([(log_m * U1).sum().item(), (log_m * U2).sum().item()])


modes_xy = [[], [], []]  # Grouped by the number of active patterns
for mask in range(1, 8):
    idx = [k for k in range(3) if (mask >> k) & 1]
    start = spd.mean_logeuclid(bank_s[idx])
    mode = mean_shift_spd(start, bank_s, SUPPORT_RADIUS)
    active = spd.airm_distance(mode, bank_s) < SUPPORT_RADIUS
    assert active.nonzero().flatten().tolist() == idx
    # Balance equation: one more full step must not move the mode
    nxt = mean_shift_spd(mode, bank_s, SUPPORT_RADIUS, n_iter=1)
    assert spd.airm_distance(mode, nxt).item() < 1e-10
    modes_xy[len(idx) - 1].append(chart_xy(mode))
orig_xy, pair_xy, (tri_xy,) = map(np.array, modes_xy)

# Trace 18 blind queries (9 angles, 2 radii) in the tangent plane
# to show attraction basins
paths = []
for ang_q in np.linspace(0.15, 2.0 * np.pi - 0.25, 9):
    direction = np.cos(ang_q) * U1 + np.sin(ang_q) * U2
    for rad_q in (0.20, 0.52):
        X = spd.exp_map_airm(I2, rad_q * SUPPORT_RADIUS * direction)
        pts = [chart_xy(X)]
        for _ in range(10):
            X = mean_shift_spd(X, bank_s, SUPPORT_RADIUS, step=0.65, n_iter=1)
            pts.append(chart_xy(X))
        paths.append(np.array(pts))

# Asymmetric Fréchet center recovery on SPD(3): 16(+a V) + 10(-1.6a V) = 0
I3 = torch.eye(3)
v_c = torch.tensor([0.6, -0.3, 0.2, 0.4, -0.25, -0.5])
C_true = spd.exp_map_airm(I3, spd.vec_to_sym(v_c))
v_d = torch.tensor([0.7, 0.3, -0.2, -0.5, 0.2, -0.2])
unit_tangent = spd.vec_to_sym(v_d / v_d.norm())
V_dir = spd.parallel_transport_airm(unit_tangent, I3, C_true)

spreads = [0.2, 0.5, 0.8, 1.1]
err_ai, err_eu = [], []
for a_sp in spreads:
    offs = [a_sp] * 16 + [-1.6 * a_sp] * 10
    b_asym = torch.stack([spd.exp_map_airm(C_true, o * V_dir) for o in offs])
    q_pt = spd.exp_map_airm(C_true, 0.12 * V_dir)
    recovered_center = mean_shift_spd(q_pt, b_asym, 2.6 * a_sp + 0.3)
    euclidean_center = spd.mean_euclid(b_asym)
    err_ai.append(spd.airm_distance(C_true, recovered_center).item())
    err_eu.append(spd.airm_distance(C_true, euclidean_center).item())
assert max(err_ai) < 1e-12

######################################################################
# .. raw:: html
#
#    </details>

print(f"Singleton 1-step AIRM error: {err_1step:.2e} | 7 / 7 modes verified")
print(
    f"Asymmetric spread a = 1.1 center error:\n"
    f"  AIRM = {err_ai[-1]:.2e} vs. Ambient Euclidean = {err_eu[-1]:.3f}"
)
figures.plot_emergence_and_denoising(
    orig_xy, pair_xy, tri_xy, paths, SUPPORT_RADIUS, spreads, err_ai, err_eu
)
plt.show()

######################################################################
# **Figure 2.** **A.** Placing :math:`N = 3` SPD matrices at radius
# :math:`0.72h` around :math:`\mathbf{I}_2` keeps all 3 originals isolated
# (blue stars) while their pairwise and triple support intersections create 3
# pairwise geodesic-midpoint memories (orange circles) and 1 triple Karcher
# memory (green square), totaling :math:`2^3 - 1 = 7` attractors, 4 of them new.
# **B.** Under balanced asymmetric tangent offsets
# (:math:`16(+a\mathbf{V}) + 10(-1.6a\mathbf{V}) = \mathbf{0}`), intrinsic AIRM
# mean shift returns the Fréchet center up to round-off (below
# :math:`10^{-12}`), while the ambient Euclidean average sits ``0.570`` away at
# :math:`a = 1.1`. The center is *defined* as the intrinsic mean, so this panel
# shows how far apart the two means are; it does not show that one of them
# resists noise better. With jitter and held-out queries, the paper reports
# median errors at :math:`a = 0.9` of 0.010 (:math:`E_{\mathrm{geo}}`) against
# 0.229 (projected Euclidean) on :math:`\mathbb{S}^2`, and 0.0067 against 0.230
# on :math:`\mathrm{SO}(3)`.
#
# 3. Synthetic covariance-state storage and retrieval (after Appendix F)
# ----------------------------------------------------------------------
#
# In Appendix F, Balasubramanian and Shi test content-addressable storage on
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
# Let us run this calibration on **synthetic Gaussian signals, not on EEG**:
# :math:`N = 48` trials of :math:`d = 8` channels with 30 independent samples
# per second. All trials share a background covariance with a 50:1 eigenvalue
# spectrum, and each one adds a small random deviation. Our queries are the
# first 1 s, 2 s, or 3 s of each trial, while the paper uses 96 stored trials
# and four windows per duration for 32 fixed targets. We compare **Intrinsic
# AIRM** against **Native Log-Euclidean** and **Native Frobenius** support
# balls, each with its own calibrated radius, across query duration and common
# channel reparameterizations
# :math:`\mathbf{C} \mapsto \mathbf{A}\mathbf{C}\mathbf{A}^\top` with
# :math:`|\det \mathbf{A}| = 1` and condition number
# :math:`\kappa(\mathbf{A}) \in [1, 100]`. Everything is repeated over the ten
# seeds 0–9, fixed in advance.
#
# .. raw:: html
#
#    <details class="sd-sphinx-override sd-dropdown sd-card sd-mb-3">
#    <summary class="sd-summary-title sd-card-header">Python for synthetic partial-window and channel-mixing retrieval</summary>

N_TR, D_CH, T_FULL = 48, 8, 120


def shrink_unit_det(signals):
    cov = spd.sample_covariance(signals)
    cov = spd.shrinkage_covariance(cov, 0.05, D_CH)
    return cov / torch.linalg.det(cov)[:, None, None] ** (1.0 / D_CH)


def simulate_trials(rng, spectrum):
    """Draw Gaussian trials around a background with a given λmax / λmin."""
    Qb, _ = np.linalg.qr(rng.standard_normal((D_CH, D_CH)))
    L_bg = Qb @ np.diag(np.sqrt(np.geomspace(spectrum, 1.0, D_CH)))
    raw_trials = []
    for _ in range(N_TR):
        U = torch.tensor(rng.standard_normal((D_CH, D_CH)))
        deviation = spd.matrix_exp.apply(spd.ensure_sym(0.096 * U)).numpy()
        noise = rng.standard_normal((D_CH, T_FULL))
        raw_trials.append(L_bg @ deviation @ noise)
    return torch.tensor(np.stack(raw_trials))


def singleton_recall(bank, queries, distance, keep=0.95):
    """Return the share of queries that activate only their own trial."""
    bank_distances = distance(bank[:, None], bank).fill_diagonal_(torch.inf)
    nearest = bank_distances.min(1).values
    # Largest radius that leaves at least ceil(keep * N) memories isolated
    n_keep = int(np.ceil(keep * len(bank)))
    calibrated_radius = nearest.sort().values[-n_keep] * (1.0 - 1e-9)
    assert (nearest > calibrated_radius).sum() >= n_keep
    active = distance(queries[:, None], bank) < calibrated_radius
    hits = active.diagonal() & (active.sum(1) == 1)
    return hits.sum().item() / len(bank)


metrics = {
    "ai": spd.airm_distance,
    "le": spd.log_euclidean_distance,
    "eu": spd.distance_euclid,
}
durations = [1.0, 2.0, 3.0]
kappas = [1.0, 5.0, 25.0, 100.0]


def recall_curves(seed, spectrum=50.0):
    """Recall per metric against query duration, then against κ(A) at 2 s."""
    rng = np.random.default_rng(seed)
    raw_trials = simulate_trials(rng, spectrum)
    bank_eeg = shrink_unit_det(raw_trials)
    recall_by_duration = {key: [] for key in metrics}
    for sec in durations:
        n_sub = int(T_FULL * (sec / 4.0))
        qs = shrink_unit_det(raw_trials[..., :n_sub])
        for key, fn in metrics.items():
            recall_by_duration[key].append(singleton_recall(bank_eeg, qs, fn))

    qs_2s = shrink_unit_det(raw_trials[..., : T_FULL // 2])
    Qo, _ = np.linalg.qr(rng.standard_normal((D_CH, D_CH)))
    recall_by_condition_number = {key: [] for key in metrics}
    for kap in kappas:
        half_log = 0.5 * np.log10(kap)
        sv = torch.logspace(-half_log, half_log, D_CH)
        A_ch = torch.diag(sv) @ torch.tensor(Qo)
        b_tr, q_tr = A_ch @ bank_eeg @ A_ch.mT, A_ch @ qs_2s @ A_ch.mT
        for key, fn in metrics.items():
            recall = singleton_recall(b_tr, q_tr, fn)
            recall_by_condition_number[key].append(recall)
    # Affine invariance of AIRM is an identity, so recall cannot change
    assert len(set(recall_by_condition_number["ai"])) == 1
    return recall_by_duration, recall_by_condition_number


def stack_seeds(curves):
    return {key: np.array([c[key] for c in curves]) for key in metrics}


SEEDS = range(10)
runs = [recall_curves(seed) for seed in SEEDS]
recall_by_duration, recall_by_condition_number = map(stack_seeds, zip(*runs))
# Same seeds with a much more anisotropic background (2500:1)
aniso = [recall_curves(seed, spectrum=2500.0)[0] for seed in SEEDS]
recall_anisotropic = stack_seeds(aniso)

######################################################################
# .. raw:: html
#
#    </details>


def print_recall(title, recall):
    for key, label in (("ai", "AIRM"), ("le", "LE"), ("eu", "Frob")):
        means = " / ".join(f"{mean:.3f}" for mean in recall[key].mean(0))
        print(f"{title}, {label:<4}: {means}")


print_recall("  50:1 spectrum, 1 / 2 / 3 s recall", recall_by_duration)
print_recall("2500:1 spectrum, 1 / 2 / 3 s recall", recall_anisotropic)
gap = recall_by_duration["ai"][:, 1] - recall_by_duration["le"][:, 1]
print(
    f"AIRM - LE at 2 s: mean {gap.mean():+.3f}, "
    f"range {gap.min():+.3f} to {gap.max():+.3f} over {len(gap)} seeds"
)
print_recall("κ = 1/5/25/100, recall at 2 s", recall_by_condition_number)
figures.plot_eeg_retrieval(
    durations, recall_by_duration, kappas, recall_by_condition_number
)
plt.show()

######################################################################
# **Figure 3.** Synthetic signals; lines are means over seeds 0–9 and bands
# span the lowest and highest seed. **A.** Longer observation windows reduce
# the sampling scatter around each stored trial. At 2 s, **Intrinsic AIRM** and
# **Native Log-Euclidean** both reach a mean recall of 0.988, so this toy
# problem shows *no advantage* of AIRM over Log-Euclidean; Frobenius reaches
# 0.729. **B.** A common sensor mixing
# :math:`\mathbf{C} \mapsto \mathbf{A}\mathbf{C}\mathbf{A}^\top` leaves AIRM
# recall unchanged, because the distance itself is affine invariant.
# Log-Euclidean moves only from 0.988 at :math:`\kappa = 1` to 0.969 at
# :math:`\kappa = 100`, while Frobenius falls from 0.729 to 0.098.
#
# The size of the Frobenius gap depends on how anisotropic we make the
# background. With a 2500:1 spectrum instead of 50:1, mean recall at 2 s is
# 0.971 (AIRM), 0.915 (Log-Euclidean), and 0.296 (Frobenius). Read these numbers
# as properties of the simulation, not as estimates for real EEG.
#
# 4. What the authors measured on BCI Competition IV-2a and WordNet
# -----------------------------------------------------------------
#
# Across their full-scale benchmarks—**BCI Competition IV-2a** (:math:`9`
# subjects, :math:`22` EEG channels on unit-determinant :math:`\mathrm{SPD}(22)`,
# :math:`96`-trial memory banks at 95% retention, Appendix F), **scale-varied
# SPD(3) cluster denoising** (Appendix B.3), and the **82,115-synset WordNet
# 3.0 noun hierarchy** in 10D hyperbolic space (Table 1)—Balasubramanian and
# Shi report the numbers below. The EEG rows give the fraction of queries whose
# target is the only active memory. The WordNet row gives recovery in banks of
# 16 memories drawn from 128 held-out leaves, when the query keeps 25%, 50%, or
# 75% of the ancestor relations. Its radius retains at least 80% of the
# originals, and a success needs a retained target and an end point within
# :math:`0.05h` of it.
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
#    * - WordNet hyperbolic, 16-memory banks
#      - 25% / 50% / 75% evidence
#      - 0.339 / 0.560 / 0.717
#      - —
#      - 0.419 / 0.617 / 0.757 (:math:`E_{\mathrm{vc}}`);
#        0.316 / 0.524 / 0.686 (:math:`E_{\mathrm{geo}}`)
#
# On real EEG the paper's gain over Log-Euclidean at 2 s is thus 0.025. Its
# radius-free affine-invariant nearest neighbor finds the right trial more often
# (0.941) than the singleton basin does (0.683), and the authors make no BCI
# decoding claim. On WordNet only the volume-corrected energy beats the ambient
# baseline; :math:`E_{\mathrm{geo}}` stays below it.
#
# Three theoretical insights complete the picture:
#
# - **Birthday-paradox vs. typical capacity (Section 3).** If :math:`q_h` is the
#   probability that two random patterns collide within distance :math:`h`,
#   retaining *every* stored pattern scales as :math:`N \asymp q_h^{-1/2}`,
#   whereas retaining a *typical* pattern scales quadratically larger as
#   :math:`N_{\mathrm{typ}} \asymp q_h^{-1}` (doubling the dimension exponent for
#   uniform patterns on spheres at fixed :math:`0 < h < \pi/2`). This holds for
#   independent patterns as :math:`q_h \to 0` with comparable ball
#   probabilities, when retention means that no two patterns are within
#   :math:`h` (Eq. 11). For :math:`E_{\mathrm{vc}}` on the sphere, capacity is zero
#   when :math:`\beta \le (m - 1)/3`.
# - **Storage vs. KDE consistency are incompatible (Corollary Q.1).** For
#   independent samples from a :math:`C^4` density on a fixed compact manifold
#   (so not directly the SPD cone), as :math:`N \to \infty` and
#   :math:`h \to 0`, retaining all patterns with probability tending to one
#   requires :math:`N^2 h^m \to 0`, whereas
#   mean-integrated-square-error KDE consistency requires :math:`N h^m \to \infty`—so
#   an associative memory and a consistent density estimator operate in disjoint
#   bandwidth regimes.
# - **Looped geometric attention.** Algorithm 1 is a sparse radius-gated
#   Riemannian attention step with query-adaptive step size. The authors leave
#   learnable, transformer-like layers built from it as future work.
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
