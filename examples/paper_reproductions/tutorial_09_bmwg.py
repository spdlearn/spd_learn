# Copyright (c) 2024-now SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause

r"""
.. _tutorial-bmwg:

BMWG: Bayesian Matrix-Weighted Graphs on the SPD Cone
=====================================================

Suppose two weather stations record temperature and humidity. We
standardize both measurements. In winter, the stations usually agree
on temperature, but their humidity readings can differ. In summer,
the stations tend to agree on the sum of the two standardized readings.
For example, one station may be warmer and drier than the other.

How would we represent this change on a graph? A single weight tells us
how strongly two stations are coupled, but gives us no way to specify
which combination of measurements they agree on.

In Bayesian Matrix-Weighted Graphs (BMWG), :cite:t:`dey2027bmwg` assigns a
symmetric positive definite (SPD) matrix to each edge. We use a four-node
example to compare two changes to the same edge. We first specify the
weights and compute the penalties directly. We then simulate observations
and estimate the weights to see whether we can identify the changed edge.

.. card::
   :class-card: sd-border-1 sd-shadow-sm sd-mb-4

   **Fifteenth International Conference on Learning Representations** (ICLR 2027)

   **Papri Dey** :sup:`1`

   | :sup:`1` Baskin School of Engineering, Department of Applied Mathematics, University of California, Santa Cruz

   `OpenReview (RhBMJ6DiHi) <https://openreview.net/forum?id=RhBMJ6DiHi>`__ ·
   `Preprint (arXiv 2609.08055) <https://arxiv.org/abs/2609.08055>`__ ·
   `Author's repository (MIT) <https://github.com/papridey/bayesian-matrix-weighted-graphs>`__ ·
   :func:`~spd_learn.functional.airm_distance` ·
   :func:`~spd_learn.functional.exp_map_airm` ·
   :func:`~spd_learn.functional.vec_to_sym`

.. meta::
   :description: Learn how Bayesian matrix-weighted graphs model multivariate relationships. Use SPD Learn and PyTorch to compare edge weights and sample their posterior with ConeMALA.

.. dropdown:: Run the walkthrough on your computer

   Run the downloaded notebook from the first cell in a fresh kernel. The
   first cell installs the matching version of SPD Learn and loads the
   plotting helpers. The example runs on CPU.

   From a local checkout, install the dependencies with
   ``python -m pip install -e . matplotlib scipy``. If you download the
   script separately, save
   :download:`bmwg_tutorial_utils.py <../../../../../examples/paper_reproductions/bmwg_tutorial_utils.py>`
   and :download:`gevd_tutorial_utils.py <../../../../../examples/paper_reproductions/gevd_tutorial_utils.py>`
   alongside the script.

1. What does a matrix on an edge penalize?
------------------------------------------

Each of the :math:`m` nodes records a vector :math:`x_i\in\mathbb{R}^d`.
We stack these vectors in node order to form :math:`x\in\mathbb{R}^{md}`.
For an edge :math:`e=(i,j)`, we want to compare the two endpoints.
The block incidence matrix :math:`B_e\in\mathbb{R}^{md\times d}` has
:math:`I_d` at node :math:`i`, :math:`-I_d` at node :math:`j` and zeros
elsewhere. Multiplying by its transpose gives :math:`B_e^\top x=x_i-x_j`.

We model :math:`x\sim\mathcal{N}(0,Q(W)^{-1})`. For edge weights
:math:`W_e\in\mathcal{S}_{++}^d` and :math:`\rho>0`, the precision matrix
and its quadratic form satisfy

.. math::

   Q(W) = \rho I_{md} + \sum_{e \in \mathcal{E}} B_e W_e B_e^\top,
   \qquad
   x^\top Q(W) x = \rho \|x\|_2^2
   + \sum_{(i,j) \in \mathcal{E}} (x_i - x_j)^\top W_{ij} (x_i - x_j).

For a scalar weight :math:`W_{ij}=w_{ij}I_d`, the edge contributes
:math:`w_{ij}\|x_i-x_j\|_2^2`. Two differences of equal length receive
the same penalty. With a full matrix, the penalty also depends on the
direction of the difference. In the weather example, this lets us assign
a larger penalty to a difference in temperature than to a difference in
humidity.

Each edge contributes a nonnegative term. For any :math:`x\ne 0`, the
ridge term :math:`\rho\|x\|_2^2` is strictly positive, so :math:`Q(W)`
is positive definite even if the graph is disconnected.

1.1 Building the graph
^^^^^^^^^^^^^^^^^^^^^^

We connect four nodes in a cycle and add the diagonal M0–M2. Each node
has two features. We keep the four cycle weights fixed at the identity
and vary the weight on M0–M2.
"""

# sphinx_gallery_thumbnail_number = 1

import bmwg_tutorial_utils as figures
import matplotlib.pyplot as plt
import numpy as np
import torch

from gevd_tutorial_utils import enable_style
from scipy.optimize import minimize

import spd_learn.functional as spd


enable_style()
dt = torch.float64
EDGES = ((0, 1), (1, 2), (2, 3), (3, 0), (0, 2))
LABELS = tuple(f"M{i}-M{j}" for i, j in EDGES)

M = 4  # Nodes
D = 2  # Features per node
E = len(EDGES)
changed_edge = EDGES.index((0, 2))
EYE = torch.eye(D, dtype=dt)

######################################################################
# 1.2 From scalar to matrix-weighted graphs
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
#
# Each row of ``incidence`` stores :math:`b_e^\top`, with a :math:`+1`
# at the first node and a :math:`-1` at the second. For M0–M2 this gives
# :math:`(1,0,-1,0)`. The Kronecker product :math:`B_e=b_e\otimes I_d`
# replaces each scalar with a scaled identity block. This lets us take
# the difference between the two nodes one feature at a time.

incidence = torch.zeros((E, M), dtype=dt)
for e, (i, j) in enumerate(EDGES):
    incidence[e, i] = 1.0
    incidence[e, j] = -1.0

# Stack one (M * D, D) block per edge.
B = torch.kron(incidence.unsqueeze(-1), EYE)
print(f"Incidence vectors: {incidence.shape}")
print(f"Block incidence matrices: {B.shape}")
print(f"Edge {LABELS[changed_edge]}:\n{B[changed_edge]}")

######################################################################
# 1.3 Two ways to change an edge
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
#
# We start with :math:`W^{(0)}=\operatorname{diag}(r,r^{-1})`. We can
# increase the penalty on feature 1 or rotate the weight by 45°. To compare
# the two changes under the affine-invariant Riemannian metric (AIRM),
# we fix the distance at :math:`D^*=1.5` and choose :math:`r` as follows.
#
# .. math::
#
#    \eta = D^*/\sqrt{2}, \qquad
#    \log r = \operatorname{arccosh}\sqrt{\cosh\eta}.
#
# Section 2 derives this choice from the two directional log-ratios.

D_STAR = 1.5
eta = D_STAR / np.sqrt(2.0)
log_r = np.arccosh(np.sqrt(np.cosh(eta)))
r = np.exp(log_r)
W0 = torch.diag(torch.tensor([r, 1.0 / r], dtype=dt))

# Scale the penalty on feature 1 alone.
W_scale = W0.clone()
W_scale[0, 0] *= np.exp(D_STAR)

# Rotate both principal directions while preserving their strengths.
theta = np.deg2rad(45)
cos_theta, sin_theta = np.cos(theta), np.sin(theta)
rotation = torch.tensor(
    [[cos_theta, -sin_theta], [sin_theta, cos_theta]],
    dtype=dt,
)
W_rot = rotation @ W0 @ rotation.mT

for name, weight in (("Scaling", W_scale), ("Rotation", W_rot)):
    distance = spd.airm_distance(W0, weight).item()
    trace_change = torch.trace(weight - W0).item()
    assert np.isclose(distance, D_STAR)
    print(f"{name:10s}  AIRM = {distance:.3f}  Δtrace = {trace_change:.3f}")

######################################################################
# To see what the rotation changes, we evaluate the penalty
# :math:`\delta^\top W\delta` for four differences :math:`\delta=x_0-x_2`.
# We normalize each difference to unit length so that only its direction
# varies.

directions = {
    "Feature 1": EYE[0],
    "Feature 2": EYE[1],
    "Sum": (EYE[0] + EYE[1]) / np.sqrt(2.0),
    "Difference": (EYE[0] - EYE[1]) / np.sqrt(2.0),
}

print(f"{'Direction':12s} {'Baseline':>10s} {'Rotated':>10s}")
for name, delta in directions.items():
    baseline = delta @ W0 @ delta
    rotated = delta @ W_rot @ delta
    print(f"{name:12s} {baseline:10.3f} {rotated:10.3f}")

######################################################################
# The largest penalty moves from feature 1 to the sum of the two features.
# Before rotation, a unit difference along the sum or the difference
# direction costs the same. After rotation, the penalties are 2.057 and
# 0.486, respectively.
#
# 1.4 Does a change of units matter?
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
#
# Suppose we apply the same invertible transformation :math:`x'_i=Ax_i`
# at every node. Substituting :math:`x_i=A^{-1}x'_i` in the edge penalty
# gives :math:`W'=A^{-\top}WA^{-1}`. We apply this transformation to both
# weights and compare their distances again.

A = torch.tensor([[2.0, 0.3], [0.0, 0.5]], dtype=dt)
A_inv = torch.linalg.inv(A)
W0_transformed = A_inv.mT @ W0 @ A_inv
W_rot_transformed = A_inv.mT @ W_rot @ A_inv

for name, baseline, rotated in (
    ("Original units", W0, W_rot),
    ("Changed units", W0_transformed, W_rot_transformed),
):
    airm = spd.airm_distance(baseline, rotated).item()
    frobenius = torch.linalg.matrix_norm(rotated - baseline).item()
    print(f"{name:16s}  AIRM = {airm:.6f}  Frobenius = {frobenius:.3f}")

######################################################################
# The Frobenius distance increases from 1.571 to 2.491. The AIRM distance
# remains 1.5 because :func:`~spd_learn.functional.airm_distance` is invariant
# under a common congruence transformation.
#
# 2. Which directions strengthened, and which weakened?
# -----------------------------------------------------
#
# Scaling and rotation both give a distance of 1.5. To distinguish them,
# we can compare the penalties along the same direction in both contexts.
# For a generalized eigenvector :math:`v_k`, the eigenvalue :math:`\lambda_k`
# is the ratio of the new penalty to the baseline penalty.
#
# We solve the generalized eigenvalue problem by Cholesky reduction
# (:cite:t:`congedo2026newlook`, :ref:`tutorial-gevd-loewner`). The log-ratios
# :math:`\eta_k` give the AIRM distance directly.
#
# .. math::
#
#    W_e^{(1)} v_k = \lambda_k W_e^{(0)} v_k, \qquad
#    \eta_k = \log \lambda_k, \qquad
#    \delta_{\mathrm{AI}}\bigl(W_e^{(0)}, W_e^{(1)}\bigr)
#    = \sqrt{\sum_{k=1}^d \eta_k^2} .
#
# We normalize the eigenvectors so that :math:`V^\top W_e^{(0)}V=I_d`.
# In this basis, :math:`V^\top W_e^{(1)}V=\operatorname{diag}(e^{\eta_k})`.
# A positive :math:`\eta_k` means the penalty increased along :math:`v_k`.
# A negative value means it decreased.
#
# For scaling, the log-ratios are 0 and 1.5. For rotation, one is negative
# and the other positive. They sum to zero because their sum is the change
# in log-determinant, and rotation preserves the determinant.


def gevd_modes(W_a, W_b):
    """Solve W_b v = lam W_a v via Cholesky reduction."""
    L = torch.linalg.cholesky(W_a)
    Li = torch.linalg.inv(L)
    lam, U = torch.linalg.eigh(spd.ensure_sym(Li @ W_b @ Li.mT))
    return lam, Li.mT @ U


lam_rot, V_rot = gevd_modes(W0, W_rot)
assert abs(float(W_rot.trace() - W0.trace())) < 1e-12
assert abs(float(lam_rot.log().norm()) - D_STAR) < 1e-13
figures.plot_contours(W0, W_scale, W_rot, lam_rot, V_rot.numpy())
plt.show()

######################################################################
# **Figure 1.** The dashed contour shows the baseline weight on M0–M2.
# Scaling stretches the contour along feature 1. Rotation preserves its
# shape and changes its orientation. We draw :math:`z^\top W_e^{-1}z=1`,
# so the longer axis corresponds to the larger penalty in Section 1.
# The arrows connect :math:`u_k=W^{(0)}v_k` on the baseline contour to
# :math:`\sqrt{\lambda_k}\,u_k` on the rotated contour.
#
# The slider interpolates between the two changes in the tangent space
# at the baseline. We rescale each step to keep the distance at 1.5.
# The percentage gives the weight of the rotation in this interpolation.
#
# .. raw:: html
#
#    <details class="sd-sphinx-override sd-dropdown sd-card sd-mb-3">
#    <summary class="sd-summary-title sd-card-header">Python for the fixed-distance slider frames</summary>

rt0, irt0 = spd.matrix_sqrt_inv.apply(W0)
S_sc = irt0 @ spd.log_map_airm(W0, W_scale) @ irt0
S_rt = irt0 @ spd.log_map_airm(W0, W_rot) @ irt0
slider_frames = []
for u in np.linspace(0.0, 1.0, 11):
    S_u = (1.0 - float(u)) * S_sc + float(u) * S_rt
    S_u = D_STAR * S_u / torch.linalg.matrix_norm(S_u)
    W_u = spd.exp_map_airm(W0, rt0 @ S_u @ rt0)
    lam_u, V_u = gevd_modes(W0, W_u)
    lbl = (
        "One-direction scale"
        if u == 0
        else ("Pure 45° rotation" if u == 1 else f"{int(u * 100)}% rotation")
    )
    U_u = (W0 @ V_u).numpy() * lam_u.sqrt().numpy()
    primal = [U_u[:, 0], U_u[:, 1]]
    slider_frames.append(
        dict(
            label=lbl,
            w0=W0.numpy(),
            w1=W_u.numpy(),
            primal=primal,
            eta=lam_u.log().numpy(),
            d_airm=spd.airm_distance(W0, W_u).item(),
            d_trace=float((W_u.trace() - W0.trace()).item()),
        )
    )

######################################################################
# .. raw:: html
#
#    </details>

figures.edge_shift_explorer(slider_frames)

######################################################################
# .. dropdown:: Choosing the baseline weight for a 45° rotation
#
#    Start from :math:`W^{(0)} = \operatorname{diag}(r, r^{-1})` with
#    :math:`r > 1`, so :math:`\det W^{(0)} = 1`. Rotating by :math:`45^\circ`
#    gives
#
#    .. math::
#
#       W_{\mathrm{rot}} = R(45^\circ)\, W^{(0)} R(45^\circ)^\top
#       = \frac{1}{2}\begin{bmatrix} r + r^{-1} & r - r^{-1} \\
#       r - r^{-1} & r + r^{-1} \end{bmatrix}.
#
#    Whitening by :math:`(W^{(0)})^{-1/2} = \operatorname{diag}(r^{-1/2}, r^{1/2})`
#    gives a symmetric matrix :math:`C` with unit determinant and diagonal
#    entries :math:`C_{11} = \frac{r + r^{-1}}{2r}` and
#    :math:`C_{22} = \frac{r + r^{-1}}{2r^{-1}}`, whose trace is
#
#    .. math::
#
#       \operatorname{tr}(C) = \frac{(r + r^{-1})^2}{2}
#       = \frac{r^2 + r^{-2}}{2} + 1 = 2\cosh^2(\log r).
#
#    Because :math:`\lambda_1 \lambda_2 = \det C = 1`, the generalized
#    eigenvalues take the reciprocal form :math:`\lambda_{1,2} = e^{\mp \eta}`
#    with :math:`2\cosh(\eta) = \operatorname{tr}(C) = 2\cosh^2(\log r)`, so
#    :math:`\cosh(\eta) = \cosh^2(\log r)` and
#    :math:`\delta_{\mathrm{AI}} = \sqrt{\eta^2 + \eta^2} = \sqrt{2}\,\eta`.
#    Setting :math:`\eta = D^*/\sqrt{2}` yields the closed-form aspect ratio
#    :math:`r = \exp\bigl(\operatorname{arccosh}\sqrt{\cosh(D^*/\sqrt{2})}\bigr) \approx 2.057`,
#    with exact GEVD modes
#    :math:`(\eta_1, \eta_2) = (-D^*/\sqrt{2}, +D^*/\sqrt{2}) \approx (-1.061, +1.061)`.
#
# 3. Sampling the edge weights with ConeMALA
# ------------------------------------------
#
# We now assume that we observe only the features at each node. To estimate
# the distance between two contexts, we fit BMWG separately to each dataset
# and use ConeMALA to sample the edge weights :cite:p:`dey2027bmwg`.
#
# 3.1 Constructing the posterior potential
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
#
# Consider :math:`n` observations of the four nodes. Since we assume zero
# mean, the sample covariance is
# :math:`S = n^{-1}\sum_{\ell=1}^n x^{(\ell)}(x^{(\ell)})^\top`.
# Even if we are only interested in M0–M2, the term :math:`\log\det Q(W)`
# in the Gaussian likelihood depends on all five edges. We use the
# incidence blocks from Section 1 to compute the precision matrix.

RHO = 0.5  # Diagonal ridge in the graph precision


def precision(W):
    """Return Q(W) for weights of shape (..., E, D, D)."""
    laplacian = torch.einsum("eab,...ebf,ecf->...ac", B, W, B)
    return spd.ensure_sym(laplacian) + RHO * torch.eye(M * D, dtype=dt)


######################################################################
# For each edge we use an independent Wishart prior with :math:`\nu=d+2`
# degrees of freedom and scale :math:`\Psi=I_d/\nu`. With this choice,
# :math:`\mathbb{E}[W_e]=I_d`.
#
# The coefficient of :math:`\log\det W_e` in the usual Wishart log-density
# is :math:`(\nu-d-1)/2`. ConeMALA uses the density with respect to the
# AIRM volume element :math:`(\det W_e)^{-(d+1)/2}\,dW_e`. Dividing the
# Wishart density by this volume factor adds :math:`(d+1)/2` to the
# coefficient. This gives the following negative log-posterior, up to an
# additive constant.
#
# .. math::
#
#    \Phi(W) =
#    \underbrace{\frac{n}{2}[\operatorname{tr}(SQ)-\log\det Q]}_{\text{data}}
#    + \underbrace{\frac{\nu}{2}\sum_e
#    [\operatorname{tr}(W_e)-\log\det W_e]}_{\text{prior}}.
#
# In ``phi``, ``nu_e`` multiplies the log-determinant and ``psi``
# multiplies the trace. Both default to :math:`\nu` here. We pass them
# separately because the MAP estimates in Section 4 use different
# coefficients.

NU = D + 2


def phi(W, S, n, nu_e=NU, psi=NU):
    """Return the potential with log-determinant and trace coefficients."""
    Q = precision(W)
    logdet_Q = torch.linalg.slogdet(Q).logabsdet
    data_term = n * ((S * Q).sum((-2, -1)) - logdet_Q)

    trace_W = torch.diagonal(W, dim1=-2, dim2=-1).sum((-2, -1))
    logdet_W = torch.linalg.slogdet(W).logabsdet.sum(-1)
    return 0.5 * (data_term + psi * trace_W - nu_e * logdet_W)


######################################################################
# 3.2 Generating a proposal on the SPD manifold
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
#
# A direct update of :math:`W_e` with additive Gaussian noise can produce
# an indefinite matrix. We compute the Langevin step in whitened tangent
# coordinates. For a step size :math:`h` and Euclidean gradient
# :math:`\nabla_{W_e}\Phi(W)`, the update in these coordinates is
#
# .. math::
#
#    T_e = -h W_e^{1/2}\nabla_{W_e}\Phi(W)W_e^{1/2} + \sqrt{2h}\,Z_e.
#
# In our example, :math:`Z_e` is a symmetric :math:`2\times 2` matrix.
# We draw three independent standard normal variables per edge.
# :func:`~spd_learn.functional.vec_to_sym` divides the off-diagonal
# coefficient by :math:`\sqrt{2}` since it appears twice in the matrix.
# The Frobenius norm of :math:`Z_e` then equals the Euclidean norm of
# the three coefficients.
#
# We then compute :math:`W'_e=W_e^{1/2}\exp(T_e)W_e^{1/2}`. Since
# :math:`T_e` is symmetric, its matrix exponential is positive definite.
# We use the eigenvalues of :math:`T_e` to check the reverse step.


def propose_weights(W, gradient, h, gen):
    sqrt_W, _ = spd.matrix_sqrt_inv.apply(W)
    drift = spd.ensure_sym(-h * (sqrt_W @ gradient @ sqrt_W))

    n_coeffs = spd.triangular_dimension(D)
    noise = torch.randn(*W.shape[:-2], n_coeffs, dtype=dt, generator=gen)
    tangent = drift + np.sqrt(2.0 * h) * spd.vec_to_sym(noise)

    exp_tangent, values, _, _ = spd.modeig_forward(tangent, torch.exp)
    proposal = spd.ensure_sym(sqrt_W @ exp_tangent @ sqrt_W)
    return proposal, tangent, drift, values


######################################################################
# 3.3 Metropolis–Hastings correction
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
#
# The proposal density :math:`q(W'\mid W)` depends on the gradient at
# :math:`W`. To evaluate :math:`q(W\mid W')` we also need the gradient at
# :math:`W'`. We accept or reject all five edge weights together, with
# acceptance probability
#
# .. math::
#
#    \alpha(W,W') = \min\left\{1,\exp[\Phi(W)-\Phi(W')]
#    \frac{q(W\mid W')}{q(W'\mid W)}\right\}.
#
# If we reject the proposal, the weights remain unchanged and we can
# reuse the gradient in the next iteration. The code accepts leading batch
# dimensions, so that we can advance many independent chains together.
#
# .. raw:: html
#
#    <details class="sd-sphinx-override sd-dropdown sd-card sd-mb-3">
#    <summary class="sd-summary-title sd-card-header">Implementation of a ConeMALA step</summary>


def potential_and_gradient(W, S, n):
    weights = W.detach().requires_grad_(True)
    potential = phi(weights, S, n)
    gradient = torch.autograd.grad(potential.sum(), weights)[0]
    return potential.detach(), spd.ensure_sym(gradient)


def conemala_step(W, potential, gradient, S, n, h, gen):
    """Propose all edge weights jointly and apply the acceptance test."""
    proposal, tangent, drift, values = propose_weights(W, gradient, h, gen)
    new_potential, new_gradient = potential_and_gradient(proposal, S, n)

    # Express the return move in the frame of the proposed weights.
    root, inv_root = spd.matrix_sqrt_inv.apply(proposal)
    relative = spd.ensure_sym(inv_root @ W @ inv_root)
    modeig = spd.modeig_forward(relative, torch.log)
    reverse_tangent, reverse_values = modeig[0], modeig[3]
    assert torch.allclose(values, -reverse_values.flip(-1), atol=1e-9)
    reverse_drift = spd.ensure_sym(-h * (root @ new_gradient @ root))

    # Gaussian noise has variance 2h in each tangent coordinate.
    axes = (-3, -2, -1)
    forward_error = (tangent - drift).square().sum(axes)
    reverse_error = (reverse_tangent - reverse_drift).square().sum(axes)
    log_ratio = (forward_error - reverse_error) / (4.0 * h)
    log_accept = potential - new_potential + log_ratio
    uniform = torch.rand(potential.shape, dtype=dt, generator=gen)
    accept = uniform.log() < log_accept
    keep = accept[..., None, None, None]
    return (
        torch.where(keep, proposal, W),
        torch.where(accept, new_potential, potential),
        torch.where(keep, new_gradient, gradient),
        accept,
    )


######################################################################
# .. raw:: html
#
#    </details>
#
# .. dropdown:: Why do the Jacobians cancel?
#
#    Mapping tangent proposals :math:`T_e \in \mathcal{S}^d` onto the SPD cone
#    via :math:`W_e' = W_e^{1/2}\exp(T_e)W_e^{1/2}` stretches AIRM volume by
#
#    .. math::
#
#       \log \bigl|\det d\operatorname{Exp}(T_e)\bigr|
#       = \sum_{1 \le i < j \le d}
#         \log \frac{\sinh\bigl((\xi_i - \xi_j)/2\bigr)}{(\xi_i - \xi_j)/2},
#
#    where :math:`\xi_i` are the eigenvalues of :math:`T_e`. To see why the
#    Jacobians cancel, consider the reverse whitened matrix:
#
#    .. math::
#
#       (W_e')^{-1/2} W_e (W_e')^{-1/2}
#       \sim W_e^{1/2} (W_e')^{-1} W_e^{1/2} = e^{-T_e}.
#
#    If the eigenvalues of :math:`T_e` are in ascending order, those of
#    the reverse tangent matrix are :math:`(-\xi_d,\ldots,-\xi_1)`.
#    This is the reason for ``flip(-1)`` in ``conemala_step``. Since
#    :math:`\sinh(x)/x` is even, the two Jacobians cancel in the ratio.
#
#    The same argument does not apply to the eigenvectors. In general,
#    :math:`T_e^{\mathrm{rev}}\ne -T_e`, so we still need to compute
#    :math:`T_e^{\mathrm{rev}}=\log((W_e')^{-1/2}W_e(W_e')^{-1/2})`
#    to evaluate the reverse Gaussian density.
#
# **Sampling from the prior.** We can check the implementation by setting
# :math:`n=0`. The likelihood term vanishes and we know the expected value
# of each weight matrix, :math:`\nu\Psi=I_2`. We run 32 chains, discard the
# first 200 iterations of each and average the diagonal entries over the
# chains, the five edges and the remaining 400 iterations.

S_zero = torch.zeros((M * D, M * D), dtype=dt)
gen0 = torch.Generator().manual_seed(9)
W_cur = EYE.repeat(32, E, 1, 1)
potential, gradient = potential_and_gradient(W_cur, S_zero, 0)
prior_draws = []
for step in range(600):
    W_cur, potential, gradient, _ = conemala_step(
        W_cur, potential, gradient, S_zero, 0, 0.12, gen0
    )
    if step >= 200:
        prior_draws.append(W_cur)

prior_stack = torch.stack(prior_draws)
min_eig = float(torch.linalg.eigvalsh(prior_stack).min())
mean_diag = float(prior_stack.mean((0, 1, 2)).diagonal().mean())
assert min_eig > 0.0 and abs(mean_diag - 1.0) < 0.05
print(f"Prior (n=0): min eig {min_eig:.3f}, mean diag {mean_diag:.3f}")

######################################################################
# In this run, the average diagonal entry is 1.002 and the smallest
# eigenvalue is positive. This checks one prior moment and positivity.
# We would need separate diagnostics to assess posterior convergence.
#
# 4. Separating structural rewiring from finite-sample noise
# ----------------------------------------------------------
#
# If we fit the model twice to independent samples from the same graph,
# the estimated weights will differ. How large is this difference compared
# with the effect we introduced on M0–M2?
#
# We use a smaller version of the controlled experiment in Section 5.1 of
# :cite:t:`dey2027bmwg`, with simulated observations. Each repetition has
# four datasets of 600 observations. The first two, :math:`C_0` and
# :math:`C'_0`, share the baseline weights. For the other two we change
# M0–M2 by scaling or rotating its weight as in Section 1. We repeat this
# ten times with seeds fixed in advance, plot the first repetition and
# report all ten.
#
# For each edge, the distances between draws from the two baseline fits
# give us a reference distribution :math:`D_{e,\mathrm{null}}`. We then
# compare :math:`C_0` with each modified graph. The score :math:`R_e` is
# the probability that the candidate distance exceeds the null distance.
#
# .. math::
#
#    R_e = \mathbb{P}\bigl(D_{e,\mathrm{cand}} > D_{e,\mathrm{null}}\bigr).
#
# We use the paper's cutoff of :math:`R_e\ge 0.95` for this simulation.
# It does not imply a 5% false positive rate.
#
# To assess how well we recover the change in the weight matrix, we
# compare the ConeMALA posterior mean with two point estimates.
#
# - **Lebesgue MAP.** We maximize the posterior density with respect to
#   :math:`dW` using L-BFGS-B in log-Cholesky coordinates. The coefficient
#   of :math:`\log\det W_e` in the log-prior is :math:`(\nu-d-1)/2`.
# - **Isotropic BMWG.** We restrict :math:`W_e=w_eI_d` and use a Gamma prior
#   with shape :math:`\nu/2` and scale :math:`2/\nu`, so the prior mean of
#   :math:`W_e` remains :math:`I_d`. For this example we optimize the
#   density in :math:`\log w_e` (intrinsic MAP). The paper estimates the
#   posterior mean of :math:`w_e` from MALA samples.
#
# .. raw:: html
#
#    <details class="sd-sphinx-override sd-dropdown sd-card sd-mb-3">
#    <summary class="sd-summary-title sd-card-header">Python for Lebesgue MAP, Isotropic BMWG, and the ConeMALA chains</summary>

W_BASE = EYE.repeat(E, 1, 1)
W_BASE[changed_edge] = W0


def fit_map(S, n, iso=False):
    ti, tj = torch.tril_indices(D, D)
    n_coeffs = spd.triangular_dimension(D)
    pars = (NU / D, NU / D) if iso else (NU - D - 1.0, NU)

    def to_W(x):
        if iso:
            return x.exp()[..., None] * EYE
        L = torch.zeros(E, D, D, dtype=dt)
        L[:, ti, tj] = x
        return spd.cholesky_exp.apply(L)

    def obj(x_np):
        x = torch.tensor(x_np, dtype=dt).reshape(E, -1).requires_grad_(True)
        v = phi(to_W(x), S, n, *pars)
        return v.item(), torch.autograd.grad(v, x)[0].reshape(-1).numpy()

    opts = {"ftol": 1e-13, "gtol": 1e-5}
    x0 = np.zeros(E if iso else E * n_coeffs)
    res = minimize(obj, x0, jac=True, method="L-BFGS-B", options=opts)
    assert float(np.max(np.abs(res.jac))) < 1e-3
    return to_W(torch.from_numpy(res.x).reshape(E, -1))


def run_chains(S, n, W_init, burn=1000, keep=15000, thin=30, h=0.0045):
    """Run four chains per dataset; return (draw, chain, dataset, E, D, D)."""
    gen = torch.Generator().manual_seed(0)
    # Different starting scales, so that split R-hat can reveal slow mixing.
    scales = torch.tensor([0.5, 0.8, 1.25, 2.0], dtype=dt)
    W = scales[:, None, None, None, None] * W_init
    potential, gradient = potential_and_gradient(W, S, n)
    draws, accepted = [], 0.0
    for t in range(burn + keep):
        state = (W, potential, gradient)
        W, potential, gradient, ok = conemala_step(*state, S, n, h, gen)
        if t >= burn:
            accepted += ok.double().mean().item() / keep
            if (t - burn + 1) % thin == 0:
                draws.append(W)
    return torch.stack(draws), accepted


def split_rhat(draws):
    """Split R-hat of every weight entry, from (draw, chain, ...) samples."""
    half = len(draws) // 2
    x = torch.cat((draws[:half], draws[half : 2 * half]), dim=1)
    within = x.var(0).mean(0)
    return ((half - 1) / half + x.mean(0).var(0) / within).sqrt()


def sim_cov(W, n, seed):
    Lq = np.linalg.cholesky(precision(W).numpy())
    z = np.random.default_rng(seed).standard_normal((M * D, n))
    y = np.linalg.solve(Lq.T, z).T
    return torch.from_numpy((y.T @ y) / n).to(dt)


N_OBS, N_REP = 600, 10
W_sp, W_rt = W_BASE.clone(), W_BASE.clone()
W_sp[changed_edge], W_rt[changed_edge] = W_scale, W_rot
contexts = (W_BASE, W_BASE, W_sp, W_rt)  # C0, C0', scaled, rotated
S_all = torch.stack(
    [
        sim_cov(W, N_OBS, 4 * rep + k)
        for rep in range(N_REP)
        for k, W in enumerate(contexts)
    ]
)
map_all = torch.stack([fit_map(S, N_OBS) for S in S_all])
iso_all = torch.stack([fit_map(S, N_OBS, True) for S in S_all])
draws, acceptance = run_chains(S_all, N_OBS, map_all)
rhat = split_rhat(draws).max().item()
# Pool the chains: (repetition, context, draw, edge, D, D).
chains = draws.flatten(0, 1).transpose(0, 1).unflatten(0, (N_REP, 4))
assert torch.linalg.eigvalsh(chains).min() > 0

######################################################################
# .. raw:: html
#
#    </details>

print(f"ConeMALA acceptance: {acceptance:.2f} | max split R-hat: {rhat:.3f}")

######################################################################
# We run four chains per dataset from different starting scales. Successive
# states are strongly correlated, so we keep every 30th of 15,000 iterations,
# or 500 draws per chain. Split :math:`\hat R` compares the variation between
# and within half-chains and approaches one when they agree. Its largest
# value here is 1.008. The paper uses the rank-normalized version with a
# limit of 1.05 and also requires an effective sample size of at least 400.
# To form 2,000 distances for each comparison, we sample with replacement
# from the pooled draws.


def draw_product_distances(chain_a, chain_b, rng, n_draws=2000):
    """Return one row per posterior pair and one column per edge."""
    ia = rng.choice(len(chain_a), n_draws)
    ib = rng.choice(len(chain_b), n_draws)
    return spd.airm_distance(chain_a[ia], chain_b[ib]).numpy()


######################################################################
# For each edge we independently resample the candidate and null distances.
# The fraction of comparisons in which the candidate distance is larger
# estimates :math:`R_e`. The dashed lines in Figure 2 show the 95th
# percentiles of the null distances for reference.


def separation_scores(candidate, null, rng):
    """Estimate the probability of exceeding the null distance per edge."""
    n_pairs = min(len(candidate), len(null))
    scores = []
    for dc, dn in zip(candidate.T, null.T, strict=True):
        candidate_sample = rng.choice(dc, n_pairs, replace=True)
        null_sample = rng.choice(dn, n_pairs, replace=True)
        scores.append(np.mean(candidate_sample > null_sample))
    return np.array(scores)


REGIMES = ("One-direction scale shift", "45° orientation rotation (Δtr = 0)")


def compare_contexts(chain, seed):
    """Return the null distances, and distances and scores per change."""
    null_rng, *rngs = np.random.default_rng(seed).spawn(3)
    null = draw_product_distances(chain[0], chain[1], null_rng)
    results = []
    for title, candidate, rng in zip(REGIMES, chain[2:], rngs, strict=True):
        distances = draw_product_distances(chain[0], candidate, rng)
        scores = separation_scores(distances, null, rng)
        results.append((title, distances, scores))
    return null, results


comparisons = [compare_contexts(c, rep) for rep, c in enumerate(chains)]
all_scores = np.array([[res[2] for res in c[1]] for c in comparisons])
unchanged = np.arange(E) != changed_edge
print(f"Score R on {LABELS[changed_edge]} in the {N_REP} repetitions")
for k, title in enumerate(REGIMES):
    score = all_scores[:, k, changed_edge]
    other = all_scores[:, k][:, unchanged]
    print(f"{title}:\n  " + " ".join(f"{v:.2f}" for v in score))
    hits, false_hits = np.sum(score >= 0.95), np.sum(other >= 0.95)
    print(
        f"  at or above 0.95: changed edge {hits}/{score.size}, "
        f"unchanged edges {false_hits}/{other.size}"
    )

figures.plot_localization(LABELS, *comparisons[0], D_STAR, changed_edge)
plt.show()

######################################################################
# **Figure 2.** The first repetition. Each point is the median distance
# between posterior draws. The bars span the 5th to 95th percentiles. The
# dashed lines mark the 95th percentile of each edge's null distribution.
# The four cycle edges have positive median distances even though their
# weights stayed fixed.
#
# M0–M2 reaches the cutoff in all ten repetitions of both changes. For each
# change, none of the 40 scores on unchanged edges does. This is a large
# change, :math:`D^*=1.5`. If we set ``D_STAR = 1.0``, the rule finds 7 of 10
# scalings and 8 of 10 rotations. The paper also detects smaller changes
# less often.
#
# These counts depend on the seeds. At :math:`D^*=1.0` several scores are
# close to the cutoff, and sampler seed 77 instead of 0 gives 6 scalings and
# 7 rotations for the same data. We also repeated the experiment after
# adding 40, 80 and 120 to the data seeds. At :math:`D^*=1.5` the rule then
# found 8 to 10 of the ten changes of each type. At :math:`D^*=1.0` it found
# 7 to 9 scalings and 3 to 9 rotations. No unchanged edge reached the cutoff.


def relative_errors(estimates):
    """Relative error of the change on M0-M2, (repetition, change)."""
    edge = estimates[:, :, changed_edge]
    delta = edge[:, 2:] - edge[:, :1]
    truth = torch.stack((W_scale, W_rot)) - W0
    norm = torch.linalg.matrix_norm
    return (norm(delta - truth) / norm(truth)).numpy()


estimates = {
    "ConeMALA": chains.mean(2),
    "Lebesgue MAP": map_all.unflatten(0, (N_REP, 4)),
    "Isotropic BMWG": iso_all.unflatten(0, (N_REP, 4)),
}
errs = {name: relative_errors(est) for name, est in estimates.items()}
methods_eta = [("Planted truth", *lam_rot.log().tolist())]
for name, est in estimates.items():
    lam, _ = gevd_modes(est[0, 0, changed_edge], est[0, 3, changed_edge])
    methods_eta.append((name, *lam.log().tolist()))

print("Relative error, mean ± SD over the repetitions")
for name, err in errs.items():
    (m1, m2), (s1, s2) = err.mean(0), err.std(0, ddof=1)
    row = f"scale {m1:.3f} ± {s1:.3f}   rotation {m2:.3f} ± {s2:.3f}"
    print(f"{name:14s}  {row}")
n1, n2 = np.sum(errs["ConeMALA"] < errs["Lebesgue MAP"], axis=0)
print(f"ConeMALA below MAP: scale {n1}/{N_REP}, rotation {n2}/{N_REP}")
figures.plot_recovery(methods_eta, errs)
plt.show()

######################################################################
# **Figure 3.** On the left, the two grey markers overlap because a scalar
# weight gives the same log-ratio in every direction. For the rotation,
# the true log-ratios have opposite signs. The isotropic model cannot
# represent this change. These estimates come from the first repetition.
#
# On the right, we compare the estimated change :math:`\widehat{\Delta W}`
# on M0–M2 with the change :math:`\Delta W^\star` used to generate the data.
# The relative error is
# :math:`\|\widehat{\Delta W}-\Delta W^\star\|_F/\|\Delta W^\star\|_F`.
# Small dots are repetitions and horizontal marks are their means. An
# estimate of zero change gives an error of one. No multiple of :math:`I_2`
# can do better than :math:`1/\sqrt{2}\approx 0.71` for this scaling or 1
# for the rotation, however much data we have. The isotropic model
# therefore shows a limit of the representation and says nothing about the
# sampler.
#
# The posterior mean and the full-matrix MAP give similar errors. For
# scaling, the posterior mean has the lower error in all ten repetitions,
# 0.106 against 0.113 on average. For the rotation, the MAP has the lower
# error in seven of ten, 0.220 against 0.224 on average. These differences
# are small. With the three other sets of data seeds, the posterior mean has
# the lower error in 7 to 10 scalings and 4 to 6 rotations. Neither method is
# uniformly better. The paper also finds that neither estimator uniformly
# dominates (Appendix D.5). In its table below, the MAP errors are equal or
# slightly lower.
#
# For Figure 2 we also need the variation across posterior draws, which
# a single MAP estimate cannot provide.
#
# 5. Results reported in the paper
# ---------------------------------
#
# In the controlled experiment (Section 5.1 and Appendix D),
# :cite:t:`dey2027bmwg` uses simulated graphs with five three-dimensional
# modules and six fixed edges. The 120 conditions combine five seeds,
# four distances :math:`D^*\in\{0.5,0.75,1.0,1.5\}`, three sample sizes and
# two types of change. All 165 posterior fits of the full model passed the
# diagnostic checks in Appendix C.
#
# The table below summarizes the paper's results across effect sizes.
# Within each cell, the three errors correspond to 200, 500 and 1,000
# observations, respectively.
#
# .. list-table:: Mean relative error of :math:`\Delta W` on the changed edge (Tables 10 and 12 of :cite:t:`dey2027bmwg`)
#    :header-rows: 1
#
#    * - Perturbation family
#      - Sample size n
#      - BMWG (ConeMALA)
#      - BMWG (Lebesgue MAP)
#      - Isotropic BMWG
#    * - One-direction (sparse)
#      - 200 / 500 / 1000
#      - 0.513 / 0.331 / 0.231
#      - 0.511 / 0.329 / 0.231
#      - 0.888 / 0.903 / 0.906
#    * - Pure orientation (Δtr = 0)
#      - 200 / 500 / 1000
#      - 0.789 / 0.458 / 0.339
#      - 0.777 / 0.454 / 0.337
#      - 1.040 / 1.037 / 1.012
#
# The `reproducibility archive
# <https://github.com/papridey/bayesian-matrix-weighted-graphs/tree/main/iclr2027>`__
# also includes the following experiments.
#
# - **Graph size (Tables 4–5).** On cycle graphs with 5 to 100 nodes and
#   three features per node, the rule detected all 25 planted changes.
#   None of the 900 unchanged edges across these comparisons reached the
#   cutoff. The largest rank-normalized split :math:`\hat R` was 1.0065.
# - **Heavy-tailed observations (Table 2).** With 2,000 observations from a
#   Student distribution with five degrees of freedom, the variance of the
#   MAP across datasets was 2.83 times the variance predicted by the
#   posterior. The nominal 90% Wald intervals covered the true value in 69%
#   of cases. Using a sandwich variance estimate increased coverage to 89%.
# - **Weather and gene expression (Appendices E and F).** The weather
#   analysis compares seasonal coupling across eight Bay Area stations
#   using temperature, humidity, wind speed and pressure. The TCGA-BRCA
#   analysis compares gene modules in ER-positive and ER-negative tumors.
#
# .. seealso::
#
#    - :ref:`tutorial-gevd-loewner` — single-GEVD AIRM geometry and
#      cancellation-free backpropagation (:cite:t:`congedo2026newlook`).
#    - :ref:`tutorial-imuon` — intrinsic coordinate invariance for SPD matrix
#      optimization (:cite:t:`li2026imuon`).
#    - :ref:`spd-concepts-tutorial` — geometric introduction to the SPD cone.
#
# References
# ----------
#
# .. bibliography::
#    :filter: docname in docnames
