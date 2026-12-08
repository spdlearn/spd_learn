# Copyright (c) 2024-now SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause

r"""
.. _tutorial-imuon:

iMuon: Intrinsic Spectral Optimization on Riemannian Matrix Manifolds
=====================================================================

Two sensors start with unit variance. We want to halve the first variance
and double the second. A single Muon step can reach that target. Now turn
up the gain on the first sensor by a factor of four, and express the
target in the new units. Where does the same optimizer step land when
we convert its answer back?

Li and colleagues ask how the choice of coordinates affects a matrix
optimizer. Their **intrinsic Muon** (iMuon) measures a step relative to
the current matrix. We work through the positive definite case, then use
the update to learn a covariance matrix for each of ten handwritten
digits :cite:p:`li2026imuon`.

.. card::
   :class-card: sd-border-1 sd-shadow-sm sd-mb-4

   **Fortieth Annual Conference on Neural Information Processing Systems** (NeurIPS 2026)

   **Yibang Li** :sup:`1` · **Bihari Lal Pandey** :sup:`2` ·
   **Ravi Sah** :sup:`2` · **Andi Han** :sup:`3` · **Cyrus Mostajeran** :sup:`1` ·
   **Pratik Jawanpuria** :sup:`2` · **Bamdev Mishra** :sup:`4`

   | Yibang Li and Bihari Lal Pandey contributed equally.
   | :sup:`1` Nanyang Technological University · :sup:`2` Indian Institute of Technology Bombay
   | :sup:`3` The University of Sydney · :sup:`4` Microsoft India

   `Camera-ready paper <https://arxiv.org/abs/2605.09238v2>`__ ·
   `Authors' experiments <https://github.com/1bang118/manifold-intrinsic-muon>`__ ·
   :func:`~spd_learn.functional.imuon_direction`

.. meta::
   :description: Reproduce the SPD update from the NeurIPS 2026 iMuon paper in PyTorch. Check its invariance to sensor units and train a covariance prototype classifier.

.. dropdown:: Run the walkthrough on your computer

   In a fresh Jupyter kernel, run the downloaded notebook from the first
   cell. It installs the matching SPD Learn source and loads the plotting
   helpers. The digits ship with scikit-learn. All computations run on CPU.

   To run the Python script from a checkout, install the dependencies with
   ``python -m pip install -e . matplotlib``. For a separate script download, place
   :download:`imuon_tutorial_utils.py <../../../../../examples/paper_reproductions/imuon_tutorial_utils.py>`
   and :download:`gevd_tutorial_utils.py <../../../../../examples/paper_reproductions/gevd_tutorial_utils.py>`
   alongside the script.

1. Change the units of one sensor
---------------------------------

Let :math:`X=I` be the starting covariance and
:math:`T=\operatorname{diag}(1/2,2)` the target. We minimize half their
squared affine-invariant distance. If :math:`A=\operatorname{diag}(s,1)`
changes the first sensor's gain, its variance is multiplied by :math:`s^2`.
Both the starting covariance and the target change coordinates.

.. math::

   f(X)=\tfrac12 d_{\mathrm{AI}}(X,T)^2,\qquad
   X'=AXA^\top,\qquad T'=ATA^\top .

PyTorch differentiates this loss in each set of units. We give both
methods the same gradient and step size :math:`\eta=\log 2`. Muon
measures the allowed direction in the ordinary matrix norm. In SPD Learn
this is the iMuon oracle evaluated at the identity. iMuon evaluates the
oracle at the current covariance instead. Both follow the same
:func:`~spd_learn.functional.exp_map_airm` from the current covariance.

.. raw:: html

   <details class="sd-sphinx-override sd-dropdown sd-card sd-mb-3">
   <summary class="sd-summary-title sd-card-header">Python for the two sensor updates</summary>
"""

# sphinx_gallery_thumbnail_number = 3

import math

import imuon_tutorial_utils as figures
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from gevd_tutorial_utils import enable_style
from sklearn.datasets import load_digits
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from torch.utils.data import BatchSampler, SubsetRandomSampler

import spd_learn.functional as spd


enable_style()
dtype = torch.float64
identity = torch.eye(2, dtype=dtype)
target = torch.diag(identity.new_tensor([0.5, 2.0]))
gains = torch.linspace(1, 4, 13, dtype=dtype)
units = torch.stack((gains, torch.ones_like(gains)), dim=-1)
A = torch.diag_embed(units)
undo = torch.diag_embed(units.reciprocal())
X = (A @ identity @ A.mT).requires_grad_()
loss = 0.5 * spd.airm_distance(X, A @ target @ A.mT).square().sum()
(gradient,) = torch.autograd.grad(loss, X)
X = X.detach()


def step_in_original_units(frame):
    direction = spd.imuon_direction(frame, gradient)
    updated = spd.exp_map_airm(X, direction, t=-math.log(2))
    return undo @ updated @ undo.mT


intrinsic = step_in_original_units(X)
ambient = step_in_original_units(identity)

######################################################################
# .. raw:: html
#
#    </details>

for name, values in (("iMuon", intrinsic), ("Muon", ambient)):
    print(
        f"{name:5s}  first variance at 1× {values[0, 0, 0]:.3f}  at 4× {values[-1, 0, 0]:.3f}"
    )
figures.plot_gain(gains, intrinsic, ambient)
plt.show()

######################################################################
# **Figure 1.** At gain 1 the two updates coincide. At gain 4, iMuon
# still halves the first variance. Muon takes it from 1 to 0.958.
# Both methods double the second variance. Move the slider to see what
# these numbers mean for the covariance ellipse. Its horizontal radius
# is the standard deviation of sensor 1.

figures.gain_explorer(gains, intrinsic, ambient)

######################################################################
# .. dropdown:: Work out both curves by hand
#
#    In the new units, :math:`X'=\operatorname{diag}(s^2,1)` and the
#    Euclidean gradient is :math:`G'=(\log 2)\operatorname{diag}(s^{-2},-1)`.
#    Ordinary Muon takes the matrix sign, which keeps the direction of
#    change and discards its magnitude. Its direction is
#    :math:`\operatorname{diag}(1,-1)` for every gain. iMuon restores the
#    local units, giving :math:`\operatorname{diag}(s^2,-1)`.
#
#    For diagonal matrices the exponential map acts on each entry as
#    :math:`x_i^+=x_i\exp(-\eta D_i/x_i)`. Divide the updated first
#    variance by :math:`s^2` to convert it back. Ordinary Muon gives
#    :math:`2^{-1/s^2}` and iMuon gives :math:`2^{-1}=1/2`.
#
# 2. Which directions get to move?
# --------------------------------
#
# A *linear maximization oracle* chooses the direction :math:`D` with the
# largest first-order decrease available when stepping along :math:`-D`.
# Write :math:`G=\nabla_X f` for the ordinary symmetric gradient. At
# :math:`X` the paper measures the size of a tangent direction in the frame
# where the current covariance is the identity. Call the direction in
# that frame :math:`Z` and the gradient it pairs with :math:`H`.
#
# .. math::
#
#    Z=X^{-1/2}DX^{-1/2},\qquad H=X^{1/2}GX^{1/2},\qquad
#    Z^*=\arg\max_{\phi(Z)\leq 1}\operatorname{tr}(HZ).
#
# The two traces :math:`\operatorname{tr}(GD)` and :math:`\operatorname{tr}(HZ)`
# agree. We can choose the unit step in the eigenbasis of :math:`H`,
# then put the original units back. Algorithm 1 uses the negative sign
# only when it takes the step.
#
# .. math::
#
#    D^*=X^{1/2}Z^*X^{1/2},\qquad
#    X^+=\operatorname{Exp}_X(-\eta D^*)
#       =X^{1/2}\exp(-\eta Z^*)X^{1/2}.
#
# Suppose the gradient in this frame has eigenvalues −4, 0, 1 and 2.
# Under a **spectral** bound, each component can take a full unit step.
# Under a **Frobenius** bound, the sum of squared components can reach 1.
# Under a **nuclear** bound, the sum of absolute components can reach 1.
# Which of the four components would you move with each budget?

eigenvalues = torch.tensor([-4, 0, 1, 2], dtype=dtype)
H = torch.diag(eigenvalues)
weights = {}
for norm in ("spectral", "frobenius", "nuclear"):
    D = spd.imuon_direction(torch.eye(4, dtype=dtype), H, norm=norm)
    weights[norm] = D.diag()
    print(f"{norm:10s}  first-order gain {torch.sum(H * D):.3f}")
figures.plot_directions(eigenvalues, weights)
plt.show()

######################################################################
# **Figure 2.** The spectral rule sends every nonzero eigenvalue to its
# sign. The Frobenius rule divides all four by :math:`\sqrt{21}`,
# preserving their proportions. The nuclear rule puts the whole step
# on the mode at −4, whose absolute gradient is largest. If two modes
# tie for largest magnitude, either one gives a maximizing nuclear step.
# A zero gradient allows the optimizer to stay put.
#
# .. dropdown:: Why the sensor calculation also holds for a full change of basis
#
#    Proposition 3.1 applies to every invertible :math:`A`. The gradient
#    in the new coordinates is :math:`A^{-\top}GA^{-1}`. Whitening
#    :math:`AXA^\top` brings us to the same frame up to an orthogonal
#    matrix. All three norms are invariant under that rotation, so the
#    set of optimal directions transforms as :math:`D\mapsto ADA^\top`.
#    For the spectral sign used here the computed direction obeys that
#    relation. This also explains why SPD Learn can whiten with a
#    Cholesky factor :math:`X=LL^\top`, diagonalize :math:`L^\top G L`
#    and recover the direction as :math:`LZ^*L^\top`.
#
# 3. Build one covariance prototype per digit
# -------------------------------------------
#
# In the paper's image experiment, each image supplies a covariance
# matrix. Each class has one learnable SPD matrix, its *prototype*.
# The classifier predicts the class whose prototype lies closest to the
# image. Appendix M uses 32-dimensional feature vectors at spatial
# locations in a frozen ResNet-18. We can run the same classifier on
# the 8 × 8 images bundled with scikit-learn.
#
# Use the eight pixel values in each column as one observation. The
# covariance across columns tells us which rows brighten together as we
# move across the image. We estimate it from eight observations. As
# in the paper, we shrink the estimate 10% toward a scaled identity
# and add :math:`10^{-4}I`. This makes even blank rows usable. Each
# class starts at the log-Euclidean mean of its training covariances.
#
# .. raw:: html
#
#    <details class="sd-sphinx-override sd-dropdown sd-card sd-mb-3">
#    <summary class="sd-summary-title sd-card-header">Python for the digit images and prototypes</summary>

digits = load_digits()
images = torch.from_numpy(digits.images).to(dtype) / 16
labels = torch.from_numpy(digits.target)
eye = torch.eye(8, dtype=dtype)
covs = (
    spd.shrinkage_covariance(spd.sample_covariance(images), 0.1, n_chans=8) + 1e-4 * eye
)
pool, test = train_test_split(
    np.arange(len(labels)), test_size=0.2, stratify=digits.target, random_state=42
)
train, valid = train_test_split(
    pool, test_size=160, stratify=digits.target[pool], random_state=42
)
membership = F.one_hot(labels[train], num_classes=10).T.to(dtype)
anchors = spd.log_euclidean_mean(
    membership / membership.sum(dim=1, keepdim=True), covs[train]
)


def logits(prototypes, indices):
    return -8 * spd.airm_distance(prototypes, covs[indices, None]).square()


def predict(prototypes, indices):
    return logits(prototypes, indices).argmax(dim=-1)


######################################################################
# .. raw:: html
#
#    </details>

example = train[digits.target[train] == 8][0]
distances = spd.airm_distance(anchors, covs[example])
nearest = int(distances.argmin())
print(
    f"Training digit 8, nearest prototype {nearest}, distance {distances[nearest]:.3f}"
)
figures.plot_descriptor(images[example], covs[example], distances)
plt.show()

######################################################################
# **Figure 3.** Each pixel row in the image corresponds to one row and one
# column in the covariance matrix. The diagonal records variation within
# each row. The initial classifier calls this 8 a 6. The prototype for 6
# is closest to its covariance. Shuffling the columns of the image would
# leave its covariance and all ten scores unchanged.
#
# 4. Fit the prototypes with the paper's six updates
# --------------------------------------------------
#
# For image :math:`C_i` and class prototype :math:`X_c`, the paper uses
# the logit :math:`z_{ic}=-8\,d_{\mathrm{AI}}(C_i,X_c)^2`. Cross-entropy
# rewards prototypes that put the right class closer than the others.
# A second term keeps each prototype near its initial class mean
# :math:`\bar X_c`. For a minibatch :math:`B` the training objective is
#
# .. math::
#
#    f(X)=\frac{1}{|B|}\sum_{i\in B}\ell_{\rm CE}(z_i,y_i)
#       +10^{-3}\sum_c d_{\mathrm{AI}}(X_c,\bar X_c)^2 .
#
# Each pair uses the same norm, starting prototypes, shuffled minibatches
# of up to 64 images, and exponential map. The rates come from the
# authors' CIFAR-100 validation sweep in Table 17. We keep those rates
# fixed for all 12 epochs on digits. This lets us see how those settings
# transfer. There are 1,277 training images, 160 validation images and
# 360 test images. The validation set supplies the curves. We score each
# fitted model once on the test set.
#
# .. raw:: html
#
#    <details class="sd-sphinx-override sd-dropdown sd-card sd-mb-3">
#    <summary class="sd-summary-title sd-card-header">Python for training and scoring the six models</summary>

initial_accuracy = accuracy_score(labels[valid], predict(anchors, valid))


def fit_prototypes(norm, intrinsic_metric, lr):
    sampler = SubsetRandomSampler(train, generator=torch.Generator().manual_seed(42))
    batches = BatchSampler(sampler, batch_size=64, drop_last=False)
    X = anchors
    history = [initial_accuracy]
    for _ in range(12):
        for indices in batches:
            X = X.detach().requires_grad_()
            loss = F.cross_entropy(logits(X, indices), labels[indices])
            loss = loss + 1e-3 * spd.airm_distance(X, anchors).square().sum()
            (grad,) = torch.autograd.grad(loss, X)
            with torch.no_grad():
                direction = spd.imuon_direction(
                    X if intrinsic_metric else eye, grad, norm=norm
                )
                X = spd.exp_map_airm(X, direction, t=-lr)
        history.append(accuracy_score(labels[valid], predict(X, valid)))
    return X, history


histories = {}
print(f"Norm        Method      Rate    Correct / {len(test)}")
for norm, ordinary, intrinsic_name, intrinsic_lr in (
    ("frobenius", "EGD", "RGD", 0.01),
    ("spectral", "Muon", "iMuon", 0.01),
    ("nuclear", "NuMuon", "iMuon-Nu", 0.001),
):
    histories[norm] = {}
    for name, use_metric, lr in (
        (ordinary, False, 0.001),
        (intrinsic_name, True, intrinsic_lr),
    ):
        fitted, histories[norm][name] = fit_prototypes(norm, use_metric, lr)
        correct = accuracy_score(labels[test], predict(fitted, test), normalize=False)
        print(f"{norm:10s}  {name:8s}  {lr:5.3f}   {correct:.0f} / {len(test)}")

######################################################################
# .. raw:: html
#
#    </details>

figures.plot_validation(histories)
plt.show()

######################################################################
# **Figure 4.** All six curves start at the same class means. The spectral
# pair finishes about four points apart on validation accuracy. On the
# 360 held-out test images, both classify 316 correctly. The Frobenius
# pair favors RGD (319 to 303), and the nuclear pair favors NuMuon (303
# to 296).
#
# What the authors measured on CIFAR-100
# --------------------------------------
#
# Table 17 reports mean test accuracy and its standard deviation in
# percentage points across three seeds. The authors used 20 coarse classes,
# 32 × 32 covariance descriptors and 20 epochs. Figure 1 of the paper
# shows the corresponding test curves.
#
# .. list-table:: CIFAR-100 test accuracy reported by Li et al. (Table 17)
#    :header-rows: 1
#
#    * - Norm
#      - Ordinary update
#      - Intrinsic update
#    * - Frobenius
#      - EGD · 52.3% ± 2.6
#      - RGD · 54.8% ± 0.2
#    * - Spectral
#      - Muon · 40.7% ± 1.6
#      - iMuon · 47.5% ± 0.9
#    * - Nuclear
#      - NuMuon · 42.2% ± 3.2
#      - iMuon-Nu · 54.6% (SD < 0.05 points)
#
# On CIFAR-100 the intrinsic update improved accuracy within each pair.
# The largest gain was 12.4 percentage points for the nuclear norm.
# On digits the spectral pair tied. The sensor result in the opening
# experiment follows from the update rule. Classification accuracy also
# depends on the descriptors, training data and learning rate.
# `Authors' CIFAR-100 experiment <https://github.com/1bang118/manifold-intrinsic-muon/blob/58932066aa2d750f6cecbd86fabb63de607a77b1/non-llm/experiments/run_cifar100_spd_proto.py>`__
#
# 5. A change of units inside a low-rank weight
# ---------------------------------------------
#
# Low-rank adaptation (LoRA) represents a weight update as the product
# :math:`W=BA`. Multiplying :math:`B` by four and dividing :math:`A` by
# four gives exactly the same weight. Would one step of optimization
# still give the same change in :math:`W`?
#
# Take a rank-one weight, so the two factors are a column and a row.
# For the loss :math:`f(W)=\sum_{ij}W_{ij}` the derivative :math:`G` is a
# matrix of ones. The factor gradients are :math:`GA^\top` and
# :math:`B^\top G`. For vectors, Muon's polar factor simply divides
# by the vector length. Call the resulting unit vectors :math:`u,v`.
# Corollary 4.1 gives the rank-one intrinsic directions
# :math:`u/\|A\|_2, v/\|B\|_2`. We measure the induced first-order
# direction of the product, :math:`\dot W=\dot BA+B\dot A`.

column = torch.tensor([[1.0], [0.0]], dtype=dtype)
G = torch.ones((2, 2), dtype=dtype)


def product_directions(scale):
    B, A = scale * column, column.T / scale
    u = F.normalize(G @ A.T, dim=0)
    v = F.normalize(B.T @ G, dim=1)
    ordinary = u @ A + B @ v
    intrinsic = (u / A.norm()) @ A + B @ (v / B.norm())
    return torch.stack((ordinary, intrinsic))


gap = torch.linalg.matrix_norm(product_directions(4) - product_directions(1))
print(
    f"Change in product direction   factor-wise Muon {gap[0]:.3f}   iMuon {gap[1]:.3f}"
)

######################################################################
# The intrinsic change is zero. The extra length of the column cancels
# the shorter step in the row, and vice versa. The paper uses the
# higher-rank version to fine-tune GPT-2 Medium with rank-four LoRA.
# Their release includes the training code and a CPU scorer for the saved
# predictions. `GPT-2 experiment <https://github.com/1bang118/manifold-intrinsic-muon/blob/58932066aa2d750f6cecbd86fabb63de607a77b1/imuon/README.md>`__
#
# For orthonormal frames (Stiefel) and subspaces (Grassmann), Section 4
# derives the directions from their respective tangent constraints.
#
# .. seealso::
#
#    - :ref:`spd-concepts-tutorial`
#    - :ref:`tutorial-gevd-loewner`
#
# References
# ----------
#
# .. bibliography::
#    :filter: docname in docnames
