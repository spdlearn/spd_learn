# Copyright (c) 2024-now SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause

r"""
.. _tutorial-msa-similarity:

Geometry-Aware Similarity Metrics for Neural Representations on Riemannian and Statistical Manifolds
====================================================================================================

Suppose you train two networks to tell which of five slices of a disk
contains a point. Both get more than 99 out of 100 test points right.
Pick a point inside one slice. Move it a little toward the center,
then start again and move it the same distance sideways. Both moves
can leave the label unchanged.

Does each network react more when you move toward the center, or when
you move sideways toward the next slice?

Accuracy counts how often each network chose the right slice. To see
what changed inside, record the activity of its hidden units. This
pattern of numbers is the network's **representation** of the point.

Cayco-Gajic and Pellegrino compare how these numbers change for
small steps in different directions. They call their method **metric
similarity analysis (MSA)**. Their starting example uses graph paper
:cite:p:`caycogajic2026geometry`.

.. card::
   :class-card: sd-border-1 sd-shadow-sm sd-mb-4

   **Fortieth Annual Conference on Neural Information Processing Systems**
   (NeurIPS 2026) · Oral presentation

   **N. Alex Cayco-Gajic** :sup:`1` · **Arthur Pellegrino** :sup:`2`
   (equal contribution, alphabetical order)

   | :sup:`1` Département d’Études Cognitives, École Normale Supérieure, PSL University, Paris
   | :sup:`2` Département d’Informatique, École Normale Supérieure, PSL University, Paris

   `Paper on arXiv <https://arxiv.org/abs/2603.28764v2>`_ ·
   :func:`~spd_learn.functional.pullback_metric` ·
   :func:`~spd_learn.functional.metric_similarity_analysis`

.. meta::
   :description: Work through Cayco-Gajic and Pellegrino's metric similarity analysis with SPD Learn. Compare what two neural networks learn from the same inputs.

1. Rolling the paper keeps a right angle
----------------------------------------

Draw a triangle with a square corner on a sheet of graph paper.
Roll the paper into a tube. Two edges of the paper come closer
together. The corner you drew is still a right angle.

Find the same corner on the last sheet in Figure 1. This sheet
lies flat. Someone has pulled its top and bottom rows wider.
The corner has narrowed from 90° to 49°.

Each bar compares one changed sheet with the original, using the same
441 dots. A score of 1 means the sheets match on that measure.

- Where do the dots sit in space? Linear centered kernel alignment
  (CKA) compares their layout. The two flat sheets score closest.
  The paper calls this the *extrinsic* view.
- What happens if you take a tiny step along the paper? MSA checks
  whether one direction stretches more than another. The roll gets a
  perfect score. This is the *intrinsic* view.

.. dropdown:: How the code bends, stretches and scores the sheets

   The numbers :math:`u` and :math:`v` locate a dot across and up the
   flat sheet. Both run from −1 to 1. The slider setting :math:`t`
   runs from 0 to 1. These formulas tell the code where to put
   each dot after you move the slider. For the roll, :math:`k=3t`.

   .. math::

      \begin{aligned}
      \mathrm{flat}(u,v)&=(u,v,0),\\
      \mathrm{bend}_t(u,v)&=\left(\frac{\sin(ku)}{k},\,v,\,
                              \frac{1-\cos(ku)}{k}\right),\quad k>0,\\
      \mathrm{widen}_t(u,v)&=\bigl(u(1+tv^2),\,v,\,0\bigr).
      \end{aligned}

   At zero bend the code uses the flat sheet. At full bend, moving one
   unit across the paper traces one unit around a cylinder of radius
   one third. At full stretch, the middle row keeps its width and
   the rows at :math:`v=\pm1` double theirs.

   For linear CKA, put the positions of matching dots in the rows of
   two tables, :math:`X` and :math:`Y`. Subtract the mean of each column
   first. The symbol :math:`\|\cdot\|_F` means to square every entry,
   add the squares and take the square root.

   At each dot, measure the same tiny step on both sheets and divide
   the two lengths. Compare all directions. Call the smallest ratio
   :math:`a_p` and the largest :math:`b_p`. MSA averages the fraction
   :math:`a_p/b_p` over the dots. Section 2 shows how to get those
   lengths from a layer.

   .. math::

      \mathrm{CKA}(X,Y)
       =\frac{\|X^\top Y\|_F^2}{\|X^\top X\|_F\,\|Y^\top Y\|_F},
       \qquad S_{\mathrm{MSA}}=\frac{1}{441}\sum_p\frac{a_p}{b_p}=1-d_{\mathrm{MSA}}.

.. raw:: html

   <details class="sd-sphinx-override sd-dropdown sd-card sd-mb-3">
   <summary class="sd-summary-title sd-card-header">Python for the grid and the two similarity scores</summary>
"""

from functools import partial

import matplotlib.pyplot as plt
import msa_tutorial_utils as demo
import torch

from gevd_tutorial_utils import enable_style
from pyriemann.geometry.distance import distance_logeuclid, distance_riemann
from pyriemann.geometry.tangentspace import upper

import spd_learn.functional as spd

from spd_learn.models import SPDNet


enable_style()
_ = torch.manual_seed(42)
axis = torch.linspace(-1, 1, 21, dtype=torch.float64)
points = torch.cartesian_prod(axis, axis)
plane = partial(demo.sheet_map, mode="bend", amount=0)
roll = partial(demo.sheet_map, mode="bend", amount=1)
warp = partial(demo.sheet_map, mode="warp", amount=1)

cka = [demo.linear_cka(plane(points), shape(points)) for shape in (roll, warp)]
msa = [
    1 - spd.metric_similarity_analysis(plane, shape, points).item()
    for shape in (roll, warp)
]
for name, a, b in zip(("Original vs. rolled", "Original vs. stretched"), cka, msa):
    print(f"{name}   linear CKA {a:.3f}   MSA similarity {b:.3f}")

######################################################################
# .. raw:: html
#
#    </details>

demo.plot_sheets(points, (plane, roll, warp), cka, msa)
plt.show()

######################################################################
# `Figure 1 <../../../_images/sphx_glr_tutorial_07_msa_similarity_001.png>`__.
# The dot marks the same corner on all three sheets. Read the bars
# on the right in pairs. CKA gives the rolled sheet 0.755 and the
# stretched sheet 0.916. MSA gives them 1.000 and 0.618.
#
# Why compare positions at all? Two brain recordings rarely pick up
# the very same neurons. In 2008, Kriegeskorte and colleagues asked
# which pictures produced similar brain responses. They could compare
# that pattern across recordings. They called the method
# **representational similarity analysis (RSA)**
# :cite:p:`kriegeskorte2008representational`.
#
# In 2019, Kornblith and colleagues used CKA to match layers in
# networks trained from different starting points. They could find
# layers that responded alike without having to match individual
# units across the two networks :cite:p:`kornblith2019similarity`.
#
# Slide **Bend** from 100% to 0% and watch the corner angle. Then
# choose **Widen** and slide back to 100%. Which move makes the corner
# narrower?
#
# .. only:: not html
#
#    At full bend the explorer reads 0.755 for CKA, 1.000 for MSA
#    and 90° at the dot. At full width the values are 0.916, 0.618 and 49°.

demo.interactive_sheet_widget(points)

######################################################################
# .. dropdown:: How the authors drew their sheets
#
#    The authors rolled the sheet loosely. From the end you see a
#    spiral. Our tube looks like a circle from the end.
#
#    The authors' flat sheet keeps its outline. Only the grid lines
#    inside move. In our drawing the top and bottom rows grow wider.
#
#    To compare positions, the authors turned one set of dots until
#    the two sets lined up as closely as possible. This is called
#    *Procrustes alignment*. We used linear CKA. Both measures give
#    the higher score to the stretched sheet.
#
# On paper you can measure the corner with a protractor. In a network
# you can change one input a little and read how much each output
# moves. A **pullback metric** records what those small moves tell us
# about lengths and angles.
#
# 2. Two small steps tell us how a layer stretches an input
# ---------------------------------------------------------
#
# Suppose two sensors record independent signals. You can turn up
# either one. A layer of :class:`~spd_learn.models.SPDNet` mixes the
# two signals into two new channels. How much does each channel
# change when you turn up the first sensor? What about the second?
#
# We measure each signal's power by its variance. In Figure 2 a small
# step right raises the first sensor's log power. A step up raises the
# second's. The middle panel shows the same two steps after we read the
# log power of each output channel. An arrow's length tells us how
# much the readings change. If the two arrows point nearly the same
# way, turning up either sensor changes the readings in a similar way.
#
# The input covariance matrix :math:`C` holds the two powers
# :math:`e^u,e^v` on its diagonal. Its other entries are zero because
# the sensors are independent. We set the layer's weights :math:`W`
# by hand so that the first output gets four fifths of its power
# from the first sensor when their powers are equal. The second
# output mixes them the other way around. This example needs no training.
#
# .. math::
#
#    p=(u,v),\quad C(p)=\operatorname{diag}(e^u,e^v),\quad
#    W=\frac{1}{\sqrt5}\begin{pmatrix}2&-1\\1&2\end{pmatrix},\quad
#    Y=W^\top C(p)W,\quad h(p)=(\log Y_{11},\log Y_{22}).
#
# The first column of the **Jacobian** :math:`J` tells us how fast
# each output changes as we move right. The second does the same
# for a step up. For any input arrow :math:`a`, the output arrow is
# :math:`Ja`, its **pushforward**. The **pullback metric** :math:`G`
# records the dot products of the two columns. It lets us measure
# the length of either output arrow and the angle between them.
# For two input arrows :math:`a,b`, the code uses
#
# .. math::
#
#    J_{ij}(p)=\frac{\partial h_i}{\partial p_j},\qquad
#    G(p)=J(p)^\top J(p),\qquad
#    \langle J(p)a,J(p)b\rangle=a^\top G(p)b .
#
# The diagonal entries are the squared lengths of the right and up
# arrows. The off-diagonal entry tells us how much they point the same
# way. Zero means a right angle.
#
# Even on a rolled sheet, two coordinates locate a dot in a small
# patch. Such a surface is an **input manifold**. A **chart** is the
# rule that assigns the coordinates. When every nonzero input arrow
# gives a nonzero hidden arrow, the pullback is a **symmetric positive
# definite (SPD)** matrix. A network gives us one of these matrices
# at each input. See :ref:`spd-concepts-tutorial`.
#
# .. dropdown:: What the paper means by an input manifold and an immersion
#
#    More generally, a patch may need :math:`m` coordinates.
#    A **tangent vector** gives a direction and speed
#    at one point. An **embedding** :math:`\psi` places each point
#    in the network's input space. If :math:`\varphi` is the network
#    up to the layer of interest, its response is
#    :math:`h=\varphi\circ\psi`. Here :math:`\psi(p)=C(p)`.
#
#    If every nonzero input direction moves the hidden response,
#    :math:`J` has full column rank. A map with this property everywhere
#    is an **immersion**. Each nonzero arrow has positive squared
#    length. The matrices at all the inputs form a **metric field**.
#
# .. dropdown:: How to read a number or an ellipse from the same matrix
#
#    For the two unit coordinate arrows, let :math:`\alpha` be the
#    angle between their hidden responses. The area factor tells us
#    how large one tiny input square becomes in the layer. Each
#    displayed ellipse has axes in the principal stretch directions.
#    If :math:`g_i` is an eigenvalue of :math:`G`, its axis has
#    length proportional to :math:`\sqrt{g_i}`.
#
#    .. math::
#
#       \cos\alpha=\frac{G_{12}}{\sqrt{G_{11}G_{22}}},
#       \qquad \text{area factor}=\sqrt{\det G}.

model = SPDNet(input_type="cov", n_chans=2, subspacedim=2, n_outputs=2).double().eval()
_ = model.requires_grad_(False)
model.bimap.weight = points.new_tensor([[[2, -1], [1, 2]]]) / 5**0.5


def sensor_covariance(p):
    return torch.diag_embed(p.exp())


def layer_covariance(p):
    return model.bimap(sensor_covariance(p).unsqueeze(-3)).squeeze(-3)


def log_powers(p):
    return layer_covariance(p).diagonal(dim1=-2, dim2=-1).log()


marked = torch.tensor([-0.4, 0.4], dtype=torch.float64)
jacobian = torch.func.jacrev(log_powers)(marked)
field = spd.pullback_metric(log_powers, points)
marked_metric = jacobian.mT @ jacobian
print(
    f"At (−0.4, 0.4)   J = {jacobian.numpy().round(2).tolist()}"
    f"   G = {marked_metric.numpy().round(2).tolist()}"
)
demo.plot_pullback(points, log_powers, marked, jacobian, field)
plt.show()

######################################################################
# `Figure 2 <../../../_images/sphx_glr_tutorial_07_msa_similarity_002.png>`__.
# At the dot, turning up either sensor raises both output readings.
# This brings the two arrows closer together. Their angle falls from
# 90° to 59°. A tiny square around the dot keeps about 54% of its
# area. Panel C places each measurement where the step began. A long,
# narrow ellipse means that one direction changes the readings much
# more than another. Darker ellipses mark larger areas.
#
# 3. Two extreme stretches tell us when the local rulers disagree
# ---------------------------------------------------------------
#
# Take the same small step through two networks. One may stretch it
# twice as far as the other. Take a step sideways. If every direction
# gives the same factor, the networks still agree on the shape of a
# small patch. If the factor depends on direction, they see the patch
# differently. The paper measures that disagreement with two numbers.
#
# At one input, call the two rulers :math:`G` and :math:`G'`.
# A **generalized eigenvalue decomposition (GEVD)** picks out input
# arrows :math:`v_i`. For each arrow, :math:`\lambda_i` tells us how
# many times larger its squared length is under :math:`G` than under
# :math:`G'`. With :math:`m` input coordinates there are :math:`m`
# such values. The largest and smallest give the extremes over all
# possible directions.
#
# .. math::
#
#    Gv_i=\lambda_i G'v_i,\qquad
#    \frac{v_i^\top Gv_i}{v_i^\top G'v_i}=\lambda_i,\qquad
#    \lambda_1\geq\cdots\geq\lambda_m>0 .
#
# Taking square roots gives ratios of ordinary lengths. Divide the
# smallest relative stretch by the largest to get a similarity.
# Subtract from one to get the paper's **spectral-ratio distance**
# (Definition 2.1). Zero means agreement up to a change of scale.
#
# .. math::
#
#    S_{\mathrm{SR}}=\sqrt{\lambda_m/\lambda_1},\qquad
#    d_{\mathrm{SR}}(G,G')=1-S_{\mathrm{SR}} .
#
# Here SR stands for spectral ratio. The distance approaches one as
# the stretches become more unequal. The **Hilbert projective distance**
# compares the same extreme values on a logarithmic scale. Both use
# the decomposition from :ref:`tutorial-gevd-loewner`.
#
# .. math::
#
#    d_H=\log(\lambda_1/\lambda_m),\qquad
#    d_{\mathrm{SR}}=1-\exp(-d_H/2).
#
# What if a third direction changes while the extremes stay fixed?
# The **affine-invariant Riemannian metric (AIRM)** uses every
# relative stretch. We will compare its distance with the spectral
# ratio on two little matrices where only the middle value moves.
#
# .. dropdown:: The matrices and distances used in Figure 3
#
#    In panel A the two coordinate arrows have unit length. The
#    phase :math:`\theta` changes their dot product. In panel B
#    :math:`r` increases one squared length and decreases the other.
#    The darkest cells pair matrices with similarity one.
#
#    .. math::
#
#       G_\theta=\begin{pmatrix}1&0.85\cos\theta\\0.85\cos\theta&1\end{pmatrix},
#       \qquad G_r=\operatorname{diag}(r,1/r).
#
#    Panel C compares :math:`G_r` with the identity matrix :math:`I`.
#    The pure-scaling line compares :math:`rI` with :math:`I`.
#    Panel D compares each diagonal matrix below with :math:`I`.
#
#    .. math::
#
#       d_{\mathrm{AIRM}}(G,G')=\sqrt{\sum_i(\log\lambda_i)^2},\qquad
#       G_{\rm left}=\operatorname{diag}(8,2,0.5),\quad
#       G_{\rm right}=\operatorname{diag}(8,7,0.5).


angles = torch.linspace(0, 2 * torch.pi, 81, dtype=torch.float64)
stretches = torch.logspace(0, 3, 65, base=2, dtype=torch.float64)
eye = torch.eye(2, dtype=torch.float64)
exchange = eye.flip(0)
phase_field = eye + (0.85 * angles.cos())[:, None, None] * exchange
stretch_field = torch.diag_embed(torch.stack((stretches, 1 / stretches), dim=-1))
angle_sims = spd.spectral_ratio_similarity(phase_field[:, None], phase_field[None, :])
stretch_sims = spd.spectral_ratio_similarity(
    stretch_field[:, None], stretch_field[None, :]
)
slice_distances = {
    "Spectral ratio": spd.spectral_ratio_distance(stretch_field, eye),
    "Hilbert": spd.hilbert_distance(stretch_field, eye),
    "AIRM": spd.airm_distance(stretch_field, eye),
    "Pure scaling": spd.spectral_ratio_distance(stretches[:, None, None] * eye, eye),
}
middle = torch.tensor([[8, 2, 0.5], [8, 7, 0.5]], dtype=torch.float64)
diagonals = torch.diag_embed(middle)
eye3 = torch.eye(3, dtype=torch.float64)
counter_distances = torch.stack(
    (spd.spectral_ratio_distance(diagonals, eye3), spd.airm_distance(diagonals, eye3))
)
print(
    "Fixed extremes   spectral ratio {:.3f} / {:.3f}   AIRM {:.3f} / {:.3f}".format(
        *counter_distances.flatten().tolist()
    )
)
demo.plot_spectral(
    angles, stretches, angle_sims, stretch_sims, slice_distances, counter_distances
)
plt.show()


######################################################################
# `Figure 3 <../../../_images/sphx_glr_tutorial_07_msa_similarity_003.png>`__.
# Start in panel D. Moving the middle value from 2 to 7
# leaves the spectral-ratio distance at 0.750. The AIRM distance rises
# from 2.299 to 2.931. In panel A the two dark ridges come from two
# phases with the same cosine and hence the same matrix. In panel B
# only the diagonal pairs match. Panel C shows what happens when
# every arrow grows by the same factor. The spectral ratio stays at zero.
#
# The explorer lets you rotate one ellipse while the dashed one stays
# fixed. Then choose **Scale both axes**. The ellipse visibly grows.
# Which readouts stay at zero?
#
# .. dropdown:: What the three controls change
#
#    The fixed ruler is :math:`G_0=\operatorname{diag}(2,1/2)`.
#    Let :math:`R_\alpha` turn an arrow counterclockwise by angle
#    :math:`\alpha`. With the size multiplier :math:`f` between 1 and 4,
#    the three choices produce
#
#    .. math::
#
#       G_{\rm rotate}=R_\alpha G_0 R_\alpha^\top,\qquad
#       G_{\rm stretch}=\operatorname{diag}(2f,1/2),\qquad
#       G_{\rm scale}=fG_0 .
#
#    Rotating this ellipse keeps its axis lengths fixed. Changing
#    the phase in Figure 3A also changes the axis lengths.
#
# .. only:: not html
#
#    In the explorer's starting position the adjusted ellipse is
#    rotated 45°. The spectral-ratio, Hilbert and affine-invariant
#    distances are 0.638, 2.033 and 1.437, respectively.

demo.interactive_metric_widget()

######################################################################
# A **conformal** change multiplies lengths at one input by the same
# positive factor in every direction. That factor may vary from dot
# to dot. The spectral ratio gives zero to such a pair of rulers.
# Mathematicians call this a **pseudodistance**. It is nonnegative
# and symmetric, vanishes on identical inputs and obeys the triangle
# inequality. Distinct rulers can also have distance zero.
#
# .. list-table:: Which changes can the spectral ratio detect?
#    :header-rows: 1
#    :widths: 32 13 55
#
#    * - Change
#      - Detected?
#      - What happens to the measurement
#    * - Rotate either network's hidden responses
#      - No
#      - Rotations preserve arrow lengths and angles. The layer below tests this (Prop. 2.5).
#    * - Give the shared inputs new coordinates
#      - No
#      - Both rulers describe the same arrows in the new coordinates. Their length ratios agree (Prop. 2.6).
#    * - Rescale one ruler equally in every direction
#      - No
#      - All relative lengths gain the same factor at that input. The factor cancels (App. A1.2).
#    * - Widen the gap between the extreme relative lengths
#      - Yes
#      - The smallest-to-largest ratio changes, as in Figure 3C (Def. 2.1).
#
# Return to the SPDNet layer from Figure 2. This time read the
# whole covariance matrix, including how the two channels vary
# together. The square weight matrix :math:`W` has perpendicular
# columns of unit length. Mixing the channels this way preserves
# lengths and angles when we keep the whole matrix.
#
# A symmetric matrix stores the same off-diagonal value twice.
# pyRiemann's ``upper`` keeps one copy and weights it so that the
# vector has the same length as all four entries taken together.
#
# .. math::
#
#    s(A)=(A_{11},\sqrt2\,A_{12},A_{22}),\qquad
#    h_1(p)=s(C(p)),\quad h_2(p)=s(W^\top C(p)W),\quad W^\top W=I .
#
# We expect the two rulers to agree at every input. With these weights
# in double precision the mean distance should be below :math:`10^{-12}`.


rotation_error = spd.metric_similarity_analysis(
    lambda p: upper(sensor_covariance(p)), lambda p: upper(layer_covariance(p)), points
)
print(f"SPDNet basis rotation   MSA distance = {rotation_error.item():.2e}")

######################################################################
# 4. Two classifiers learn the same sectors and stretch the disk differently
# --------------------------------------------------------------------------
#
# Return to the five slices of the disk. Pick a point and slide it
# outward along a straight line from the center. Its label stays the
# same all the way to the rim. A network could largely ignore that
# movement, or its hidden units could respond strongly to it. We can
# now measure which movements each trained network amplifies.
#
# Each classifier has one hidden layer. A fixed matrix :math:`Q` sends
# the input :math:`p` into 100 dimensions. Its columns have unit
# length and are perpendicular, so this step preserves distances. The
# learned weights :math:`W_1,W_2` and bias :math:`b` give a vector
# of hidden responses :math:`h(p)` and five output scores
# :math:`\ell(p)`, one for each sector.
#
# .. math::
#
#    Q^\top Q=I_2,\qquad h(p)=\tanh(W_1 Qp+b),\qquad
#    \ell(p)=W_2 h(p).
#
# The paper starts the hidden weights at two different scales. At the
# small scale of 0.1 (*rich*), many units start on the sloping part
# of :math:`\tanh`. At the large scale of 10 (*lazy*), more units
# reach the flatter parts of the curve, near :math:`-1` and :math:`1`.
# There a small input change has a smaller effect.
# We train two random seeds at each scale. Networks with the same seed
# start from the same random draws and differ only in the hidden scale.
#
# .. dropdown:: How the four networks are initialized
#
#    The code takes the orthonormal columns from a QR factorization
#    of one random :math:`100\times2` matrix. All four networks
#    share this same :math:`Q`. For independent standard normal
#    draws :math:`\xi_{ij}` and :math:`\eta_{kj}`, the weights start at
#
#    .. math::
#
#       (W_1)_{ij}=\frac{\sigma}{\sqrt{100}}\,\xi_{ij},\qquad
#       (W_2)_{kj}=0.1\,\eta_{kj},\qquad b=0.
#
#    The factor :math:`\sigma` is the hidden scale. We use 256 hidden
#    units in place of the 500 in Appendix A3.2.

K_CLASSES, N_IN, HIDDEN = 5, 100, 256
generator = torch.Generator().manual_seed(123)
Q_emb, _ = torch.linalg.qr(torch.randn(N_IN, 2, generator=generator))


######################################################################
# To draw points evenly over the disk, choose two independent uniform
# numbers :math:`U,V\in[0,1)`. Take the square root for the radius.
# This puts one quarter of the points within half the radius, as
# required by the area of a disk. The angle determines the label
# :math:`y`, numbered 0 through 4.
#
# .. math::
#
#    r=\sqrt U,\qquad \theta=2\pi V,\qquad
#    p=(r\cos\theta,\,r\sin\theta),\qquad
#    y=\left\lfloor\frac{5\theta}{2\pi}\right\rfloor.
#
# Training rewards the network for assigning high probability to the
# correct sector. Each update uses a fresh batch of 2,048 points
# (the paper uses 16,384). All four networks see the same batches.
# We keep the paper's 300 Adam updates and learning rate 0.001.
#
# .. dropdown:: The loss for one batch
#
#    For an input :math:`p_i` with sector :math:`y_i`, turn the five
#    output scores into probabilities with a softmax. Cross-entropy
#    is the mean negative log probability of the correct sectors.
#    For a batch of :math:`B` points this gives
#
#    .. math::
#
#       \mathcal L=-\frac{1}{B}\sum_{i=1}^{B}
#         \log\frac{\exp\bigl(\ell_{y_i}(p_i)\bigr)}
#                        {\sum_{k=0}^{4}\exp\bigl(\ell_k(p_i)\bigr)}.
#
#    PyTorch differentiates this loss with respect to both weight
#    matrices and the bias. Adam uses those derivatives to update them.


def sample_disk(count, generator):
    radius = torch.rand(count, generator=generator).sqrt()
    angle = torch.rand(count, generator=generator) * (2 * torch.pi)
    samples = radius[:, None] * torch.stack((angle.cos(), angle.sin()), dim=-1)
    targets = (angle / (2 * torch.pi) * K_CLASSES).long() % K_CLASSES
    return samples, targets


def train_disk_net(sigma, seed):
    embed = torch.nn.Linear(2, N_IN, bias=False)
    embed.weight = torch.nn.Parameter(Q_emb, requires_grad=False)
    hidden = torch.nn.Linear(N_IN, HIDDEN)
    output = torch.nn.Linear(HIDDEN, K_CLASSES, bias=False)
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        hidden.weight.normal_(generator=generator).mul_(sigma / N_IN**0.5)
        hidden.bias.zero_()
        output.weight.normal_(generator=generator).mul_(0.1)
    net = torch.nn.Sequential(embed, hidden, torch.nn.Tanh(), output)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    batches = torch.Generator().manual_seed(999)
    for _ in range(300):
        samples, labels = sample_disk(2048, batches)
        loss = torch.nn.functional.cross_entropy(net(samples), labels)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval().requires_grad_(False).double()


######################################################################
# For a new point, predict the sector with the largest output score.
# We test the four networks on the same 4,096 fresh points. Each
# correct guess contributes one to the count.
#
# .. math::
#
#    \widehat y_i=\arg\max_{0\le k<5}\ell_k(p_i),\qquad
#    \mathrm{accuracy}=\frac{1}{4096}\sum_{i=1}^{4096}
#    \mathbf{1}\{\widehat y_i=y_i\}.

nets = [train_disk_net(sigma, seed) for sigma in (0.1, 10.0) for seed in (1, 2)]
test_points, test_labels = sample_disk(4096, torch.Generator().manual_seed(2026))
accuracy = [
    (net(test_points.double()).argmax(1) == test_labels).double().mean().item()
    for net in nets
]
print(
    f"Held-out accuracy on {len(test_labels):,} disk points (rich 1, rich 2, lazy 1, lazy 2)   "
    + " / ".join(f"{a:.2%}" for a in accuracy)
)

######################################################################
# Both rich networks get 4,085 of the 4,096 labels right (99.73%).
# The lazy networks get 4,067 (99.29%) and 4,082 (99.66%) right.
# A correct label tells us which output score was largest. It tells
# us little about how the hidden responses change around that input.
# A single average could also hide one patch of unusually large
# disagreement. We first locate those patches on a map.
#
# As in Appendix A3.2, train on the disk and measure the hidden geometry
# on the whole square :math:`[-1,1]^2`, including its untrained corners.
# At a point :math:`p`, let :math:`G_i(p)` be the pullback metric
# of network :math:`i`. Its area factor :math:`a_i` tells us how
# much hidden area a small patch of input occupies. The local distance
# :math:`\delta_{ij}` compares how two networks stretch its directions.
#
# .. math::
#
#    a_i(p)=\sqrt{\det G_i(p)},\qquad
#    \delta_{ij}(p)=d_{\mathrm{SR}}\bigl(G_i(p),G_j(p)\bigr).
#
# Give each of the 441 grid points the same weight. At each point
# compare the two rulers, then average those distances. In the paper's
# integral (Definition 2.3), :math:`\mathrm dV_g` is the amount of
# input space in a small patch of the manifold :math:`\mathcal M`.
# It determines how much that patch counts.
#
# .. math::
#
#    \begin{aligned}
#    d_{\mathrm{MSA}}(i,j)
#      &=\frac{\int_{\mathcal M}\delta_{ij}(p)\,\mathrm dV_g(p)}
#              {\int_{\mathcal M}\mathrm dV_g(p)},\\
#    \widehat d_{\mathrm{MSA}}(i,j)
#      &=\frac{1}{441}\sum_{q=1}^{441}\delta_{ij}(p_q),\qquad
#    \widehat S_{\mathrm{MSA}}=1-\widehat d_{\mathrm{MSA}}.
#    \end{aligned}
#
# Random draws from the chosen volume also permit an ordinary average.
# For a weighted grid, use the same nonnegative weights for every
# pair and divide by their positive sum. Averaging this way preserves
# the pointwise pseudodistance inequalities (Theorem 2.4).
#
# .. dropdown:: How the hidden meshes are drawn
#
#    A **geodesic** runs locally straight according to the hidden
#    metric. Let :math:`p(t)` trace its input path at constant metric
#    speed. Its hidden acceleration is perpendicular to every tangent.
#    With :math:`J` the Jacobian of :math:`h`, this means
#
#    .. math::
#
#       J(p(t))^\top\frac{\mathrm d^2}{\mathrm dt^2}h(p(t))=0.
#
#    We integrate six paths from the same starting points and
#    directions in each network, stopping at the square's edge.
#    The diamonds mark sector midpoints at radius 0.65. Sector
#    :math:`k` has midpoint angle :math:`2\pi(k+1/2)/5`.
#
#    To draw all 256 hidden responses on one page, fit **principal
#    components** to the rich network's centered responses. These
#    are the perpendicular directions of greatest variation.
#    Let :math:`v_1,v_2` be the first two and :math:`\bar h` the
#    rich network's mean. Both panels use the same projection.
#
#    .. math::
#
#       h\longmapsto
#       \bigl(v_1^\top(h-\bar h),\;v_2^\top(h-\bar h)\bigr).
#
# We compute the four fields once, in double precision. To answer
# the opening question, pick :math:`p=(0,0.8)`, directly above the
# center of the disk. Here right is sideways and down points toward
# the center. The diagonal entries of each local ruler give the two
# squared lengths. For equal small steps their hidden length ratio is
#
# .. math::
#
#    \frac{\text{response to a sideways step}}{\text{response to a step toward the center}}
#    =\frac{\sqrt{G_{11}(p)}}{\sqrt{G_{22}(p)}} .

hidden_layers = [net[:-1] for net in nets]
fields = torch.stack([spd.pullback_metric(layer, points) for layer in hidden_layers])
activations = torch.stack([layer(points) for layer in hidden_layers])
pair = (0, 2)
step_point = points.new_tensor([0.0, 0.8])
step_index = (points - step_point).square().sum(-1).argmin()
local = fields[[0, 2], step_index]
sideways_to_inward = (local[:, 0, 0] / local[:, 1, 1]).sqrt()
print(
    f"Sideways / inward at (0, 0.8)   rich {sideways_to_inward[0]:.2f}   "
    f"lazy {sideways_to_inward[1]:.2f}"
)
point_distance = spd.spectral_ratio_distance(fields[0], fields[2])
volumes = torch.linalg.det(fields[[0, 2]]).sqrt()
sector_angles = (torch.arange(K_CLASSES, dtype=torch.float64) + 0.5) * (
    2 * torch.pi / K_CLASSES
)
sector_centers = 0.65 * torch.stack((sector_angles.cos(), sector_angles.sin()), dim=-1)
centers = [hidden_layers[i](sector_centers) for i in pair]
geodesics = []
for i in pair:
    embed, linear, _ = hidden_layers[i]
    paths = demo.geodesic_mesh(linear.weight @ embed.weight, linear.bias)
    geodesics.append([hidden_layers[i](path) for path in paths])
demo.plot_regime_fields(
    points, activations[[0, 2]], centers, point_distance, volumes, geodesics, step_point
)
plt.show()

######################################################################
# `Figure 4 <../../../_images/sphx_glr_tutorial_07_msa_similarity_004.png>`__.
# Start with the two arrows near the top of the disk in panel B.
# At that point, a small sideways step changes the first rich network's
# response **1.17 times** as much as an equally long step toward the
# center. In the first lazy network the factor is **2.00**.
# Both respond more strongly to sideways movement here.
#
# The background color compares the two rulers over all directions.
# The dashed rays divide the five sectors. Distance is 0.051 at the
# center. The largest sampled distance on the disk, 0.528, lies within
# one degree of a boundary on the rim. Large values also run along
# the rim between boundaries.
#
# Panel A uses the two directions in which the rich network's responses
# vary most, its first two principal components (PC 1 and PC 2).
# The thin lines follow the input grid. The heavier curves are
# **geodesics**, paths that run locally straight under each network's
# own ruler. Diamonds mark the sectors. Panel C uses one logarithmic
# scale for both area factors. Their peaks on the square are 65 and 397.
#
# In the paper's networks, rich features stretch space near class
# boundaries (Fig. A11). Our strongest pattern runs from center to rim.
# The authors also compare networks before and after training. They
# find that lazy features stay close to random initialization (Fig. A12).
# Our trained networks make a narrower point. Their activation clouds
# have linear CKA near 0.99, yet their local rulers differ across
# the disk.

######################################################################
# 5. The choice of distance changes the size of the regime gap
# ------------------------------------------------------------
#
# How large is the difference we saw on the disk? Train the same
# network twice and the random seed alone can change what its units
# learn. Start with that seed-to-seed difference. Then compare it
# with what happens when we also change the training regime.
#
# The authors allow “pre-existing distances on the SPD cone, like
# the AIRM or Hilbert metric” (Section 2). We can measure the regime
# gap four ways on the same trained networks and inputs. Which answer
# matters depends on whether an overall change of scale counts.
#
# An entry in the MSA matrix averages local distances. An entry in
# the CKA matrix uses all the activations together. Write :math:`H_i`
# for the matrix with one row of hidden responses per input, and
# :math:`d` for the chosen local distance. On our common grid,
#
# .. math::
#
#    D_{ij}^{(d)}=\frac{1}{441}\sum_{q=1}^{441}
#         d\bigl(G_i(p_q),G_j(p_q)\bigr),\qquad
#    C_{ij}=\mathrm{CKA}(H_i,H_j).
#
# The spectral ratio and Hilbert distance ignore uniform scaling.
# Both use only the smallest and largest relative stretches. AIRM
# measures the relative stretch in every principal direction and
# detects an overall change of scale. The log-Euclidean distance
# compares the logarithms of the two matrices. Changing input units
# on one axis in both networks can change this distance.
# Only the spectral ratio is bounded among these four.
#
# .. dropdown:: Four choices for the local distance
#
#    For two SPD matrices :math:`G,G'`, write :math:`\lambda_a`
#    for the generalized eigenvalues of :math:`Gv=\lambda G'v`.
#    All logarithms are natural. The first two distances use the
#    same ratio on different scales.
#
#    .. math::
#
#       \begin{aligned}
#       d_{\mathrm{SR}}&=1-\sqrt{\lambda_{\min}/\lambda_{\max}},\\
#       d_{\mathrm H}&=\log(\lambda_{\max}/\lambda_{\min}),\\
#       d_{\mathrm{AIRM}}&=\sqrt{\sum_a(\log\lambda_a)^2},\\
#       d_{\text{log-Euclidean}}&=\|\log G-\log G'\|_{\mathrm F}.
#       \end{aligned}
#
#    A matrix logarithm takes the log of each eigenvalue in its own
#    eigenbasis. The Frobenius norm :math:`\|A\|_{\mathrm F}` is the
#    square root of the sum of the squared matrix entries.
#
# pyRiemann supplies the affine-invariant and log-Euclidean functions
# in the code below. Both accept a batch of PyTorch matrices and
# return one distance per input. SPD Learn's
# :func:`~spd_learn.functional.msa_distance` takes their average.
#
# For the curves we take the first rich seed as the reference
# (:math:`R_1`). The other rich seed is :math:`R_2`, and the lazy
# seeds are :math:`L_1,L_2`. For any one distance matrix :math:`D`
# the three points on a curve are
#
# .. math::
#
#    \underbrace{\tfrac12(D_{R_1L_1}+D_{R_1L_2})}
#                _{\text{other regime}},\qquad
#    \underbrace{D_{R_1R_2}}_{\text{same regime}},\qquad
#    \underbrace{D_{R_1R_1}}_{\text{same model}}.

distances = {
    "Spectral ratio": spd.spectral_ratio_distance,
    "Hilbert": spd.hilbert_distance,
    "AIRM": distance_riemann,
    "Log-Euclidean": distance_logeuclid,
}
msa_matrix = spd.spectral_ratio_distance(fields[:, None], fields[None, :]).mean(-1)
cka_matrix = torch.tensor(
    [[demo.linear_cka(x, y) for y in activations] for x in activations],
    dtype=torch.float64,
)
ref_distances = {
    method: torch.stack(
        [spd.msa_distance(fields[0], other, distance=fn) for other in fields]
    )
    for method, fn in distances.items()
}
groups = {
    name: [row[2:].mean().item(), row[1].item(), row[0].item()]
    for name, row in ref_distances.items()
    if name != "Log-Euclidean"
}
cka_gap = 1 - cka_matrix[0]
groups["1 − CKA"] = [cka_gap[2:].mean().item(), cka_gap[1].item(), cka_gap[0].item()]
print(
    f"Rich–lazy distance {msa_matrix[0, 2]:.2f}, rich–rich {msa_matrix[0, 1]:.2f}, "
    f"lazy–lazy {msa_matrix[2, 3]:.2f}; rich–lazy linear CKA {cka_matrix[0, 2]:.3f}"
)
demo.plot_hierarchy(msa_matrix, cka_matrix, groups)
plt.show()

######################################################################
# `Figure 5 <../../../_images/sphx_glr_tutorial_07_msa_similarity_005.png>`__.
# R1 and R2 denote the two rich seeds, L1 and L2 the
# two lazy seeds. Solid boxes enclose comparisons within each regime.
# The dotted outer border encloses all four models on the same task.
# The paper's Figure 6 also varies the task and stage of training.
#
# Read across the first row of panels A and B. MSA distance grows
# from 0.047 (R1 to R2) to 0.395 (R1 to L1), while R1 and L1 still
# have linear CKA similarity 0.988. The distance between the two
# lazy seeds is 0.08. In this run the rich and lazy networks are
# farther from each other than two seeds within either regime.
#
# In panel C, “other regime” averages R1's distances to L1 and L2.
# “Same regime” compares R1 to R2, and “same model” compares R1 to
# itself. We plot :math:`1-C_{ij}` so that zero means agreement
# for every curve. The table gives the individual pairs.
#
# .. list-table:: Mean pointwise distance from rich seed 1
#    :header-rows: 1
#
#    * - Local distance
#      - To rich seed 2
#      - To lazy seed 1
#    * - Spectral ratio
#      - 0.047
#      - 0.395
#    * - Hilbert
#      - 0.097
#      - 1.046
#    * - Affine-invariant
#      - 0.072
#      - 1.403
#    * - Log-Euclidean
#      - 0.072
#      - 1.403
#
# The last two rows agree to the precision shown for these fields.
# Passing a distance function to :func:`~spd_learn.functional.msa_distance`
# applies it at every matched point. The same argument accepts the
# Bures–Wasserstein, log-Cholesky and power-Cholesky distances in
# :mod:`spd_learn.functional.metrics`, or generalized Bures–Wasserstein
# with a specified reference matrix.
#
# .. dropdown:: Where nonlinear CKA meets the pullback metric
#
#    Appendix A1.7 studies dense sampling and a radial basis function
#    kernel whose width tends to zero. On a compact input manifold,
#    the normalized alignment involves an integral of the function
#
#    .. math::
#
#       f(G,G')=\frac{1}{\sqrt{\det\bigl((G+G')/2\bigr)}}.
#
#    The function measures inverse area (inverse volume in higher
#    dimensions). Even comparing a metric to itself gives
#    :math:`f(G,G)=1/\sqrt{\det G}`, which varies with its scale.
#    This explains why it cannot serve as a local distance. The full
#    alignment has separate normalization factors for the two fields.

for name, row in ref_distances.items():
    print(f"{name:15s}   rich–rich {row[1].item():.3f}   rich–lazy {row[2].item():.3f}")

######################################################################
# 6. Matching the scales fixes the distance between two Fisher metrics
# --------------------------------------------------------------------
#
# So far we paired each input with the same point on the disk. The
# choice is less obvious when two models predict distributions. Suppose
# two researchers describe their measurement errors as “scale one.”
# One fits a Gaussian. The other fits a Laplace distribution, which
# gives more weight to large errors. For the Gaussian, scale one means
# a standard deviation of one. For the Laplace, it means :math:`\sqrt 2`.
# Do we compare the reported scales or the same spread?
#
# Pick a center and a scale. Together they specify a distribution.
# The collection of these distributions is a **statistical manifold**.
# Now hold one observed error :math:`x` fixed. How much would a small
# change in the center or scale change its log density? The two
# rates of change make up the **score** :math:`u_\eta(x)`, where
# :math:`\eta` stands for the two parameters.
#
# Multiply the score by its transpose to get a matrix, as we did
# with the Jacobian in Figure 2. One observation gives a matrix of
# rank at most one. Its average over observations drawn from the
# model is the **Fisher information**, which can have full rank.
#
# .. math::
#
#    u_\eta(x)=\nabla_\eta\log p_\eta(x),\qquad
#    F(\eta)=\mathbb E_{X\sim p_\eta}
#              \bigl[u_\eta(X)u_\eta(X)^\top\bigr].
#
# For a regular, identifiable model this gives a Riemannian metric.
# First pair distributions with the same location :math:`\mu` and
# the same numerical value :math:`s>0` of their native scales. Write
# :math:`b` for the Laplace scale, so this choice sets :math:`b=s`.
# In the order (location, scale) their Fisher matrices are
#
# .. math::
#
#    F_{\mathrm G}(\mu,s)=s^{-2}\operatorname{diag}(1,2),\qquad
#    F_{\mathrm L}(\mu,b=s)=s^{-2}\operatorname{diag}(1,1).
#
# A small location change therefore has the same squared length in
# both models. For the same change in scale the Gaussian gives twice
# the squared length. The common factor :math:`s^{-2}` drops out of
# the two matrices. Their generalized eigenvalues are 1 and 2 at
# every location and scale.
#
# .. math::
#
#    d_{\mathrm{SR}}=1-\sqrt{1/2},\qquad
#    d_{\mathrm H}=\log 2.
#
# .. dropdown:: From the two densities to their Fisher matrices
#
#    Let :math:`z=(x-\mu)/s` for the Gaussian and :math:`w=(x-\mu)/b`
#    for the Laplace. Differentiating their log densities gives the
#    scores in native coordinates.
#
#    .. math::
#
#       \begin{aligned}
#       p_{\mathrm G}(x)&=\frac{e^{-z^2/2}}{s\sqrt{2\pi}},
#       &u_{\mathrm G}(x)&=\frac{1}{s}(z,\,z^2-1)^\top,\\
#       p_{\mathrm L}(x)&=\frac{e^{-|w|}}{2b},
#       &u_{\mathrm L}(x)&=\frac{1}{b}(\operatorname{sign} w,\,|w|-1)^\top.
#       \end{aligned}
#
#    The Gaussian residual has mean square one, and its square has
#    variance two. For the Laplace, :math:`|w|` has mean and variance
#    one. Reflection about :math:`\mu` makes the two cross terms zero.
#
# Now pair the distributions by **standard deviation**, as in the
# paper's Figure 8. Keep the Gaussian scale at :math:`s`, and set
# the Laplace scale to :math:`b=s/\sqrt 2`. A unit step in the
# shared :math:`s` coordinate changes :math:`b` by only
# :math:`1/\sqrt 2`. The matrix :math:`T` records this change of
# coordinates for the Laplace family. The chain rule gives
#
# .. math::
#
#    F_{\mathrm L}^{(\mu,s)}
#      =T^\top F_{\mathrm L}(\mu,s/\sqrt 2)T
#      =s^{-2}\operatorname{diag}(2,1),\qquad
#    T=\operatorname{diag}(1,1/\sqrt 2).
#
# The two relative eigenvalues are now :math:`1/2` and 2, so the
# spectral-ratio distance is :math:`1-\sqrt{(1/2)/2}=0.5`.
# The comparison changes because we paired different distributions.
# Relabeling the coordinates of both families together would preserve
# the distance, just as relabeling both sheets preserved their angle.
#
# We check seven scales from 0.5 to 2. The matrices are diagonal,
# so we can also read their relative eigenvalues from the ratios
# of corresponding diagonal entries.

scales = torch.linspace(0.5, 2, 7, dtype=torch.float64)
gaussian = torch.diag(eye.new_tensor([1, 2])) / scales[:, None, None].square()
laplace = eye / scales[:, None, None].square()
laplace_matched = torch.diag(eye.new_tensor([2, 1])) / scales[:, None, None].square()
fisher_sr = spd.spectral_ratio_distance(gaussian, laplace)
fisher_h = spd.hilbert_distance(gaussian, laplace)
matched_sr = spd.spectral_ratio_distance(gaussian, laplace_matched)
eigenvalues = gaussian.diagonal(dim1=-2, dim2=-1) / laplace.diagonal(dim1=-2, dim2=-1)
print(
    f"Native scales   eigenvalues {eigenvalues[0].tolist()}   spectral ratio "
    f"{fisher_sr.min():.4f}–{fisher_sr.max():.4f}   Hilbert {fisher_h[0]:.4f}   "
    f"matched standard deviations {matched_sr[0]:.4f}"
)
demo.plot_fisher(scales, gaussian, laplace, fisher_sr, fisher_h, matched_sr)
plt.show()

######################################################################
# `Figure 6 <../../../_images/sphx_glr_tutorial_07_msa_similarity_006.png>`__.
# In panels A and B, doubling the native scale halves
# each ellipse axis. The Gaussian stays elongated in the scale direction
# and the Laplace remains circular. In panel C the dashed lines give the
# analytic predictions. Every marker is a distance computed from two
# matrices. Matching native scales gives a spectral-ratio distance of
# 0.293 at every point. Matching standard deviations gives 0.500.
#
# The authors also followed Fisher geometry over diffusion time and
# guidance strength in Stable Diffusion XL. They compared residual
# layers of ResNet18 on a curved slice of ImageNet. These larger
# experiments used an A100 GPU and are not reproduced here (Fig. 10
# and App. A3.5 of :cite:t:`caycogajic2026geometry`).

######################################################################
# Summary and Practical Limits
# ----------------------------
#
# - Linear CKA gave the higher score to the stretched sheet. MSA
#   gave the roll a perfect score. Its grid kept the same lengths
#   and angles as the original.
# - At the marked point on the disk, both classifiers respond more to
#   a sideways step than to one toward the center. The effect is
#   stronger in the lazy network, even though both get over 99% of
#   the labels right. Across the square the four networks group by
#   training regime.
# - At equal native scale, the spectral-ratio distance between the two
#   Fisher matrices stays at :math:`1-1/\sqrt 2` everywhere. At equal
#   standard deviation it is 0.5.
#
# For a new pair of networks, four choices affect what the score means.
#
# - **Access and inputs.** Identify corresponding points on a known,
#   usually low-dimensional manifold. Differentiation needs a white-box
#   representation map. Fitting one to recorded activations may need
#   dense sampling. Linear CKA and representational similarity analysis
#   (RSA) can work directly with sparse matched activations.
# - **Measure.** Choose which inputs should count. A sample average
#   emphasizes frequently sampled inputs. Draw from the intended
#   volume or supply integration weights for that volume.
# - **Rank.** Check that the Jacobian has independent columns. A lost
#   input direction makes the pullback singular. Adding a small number
#   to the diagonal (``jitter``) changes the measured geometry. The
#   examples here use zero jitter.
# - **Information retained.** Proportional metrics have zero
#   spectral-ratio distance. In one dimension every pair is
#   proportional. In three or more dimensions a middle eigenvalue can
#   move without changing the distance to a reference. Inspect area
#   or volume to recover scale, or use AIRM for the full spectrum.
#
# Appendix A2.1 of the supplied preprint describes a forthcoming
# package. We checked the formulas against analytic examples,
# invariances and the ordering of the reduced experiment.
#
# :func:`~spd_learn.functional.pullback_metric` takes derivatives at
# many inputs in one call. SPDNet's bilinear layer supports this.
# Its full classifier currently needs a separate derivative at each input.
#
# Choose the readings that answer your question. In our
# :class:`~spd_learn.models.SPDNet` example, reading just the two
# output powers turned a right angle into 59°. Keeping the full
# covariance preserved the angle.
#
# .. seealso::
#
#    - :ref:`tutorial-gevd-loewner`
#    - :ref:`spd-concepts-tutorial`
#    - :ref:`tutorial-numerical-precision`
#
# .. dropdown:: Run the example on your computer
#
#    Use an environment with this checkout of SPD Learn installed.
#    Skip the notebook's package-install cell when using this environment.
#    Place :download:`msa_tutorial_utils.py <../../../../../examples/paper_reproductions/msa_tutorial_utils.py>`
#    and :download:`gevd_tutorial_utils.py <../../../../../examples/paper_reproductions/gevd_tutorial_utils.py>`
#    beside the downloaded tutorial or notebook. All figures use
#    generated data and run on the CPU.
#
# References
# ----------
#
# .. bibliography::
#    :filter: docname in docnames
