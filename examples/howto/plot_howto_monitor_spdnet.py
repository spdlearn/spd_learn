# Copyright (c) 2024-now SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause

"""
.. _howto-monitor-spdnet:

How to Monitor SPDNet During Training
=====================================

The :class:`~spd_learn.SPDMonitor` can help during training by capturing
the statistics of each SPD layer over every epoch. It can report
pre-defined metrics such as the minimum eigenvalue and condition number,
as well as custom metrics.

To illustrate its use, we simulate a channel fault in synthetic
trials and use :class:`~spd_learn.SPDMonitor` to monitor the covariance
matrices across epochs.

"""

######################################################################
# Synthetic Trials with a Channel Fault
# ------------------------------------------------
#
# We generate 32 synthetic trials with three channels and 128 time samples,
# that is ``(32,3,128)``, having two classes of equal size. The first two
# channels are independent Gaussian noise, while the third channel is a
# mixture of the first channel and independent noise. The mixing weight increases
# from 0 to 0.99 across epochs, simulating a channel fault.
#

import matplotlib.pyplot as plt
import torch

from spd_learn import SPDMonitor, SPDNet


torch.manual_seed(42)
labels = torch.arange(32) % 2
trials = torch.randn(32, 3, 128)
trials[torch.arange(32), labels] *= 2
mixing = [0.0] * 4 + [0.2, 0.4, 0.6, 0.75, 0.85, 0.9, 0.95, 0.98, 0.99]


def mix_channels(weight):
    x = trials.clone()
    x[:, 2] = weight * trials[:, 0] + (1 - weight) * trials[:, 2]
    return x


######################################################################
# Adding a Custom metric
# -------------------------------
#
# Let us construct a metric that tests whether two channels carry the same signal.
# For this we can compute the largest absolute correlation between distinct
# channels in each trial.
#


def peak_corr(x):
    std = x.diagonal(dim1=-2, dim2=-1).sqrt()
    corr = x / (std.unsqueeze(-1) * std.unsqueeze(-2))
    return corr.triu(diagonal=1).abs().amax(dim=(-2, -1))


######################################################################
# Monitoring the Training
# ------------------------
#
# We can pass ``metrics`` to the :class:`~spd_learn.SPDMonitor` to include
# our custom metric alongside the built-in metrics. By setting ``every_n_steps=2``,
# we sample the SPD layers every two batches. With ``verbose=True``, we print the
# running epoch summary after each sampled forward.
#
# Call ``end_epoch()`` after each epoch. Otherwise, subsequent batches keep
# accumulating in the same history entry.
# You can also call ``reset()`` to clear the history if needed.

model = SPDNet(n_chans=3, n_outputs=2, subspacedim=3, threshold=1e-3)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
metrics = [
    "min_eigenvalue",
    "condition_number",
    "effective_rank",
    "rectification_rate",
    peak_corr,
]

with SPDMonitor(model, every_n_steps=2, metrics=metrics, verbose=True) as monitor:
    for weight in mixing:
        inputs = mix_channels(weight)
        for x, y in zip(inputs.split(8), labels.split(8)):
            optimizer.zero_grad()
            loss = torch.nn.functional.cross_entropy(model(x), y)
            loss.backward()
            optimizer.step()
        monitor.end_epoch()


######################################################################
# Plot the changes across epochs
# ------------------------------
#
# Each snapshot has keys ``(phase, layer, dimension)``, and unavailable
# metrics are ``None`` (for example, layers without a rectification floor
# report no rectification rate). The dotted line marks the start of the fault.

history = monitor.history
for name, value in history[-1]["train", "cov", 3].items():
    print(f"{name}: {value}")


def series(layer, metric):
    return [rows["train", layer, 3][metric] for rows in history]


epochs = range(1, len(history) + 1)
fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True, layout="constrained")
correlation, rank, condition, clipping = axes.flat

correlation.plot(epochs, series("cov", "peak_corr"), "o-", color="teal")
correlation.set(title="Strongest channel correlation", ylim=(0, 1.05))
rank.plot(epochs, series("cov", "effective_rank"), "o-", color="teal")
rank.set(title="Effective rank of the covariance")

for layer, style in [("bimap", "o-"), ("reeig", "x--")]:
    condition.semilogy(epochs, series(layer, "condition_number"), style, label=layer)
condition.set(title="Condition number before and after ReEig", xlabel="Epoch")
condition.legend()

rates = series("reeig", "rectification_rate")
clipping.bar(epochs, [100 * rate for rate in rates], color="darkorange")
clipping.set(title="Eigenvalues clipped by ReEig (%)", xlabel="Epoch")
for ax in axes.flat:
    ax.axvline(4.5, color="0.5", linestyle=":")
    ax.grid(axis="y", alpha=0.25)
plt.show()

######################################################################
# Check the diagnosis at fixed weights
# ------------------------------------
#
# Run the final model on the faulty trials and on the original trials,
# using a fresh monitor for each pass so the statistics stay separate. Only
# ``peak_corr`` and ``rectification_rate`` are needed here.

model.eval()
with torch.no_grad():
    for name, batch in [("Faulty", mix_channels(mixing[-1])), ("Original", trials)]:
        with SPDMonitor(
            model, max_samples=len(batch), metrics=[peak_corr, "rectification_rate"]
        ) as check:
            model(batch)
        rows = check.statistics()
        corr = rows["eval", "cov", 3]["peak_corr"]
        rate = rows["eval", "reeig", 3]["rectification_rate"]
        print(f"{name}: peak correlation {corr:.5f}, {rate:.1%} rectified")

######################################################################
# Restoring the independent channel removes clipping with the same weights
# and threshold. On real data, check channel selection and preprocessing
# when conditioning deteriorates at the covariance layer. If the input
# stays stable and κ rises only after BiMap, inspect the projection first.
# For more on choosing a floor, see :ref:`tutorial-numerical-precision`.
