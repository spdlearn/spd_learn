# Copyright (c) 2024-now SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause
"""Figures for the iMuon paper walkthrough."""

import json

from uuid import uuid4

import matplotlib.pyplot as plt
import numpy as np

from gevd_tutorial_utils import (
    SPD_BLUE,
    SPD_GREY,
    SPD_ORANGE,
    _ellipse_svg_path,
    _widget_card,
    plot_series_comparison,
    style_axes,
)
from matplotlib.colors import CenteredNorm


def plot_gain(gains, intrinsic, ambient):
    """Show the recovered variance in the first sensor's original units."""
    _, ax = plt.subplots(figsize=(6.6, 3.0), layout="constrained")
    plot_series_comparison(
        np.asarray(gains),
        [
            dict(y=intrinsic[:, 0, 0], label="iMuon", color=SPD_BLUE, marker="o"),
            dict(
                y=ambient[:, 0, 0], label="Muon", color=SPD_ORANGE, ls="--", marker="s"
            ),
        ],
        xlabel="Gain on the first sensor",
        ylabel="Variance after one step\n(original units)",
        legend_loc="center right",
        ax=ax,
    )
    ax.set(xticks=[1, 2, 3, 4], yticks=[0.5, 0.65, 0.8, 0.95], ylim=(0.45, 1.0))
    style_axes(ax)


def gain_explorer(gains, intrinsic, ambient):
    """Use the measured covariance matrices as frames for a keyboard-operated slider."""
    uid = f"imuon_{uuid4().hex[:10]}"
    frames = [
        {
            "paths": [_ellipse_svg_path(matrix, 130, 92, 56) for matrix in (a, b)],
            "gain": f"{gain:g}×",
            "values": f"iMuon {a[0, 0]:.3f} · Muon {b[0, 0]:.3f}",
        }
        for gain, a, b in zip(gains, intrinsic, ambient)
    ]
    last = len(frames) - 1
    frame = frames[last]
    svg = f"""
      <title>Covariance contours in the original sensor units</title>
      <path d="M38 92h184 M130 7v170" fill="none" stroke="#d1d5db"/>
      <path data-contour d="{frame["paths"][0]}" fill="none" stroke="{SPD_BLUE}" stroke-width="3"/>
      <path data-contour d="{frame["paths"][1]}" fill="none" stroke="{SPD_ORANGE}"
            stroke-width="2.5" stroke-dasharray="6 3"/>
      <text x="200" y="108" font-size="11">Sensor 1</text>
      <text x="144" y="13" font-size="11">Sensor 2</text>"""
    controls = f"""
      <style>@media print {{ #{uid} [data-control] {{ display:none }} }}</style>
      <div data-control hidden>
        <label for="{uid}_gain">Gain on sensor 1</label>
        <input id="{uid}_gain" type="range" min="0" max="{last}" value="{last}"
               aria-valuetext="{frame["gain"]}" style="width:100%">
      </div>
      <div aria-live="polite" aria-atomic="true">
        <strong data-gain>{frame["gain"]}</strong> · Variance in original units<br>
        <span data-values>{frame["values"]}</span>
      </div>"""
    script = f"""
      const root = document.getElementById("{uid}");
      const slider = root.querySelector("input");
      const frames = {json.dumps(frames, separators=(",", ":"))};
      slider.addEventListener("input", () => {{
        const frame = frames[slider.value];
        root.querySelectorAll("[data-contour]").forEach((path, i) =>
          path.setAttribute("d", frame.paths[i]));
        root.querySelector("[data-gain]").textContent = frame.gain;
        root.querySelector("[data-values]").textContent = frame.values;
        slider.setAttribute("aria-valuetext", frame.gain);
      }});
      root.querySelector("[data-control]").hidden = false;"""
    return _widget_card(
        uid,
        "Change the sensor gain",
        "The horizontal axis measures sensor 1. The solid contour shows iMuon. "
        "The dashed contour shows Muon. Both use the original units.",
        svg,
        controls,
        script,
        svg_w=260,
        svg_h=184,
    )


def plot_directions(eigenvalues, weights):
    """Compare signed components in a common eigenbasis and on a common scale."""
    _, axes = plt.subplots(1, 3, figsize=(8.0, 2.9), sharey=True, layout="constrained")
    rows = np.arange(len(eigenvalues))
    for ax, (norm, values) in zip(axes, weights.items()):
        ax.axvline(0, color=SPD_GREY, lw=0.8)
        ax.barh(rows, values, height=0.44, color=SPD_BLUE)
        ax.plot(values, rows, "o", ms=4, color=SPD_BLUE)
        ax.set(title=norm.capitalize(), xlim=(-1.15, 1.15), xticks=[-1, 0, 1])
    axes[0].set_yticks(rows, [f"{v:+g}" if v else "0" for v in eigenvalues])
    axes[0].invert_yaxis()
    axes[0].set_ylabel("Scaled gradient eigenvalue")
    axes[1].set_xlabel("Signed component of the unit step")
    style_axes(axes, grid_axis="none")


def plot_descriptor(image, covariance, distances):
    """Follow one training image from pixels to class distances."""
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 3.0), layout="constrained")
    pixels, matrix, scores = axes
    pixels.imshow(image, cmap="gray_r", vmin=0, vmax=1, interpolation="nearest")
    heat = matrix.imshow(
        covariance, cmap="RdBu_r", norm=CenteredNorm(), interpolation="nearest"
    )
    fig.colorbar(heat, ax=matrix, shrink=0.67, label="Covariance")
    for ax, title, xname in (
        (pixels, "Training image", "Pixel column"),
        (matrix, "Row covariance", "Pixel row"),
    ):
        ax.set(title=title, xlabel=xname, ylabel="Pixel row")
        ax.set_xticks([0, 3, 7], ["1", "4", "8"])
        ax.set_yticks([0, 3, 7], ["1", "4", "8"])
    nearest = int(distances.argmin())
    scores.bar(
        range(len(distances)),
        distances,
        color=[
            SPD_BLUE if digit == nearest else SPD_GREY
            for digit in range(len(distances))
        ],
    )
    scores.set(
        title="Initial prototypes",
        xlabel="Digit",
        ylabel="AIRM distance",
        xticks=range(10),
    )
    style_axes(scores)


def plot_validation(histories):
    """Compare the norm-matched prototype fits on the same validation set."""
    _, axes = plt.subplots(1, 3, figsize=(9.0, 3.1), sharey=True, layout="constrained")
    for ax, (norm, pair) in zip(axes, histories.items()):
        curves = [
            dict(label=name, y=100 * np.asarray(values), color=color, ls=ls)
            for (name, values), color, ls in zip(
                pair.items(), (SPD_ORANGE, SPD_BLUE), ("--", "-")
            )
        ]
        plot_series_comparison(
            np.arange(len(curves[0]["y"])),
            curves,
            ax=ax,
            panel_title=norm.capitalize(),
            xlabel="Epoch",
            legend_loc="upper left",
        )
    axes[0].set_ylabel("Validation accuracy (%)")
    style_axes(axes)
