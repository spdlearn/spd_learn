# Copyright (c) 2024-now SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause
"""Geometry experiments and figures for the metric similarity analysis tutorial."""

import json

from uuid import uuid4

import matplotlib.pyplot as plt
import numpy as np
import torch

from gevd_tutorial_utils import (
    SPD_BLUE,
    SPD_GREY,
    SPD_INK,
    SPD_MUTED,
    SPD_ORANGE,
    SPD_PURPLE,
    _ellipse_svg_path,
    _widget_card,
    plot_grouped_bars,
    plot_series_comparison,
    spd_ellipse,
    style_axes,
)
from matplotlib.collections import PolyCollection
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Rectangle
from matplotlib.ticker import NullLocator, ScalarFormatter

from spd_learn.functional import (
    airm_distance,
    hilbert_distance,
    msa_similarity,
    pullback_metric,
    spectral_ratio_distance,
)


_TRIANGLE = ((-0.58, -0.75), (0.12, -0.75), (-0.58, -0.18))


def linear_cka(x, y):
    """Alignment of centered Gram matrices, computed in feature space."""
    x, y = x - x.mean(0), y - y.mean(0)
    return ((x.mT @ y).norm().square() / ((x.mT @ x).norm() * (y.mT @ y).norm())).item()


def sheet_map(p, mode, amount):
    """Bend or stretch a sheet, keeping the same material coordinates."""
    u, v = p.unbind(-1)
    if amount == 0:
        return torch.stack((u, v, torch.zeros_like(u)), dim=-1)
    if mode == "warp":
        return torch.stack(
            (u * (1 + amount * v.square()), v, torch.zeros_like(u)), dim=-1
        )
    curvature = 3 * amount
    return torch.stack(
        ((curvature * u).sin() / curvature, v, (1 - (curvature * u).cos()) / curvature),
        dim=-1,
    )


def plot_sheets(points, embeddings, cka, msa):
    """Trace a material triangle on three embedded sheets and compare the scores."""
    fig = plt.figure(figsize=(10.4, 3.05))
    layout = fig.add_gridspec(
        1,
        2,
        width_ratios=(2.6, 1),
        left=0.055,
        right=0.99,
        top=0.82,
        bottom=0.20,
        wspace=0.22,
    )
    sheets = fig.add_subplot(layout[0])
    bars = fig.add_subplot(layout[1])
    style_axes([sheets, bars], panel_letters=("A", "B"))
    sheets.texts[0].set_x(-0.055)
    sheets.set_axis_off()
    sheets.set_title("The same triangle on three sheets", loc="left", pad=10)
    sheets.set(xlim=(0, 3), ylim=(0, 1))

    # Sort the visible faces in the orthographic view, including the far side of the roll.
    grid = points.reshape(len(torch.unique(points[:, 0])), -1, 2)[::2, ::2]
    corners = points.new_tensor(_TRIANGLE)
    t = torch.linspace(0, 1, 32, dtype=points.dtype, device=points.device)
    edges = torch.lerp(corners[:, None], corners.roll(-1, 0)[:, None], t[None, :, None])
    cells = torch.stack(
        (grid[:-1, :-1], grid[1:, :-1], grid[1:, 1:], grid[:-1, 1:]), dim=2
    ).reshape(-1, 4, 2)
    fine = torch.linspace(0, 1, 9, dtype=points.dtype, device=points.device)[:-1]
    boundaries = torch.lerp(
        cells[:, :, None], cells.roll(-1, 1)[:, :, None], fine[None, None, :, None]
    ).flatten(1, 2)
    cameras = [(0.38, -0.67, 0.64), (-0.67, -0.65, -0.40), (0.38, -0.67, 0.64)]
    for i, (embed, name, view) in enumerate(
        zip(embeddings, ("Plane", "Rolled", "Warped"), cameras)
    ):
        ax = sheets.inset_axes([i / 3, 0.02, 1 / 3, 0.94])
        eye = np.asarray(view) / np.linalg.norm(view)
        right = np.cross([0, 0, 1], eye)
        right /= np.linalg.norm(right)
        camera = np.stack([right, np.cross(eye, right), eye], axis=1)
        faces = embed(boundaries).detach().numpy() @ camera
        quads = faces[:, :: len(fine)]
        normals = np.cross(quads[:, 1] - quads[:, 0], quads[:, 3] - quads[:, 0])
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        tone = (
            0.28 + 0.18 * (1 - abs(normals[:, 2])) + 0.10 * (1 - cells[:, 0, 1].numpy())
        )
        if name == "Rolled":
            tone += 0.20 * (normals[:, 2] > 0)
        order = np.argsort(quads[:, :, 2].mean(axis=1))
        ax.add_collection(
            PolyCollection(
                faces[order, :, :2],
                facecolors=plt.cm.Blues(tone[order]),
                edgecolors="white",
                linewidths=0.55,
            )
        )
        if name == "Rolled":
            rim = torch.stack(
                (
                    torch.linspace(-1, 1, 100, dtype=points.dtype),
                    -torch.ones(100, dtype=points.dtype),
                ),
                dim=1,
            )
            ax.plot(
                *(embed(rim).detach().numpy() @ camera)[:, :2].T, color=SPD_BLUE, lw=1.2
            )
        border = (embed(edges).reshape(-1, 3).detach().numpy() @ camera)[:, :2]
        ax.plot(*border.T, color="white", lw=3.5)
        ax.plot(*border.T, color=SPD_INK, lw=1.9)
        ax.plot(*border[0], "o", color=SPD_ORANGE, mec=SPD_INK, mew=0.7, ms=5)
        du, dv = torch.func.jacrev(embed)(corners[0]).mT
        angle = torch.rad2deg(torch.acos((du @ dv) / (du.norm() * dv.norm())))
        ax.set_aspect("equal")
        ax.autoscale_view()
        ax.margins(0.035)
        ax.set_axis_off()
        sheets.text(
            (i + 0.5) / 3,
            0.01,
            f"{name}  {angle:.0f}°",
            transform=sheets.transAxes,
            ha="center",
            va="top",
            color=SPD_INK,
        )

    plot_grouped_bars(
        ["Plane–roll", "Plane–warp"],
        [
            {"label": "CKA", "values": cka, "color": SPD_BLUE, "alpha": 0.75},
            {"label": "MSA", "values": msa, "color": SPD_ORANGE},
        ],
        panel_title="Similarity to the plane",
        ylabel="Similarity",
        ax=bars,
    )
    bars.get_legend().remove()
    bars.set(ylim=(0, 1), yticks=[0, 0.5, 1])
    for container in bars.containers:
        bars.bar_label(
            container,
            fmt="%.3f",
            label_type="edge",
            padding=-13,
            color=SPD_INK,
            fontsize=9.2,
        )
        for bar in container:
            bars.text(
                bar.get_x() + bar.get_width() / 2,
                0.06,
                container.get_label(),
                color=SPD_INK,
                ha="center",
                va="bottom",
                fontsize=9.2,
            )
    return fig


def plot_pullback(points, mapping, marked, jacobian, field):
    """Map two input tangents and display stretches in their original coordinates."""
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.35))
    fig.subplots_adjust(left=0.065, right=0.915, top=0.83, bottom=0.19, wspace=0.37)
    style_axes(axes, panel_letters=("A", "B", "C"), grid_axis="none")
    n = len(torch.unique(points[:, 0]))
    grid = points.reshape(n, -1, 2)
    tangents = 0.43 * np.eye(2)
    for i, (ax, mesh, mark, arrows, prefix) in enumerate(
        zip(
            axes,
            [grid, mapping(grid)],
            [marked, mapping(marked)],
            [tangents, jacobian.detach().numpy() @ tangents],
            ["", "J"],
        )
    ):
        mesh = mesh.detach().numpy()
        for strands in [mesh[::2], mesh.transpose(1, 0, 2)[::2]]:
            for line in strands:
                ax.plot(*line.T, color=SPD_BLUE, lw=0.8, alpha=0.53)
        mark = mark.detach().numpy()
        for j, (direction, color) in enumerate(zip(arrows.T, [SPD_BLUE, SPD_ORANGE])):
            tip = mark + direction
            ax.annotate(
                "",
                xy=tip,
                xytext=mark,
                arrowprops={
                    "arrowstyle": "-|>",
                    "color": color,
                    "lw": 2,
                    "mutation_scale": 14,
                    "shrinkA": 0,
                    "shrinkB": 0,
                },
            )
            ax.annotate(
                f"${prefix}v_{j + 1}$",
                tip,
                xytext=(4, 1 if j == 0 else 3),
                textcoords="offset points",
            )
        angles = np.unwrap(np.arctan2(arrows[1], arrows[0]))
        arc = np.linspace(*angles, 32)
        ax.plot(
            mark[0] + 0.13 * np.cos(arc),
            mark[1] + 0.13 * np.sin(arc),
            color=SPD_INK,
            lw=0.8,
        )
        midpoint = angles.mean()
        label = mark + 0.29 * np.array([np.cos(midpoint), np.sin(midpoint)])
        ax.text(
            *label,
            f"{np.rad2deg(abs(angles[1] - angles[0])):.0f}°",
            ha="center",
            va="center",
            fontsize=9.2,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.7},
        )
        ax.plot(*mark, "o", color=SPD_INK, mec="white", mew=0.8, ms=5.7)
        ax.set(
            xlabel=(r"$u$" if i == 0 else r"$h_1$"),
            ylabel=(r"$v$" if i == 0 else r"$h_2$"),
        )

    ax = axes[2]
    centers = grid[2::4, 2::4].reshape(-1, 2).numpy()
    metrics = field.reshape(n, -1, 2, 2)[2::4, 2::4].reshape(-1, 2, 2).detach().numpy()
    scale = 0.165 / np.sqrt(np.linalg.eigvalsh(metrics).max())
    contours = [
        p + scale * spd_ellipse(g, n_pts=64).T for p, g in zip(centers, metrics)
    ]
    glyphs = PolyCollection(
        contours, cmap="Oranges", edgecolors=SPD_INK, linewidths=0.6
    )
    areas = np.sqrt(np.linalg.det(metrics))
    glyphs.set_array(areas)
    upper_area = np.ceil(2 * areas.max()) / 2
    glyphs.set_clim(0, upper_area)
    ax.add_collection(glyphs)
    ax.plot(*marked.detach().numpy(), "o", color=SPD_INK, mec="white", ms=5.7, mew=0.8)
    marked_area = abs(np.linalg.det(jacobian.detach().numpy()))
    ax.annotate(
        f"{marked_area:.2f}×",
        marked,
        xytext=(-6, 11),
        textcoords="offset points",
        ha="right",
        va="bottom",
        fontsize=9.2,
        arrowprops={"arrowstyle": "-", "color": SPD_INK, "lw": 0.8},
    )
    ax.set(xlabel=r"$u$", ylabel=r"$v$")
    for ax, title in zip(
        axes, ("Input tangents", "Pushed-forward tangents", "Local stretches")
    ):
        ax.set(
            aspect="equal",
            xlim=(-1.13, 1.13),
            ylim=(-1.13, 1.13),
            xticks=[-1, 0, 1],
            yticks=[-1, 0, 1],
        )
        ax.set_title(title, loc="left", pad=10)
    colorbar = fig.colorbar(glyphs, cax=axes[2].inset_axes([1.08, 0.03, 0.043, 0.94]))
    colorbar.set_ticks(np.linspace(0, upper_area, 4))
    colorbar.set_label(r"Area factor $\sqrt{\det G}$")
    return fig


def plot_spectral(
    angles, stretches, angle_sims, stretch_sims, slice_distances, counter_distances
):
    """Compare two slices of the SPD cone and expose the unused middle eigenvalue."""
    angles, stretches = np.asarray(angles), np.asarray(stretches)
    fig, ((phase, stretch), (sweep, middle)) = plt.subplots(
        2,
        2,
        figsize=(10.4, 6.55),
        gridspec_kw={"height_ratios": [1.18, 1]},
    )
    fig.subplots_adjust(
        left=0.085, right=0.94, bottom=0.095, top=0.93, wspace=0.47, hspace=0.55
    )
    style_axes([phase, stretch], panel_letters=("A", "B"), grid_axis="none")
    style_axes([sweep, middle], panel_letters=("C", "D"), grid_axis="y")

    for ax, x, values in (
        (phase, angles, angle_sims),
        (stretch, stretches, stretch_sims),
    ):
        im = ax.pcolormesh(
            x,
            x,
            np.asarray(values),
            shading="nearest",
            cmap="Oranges",
            vmin=0,
            vmax=1,
            rasterized=True,
        )
        ax.set_xlim(x[0], x[-1])
        ax.set_ylim(x[0], x[-1])
        ax.set_box_aspect(1)
        ax.set_anchor("W")

    phase.set_title("Column-angle phase", loc="left", pad=8)
    for direction in (phase.xaxis, phase.yaxis):
        direction.set_ticks([0, np.pi, 2 * np.pi], labels=["0", r"$\pi$", r"$2\pi$"])
    phase.set(xlabel=r"Phase $\theta_1$", ylabel=r"Phase $\theta_2$")

    glyphs = phase.inset_axes([1.15, 0.02, 0.45, 0.96])
    glyphs.set(xlim=(-0.45, 1.75), ylim=(-0.65, 3.65), aspect="equal")
    glyphs.set_axis_off()
    glyphs.text(-0.42, 3.45, r"Metric at $\theta$", ha="left", va="bottom", fontsize=9)
    for phase_value, height, label in (
        (0, 2.88, r"$0$"),
        (np.pi / 2, 1.50, r"$\pi/2$"),
        (np.pi, 0.12, r"$\pi$"),
    ):
        offdiag = 0.85 * np.cos(phase_value)
        xy = 0.34 * spd_ellipse([[1, offdiag], [offdiag, 1]], n_pts=64)
        glyphs.fill(xy[0], xy[1] + height, facecolor="none", edgecolor=SPD_INK, lw=1.25)
        glyphs.text(0.57, height, label, va="center")

    stretch.set_title("Relative stretch", loc="left", pad=8)
    stretch.set(
        xscale="log", yscale="log", xlabel=r"Stretch $r_1$", ylabel=r"Stretch $r_2$"
    )
    for direction in (stretch.xaxis, stretch.yaxis):
        direction.set_ticks([1, 2, 4, 8], labels=["1", "2", "4", "8"])
        direction.set_ticks([], minor=True)
    bar = stretch.inset_axes([1.10, 0.0, 0.065, 1.0])
    colorbar = fig.colorbar(im, cax=bar, ticks=[0, 0.5, 1])
    colorbar.set_label(r"Similarity $1-d_{\mathrm{SR}}$")
    colorbar.outline.set_visible(False)

    colors = (SPD_ORANGE, SPD_PURPLE, SPD_BLUE, SPD_GREY)
    patterns = ("-", "--", "-.", ":")
    labels = ("Spectral ratio", "Hilbert", "AIRM", "Pure scaling")
    series = [
        dict(y=np.asarray(slice_distances[label]), color=color, ls=ls)
        for label, color, ls in zip(labels, colors, patterns)
    ]
    plot_series_comparison(
        stretches,
        series,
        ax=sweep,
        xlabel=r"Relative stretch $r$",
        ylabel="Distance from identity",
    )
    sweep.set_title("Anisotropy and pure scaling", loc="left", pad=8)
    sweep.set_xscale("log", base=2)
    sweep.set_xlim(1, 8.05)
    sweep.set_ylim(-0.18, 4.55)
    sweep.set_xticks([1, 2, 4, 8], labels=["1", "2", "4", "8"])
    sweep.set_yticks([0, 2, 4])
    sweep.axhline(1, color=SPD_GREY, ls=(0, (2, 4)), lw=0.8)
    sweep.text(1.04, 1.05, "SR limit 1", va="bottom", fontsize=9.2)
    for label in labels:
        endpoint = np.asarray(slice_distances[label])[-1]
        line_label = "SR · pure scaling" if label == "Pure scaling" else label
        sweep.annotate(
            line_label,
            (stretches[-1], endpoint),
            xytext=(5, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
        )

    middle.set_title("Fixed extremes, moving middle", loc="left", pad=8)
    middle.set(
        xlim=(-0.23, 1.23),
        ylim=(0, 3.45),
        xlabel="Generalized eigenvalues",
        ylabel="Distance from identity",
    )
    middle.set_xticks([0, 1], labels=[r"$(8,\,2,\,0.5)$", r"$(8,\,7,\,0.5)$"])
    middle.set_yticks([0, 1, 2, 3])
    for values, name, color, ls, marker in zip(
        np.asarray(counter_distances),
        ("Spectral ratio", "AIRM"),
        (SPD_ORANGE, SPD_BLUE),
        ("-", "-."),
        ("o", "s"),
    ):
        middle.plot([0, 1], values, color=color, ls=ls, marker=marker, lw=2, ms=5)
        middle.annotate(
            name,
            (0.5, values.mean()),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
            fontsize=9,
        )
        for i, value in enumerate(values):
            middle.annotate(
                f"{value:.3f}",
                (i, value),
                xytext=(0, -8),
                textcoords="offset points",
                ha="center",
                va="top",
                fontsize=9,
            )
    return fig


def plot_fisher(scales, gaussian, laplace, fisher_sr, fisher_h, matched_sr):
    """Draw Fisher stretch glyphs and compare two correspondences of distributions."""
    scales = np.asarray(scales)
    fig, (normal, lap, distance) = plt.subplots(
        1,
        3,
        figsize=(10.4, 3.45),
        gridspec_kw=dict(width_ratios=[1, 1, 1.10], wspace=0.47),
    )
    fig.subplots_adjust(left=0.075, right=0.80, top=0.87, bottom=0.21)
    style_axes([normal, lap], panel_letters=("A", "B"), grid_axis="none")
    style_axes([distance], panel_letters=("C",), grid_axis="y")
    for ax, name, matrices, diagonal in (
        (normal, r"Gaussian, $\sigma=s$", gaussian, "1, 2"),
        (lap, r"Laplace, $b=s$", laplace, "1, 1"),
    ):
        ax.set_title(name, loc="left", pad=8)
        ax.set(
            xlim=(-1.3, 1.3),
            ylim=(0.08, 2.55),
            aspect="equal",
            xlabel=r"Location $\mu$",
        )
        ax.set_xticks([-1, 0, 1])
        ax.set_yticks([0.5, 1, 1.5, 2])
        ax.text(
            0.5,
            0.97,
            rf"$s^2 F=\mathrm{{diag}}({diagonal})$",
            ha="center",
            va="top",
            transform=ax.transAxes,
        )
        for i in range(0, len(scales), 2):
            xy = 0.102 * spd_ellipse(np.asarray(matrices)[i], n_pts=80)
            for mu in (-1, 0, 1):
                ax.fill(
                    mu + xy[0],
                    scales[i] + xy[1],
                    edgecolor=SPD_BLUE,
                    facecolor="none",
                    lw=1.5,
                )
    normal.set_ylabel(r"Native scale $s$")

    distance.set_box_aspect((2.55 - 0.08) / (2.6 * 1.10))
    distance.set_title("Distance under two pairings", loc="left", pad=8)
    distance.set(
        xlabel=r"Scale $s$", ylabel="Distance", xlim=(0.45, 2.06), ylim=(0, 0.85)
    )
    distance.set_xticks([0.5, 1, 1.5, 2])
    distance.set_yticks([0, 0.25, 0.5, 0.75])
    for scores, exact, label, color, marker in (
        (
            fisher_h,
            np.log(2),
            "Native scales · Hilbert\nlog 2 = 0.693",
            SPD_PURPLE,
            "D",
        ),
        (
            matched_sr,
            0.5,
            "Equal standard deviations\nSpectral ratio = 0.500",
            SPD_ORANGE,
            "s",
        ),
        (
            fisher_sr,
            1 - 1 / np.sqrt(2),
            "Native scales · spectral ratio\n1 − 1/√2 = 0.293",
            SPD_ORANGE,
            "o",
        ),
    ):
        distance.plot(scales[[0, -1]], [exact, exact], "--", lw=1.3, color=SPD_GREY)
        distance.plot(
            scales,
            np.asarray(scores),
            ls="",
            marker=marker,
            ms=5,
            mec=color,
            mfc="white",
            mew=1.5,
        )
        distance.annotate(
            label,
            (scales[-1], exact),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            fontsize=9.3,
        )
    return fig


class DiskNet(torch.nn.Module):
    """A five-sector classifier with a prescribed hidden-weight scale."""

    def __init__(self, embedding, hidden_width, n_classes, sigma, seed):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.register_buffer("Q", embedding)
        n_inputs = embedding.shape[0]
        self.W1 = torch.nn.Parameter(
            torch.randn(hidden_width, n_inputs, generator=g) * (sigma / n_inputs**0.5)
        )
        self.b = torch.nn.Parameter(torch.zeros(hidden_width))
        self.W2 = torch.nn.Parameter(
            torch.randn(n_classes, hidden_width, generator=g) * 0.1
        )

    def hidden(self, p):
        return ((p @ self.Q.mT) @ self.W1.mT + self.b).tanh()

    def forward(self, p):
        return self.hidden(p) @ self.W2.mT


@torch.no_grad()
def geodesic_mesh(weight, bias):
    """Shoot six geodesics of the hidden tanh map to the edges of the input square.

    Integrate the geodesic equation by fourth-order Runge–Kutta in both
    directions from three points on each midline. Clip the last step at the
    boundary. The weights must have two linearly independent columns.
    """

    def flow(state):
        p, v = state
        h = (p @ weight.mT + bias).tanh()
        slope = 1 - h.square()
        jac = slope[..., None] * weight
        # Zero tangential acceleration gives (JᵀJ)p″ = −Jᵀ Hess(h)[v,v].
        curvature = -2 * h * slope * (v @ weight.mT).square()
        rhs = -jac.mT @ curvature.unsqueeze(-1)
        acceleration = torch.linalg.solve(jac.mT @ jac, rhs).squeeze(-1)
        return torch.stack((v, acceleration))

    directions = torch.eye(
        2, dtype=weight.dtype, device=weight.device
    ).repeat_interleave(3, dim=0)
    starts = (
        directions.flip(1) * weight.new_tensor([-0.55, 0.0, 0.55]).repeat(2)[:, None]
    )
    state = torch.stack((starts.repeat(2, 1), torch.cat((-directions, directions))))
    points = [state[0]]
    lengths = torch.ones(len(state[0]), dtype=torch.long, device=weight.device)
    active = lengths.bool()
    step = 1 / 96
    for _ in range(360):
        k1 = flow(state)
        k2 = flow(state + step * k1 / 2)
        k3 = flow(state + step * k2 / 2)
        k4 = flow(state + step * k3)
        state = state + step * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        new, velocity = state
        delta = new - points[-1]
        crossed = (new.abs() >= 1) & active[:, None]
        fraction = torch.where(crossed, (new.sign() - points[-1]) / delta, 1.0)
        points.append(points[-1] + fraction.amin(dim=1, keepdim=True) * delta)
        lengths += active
        active = active & ~crossed.any(dim=1)
        if not active.any():
            break
        state = torch.stack((points[-1], velocity * active[:, None]))
    else:
        raise RuntimeError("Geodesic did not reach the edge of the input square.")

    paths = [ray[:n] for ray, n in zip(torch.stack(points, dim=1), lengths)]
    return [
        torch.cat((back.flip(0), front[1:]))
        for back, front in zip(paths[:6], paths[6:])
    ]


def plot_regime_fields(
    points, activations, centers, point_distance, volumes, geodesics, step_point
):
    """Project both hidden meshes onto the rich model's axes and map local geometry."""
    points = np.asarray(points)
    coords = np.unique(points[:, 0])
    n = len(coords)
    hidden = np.asarray(activations)
    mean = hidden[0].mean(axis=0)
    _, _, directions = np.linalg.svd(hidden[0] - mean, full_matrices=False)
    basis = directions[:2].T

    def project(values):
        return np.einsum("...j,jk->...k", np.asarray(values) - mean, basis)

    projected = project(hidden).reshape(2, n, n, 2)
    limit = 1.05 * np.max(np.abs(projected))
    fig = plt.figure(figsize=(10.5, 6.1))
    gs = fig.add_gridspec(
        2,
        3,
        left=0.066,
        right=0.98,
        bottom=0.19,
        top=0.875,
        width_ratios=(1, 1, 1.40),
        wspace=0.4,
        hspace=0.66,
    )
    meshes = [fig.add_subplot(gs[0, j]) for j in range(2)]
    maps = [fig.add_subplot(gs[1, j]) for j in range(2)]
    distance_ax = fig.add_subplot(gs[:, 2])
    style_axes(meshes[:1], panel_letters=("A",), grid_axis="none")
    style_axes(meshes[1:], grid_axis="none")
    style_axes([distance_ax], panel_letters=("B",), grid_axis="none")
    style_axes(maps[:1], panel_letters=("C",), grid_axis="none")
    style_axes(maps[1:], grid_axis="none")

    for ax, mesh, sites, paths, regime, color in zip(
        meshes, projected, centers, geodesics, ("Rich", "Lazy"), (SPD_ORANGE, SPD_BLUE)
    ):
        for lines in (mesh, mesh.swapaxes(0, 1)):
            for line in lines[::2]:
                ax.plot(*line.T, color=SPD_MUTED, lw=0.65, alpha=0.48)
        for path in paths:
            ax.plot(*project(path).T, color=color, lw=1.45)
        ax.scatter(
            *project(sites).T,
            marker="D",
            s=24,
            color=SPD_INK,
            edgecolors="white",
            linewidths=0.7,
            zorder=4,
        )
        ax.set(
            xlim=(-limit, limit),
            ylim=(-limit, limit),
            aspect="equal",
            xlabel="Rich PC 1",
            xticks=(-6, 0, 6),
            yticks=(-6, 0, 6),
        )
        ax.set_title(f"{regime} hidden mesh", loc="left")
    meshes[0].set_ylabel("Rich PC 2")
    fig.legend(
        handles=[
            Line2D([], [], color=SPD_MUTED, lw=0.75, label="Input grid"),
            Line2D([], [], color=SPD_INK, lw=1.65, label="Geodesic"),
            Line2D(
                [], [], marker="D", color=SPD_INK, ls="", ms=4.5, label="Class centre"
            ),
        ],
        loc="upper left",
        bbox_to_anchor=(0.073, 0.995),
        ncol=3,
        handlelength=1.6,
        columnspacing=1.35,
        fontsize=9,
        frameon=False,
    )

    volume_grids = np.asarray(volumes).reshape(2, n, n)
    norm = LogNorm(vmin=volume_grids.min(), vmax=volume_grids.max())
    for ax, volume, regime in zip(maps, volume_grids, ("Rich", "Lazy")):
        tile = ax.pcolormesh(
            coords,
            coords,
            volume.T,
            cmap="Purples",
            norm=norm,
            shading="nearest",
            rasterized=True,
        )
        ax.set_title(f"{regime} volume density", loc="left")
        ax.set(
            aspect="equal",
            xlim=(-1, 1),
            ylim=(-1, 1),
            xticks=(-1, 0, 1),
            yticks=(-1, 0, 1),
            xlabel=r"Input $p_1$",
        )
        ax.text(
            0.96,
            0.05,
            f"Peak {volume.max():.0f}",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            size=9,
            color=SPD_INK,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 2},
        )
    maps[0].set_ylabel(r"Input $p_2$")
    area_bar = fig.colorbar(
        tile,
        cax=fig.add_axes((0.12, 0.077, 0.38, 0.020)),
        orientation="horizontal",
        ticks=[30, 100, 300],
        format=ScalarFormatter(),
    )
    area_bar.ax.xaxis.set_minor_locator(NullLocator())
    area_bar.set_label(r"Hidden area / input area  $\sqrt{\det G}$  (log scale)")
    area_bar.outline.set_visible(False)

    values = np.asarray(point_distance)
    disk = np.linalg.norm(points, axis=1) <= 1 + 1e-12
    k = np.argmax(np.where(disk, values, -np.inf))
    distance_ax.add_patch(Circle((0, 0), 1, fill=False, edgecolor=SPD_MUTED, lw=0.65))
    image = distance_ax.tripcolor(
        *points[disk].T,
        values[disk],
        cmap="Oranges",
        vmin=0,
        vmax=values[k],
        shading="gouraud",
        rasterized=True,
    )
    angles = np.linspace(0, 2 * np.pi, len(centers[0]), endpoint=False)
    for a in angles:
        distance_ax.plot(
            [0, np.cos(a)],
            [0, np.sin(a)],
            color=SPD_INK,
            ls=(0, (3, 3)),
            lw=0.9,
            alpha=0.82,
        )
    x, y = np.asarray(step_point)
    distance_ax.quiver(
        (x, x),
        (y, y),
        (0.2, 0),
        (0, -0.2),
        angles="xy",
        scale_units="xy",
        scale=1,
        width=0.012,
        facecolor="white",
        edgecolor=SPD_INK,
        linewidth=0.8,
        zorder=4,
    )
    distance_ax.scatter(
        *points[k],
        s=34,
        marker="o",
        facecolor="white",
        edgecolor=SPD_INK,
        linewidth=1.2,
        zorder=4,
    )
    distance_ax.annotate(
        f"Peak {values[k]:.2f}",
        xy=points[k],
        xytext=(-0.99, 1.0),
        size=9.5,
        weight="bold",
        ha="left",
        arrowprops={"arrowstyle": "-", "color": SPD_INK, "lw": 0.9},
    )
    origin = np.argmin(np.linalg.norm(points, axis=1))
    distance_ax.annotate(
        f"Centre {values[origin]:.2f}",
        xy=points[origin],
        xytext=(-0.47, 0.18),
        fontsize=9.3,
        arrowprops={"arrowstyle": "-", "color": SPD_INK, "lw": 0.7},
    )
    distance_ax.annotate(
        "Sector boundary",
        xy=(0.27, -0.83),
        xytext=(1, -1.0),
        size=9.3,
        ha="right",
        arrowprops={"arrowstyle": "-", "color": SPD_INK, "lw": 0.7},
    )
    distance_ax.set_title("Rich–lazy distance", loc="left")
    distance_ax.set(
        aspect="equal",
        xlim=(-1.05, 1.05),
        ylim=(-1.05, 1.10),
        xticks=(-1, 0, 1),
        yticks=(-1, 0, 1),
        xlabel=r"Input $p_1$",
        ylabel=r"Input $p_2$",
    )
    distance_bar = fig.add_axes((0.675, 0.168, 0.265, 0.020))
    bar = fig.colorbar(
        image, cax=distance_bar, orientation="horizontal", ticks=(0, 0.25, 0.5)
    )
    bar.set_label(r"Pointwise spectral-ratio distance  $d_{\rm SR}$")
    bar.outline.set_visible(False)
    return fig


def plot_hierarchy(msa_matrix, cka_matrix, method_means):
    """Compare four models on bounded scales and retain the raw method distances."""
    fig, (left, middle, right) = plt.subplots(
        1,
        3,
        figsize=(10.6, 3.6),
        layout="constrained",
        gridspec_kw={"width_ratios": (1, 1, 1.40)},
    )
    style_axes([left, middle], panel_letters=("A", "B"), grid_axis="none")
    style_axes([right], panel_letters=("C",), grid_axis="y")
    labels = ("R1", "R2", "L1", "L2")
    for ax, matrix, cmap, title, colorbar_label, precision in (
        (left, np.asarray(msa_matrix), "Oranges", "MSA distance", "Distance", 2),
        (middle, np.asarray(cka_matrix), "Greys_r", "Linear CKA", "Similarity", 3),
    ):
        tile = ax.imshow(matrix, cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(title, loc="left")
        ax.set(
            xticks=np.arange(4),
            xticklabels=labels,
            yticks=np.arange(4),
            yticklabels=("Rich 1", "Rich 2", "Lazy 1", "Lazy 2"),
            aspect="equal",
        )
        ax.add_patch(
            Rectangle(
                (-0.49, -0.49), 3.98, 3.98, fill=False, color=SPD_MUTED, lw=0.95, ls=":"
            )
        )
        for start in (0, 2):
            ax.add_patch(
                Rectangle(
                    (start - 0.47, start - 0.47),
                    1.94,
                    1.94,
                    fill=False,
                    color=SPD_INK,
                    lw=1.2,
                )
            )
        for row, col in ((0, 1), (0, 2), (2, 3)):
            ax.text(
                col,
                row,
                f"{matrix[row, col]:.{precision}f}",
                ha="center",
                va="center",
                fontsize=9.3,
                color=SPD_INK,
            )
        bar = fig.colorbar(
            tile,
            ax=ax,
            location="bottom",
            pad=0.06,
            shrink=0.9,
            aspect=25,
            ticks=(0, 0.5, 1),
        )
        bar.set_label(colorbar_label)
        bar.outline.set_visible(False)

    series = []
    for method, color, marker, ls in (
        ("AIRM", SPD_BLUE, "o", "-"),
        ("Hilbert", SPD_PURPLE, "s", "--"),
        ("Spectral ratio", SPD_ORANGE, "D", "-"),
        ("1 − CKA", SPD_GREY, "^", ":"),
    ):
        values = np.asarray(method_means[method])
        series.append(
            {"y": values, "color": color, "marker": marker, "ls": ls, "lw": 1.7}
        )
        right.annotate(
            method,
            (0, values[0]),
            xytext=(-7, 0),
            textcoords="offset points",
            ha="right",
            va="center",
            fontsize=9,
        )
        right.annotate(
            f"{values[0]:.3f}" if method == "1 − CKA" else f"{values[0]:.2f}",
            (0, values[0]),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9.2,
        )
    plot_series_comparison(
        np.arange(3),
        series,
        ylabel="Mean distance",
        panel_title="Distance from rich seed 1",
        ax=right,
    )
    right.set(
        xlim=(-0.90, 2.05),
        ylim=(-0.05, max(v[0] for v in method_means.values()) * 1.15),
        xticks=(0, 1, 2),
        xticklabels=("Other\nregime", "Same\nregime", "Same\nmodel"),
    )
    return fig


def _msa_explorer(title, caption, diagram, frames, scores, initial, mode_label):
    """Populate the house widget card before attaching its keyboard-native controls."""
    uid = f"msa_{uuid4().hex[:10]}"
    mode = next(iter(frames))
    frame = frames[mode][initial]
    options = "".join(f"<option>{option}</option>" for option in frames)
    rows = "".join(
        '<div style="display:flex;justify-content:space-between;gap:1em;'
        'border-bottom:1px solid #e5e7eb;padding:3px 0">'
        f'<dt>{label}</dt><dd data-value style="margin:0;font-weight:600;'
        f'font-variant-numeric:tabular-nums">{value}</dd></div>'
        for label, value in zip(scores, frame["values"])
    )
    controls = f"""
    <style>
      #{uid} svg {{ width: min(320px, 100%); }}
      @media print {{ #{uid} [data-controls] {{ display: none; }} }}
    </style>
    <div data-controls hidden>
      <label for="{uid}_mode">{mode_label}</label>
      <select id="{uid}_mode" style="margin-left:0.5em">{options}</select>
      <label for="{uid}_amount" style="display:block;margin-top:8px">
        {mode_label} amount</label>
      <input id="{uid}_amount" type="range" min="0" max="{len(frames[mode]) - 1}"
        value="{initial}" aria-valuetext="{frame["setting"]}"
        style="width:100%;accent-color:{SPD_BLUE}">
    </div>
    <div aria-live="polite" aria-atomic="true">
      <strong data-setting>{mode} · {frame["setting"]}</strong>
      <dl style="margin:5px 0 0">{rows}</dl>
    </div>"""
    script = f"""
    const root = document.getElementById("{uid}");
    const frames = {json.dumps(frames, separators=(",", ":"))};
    const mode = root.querySelector("select");
    const amount = root.querySelector("input");
    const paths = root.querySelectorAll("[data-path]");
    const values = root.querySelectorAll("[data-value]");
    function render() {{
      const frame = frames[mode.value][Number(amount.value)];
      paths.forEach(path => path.setAttribute("d", frame.paths[path.dataset.path]));
      values.forEach((value, i) => value.textContent = frame.values[i]);
      root.querySelector("[data-setting]").textContent =
        mode.value + " · " + frame.setting;
      amount.setAttribute("aria-valuetext", frame.setting);
    }}
    mode.addEventListener("change", render);
    amount.addEventListener("input", render);
    root.querySelector("[data-controls]").hidden = false;
    """
    return _widget_card(
        uid,
        title,
        caption,
        diagram.format(*frame["paths"]),
        controls,
        script,
        svg_w=360,
        svg_h=214,
    )


def _project_widget_sheet(points):
    projection = np.array([[0.804, 0.354], [0.595, -0.479], [0.0, -0.803]])
    return np.asarray(points) @ projection * 76 + (180, 116)


def _closed_svg_path(points):
    return "M" + "L".join(f"{x:.1f},{y:.1f}" for x, y in points) + "Z"


def _sheet_paths(surface, triangle):
    """Separate back and front grid cells in one fixed orthographic projection."""
    grid = _project_widget_sheet(surface)
    quads = np.stack(
        (grid[:-1, :-1], grid[1:, :-1], grid[1:, 1:], grid[:-1, 1:]), axis=-2
    ).reshape(-1, 4, 2)
    far, near = [], []
    for quad in quads:
        du, dv = quad[1] - quad[0], quad[3] - quad[0]
        facing = du[0] * dv[1] - du[1] * dv[0] < 0
        (near if facing else far).append(_closed_svg_path(quad))
    marked = _project_widget_sheet(triangle)
    x, y = marked[0]
    return [
        "".join(far),
        "".join(near),
        _closed_svg_path(marked),
        f"M{x:.1f},{y:.1f}h0.01",
    ]


def interactive_sheet_widget(points):
    """Bend or widen a material triangle and measure both scores on the full grid."""
    flat = sheet_map(points, "bend", 0)
    fixed = pullback_metric(lambda p: sheet_map(p, "bend", 0), points)
    axis = torch.linspace(-1, 1, 11, dtype=points.dtype, device=points.device)
    mesh = torch.stack(torch.meshgrid(axis, axis, indexing="ij"), dim=-1)
    edges = mesh[[0, -1, -1, 0], [0, 0, -1, -1]]
    outline = _closed_svg_path(_project_widget_sheet(sheet_map(edges, "bend", 0)))
    corners = points.new_tensor(_TRIANGLE)
    t = torch.linspace(0, 1, 17, dtype=points.dtype, device=points.device)[:, None]
    perimeter = torch.cat(
        [torch.lerp(a, b, t) for a, b in zip(corners, corners.roll(-1, 0))]
    )
    locations = torch.cat((points, corners[:1]))
    frames = {}
    for name, mode in [("Bend", "bend"), ("Widen", "warp")]:
        frames[name] = []
        for level in range(21):
            amount = level / 20

            def mapped(p, mode=mode, amount=amount):
                return sheet_map(p, mode, amount)

            metric = pullback_metric(mapped, locations)
            local = metric[-1]
            cosine = local[0, 1] / local.diag().prod().sqrt()
            angle = torch.rad2deg(cosine.clamp(-1, 1).acos())
            frames[name].append(
                {
                    "setting": f"{amount:.0%}",
                    "paths": _sheet_paths(mapped(mesh), mapped(perimeter)),
                    "values": [
                        f"{linear_cka(flat, mapped(points)):.3f}",
                        f"{msa_similarity(fixed, metric[:-1]):.3f}",
                        f"{angle:.1f}°",
                    ],
                }
            )

    diagram = f"""
    <title>Sheet with one marked surface triangle</title>
    <desc>The dashed outline is the original plane. The shaded mesh follows
    its deformation. The listed angle is measured on the sheet.</desc>
    <path d="{outline}"
      fill="none" stroke="{SPD_GREY}" stroke-width="1.6" stroke-dasharray="4 4"/>
    <path data-path="0" d="{{0}}" stroke="{SPD_BLUE}" stroke-width=".7"
      fill="#b3cfdf" stroke-linejoin="round"/>
    <path data-path="1" d="{{1}}" stroke="{SPD_BLUE}" stroke-width=".7"
      fill="#e0eef5" stroke-linejoin="round"/>
    <path data-path="2" d="{{2}}" stroke="{SPD_INK}" stroke-width="4.3"
      fill="none" stroke-linejoin="round"/>
    <path data-path="2" d="{{2}}" stroke="{SPD_ORANGE}" stroke-width="2.5"
      fill="{SPD_ORANGE}" fill-opacity=".24" stroke-linejoin="round"/>
    <path data-path="3" d="{{3}}" stroke="{SPD_INK}" stroke-width="5"
      stroke-linecap="round"/>
    """
    return _msa_explorer(
        "Bend or widen a sheet",
        "Follow the orange triangle against the original dashed outline. "
        "The dot marks the corner whose angle is measured on the sheet.",
        diagram,
        frames,
        ("Linear CKA similarity", "MSA similarity", "Corner angle"),
        20,
        "Deformation",
    )


def interactive_metric_widget():
    """Compare eigenvector rotation, one-axis stretch and uniform metric scaling."""
    fixed = torch.diag(torch.tensor([2.0, 0.5], dtype=torch.float64))
    ref_path = _ellipse_svg_path(fixed.numpy(), 180, 111, 54)
    frames = {}
    for mode in ("Rotate axes", "Stretch one axis", "Scale both axes"):
        frames[mode] = []
        for level in range(21):
            amount = level / 20
            factor = 1 + 3 * amount
            if mode == "Rotate axes":
                angle = np.pi * amount / 2
                co, si = np.cos(angle), np.sin(angle)
                rotation = fixed.new_tensor([[co, -si], [si, co]])
                changed = rotation @ fixed @ rotation.mT
                setting = f"{90 * amount:g}°"
            elif mode == "Stretch one axis":
                changed = torch.diag(fixed.diag() * fixed.new_tensor([factor, 1]))
                setting = f"first eigenvalue × {factor:.2f}"
            else:
                changed = factor * fixed
                setting = f"both eigenvalues × {factor:.2f}"
            frames[mode].append(
                {
                    "setting": setting,
                    "paths": [_ellipse_svg_path(changed.numpy(), 180, 111, 54)],
                    "values": [
                        f"{fn(changed, fixed):.3f}"
                        for fn in (
                            spectral_ratio_distance,
                            hilbert_distance,
                            airm_distance,
                        )
                    ],
                }
            )
    diagram = f"""
    <title>Reference and adjusted metric ellipses</title>
    <desc>The same input axes and scale are used for both ellipses.</desc>
    <path d="M15,111H345 M180,22V200" stroke="#d8dde1" fill="none"/>
    <path data-path="0" d="{{0}}" stroke="{SPD_ORANGE}" stroke-width="2.8"
      fill="{SPD_ORANGE}" fill-opacity=".16"/>
    <path d="{ref_path}" stroke="{SPD_INK}" stroke-width="1.5"
      stroke-dasharray="5 4" fill="none"/>
    """
    return _msa_explorer(
        "Change one metric",
        "The dashed ellipse stays fixed. The orange ellipse shows the adjusted "
        "metric. Axis lengths are the square roots of its eigenvalues.",
        diagram,
        frames,
        ("Spectral ratio distance", "Hilbert distance", "Affine-invariant distance"),
        10,
        "Adjustment",
    )
