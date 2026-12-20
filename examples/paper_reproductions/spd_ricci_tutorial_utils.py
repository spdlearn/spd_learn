# Copyright (c) 2024-now SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause
"""Figures and interactive explorer for the SPD Ricci Flow graph learning tutorial."""

import json

from uuid import uuid4

import matplotlib.pyplot as plt
import numpy as np

from gevd_tutorial_utils import (
    SPD_BLUE,
    SPD_GREEN,
    SPD_GREY,
    SPD_ORANGE,
    SPD_PURPLE,
    _widget_card,
    style_axes,
)


def plot_metric_evolution_vs_oversmoothing(
    steps, cross_ricci, in_ricci, cross_iso, in_iso
):
    """Plot AIRM cross-class separation vs within-class scatter on heterophilic graph."""
    _, ax = plt.subplots(figsize=(5.6, 3.8), layout="constrained")
    ax.plot(
        steps,
        cross_ricci,
        "o-",
        color=SPD_BLUE,
        lw=2.3,
        ms=4.6,
        label="SPD Ricci (β = 2.5): inter-class AIRM gap",
    )
    ax.plot(
        steps,
        in_ricci,
        "s--",
        color=SPD_GREEN,
        lw=2.0,
        ms=4.4,
        label="SPD Ricci (β = 2.5): within-class scatter",
    )
    ax.plot(
        steps,
        cross_iso,
        "^:",
        color=SPD_ORANGE,
        lw=2.1,
        ms=4.8,
        label="Isotropic β = 0: inter-class collapses → 0",
    )
    ax.plot(
        steps,
        in_iso,
        "--",
        color=SPD_GREY,
        lw=1.4,
        alpha=0.8,
        label="Isotropic β = 0: within-class → 0",
    )
    ax.set(
        title="AIRM Ricci flow smooths classes without heterophilic collapse",
        xlabel="Discrete metric-evolution step t",
        ylabel="Mean pairwise AIRM distance δ_AI",
        ylim=(-0.08, 3.55),
    )
    ax.legend(loc="upper right", frameon=False, fontsize=7.4)
    style_axes(ax, grid_axis="both")


def spd_ricci_beta_explorer(frames):
    """Interactive SVG slider sweeping AIRM heat-kernel anisotropy beta on 2D tangent clouds."""
    uid = f"spdricci_{uuid4().hex[:10]}"
    x_min, x_max = -1.75, 1.75
    y_min, y_max = -1.45, 1.45
    px0, px1 = 26.0, 254.0
    py0, py1 = 166.0, 22.0

    def _to_px(xy):
        px = px0 + ((float(xy[0]) - x_min) / (x_max - x_min)) * (px1 - px0)
        py = py0 - ((float(xy[1]) - y_min) / (y_max - y_min)) * (py0 - py1)
        return round(min(max(px, px0), px1), 1), round(min(max(py, py1), py0), 1)

    data = []
    c0_all, c1_all = [], []
    for f in frames:
        c0 = [_to_px(pt) for pt in f["c0"]]
        c1 = [_to_px(pt) for pt in f["c1"]]
        c0_all.append(c0)
        c1_all.append(c1)
        data.append(
            dict(
                c0=c0,
                c1=c1,
                b=f"{f['beta']:.1f}",
                e0=f"{f['e_start']:.2f}",
                e1=f"{f['e_end']:.2f}",
                cr=f"{f['cross_d']:.2f}",
                wi=f"{f['within_d']:.2f}",
                st=f["regime"],
            )
        )
    init = 3
    f0 = data[init]
    c0_svg = "\n".join(
        f'<circle data-c0="{i}" cx="{x}" cy="{y}" r="4.3" fill="{SPD_BLUE}" opacity="0.88"/>'
        for i, (x, y) in enumerate(c0_all[init])
    )
    c1_svg = "\n".join(
        f'<rect data-c1="{i}" x="{x - 3.8:.1f}" y="{y - 3.8:.1f}" width="7.6" height="7.6" '
        f'rx="1.2" fill="{SPD_ORANGE}" opacity="0.88"/>'
        for i, (x, y) in enumerate(c1_all[init])
    )
    cx_mid, cy_mid = _to_px((0.0, 0.0))
    svg = f"""
      <title>Evolved node SPD metrics in tangent coordinates across beta</title>
      <line x1="{px0}" y1="{cy_mid}" x2="{px1}" y2="{cy_mid}"
            stroke="#E5E7EB" stroke-dasharray="3 3"/>
      <line x1="{cx_mid}" y1="{py1}" x2="{cx_mid}" y2="{py0}"
            stroke="#E5E7EB" stroke-dasharray="3 3"/>
      <line x1="{px0}" y1="{py1}" x2="{px0}" y2="{py0}" stroke="#9CA3AF"/>
      <line x1="{px0}" y1="{py0}" x2="{px1}" y2="{py0}" stroke="#9CA3AF"/>
      {c0_svg}
      {c1_svg}
      <text x="28" y="15" font-size="9.8" fill="{SPD_BLUE}"
            font-weight="600">● Class A metrics (8)</text>
      <text x="150" y="15" font-size="9.8" fill="{SPD_ORANGE}"
            font-weight="600">■ Class B metrics (8)</text>
      <text x="{(px0 + px1) / 2:.0f}" y="184" font-size="10" text-anchor="middle"
            fill="#4B5563">2D tangent log-metric coordinates after 20 Ricci steps</text>"""
    controls = f"""
      <style>@media print {{ #{uid} [data-c] {{ display:none }} }}</style>
      <div data-c hidden style="margin-bottom:8px;">
        <label for="{uid}_s" style="font-weight:600;display:block;margin-bottom:4px;">
          AIRM heat-kernel sharpness β = <span data-b>{f0["b"]}</span></label>
        <input id="{uid}_s" type="range" min="0" max="{len(data) - 1}" value="{init}"
               aria-valuetext="beta {f0["b"]}" style="width:100%;accent-color:{SPD_BLUE};">
      </div>
      <div aria-live="polite" aria-atomic="true"
           style="padding:8px 10px;border-radius:6px;background:#F9FAFB;
                  font-family:ui-monospace,monospace;font-size:11.5px;">
        <div>Regime: <strong data-st style="color:{SPD_BLUE};">{f0["st"]}</strong></div>
        <div>Energy E_β(G⁰ → G²⁰): <strong data-e0>{f0["e0"]}</strong> → <strong data-e1>{f0["e1"]}</strong></div>
        <div>Inter-class AIRM gap: <strong data-cr>{f0["cr"]}</strong></div>
        <div>Within-class scatter: <strong data-wi>{f0["wi"]}</strong></div>
      </div>"""
    script = f"""
      const r = document.getElementById("{uid}");
      const s = r.querySelector("input");
      const F = {json.dumps(data, separators=(",", ":"))};
      s.addEventListener("input", () => {{
        const f = F[+s.value];
        f.c0.forEach((pt, i) => {{
          const el = r.querySelector(`[data-c0="${{i}}"]`);
          el.setAttribute("cx", pt[0]);
          el.setAttribute("cy", pt[1]);
        }});
        f.c1.forEach((pt, i) => {{
          const el = r.querySelector(`[data-c1="${{i}}"]`);
          el.setAttribute("x", (pt[0] - 3.8).toFixed(1));
          el.setAttribute("y", (pt[1] - 3.8).toFixed(1));
        }});
        ["b", "e0", "e1", "cr", "wi", "st"].forEach(k =>
          r.querySelector(`[data-${{k}}]`).textContent = f[k]);
        s.setAttribute("aria-valuetext", "beta " + f.b);
      }});
      r.querySelector("[data-c]").hidden = false;"""
    return _widget_card(
        uid,
        "Interactive AIRM Curvature-Gating Explorer: Over-Smoothing vs. Metric Clustering",
        "Sweep β from 0 (isotropic Laplacian collapse across heterophilic bridges) to "
        "6.0 (anisotropic AIRM Ricci flow condensing each class onto its own SPD metric).",
        svg,
        controls,
        script,
        svg_w=272,
        svg_h=192,
    )


def plot_deturck_and_tgrelu(etas, lin_errs, deltas, gaps_tg, gaps_re):
    """Plot O(eta^2) Ricci-DeTurck heat limit and TGReLU vs ReEig spectral gap."""
    _, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.6, 3.6), layout="constrained")
    ax1.loglog(
        etas,
        lin_errs,
        "o-",
        color=SPD_BLUE,
        lw=2.3,
        ms=6.2,
        label="‖Ric(exp(ηH)) − η LH‖_F",
    )
    ref_e2 = lin_errs[-1] * (np.asarray(etas) / etas[-1]) ** 2
    ax1.loglog(
        etas,
        ref_e2,
        "--",
        color=SPD_GREY,
        lw=1.4,
        label="Exact O(η²) quadratic Taylor slope",
    )
    ax1.xaxis.set_minor_formatter(plt.NullFormatter())
    ax1.set_xticks([6e-3, 1.5e-2, 4e-2, 1e-1])
    ax1.set_xticklabels(["0.006", "0.015", "0.04", "0.1"])
    ax1.set(
        title="Continuum limit matches Ricci–DeTurck heat LH",
        xlabel="Tangent perturbation scale η",
        ylabel="Linearization residual norm",
    )
    ax1.legend(loc="upper left", frameon=False, fontsize=7.8)

    ax2.plot(
        deltas,
        gaps_tg,
        "o-",
        color=SPD_BLUE,
        lw=2.3,
        ms=6.2,
        label="TGReLU tangent ladder (non-degenerate)",
    )
    ax2.plot(
        deltas,
        gaps_re,
        "s--",
        color=SPD_ORANGE,
        lw=2.1,
        ms=6.0,
        label="Clamped ReEig (repeated floor → gap = 0)",
    )
    ax2.set(
        title="TGReLU prevents repeated-eigenvalue collapse",
        xlabel="Tangent-ladder spacing Δ",
        ylabel="Minimum output eigenvalue gap",
        ylim=(-0.04, max(gaps_tg) * 1.28),
    )
    ax2.legend(loc="upper left", frameon=False, fontsize=7.7)
    style_axes((ax1, ax2), grid_axis="both")


def plot_heterophilic_classification(
    epochs, acc_ricci, acc_iso, acc_gcn, hom_frac, tension_vals
):
    """Plot heterophilic test accuracy curves and neighbor AIRM tension vs homophily."""
    _, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.6, 3.6), layout="constrained")
    ax1.plot(
        epochs,
        acc_ricci,
        color=SPD_BLUE,
        lw=2.3,
        label="2-layer SPD Ricci Flow (β = 12)",
    )
    ax1.plot(
        epochs,
        acc_iso,
        "--",
        color=SPD_PURPLE,
        lw=2.0,
        label="Isotropic SPD diffusion (β = 0)",
    )
    ax1.plot(
        epochs,
        acc_gcn,
        ":",
        color=SPD_ORANGE,
        lw=2.1,
        label="2-layer Euclidean GCN",
    )
    ax1.set(
        title="Disassortative graph accuracy (homophily = 0.15)",
        xlabel="Training epoch",
        ylabel="Held-out test accuracy (%)",
        ylim=(25.0, 106.0),
    )
    ax1.legend(loc="lower right", frameon=False, fontsize=7.8)

    ax2.scatter(
        hom_frac,
        tension_vals,
        c=SPD_BLUE,
        s=32,
        alpha=0.80,
        edgecolors="white",
        linewidths=0.5,
        label="Graph nodes (N = 60)",
    )
    coef = np.polyfit(hom_frac, tension_vals, 1)
    xs = np.linspace(float(np.min(hom_frac)), float(np.max(hom_frac)), 50)
    ax2.plot(
        xs,
        np.polyval(coef, xs),
        "--",
        color=SPD_ORANGE,
        lw=1.9,
        label="Linear trend (curvature tension)",
    )
    y_span = float(np.max(tension_vals) - np.min(tension_vals))
    ax2.set(
        title="Neighbor AIRM tension tracks heterophily",
        xlabel="Node homophilic neighbor fraction",
        ylabel="Mean neighbor AIRM discrepancy",
        ylim=(
            float(np.min(tension_vals)) - 0.12 * y_span,
            float(np.max(tension_vals)) + 0.28 * y_span,
        ),
    )
    ax2.legend(loc="upper right", frameon=False, fontsize=7.8)
    style_axes((ax1, ax2), grid_axis="both")
