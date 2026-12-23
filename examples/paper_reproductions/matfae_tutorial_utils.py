# Copyright (c) 2024-now SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause
"""Figures and interactive explorer for the MatFAE paper walkthrough."""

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
    _ellipse_svg_path,
    _widget_card,
    spd_ellipse,
    style_axes,
)


def plot_activated_pooling(X1_heads, X2_le, X3_le, X3_lc, alpha):
    """Plot 2x2 multi-head BiMap outputs, Frechet mean, and geodesic shrinkage."""
    _, ax = plt.subplots(figsize=(5.4, 3.7), layout="constrained")
    ix, iy = spd_ellipse(np.eye(2))
    ax.plot(ix, iy, color=SPD_GREY, ls=":", lw=1.6, label="Identity I₂")
    for h in range(X1_heads.shape[0]):
        hx, hy = spd_ellipse(X1_heads[h].numpy())
        lb = "BiMap heads X₁ʰ" if h == 0 else None
        ax.plot(hx, hy, color="#9CA3AF", ls="--", lw=1.1, alpha=0.75, label=lb)
    m2x, m2y = spd_ellipse(X2_le.numpy())
    ax.plot(m2x, m2y, color=SPD_PURPLE, ls="-.", lw=2.0, label="LE pooled (α = 1)")
    lcx, lcy = spd_ellipse(X3_lc.numpy())
    ax.plot(
        lcx, lcy, color=SPD_ORANGE, ls="-", lw=1.9, label=f"LC shrunk (α = {alpha:g})"
    )
    lex, ley = spd_ellipse(X3_le.numpy())
    ax.fill(lex, ley, color=SPD_BLUE, alpha=0.13)
    ax.plot(
        lex, ley, color=SPD_BLUE, ls="-", lw=2.4, label=f"LE shrunk (α = {alpha:g})"
    )
    ax.set(aspect="equal", xlim=(-3.2, 3.2), ylim=(-2.5, 3.6))
    ax.set(xlabel="Subspace axis 1", ylabel="Subspace axis 2")
    ax.set_title("Activated pooling contracts SPD contours toward I₂")
    ax.legend(loc="upper left", frameon=False, fontsize=8.0, ncol=2)
    style_axes(ax, grid_axis="both")


def activated_pooling_explorer(frames):
    """Keyboard-operated SVG slider sweeping geodesic shrinkage alpha in (0, 1]."""
    uid = f"matfae_{uuid4().hex[:10]}"
    cx, cy, sc = 135.0, 104.0, 31.0
    id_path = _ellipse_svg_path(np.eye(2), cx, cy, sc)
    data = []
    for f in frames:
        data.append(
            dict(
                le=_ellipse_svg_path(f["x3_le"], cx, cy, sc),
                lc=_ellipse_svg_path(f["x3_lc"], cx, cy, sc),
                a=f"{f['alpha']:.2f}",
                dle=f"{f['d_le']:.3f}",
                dlc=f"{f['d_lc']:.3f}",
                kap=f"{f['kappa']:.2f}",
            )
        )
    mid = len(data) // 2
    f0 = data[mid]
    svg = f"""
      <title>Geodesic shrinkage from identity to pooled Frechet mean</title>
      <path d="M18 {cy}h234 M{cx} 22v162" fill="none" stroke="#E5E7EB"/>
      <path d="{id_path}" fill="none" stroke="{SPD_GREY}" stroke-width="1.6"
            stroke-dasharray="3 3"/>
      <path data-lc d="{f0["lc"]}" fill="none" stroke="{SPD_ORANGE}"
            stroke-width="2.0" stroke-dasharray="6 3"/>
      <path data-le d="{f0["le"]}" fill="{SPD_BLUE}" fill-opacity="0.13"
            stroke="{SPD_BLUE}" stroke-width="2.5"/>
      <text x="12" y="15" font-size="10.5" fill="{SPD_GREY}">⋯ I₂</text>
      <text x="54" y="15" font-size="10.5" fill="{SPD_BLUE}"
            font-weight="600">— LE X₃(α)</text>
      <text x="134" y="15" font-size="10.5" fill="{SPD_ORANGE}">-- LC X₃(α)</text>"""
    controls = f"""
      <style>@media print {{ #{uid} [data-c] {{ display:none }} }}</style>
      <div data-c hidden style="margin-bottom:8px;">
        <label for="{uid}_s" style="font-weight:600;display:block;margin-bottom:4px;">
          Geodesic shrinkage α = <span data-a>{f0["a"]}</span></label>
        <input id="{uid}_s" type="range" min="0" max="{len(data) - 1}" value="{mid}"
               aria-valuetext="alpha {f0["a"]}" style="width:100%;accent-color:{SPD_BLUE};">
      </div>
      <div aria-live="polite" aria-atomic="true"
           style="padding:8px 10px;border-radius:6px;background:#F9FAFB;
                  font-family:ui-monospace,monospace;font-size:11.5px;">
        <div>LE dist d_LE(I₂, X₃): <strong data-dle style="color:{SPD_BLUE};">{f0["dle"]}</strong></div>
        <div>LC dist d_LC(I₂, X₃): <strong data-dlc style="color:{SPD_ORANGE};">{f0["dlc"]}</strong></div>
        <div>LE condition κ(X₃): <strong data-kap style="color:{SPD_PURPLE};">{f0["kap"]}</strong></div>
      </div>"""
    script = f"""
      const r = document.getElementById("{uid}");
      const s = r.querySelector("input");
      const F = {json.dumps(data, separators=(",", ":"))};
      s.addEventListener("input", () => {{
        const f = F[+s.value];
        r.querySelector("[data-le]").setAttribute("d", f.le);
        r.querySelector("[data-lc]").setAttribute("d", f.lc);
        ["a", "dle", "dlc", "kap"].forEach(k =>
          r.querySelector(`[data-${{k}}]`).textContent = f[k]);
        s.setAttribute("aria-valuetext", "alpha " + f.a);
      }});
      r.querySelector("[data-c]").hidden = false;"""
    return _widget_card(
        uid,
        "Interactive Activated Pooling: Geodesic Shrinkage α ∈ [0.10, 1.00]",
        "Slide α from 0.10 (strong contraction toward I₂) to 1.00 (unshrunk Fréchet mean): "
        "d_LE(I₂, X₃) and d_LC(I₂, X₃) scale linearly with α and κ(X₃) grows with α.",
        svg,
        controls,
        script,
        svg_w=270,
        svg_h=194,
    )


def plot_regime_ablation(t_grid, c_ab, c_ba, ari_rows):
    """Plot the two state orders and the ARI of every control and seed."""
    _, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.6, 3.5), layout="constrained")
    ax1.axhline(0.0, color=SPD_GREY, ls=":", lw=1.1)
    ax1.plot(t_grid, c_ab, color=SPD_BLUE, lw=2.3)
    ax1.plot(t_grid, c_ba, color=SPD_ORANGE, lw=2.1, ls="--")
    ax1.text(0.02, 1.08, "Cohort 0: A → B", color=SPD_BLUE, size=8.5)
    ax1.text(0.98, 1.08, "Cohort 1: B → A", color=SPD_ORANGE, size=8.5, ha="right")
    ax1.set(
        title="Planted state order",
        xlabel="Normalized scan time t",
        ylabel="Regime log-contrast (A minus B)",
        ylim=(-1.15, 1.3),
    )

    for row, (_, scores) in enumerate(ari_rows):
        trained = len(scores) > 1
        offset = np.linspace(-0.24, 0.24, len(scores)) if trained else 0.0
        ax2.scatter(
            scores,
            row + offset,
            s=20 if trained else 42,
            marker="o" if trained else "D",
            color=SPD_BLUE if trained else SPD_GREY,
            alpha=0.75,
            linewidths=0,
        )
    ax2.axvline(0.0, color=SPD_GREY, ls="--", lw=0.8)
    ax2.set_yticks(range(len(ari_rows)), [row[0] for row in ari_rows])
    ax2.invert_yaxis()
    ax2.text(0.5, 0.4, "◆ no training", color=SPD_GREY, size=8.5, ha="center")
    ax2.text(0.5, 3.0, "● one seed", color=SPD_BLUE, size=8.5, ha="center")
    ax2.set(
        title="Clustering agreement",
        xlabel="Adjusted Rand Index (chance = 0)",
        xlim=(-0.10, 1.08),
    )
    style_axes((ax1, ax2), panel_letters="AB")
    ax2.grid(False)


def plot_temporal_saliency(t_grid, env, raw_g, corr_g, cohort_div, win):
    """Plot clamped B-spline boundary inflation and basis-corrected saliency."""
    _, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.6, 3.5), layout="constrained")

    def _mm(v):
        return (v - v.min()) / (v.max() - v.min() + 1e-12)

    for ax in (ax1, ax2):
        ax.axvspan(win[0], win[1], color=SPD_GREEN, alpha=0.12, lw=0)
        ax.text(0.5, 1.04, "burst", color=SPD_GREEN, size=8.5, ha="center")
    ax1.plot(t_grid, env / env.max(), color=SPD_GREY, ls="--", lw=1.6)
    ax1.plot(t_grid, raw_g / raw_g.max(), color=SPD_PURPLE, ls="-.", lw=1.7)
    ax1.plot(t_grid, corr_g / corr_g.max(), color=SPD_BLUE, lw=2.3)
    ax1.text(0.7, 0.73, "envelope e(t)", color=SPD_GREY, size=8.5)
    ax1.text(0.63, 0.95, "raw g(t)", color=SPD_PURPLE, size=8.5)
    ax1.text(0.63, 0.87, "corrected g̃(t)", color=SPD_BLUE, size=8.5)
    ax1.set(
        title="Envelope correction",
        xlabel="Normalized scan time t",
        ylabel="Profile (scaled to max = 1)",
        ylim=(0.0, 1.12),
    )
    ax2.plot(t_grid, _mm(cohort_div), color=SPD_ORANGE, lw=2.0, ls="--")
    ax2.plot(t_grid, _mm(corr_g), color=SPD_BLUE, lw=2.3)
    ax2.text(0.63, 0.95, "cohort divergence", color=SPD_ORANGE, size=8.5)
    ax2.text(0.63, 0.87, "saliency g̃(t)", color=SPD_BLUE, size=8.5)
    ax2.set(
        title="Saliency and cohort divergence",
        xlabel="Normalized scan time t",
        ylabel="Min-max normalized profile",
        ylim=(-0.04, 1.12),
    )
    style_axes((ax1, ax2), panel_letters="AB")
