# Copyright (c) 2024-now SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause
"""Figures and interactive explorer for the ProLand Stiefel optimization tutorial."""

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


def plot_infeasible_escape(b_pro, b_ret):
    """Plot the infeasible ProLand excursion vs. per-step retraction on St(2, 1)."""
    _, ax = plt.subplots(figsize=(5.6, 3.9), layout="constrained")
    xx, yy = np.meshgrid(np.linspace(-1.6, 1.4, 200), np.linspace(-0.45, 1.4, 140))
    # Loss of the slice A = c B^T, minimized over the scale c
    num = 1.5 * xx**2 + 1.0 * yy**2
    den = xx**4 + yy**4 + 8.0 * (xx**2) * (yy**2)
    c_opt = num / np.maximum(den, 1e-6)
    w11, w22, w12 = c_opt * xx**2, c_opt * yy**2, c_opt * xx * yy
    z_bg = 0.5 * ((w11 - 1.5) ** 2 + (w22 - 1.0) ** 2 + 8.0 * w12**2)
    z_bg = np.where(xx**2 + yy**2 < 0.05, np.nan, z_bg)
    levels = [0.55, 0.80, 1.02, 1.20]
    ax.contour(xx, yy, z_bg, levels=levels, colors="#E2E8F0", linewidths=0.85)

    th = np.linspace(-0.09 * np.pi, 1.09 * np.pi, 260)
    ax.plot(np.cos(th), np.sin(th), ls=":", lw=1.3, color=SPD_GREY)
    ax.plot(b_ret[:, 0], b_ret[:, 1], ls="--", lw=2.3, color=SPD_ORANGE)
    ax.plot(b_pro[:, 0], b_pro[:, 1], lw=2.3, color=SPD_BLUE)
    ax.plot(b_pro[0, 0], b_pro[0, 1], "D", color="#374151", ms=6.5, zorder=6)
    ax.plot([-1.0, 1.0], [0.0, 0.0], "*", color=SPD_GREEN, ms=11.5, zorder=7)
    ax.plot(0.0, 1.0, "^", color=SPD_ORANGE, ms=8.5, zorder=7)
    for xy, text, col, ha in (
        ((0.56, 0.90), "start B₀", "#374151", "left"),
        ((0.04, 1.17), "local min, f = 1.125", SPD_ORANGE, "center"),
        ((-0.92, -0.33), "global min, f = 0.500", SPD_GREEN, "center"),
        ((1.0, -0.33), "global min", SPD_GREEN, "center"),
        ((0.95, 0.45), "BᵀB = 1", SPD_GREY, "left"),
        ((0.22, 0.74), "retraction", SPD_ORANGE, "center"),
        ((-1.28, 0.62), "ProLand", SPD_BLUE, "center"),
    ):
        ax.text(*xy, text, color=col, ha=ha, fontsize=8.5)
    ax.set(
        aspect="equal",
        xlim=(-1.55, 1.35),
        ylim=(-0.42, 1.36),
        title="Basis trajectories",
        xlabel="Basis coordinate B₁",
        ylabel="Basis coordinate B₂",
    )
    style_axes(ax, grid_axis="none")


def proland_landing_explorer(frames):
    """Interactive SVG slider over sampled Landing strengths rho and retraction."""
    uid = f"proland_{uuid4().hex[:10]}"
    x_min, x_max = -1.32, 0.72
    y_min, y_max = -0.26, 1.44
    px0, px1 = 26.0, 254.0
    py0, py1 = 166.0, 22.0

    def _map_xy(xv, yv):
        px = px0 + ((float(xv) - x_min) / (x_max - x_min)) * (px1 - px0)
        py = py0 - ((float(yv) - y_min) / (y_max - y_min)) * (py0 - py1)
        return min(max(px, px0), px1), min(max(py, py1), py0)

    def _poly(pts_xy):
        out = []
        for xv, yv in pts_xy:
            px, py = _map_xy(xv, yv)
            out.append(f"{px:.1f},{py:.1f}")
        return "M" + " L".join(out)

    th = np.linspace(0.24 * np.pi, 1.08 * np.pi, 95)
    circ_path = _poly(np.column_stack([np.cos(th), np.sin(th)]))
    sx0, sy0 = _map_xy(0.5, np.sqrt(3.0) / 2.0)
    gx1, gy1 = _map_xy(-1.0, 0.0)
    lx1, ly1 = _map_xy(0.0, 1.0)

    data = []
    for f in frames:
        ex, ey = _map_xy(f["end_xy"][0], f["end_xy"][1])
        data.append(
            dict(
                path=_poly(f["pts"]),
                ex=round(ex, 1),
                ey=round(ey, 1),
                lbl=f["label"],
                loss=f"{f['loss']:.3f}",
                vmax=f"{f['viol_max']:.3f}",
                vend=f"{f['viol_end']:.1e}",
                basin=f["basin"],
                col=SPD_GREEN if f["loss"] < 0.7 else SPD_ORANGE,
            )
        )
    init = 4
    f0 = data[init]
    svg = f"""
      <title>Basis B trajectory across sampled Landing strengths rho</title>
      <line x1="{px0}" y1="{py1}" x2="{px0}" y2="{py0}" stroke="#9CA3AF"/>
      <line x1="{px0}" y1="{py0}" x2="{px1}" y2="{py0}" stroke="#9CA3AF"/>
      <path d="{circ_path}" fill="none" stroke="{SPD_GREY}"
            stroke-width="1.4" stroke-dasharray="4 3"/>
      <path data-tr d="{f0["path"]}" fill="none" stroke="{SPD_BLUE}"
            stroke-width="2.4"/>
      <circle cx="{sx0:.1f}" cy="{sy0:.1f}" r="3.8" fill="#374151"/>
      <circle cx="{gx1:.1f}" cy="{gy1:.1f}" r="5.0" fill="{SPD_GREEN}"/>
      <circle cx="{lx1:.1f}" cy="{ly1:.1f}" r="4.6" fill="{SPD_ORANGE}"/>
      <circle data-end cx="{f0["ex"]}" cy="{f0["ey"]}" r="4.2"
              fill="none" stroke="{SPD_BLUE}" stroke-width="2.0"/>
      <text x="28" y="14" font-size="9.5" fill="{SPD_GREY}">-- St(2,1)</text>
      <text x="88" y="14" font-size="9.5" fill="{SPD_GREEN}"
            font-weight="600">● Global (−1,0)</text>
      <text x="176" y="14" font-size="9.5" fill="{SPD_ORANGE}"
            font-weight="600">● Local (0,1)</text>
      <text x="{(px0 + px1) / 2:.0f}" y="184" font-size="10" text-anchor="middle"
            fill="#4B5563">Basis vector B = (B₁, B₂)ᵀ trajectory</text>"""
    controls = f"""
      <style>@media print {{ #{uid} [data-c] {{ display:none }} }}</style>
      <div data-c hidden style="margin-bottom:8px;">
        <label for="{uid}_s" style="font-weight:600;display:block;margin-bottom:4px;">
          Feasibility rule: <span data-lbl>{f0["lbl"]}</span></label>
        <input id="{uid}_s" type="range" min="0" max="{len(data) - 1}" value="{init}"
               aria-valuetext="{f0["lbl"]}" style="width:100%;accent-color:{SPD_BLUE};">
      </div>
      <div aria-live="polite" aria-atomic="true"
           style="padding:8px 10px;border-radius:6px;background:#F9FAFB;
                  font-family:ui-monospace,monospace;font-size:11.5px;">
        <div>Converged minimum: <strong data-bs style="color:{f0["col"]};">{f0["basin"]}</strong></div>
        <div>Final objective f(BA): <strong data-ls>{f0["loss"]}</strong></div>
        <div>Peak tube excursion max |BᵀB−1|: <strong data-vm>{f0["vmax"]}</strong></div>
        <div>Final feasibility |BᵀB−1|: <strong data-ve>{f0["vend"]}</strong></div>
      </div>"""
    script = f"""
      const r = document.getElementById("{uid}");
      const s = r.querySelector("input");
      const F = {json.dumps(data, separators=(",", ":"))};
      s.addEventListener("input", () => {{
        const f = F[+s.value];
        r.querySelector("[data-tr]").setAttribute("d", f.path);
        const e = r.querySelector("[data-end]");
        e.setAttribute("cx", f.ex);
        e.setAttribute("cy", f.ey);
        r.querySelector("[data-lbl]").textContent = f.lbl;
        const bs = r.querySelector("[data-bs]");
        bs.textContent = f.basin;
        bs.style.color = f.col;
        r.querySelector("[data-ls]").textContent = f.loss;
        r.querySelector("[data-vm]").textContent = f.vmax;
        r.querySelector("[data-ve]").textContent = f.vend;
        s.setAttribute("aria-valuetext", f.lbl);
      }});
      r.querySelector("[data-c]").hidden = false;"""
    return _widget_card(
        uid,
        "Final minimum for sampled values of ρ",
        "Same start and schedule, nine feasibility rules. ρ = 0.20, 0.30 and 0.34 reach "
        "the global minimum (−1, 0); ρ = 0.23, the other sampled values and retraction "
        "end at (0, 1).",
        svg,
        controls,
        script,
        svg_w=272,
        svg_h=192,
    )


def plot_gram_floor(gammas, viol_orth, viol_unproj):
    """Plot constraint violation vs step size with and without B^T D = 0."""
    _, ax = plt.subplots(figsize=(4.8, 3.6), layout="constrained")
    ax.loglog(gammas, viol_unproj, "s--", color=SPD_ORANGE, lw=2.1, ms=6.0)
    ax.loglog(gammas, viol_orth, "o-", color=SPD_BLUE, lw=2.3, ms=6.2)
    ref_g2 = 0.45 * viol_orth[0] * (np.asarray(gammas) / gammas[0]) ** 2
    ax.loglog(gammas, ref_g2, ":", color=SPD_GREY, lw=1.3)
    ax.text(gammas[1], 2.1 * viol_unproj[1], "BᵀD ≠ 0", color=SPD_ORANGE, ha="center")
    ax.text(gammas[2], 3.2 * viol_orth[2], "BᵀD = 0", color=SPD_BLUE, ha="right")
    ax.text(1.15 * gammas[2], 0.4 * ref_g2[2], "slope 2", color=SPD_GREY, ha="left")
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xticks([4e-3, 1e-2, 3e-2, 6e-2])
    ax.set_xticklabels(["0.004", "0.01", "0.03", "0.06"])
    ax.set(
        title="Violation floor",
        xlabel="Step size γ",
        ylabel="‖BᵀB − I‖ after 100 updates",
    )
    style_axes(ax)


def plot_bimap_spd_adaptation(runs):
    """Plot median and IQR of loss and Stiefel violation over held-out problems."""
    _, axes = plt.subplots(1, 2, figsize=(8.6, 3.6), layout="constrained")
    specs = (
        ("ProLand", SPD_BLUE, "-"),
        ("No Landing", SPD_PURPLE, "--"),
        ("Per-factor Muon", SPD_ORANGE, "-."),
    )
    for name, col, sty in specs:
        for k, ax in enumerate(axes):
            lo, med, hi = np.percentile(runs[name][:, k], [25, 50, 75], axis=0)
            steps = np.arange(len(med))
            keep = med > 1e-12  # the initial basis is feasible to rounding error
            ax.semilogy(steps[keep], med[keep], ls=sty, color=col, lw=2.2, label=name)
            ax.fill_between(
                steps[keep], lo[keep], hi[keep], color=col, alpha=0.15, lw=0
            )
    worst = runs["ProLand"][:, 1].max(axis=0)
    axes[1].semilogy(steps[1:], worst[1:], color=SPD_BLUE, lw=0.8)
    axes[1].text(48, 0.2, "ProLand, maximum", color=SPD_BLUE, fontsize=8.5)
    axes[0].set(title="Teacher-fitting loss", ylabel="Mean squared AIRM distance")
    axes[1].set(
        title="Basis violation", ylabel="‖BᵀB − I‖ (operator norm)", ylim=(1e-4, 20)
    )
    axes[0].legend(loc="lower left", frameon=False, fontsize=8.5)
    for ax in axes:
        ax.set_xlabel("Update")
    style_axes(axes, panel_letters="AB")
