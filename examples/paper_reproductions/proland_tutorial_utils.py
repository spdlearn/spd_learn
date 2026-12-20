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
    """Plot ProLand infeasible excursion vs. per-step polar retraction on St(2, 1)."""
    _, ax = plt.subplots(figsize=(5.6, 3.9), layout="constrained")
    gx = np.linspace(-1.38, 1.05, 170)
    gy = np.linspace(-0.32, 1.38, 140)
    xx, yy = np.meshgrid(gx, gy)
    r2 = np.maximum(xx**2 + yy**2, 1e-6)
    num = 1.5 * xx**2 + 1.0 * yy**2
    den = xx**4 + yy**4 + 8.0 * (xx**2) * (yy**2)
    c_opt = num / np.maximum(den, 1e-6)
    w11, w22, w12 = c_opt * xx**2, c_opt * yy**2, c_opt * xx * yy
    z_bg = 0.5 * ((w11 - 1.5) ** 2 + (w22 - 1.0) ** 2 + 8.0 * w12**2)
    z_bg = np.where(r2 < 0.05, np.nan, z_bg)
    ax.contour(
        xx,
        yy,
        z_bg,
        levels=[0.55, 0.80, 1.02, 1.20],
        colors="#E2E8F0",
        linewidths=0.85,
    )

    th = np.linspace(-0.12 * np.pi, 1.12 * np.pi, 260)
    ax.plot(
        np.cos(th),
        np.sin(th),
        ls="--",
        lw=1.3,
        color=SPD_GREY,
        label="Stiefel circle BᵀB = 1",
    )
    ax.plot(
        b_ret[:, 0],
        b_ret[:, 1],
        ls="--",
        lw=2.3,
        color=SPD_ORANGE,
        label="Per-step retraction (f = 1.125)",
    )
    ax.plot(
        b_pro[:, 0],
        b_pro[:, 1],
        lw=2.5,
        color=SPD_BLUE,
        label="ProLand ρ = 0.30 (f = 0.500)",
    )
    ax.plot(
        b_pro[0, 0],
        b_pro[0, 1],
        "D",
        color="#374151",
        ms=6.8,
        zorder=6,
        label="Initial basis B₀",
    )
    ax.plot(
        [-1.0, 1.0],
        [0.0, 0.0],
        "*",
        color=SPD_GREEN,
        ms=11.5,
        zorder=7,
        label="Global min diag(1.5, 0)",
    )
    ax.plot(
        0.0,
        1.0,
        "^",
        color=SPD_ORANGE,
        ms=8.5,
        zorder=7,
        label="Local trap diag(0, 1)",
    )
    ax.set(
        aspect="equal",
        xlim=(-1.36, 1.08),
        ylim=(-0.30, 1.36),
        title="Infeasible ProLand escapes a strict Stiefel local trap",
        xlabel="Basis coordinate B₁",
        ylabel="Basis coordinate B₂",
    )
    ax.legend(loc="lower right", frameon=False, fontsize=7.5)
    style_axes(ax, grid_axis="both")


def proland_landing_explorer(frames):
    """Interactive SVG slider sweeping Landing strength rho from soft to hard retraction."""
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
    init = 3
    f0 = data[init]
    svg = f"""
      <title>Basis B trajectory across Landing strength rho</title>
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
            font-weight="600">● Trap (0,1)</text>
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
        "Interactive Landing-Tube Explorer: Escape Window vs. Hard Retraction",
        "Sweep ρ from soft Landing to per-step Polar Retraction: moderate Landing "
        "(ρ ∈ [0.20, 0.34]) swings past (0, 1) in the ambient tube to reach the global "
        "minimum (−1, 0), whereas stiff ρ or retraction stalls at (0, 1).",
        svg,
        controls,
        script,
        svg_w=272,
        svg_h=192,
    )


def plot_gram_floor_and_core_cost(
    gammas, viol_orth, viol_unproj, dims, cost_dense, cost_thin
):
    """Plot O(gamma^2) feasibility floor from B^T D_B = 0 and 2r x 2r core FLOP scaling."""
    _, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.6, 3.6), layout="constrained")
    ax1.loglog(
        gammas,
        viol_unproj,
        "s--",
        color=SPD_ORANGE,
        lw=2.1,
        ms=6.0,
        label="Unprojected BᵀD_B ≠ 0  ~  O(γ)",
    )
    ax1.loglog(
        gammas,
        viol_orth,
        "o-",
        color=SPD_BLUE,
        lw=2.3,
        ms=6.2,
        label="ProLand BᵀD_B = 0  ~  O(γ²)",
    )
    ref_g2 = viol_orth[0] * (np.asarray(gammas) / gammas[0]) ** 2
    ax1.loglog(
        gammas,
        ref_g2,
        ":",
        color=SPD_GREY,
        lw=1.3,
        label="Exact quadratic slope 2.0",
    )
    ax1.xaxis.set_minor_formatter(plt.NullFormatter())
    ax1.set_xticks([4e-3, 1e-2, 3e-2, 6e-2])
    ax1.set_xticklabels(["0.004", "0.01", "0.03", "0.06"])
    ax1.set(
        title="BᵀD_B = 0 cancels O(γ) feasibility drift",
        xlabel="Optimization step size γ",
        ylabel="Steady-state violation ‖BᵀB − I‖_op",
    )
    ax1.legend(loc="upper left", frameon=False, fontsize=7.8)

    ax2.loglog(
        dims,
        cost_dense,
        "s--",
        color=SPD_ORANGE,
        lw=2.1,
        ms=6.0,
        label="Dense m × m polar SVD  O(m³)",
    )
    ax2.loglog(
        dims,
        cost_thin,
        "o-",
        color=SPD_BLUE,
        lw=2.3,
        ms=6.2,
        label="Exact 2r × 2r thin core  O(mr² + r³)",
    )
    ax2.annotate(
        "Exact match (< 10⁻¹⁴)\n23,000× fewer ops at m = 1024",
        xy=(dims[-2], cost_thin[-2]),
        xytext=(dims[2] * 1.05, cost_thin[-2] * 2.6),
        fontsize=7.8,
        weight="bold",
        color=SPD_BLUE,
    )
    ax2.set(
        title="Small-core polar realization (r = 4)",
        xlabel="Adapter row/column dimension m",
        ylabel="Polar + direction FLOPs per step",
    )
    ax2.legend(loc="upper left", frameon=False, fontsize=7.8)
    style_axes((ax1, ax2), grid_axis="both")


def plot_bimap_spd_adaptation(steps, l_pro, l_nol, l_pf, v_pro, v_nol, v_pf):
    """Plot BiMap SPD spatial-filter AIRM loss and Stiefel feasibility trajectories."""
    _, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.6, 3.6), layout="constrained")
    specs = (
        ("ProLand (ρ = 0.12)", l_pro, v_pro, SPD_BLUE, "-"),
        ("Without Landing (ρ = 0)", l_nol, v_nol, SPD_PURPLE, "--"),
        ("Per-factor Muon (ρ = 0)", l_pf, v_pf, SPD_ORANGE, ":"),
    )
    for lb, ls_arr, vs_arr, col, sty in specs:
        ax1.semilogy(steps, ls_arr, ls=sty, color=col, lw=2.2, label=lb)
        ax2.semilogy(
            steps,
            np.maximum(vs_arr, 1e-5),
            ls=sty,
            color=col,
            lw=2.2,
            label=lb,
        )
    ax1.set(
        title="BiMap SPD spatial-filter AIRM loss",
        xlabel="Optimization iteration t",
        ylabel="Mean squared AIRM distance",
    )
    ax1.legend(loc="upper right", frameon=False, fontsize=7.8)
    ax2.set(
        title="Basis orthonormality error ‖BᵀB − I‖_op",
        xlabel="Optimization iteration t",
        ylabel="Operator-norm Stiefel violation",
        ylim=(5e-4, 4.5),
    )
    ax2.legend(loc="center right", frameon=False, fontsize=7.8)
    style_axes((ax1, ax2), grid_axis="both")
