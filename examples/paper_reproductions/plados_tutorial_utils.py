# Copyright (c) 2024-now SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause
"""Figures and interactive explorer for the PLADOS decentralized Stiefel tutorial."""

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


def plot_penalty_contraction(steps, d_comp, d_er, d_ring, s2_er, s2_ring):
    """Plot Q-linear contraction of F(X) = W Phi_{1/3}(X) vs rho_*^t theory."""
    _, ax = plt.subplots(figsize=(5.6, 3.8), layout="constrained")
    specs = (
        ("Complete (σ₂ = 0 → ρ* = 1/3)", d_comp, 1.0 / 3.0, SPD_BLUE),
        (f"ER(0.65) (σ₂ = {s2_er:.2f} → ρ* = {s2_er:.2f})", d_er, s2_er, SPD_GREEN),
        (
            f"8-node Ring (σ₂ = {s2_ring:.2f} → ρ* = {s2_ring:.2f})",
            d_ring,
            s2_ring,
            SPD_ORANGE,
        ),
    )
    for k, (lb, arr, rate, col) in enumerate(specs):
        ax.semilogy(steps, arr, "o-", color=col, lw=2.2, ms=4.8, label=lb)
        ref = arr[0] * (rate ** np.asarray(steps, dtype=float))
        ref_lb = "Exact ρ*ᵗ = max(σ₂(W), 1/3)ᵗ" if k == 0 else None
        ax.semilogy(steps, ref, "--", color=col, lw=1.2, alpha=0.65, label=ref_lb)
    ax.set(
        title="Parameter-free γ = 1/3 contracts consensus + Stiefel error",
        xlabel="Penalty-only iteration t",
        ylabel="Distance d(Xᵗ) to consensus Stiefel C",
        ylim=(5e-11, 3.5),
    )
    ax.legend(loc="lower left", frameon=False, fontsize=7.5)
    style_axes(ax, grid_axis="both")


def plados_contraction_explorer(frames):
    """Interactive SVG slider sweeping (graph topology, Landing gamma) on log10 d(X^t)."""
    uid = f"plados_{uuid4().hex[:10]}"
    px0, px1 = 38.0, 254.0
    py0, py1 = 160.0, 28.0
    y_lo, y_hi = -9.5, 0.5
    n_t = len(frames[0]["log_emp"]) - 1

    def _poly(vals):
        pts = []
        for idx, yv in enumerate(vals):
            px = px0 + (idx / max(n_t, 1)) * (px1 - px0)
            yc = min(max(float(yv), y_lo), y_hi)
            py = py0 - ((yc - y_lo) / (y_hi - y_lo)) * (py0 - py1)
            pts.append(f"{px:.1f},{py:.1f}")
        return "M" + " L".join(pts)

    data = []
    for f in frames:
        data.append(
            dict(
                emp=_poly(f["log_emp"]),
                th=_poly(f["log_th"]),
                lbl=f["label"],
                s2=f"{f['sigma2']:.3f}",
                nrm=f"{f['norm_factor']:.3f}",
                rs=f"{f['rho_star']:.3f}",
                re=f"{f['emp_rate']:.3f}",
                dom=f["bottleneck"],
            )
        )
    init = 1
    f0 = data[init]
    svg = f"""
      <title>Log10 consensus-Stiefel error across gamma and topology</title>
      <line x1="{px0}" y1="{py1}" x2="{px0}" y2="{py0}" stroke="#9CA3AF"/>
      <line x1="{px0}" y1="{py0}" x2="{px1}" y2="{py0}" stroke="#9CA3AF"/>
      <path data-th d="{f0["th"]}" fill="none" stroke="{SPD_ORANGE}"
            stroke-width="1.8" stroke-dasharray="5 3"/>
      <path data-em d="{f0["emp"]}" fill="none" stroke="{SPD_BLUE}"
            stroke-width="2.4"/>
      <text x="40" y="16" font-size="9.8" fill="{SPD_BLUE}"
            font-weight="600">— Measured log₁₀ d(Xᵗ)</text>
      <text x="160" y="16" font-size="9.8" fill="{SPD_ORANGE}"
            font-weight="600">-- Theory ρ*ᵗ</text>
      <text x="10" y="36" font-size="9.2" fill="#6B7280">10⁰</text>
      <text x="6" y="158" font-size="9.2" fill="#6B7280">10⁻⁹</text>
      <text x="{(px0 + px1) / 2:.0f}" y="182" font-size="10" text-anchor="middle"
            fill="#4B5563">Iteration t = 0 … {n_t}</text>"""
    controls = f"""
      <style>@media print {{ #{uid} [data-c] {{ display:none }} }}</style>
      <div data-c hidden style="margin-bottom:8px;">
        <label for="{uid}_s" style="font-weight:600;display:block;margin-bottom:4px;">
          Setting: <span data-lbl>{f0["lbl"]}</span></label>
        <input id="{uid}_s" type="range" min="0" max="{len(data) - 1}" value="{init}"
               aria-valuetext="{f0["lbl"]}" style="width:100%;accent-color:{SPD_BLUE};">
      </div>
      <div aria-live="polite" aria-atomic="true"
           style="padding:8px 10px;border-radius:6px;background:#F9FAFB;
                  font-family:ui-monospace,monospace;font-size:11.5px;">
        <div>Graph σ₂(W): <strong data-s2>{f0["s2"]}</strong> · |1 − 2γ|: <strong data-nr>{f0["nrm"]}</strong></div>
        <div>Theory ρ* = max(σ₂, |1−2γ|): <strong data-rs style="color:{SPD_ORANGE};">{f0["rs"]}</strong></div>
        <div>Measured tail contraction: <strong data-re style="color:{SPD_BLUE};">{f0["re"]}</strong></div>
        <div>Active bottleneck: <strong data-dm>{f0["dom"]}</strong></div>
      </div>"""
    script = f"""
      const r = document.getElementById("{uid}");
      const s = r.querySelector("input");
      const F = {json.dumps(data, separators=(",", ":"))};
      s.addEventListener("input", () => {{
        const f = F[+s.value];
        r.querySelector("[data-em]").setAttribute("d", f.emp);
        r.querySelector("[data-th]").setAttribute("d", f.th);
        r.querySelector("[data-lbl]").textContent = f.lbl;
        r.querySelector("[data-s2]").textContent = f.s2;
        r.querySelector("[data-nr]").textContent = f.nrm;
        r.querySelector("[data-rs]").textContent = f.rs;
        r.querySelector("[data-re]").textContent = f.re;
        r.querySelector("[data-dm]").textContent = f.dom;
        s.setAttribute("aria-valuetext", f.lbl);
      }});
      r.querySelector("[data-c]").hidden = false;"""
    return _widget_card(
        uid,
        "Interactive RSI Contraction Explorer: Topology σ₂(W) vs. Normal |1 − 2γ|",
        "Sweep across network topologies and Landing coefficients γ: Lemma A.4 splits "
        "normal errors orthogonally into consensus-normal (|1 − 2γ|) and disagreement "
        "(σ₂(W)), fixing γ = 1/3 universally without problem-dependent tuning.",
        svg,
        controls,
        script,
        svg_w=272,
        svg_h=190,
    )


def plot_drsgd_and_topologies(it_grid, e_plados, e_drsgd, topo_curves):
    """Plot PLADOS vs retraction-based DRSGD and topology invariance across 4 networks."""
    _, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(8.6, 3.6), sharey=True, layout="constrained"
    )
    ax1.semilogy(
        it_grid,
        e_drsgd,
        "--",
        color=SPD_ORANGE,
        lw=2.2,
        label="DRSGD (per-node polar SVD)",
    )
    ax1.semilogy(
        it_grid,
        e_plados,
        "-",
        color=SPD_BLUE,
        lw=2.2,
        label="PLADOS γ = 1/3 (GEMM only)",
    )
    ax1.set(
        title="PLADOS matches retraction-based DRSGD",
        xlabel="Stochastic iteration k (8-node Ring)",
        ylabel="Consensus Grassmann error",
    )
    ax1.legend(loc="upper right", frameon=False, fontsize=7.8)

    cols = (SPD_BLUE, SPD_GREEN, SPD_PURPLE, SPD_ORANGE)
    stys = ("-", "--", "-.", ":")
    for (name, vals), col, sty in zip(topo_curves, cols, stys):
        ax2.semilogy(it_grid, vals, ls=sty, color=col, lw=2.1, label=name)
    ax2.set(
        title="Topology invariance at γ = 1/3",
        xlabel="Stochastic iteration k",
    )
    ax2.legend(loc="upper right", frameon=False, fontsize=7.8)
    style_axes((ax1, ax2), grid_axis="both")


def plot_speedup_and_heterogeneity(nodes, mse_nodes, it_het, het_curves):
    """Plot 1/n multi-node variance speedup and non-IID heterogeneity plateaus."""
    _, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.6, 3.6), layout="constrained")
    ax1.loglog(
        nodes,
        mse_nodes,
        "o-",
        color=SPD_BLUE,
        lw=2.3,
        ms=6.5,
        label="PLADOS steady-state E[d_Gr²]",
    )
    ref_1n = mse_nodes[0] * (nodes[0] / np.asarray(nodes, dtype=float))
    ax1.loglog(
        nodes,
        ref_1n,
        "--",
        color=SPD_GREY,
        lw=1.5,
        label="Ideal 1 / n linear variance scaling",
    )
    ax1.xaxis.set_minor_formatter(plt.NullFormatter())
    ax1.yaxis.set_minor_formatter(plt.NullFormatter())
    ax1.set_xticks(nodes)
    ax1.set_xticklabels([str(n_v) for n_v in nodes])
    ax1.set_yticks([1e-3, 3e-3, 1e-2, 2e-2])
    ax1.set_yticklabels(["0.001", "0.003", "0.01", "0.02"])
    ax1.set(
        title="Linear multi-node variance reduction",
        xlabel="Number of decentralized nodes n",
        ylabel="Tail squared Grassmann error",
    )
    ax1.legend(loc="upper right", frameon=False, fontsize=7.8)

    h_specs = (
        ("IID partition (ρ_het = 0.0)", het_curves[0.0], SPD_BLUE, "-"),
        ("Mixed skew (ρ_het = 0.6)", het_curves[0.6], SPD_PURPLE, "--"),
        ("Full block skew (ρ_het = 1.0)", het_curves[1.0], SPD_ORANGE, "-."),
    )
    for lb, vals, col, sty in h_specs:
        ax2.semilogy(it_het, vals, ls=sty, color=col, lw=2.1, label=lb)
    ax2.set(
        title="Constant-step non-IID plateaus O(nα²ξ²)",
        xlabel="Full-gradient epoch k (8-node Ring)",
        ylabel="Consensus Riemannian grad ‖grad f(X̄)‖_F",
    )
    ax2.legend(loc="upper right", frameon=False, fontsize=7.7)
    style_axes((ax1, ax2), grid_axis="both")
