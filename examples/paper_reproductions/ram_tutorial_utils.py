# Copyright (c) 2024-now SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause
"""Figures and interactive explorer for the Riemannian Associative Memory tutorial."""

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


def plot_curvature_profiles(u_grid, de_geo, de_sph, de_spd, u_shell):
    """Plot radial energy shifts ΔE(r) on S^63 vs. SPD(128) at beta = 10 < 62/3."""
    _, ax = plt.subplots(figsize=(5.5, 3.7), layout="constrained")
    ax.axhline(0.0, color=SPD_GREY, ls=":", lw=1.1)
    ax.plot(
        u_grid,
        de_geo,
        color=SPD_GREY,
        ls="--",
        lw=1.9,
        label="Geodesic E_geo (any manifold)",
    )
    ax.plot(
        u_grid,
        de_sph,
        color=SPD_ORANGE,
        lw=2.3,
        label="Corrected E_vc on S⁶³ (+Ric erases)",
    )
    ax.plot(
        u_grid,
        de_spd,
        color=SPD_BLUE,
        lw=2.4,
        label="Corrected E_vc on SPD(128) (−Ric reinforces)",
    )
    idx_s = int(np.argmin(de_sph))
    ax.plot(u_shell, de_sph[idx_s], "o", color=SPD_ORANGE, ms=7.0)
    ax.annotate(
        f"Erasure shell (r = {u_shell:.2f}h)",
        xy=(u_shell, de_sph[idx_s]),
        xytext=(u_shell - 0.36, de_sph[idx_s] - 0.042),
        fontsize=8.2,
        weight="bold",
        color=SPD_ORANGE,
    )
    ax.plot(0.0, 0.0, "*", color=SPD_BLUE, ms=10.0, zorder=5)
    ax.set(
        title="Curvature splits two energies identical in flat space (β = 10)",
        xlabel="Normalized geodesic radius r / h from stored memory",
        ylabel="Energy shift E(r) − E(0)",
        xlim=(-0.02, 0.97),
        ylim=(-0.18, 0.48),
    )
    ax.legend(loc="upper left", frameon=False, fontsize=8.0)
    style_axes(ax, grid_axis="both")


def curvature_energy_explorer(frames):
    """Keyboard-operated SVG slider sweeping inverse bandwidth beta across beta*=62/3."""
    uid = f"ram_{uuid4().hex[:10]}"
    x0, x1, y0, y1 = 36.0, 256.0, 156.0, 32.0

    def _poly(xs, ys, y_min, y_max):
        pts = []
        for xv, yv in zip(xs, ys):
            px = x0 + float(xv) * (x1 - x0)
            py = y0 - ((float(yv) - y_min) / (y_max - y_min)) * (y0 - y1)
            pts.append(f"{px:.1f},{py:.1f}")
        return "M" + " L".join(pts)

    # One range for every slider state, wide enough that no curve is cut.
    y_all = np.concatenate(
        [f[k] for f in frames for k in ("de_geo", "de_sph", "de_spd")]
    )
    y_lo, y_hi = float(y_all.min()) - 0.02, float(y_all.max()) + 0.02
    y_zero = round(y0 - ((0.0 - y_lo) / (y_hi - y_lo)) * (y0 - y1), 1)
    data = []
    for f in frames:
        u = f["u"]
        sh_x = round(x0 + f["shell_u"] * (x1 - x0), 1)
        sh_y = round(
            y0 - ((f["shell_y"] - y_lo) / (y_hi - y_lo)) * (y0 - y1),
            1,
        )
        data.append(
            dict(
                geo=_poly(u, f["de_geo"], y_lo, y_hi),
                sph=_poly(u, f["de_sph"], y_lo, y_hi),
                spd=_poly(u, f["de_spd"], y_lo, y_hi),
                sx=sh_x,
                sy=sh_y,
                b=f"{f['beta']:.1f}",
                st=f["status"],
                rs=f"{f['shell_u']:.2f}h",
                hs=f"{f['hess_sph']:+.2f}",
            )
        )
    init = 3
    f0 = data[init]
    svg = f"""
      <title>Radial energy profiles across Ricci curvature threshold</title>
      <line x1="{x0}" y1="{y_zero}" x2="{x1}" y2="{y_zero}"
            stroke="#D1D5DB" stroke-dasharray="3 3"/>
      <line x1="{x0}" y1="{y1}" x2="{x0}" y2="{y0}" stroke="#9CA3AF"/>
      <line x1="{x0}" y1="{y0}" x2="{x1}" y2="{y0}" stroke="#9CA3AF"/>
      <path data-geo d="{f0["geo"]}" fill="none" stroke="{SPD_GREY}"
            stroke-width="1.8" stroke-dasharray="5 3"/>
      <path data-sph d="{f0["sph"]}" fill="none" stroke="{SPD_ORANGE}"
            stroke-width="2.3"/>
      <path data-spd d="{f0["spd"]}" fill="none" stroke="{SPD_BLUE}"
            stroke-width="2.4"/>
      <circle data-sh cx="{f0["sx"]}" cy="{f0["sy"]}" r="4.2" fill="{SPD_ORANGE}"/>
      <text x="12" y="15" font-size="9.8" fill="{SPD_GREY}">-- E_geo</text>
      <text x="68" y="15" font-size="9.8" fill="{SPD_ORANGE}"
            font-weight="600">— S⁶³ E_vc</text>
      <text x="138" y="15" font-size="9.8" fill="{SPD_BLUE}"
            font-weight="600">— SPD(128) E_vc</text>
      <text x="{(x0 + x1) / 2:.0f}" y="184" font-size="10" text-anchor="middle"
            fill="#4B5563">Normalized geodesic distance r / h</text>"""
    controls = f"""
      <style>@media print {{ #{uid} [data-c] {{ display:none }} }}</style>
      <div data-c hidden style="margin-bottom:8px;">
        <label for="{uid}_s" style="font-weight:600;display:block;margin-bottom:4px;">
          Inverse bandwidth β = <span data-b>{f0["b"]}</span>
          (S⁶³ threshold β* = 20.7)</label>
        <input id="{uid}_s" type="range" min="0" max="{len(data) - 1}" value="{init}"
               aria-valuetext="beta {f0["b"]}" style="width:100%;accent-color:{SPD_BLUE};">
      </div>
      <div aria-live="polite" aria-atomic="true"
           style="padding:8px 10px;border-radius:6px;background:#F9FAFB;
                  font-family:ui-monospace,monospace;font-size:11.5px;">
        <div>S⁶³ center: <strong data-st style="color:{SPD_ORANGE};">{f0["st"]}</strong></div>
        <div>S⁶³ Hess coeff (1 − 62/3β)/(1 + ε): <strong data-hs>{f0["hs"]}</strong></div>
        <div>S⁶³ min radius: <strong data-rs>{f0["rs"]}</strong></div>
        <div>SPD(128) center: <strong style="color:{SPD_BLUE};">Stable (r = 0.00h)</strong></div>
      </div>"""
    script = f"""
      const r = document.getElementById("{uid}");
      const s = r.querySelector("input");
      const F = {json.dumps(data, separators=(",", ":"))};
      s.addEventListener("input", () => {{
        const f = F[+s.value];
        r.querySelector("[data-geo]").setAttribute("d", f.geo);
        r.querySelector("[data-sph]").setAttribute("d", f.sph);
        r.querySelector("[data-spd]").setAttribute("d", f.spd);
        const c = r.querySelector("[data-sh]");
        c.setAttribute("cx", f.sx);
        c.setAttribute("cy", f.sy);
        ["b", "st", "rs", "hs"].forEach(k =>
          r.querySelector(`[data-${{k}}]`).textContent = f[k]);
        s.setAttribute("aria-valuetext", "beta " + f.b);
      }});
      r.querySelector("[data-c]").hidden = false;"""
    return _widget_card(
        uid,
        "Interactive Ricci Threshold Explorer: S⁶³ Erasure vs. SPD(128) Reinforcement",
        "Sweep β across β* = 62/3 ≈ 20.7: below β*, S⁶³ E_vc flips its memory center "
        "unstable (orange dot moves off-center); at β* the center is degenerate. "
        "SPD(128) stays stable at r = 0.",
        svg,
        controls,
        script,
        svg_w=272,
        svg_h=192,
    )


def plot_emergence_and_denoising(
    orig_xy, pair_xy, tri_xy, paths_xy, h_rad, spreads, err_ai, err_eu
):
    """Plot all 2^3 - 1 = 7 SPD modes in tangent chart and asymmetric denoising bias."""
    _, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.6, 3.6), layout="constrained")
    th = np.linspace(0.0, 2.0 * np.pi, 160)
    for k, (ox, oy) in enumerate(orig_xy):
        lb = "Support radius h" if k == 0 else None
        ax1.plot(
            ox + h_rad * np.cos(th),
            oy + h_rad * np.sin(th),
            color="#9CA3AF",
            ls="--",
            lw=1.0,
            label=lb,
        )
    for k, pxy in enumerate(paths_xy):
        lb = "Mean-shift path" if k == 0 else None
        ax1.plot(pxy[:, 0], pxy[:, 1], color=SPD_GREY, lw=1.1, alpha=0.75, label=lb)
    ax1.plot(
        orig_xy[:, 0],
        orig_xy[:, 1],
        "*",
        color=SPD_BLUE,
        ms=11,
        zorder=5,
        label="Stored SPD (3)",
    )
    ax1.plot(
        pair_xy[:, 0],
        pair_xy[:, 1],
        "o",
        color=SPD_ORANGE,
        ms=7.5,
        zorder=5,
        label="Emergent pairs (3)",
    )
    ax1.plot(
        tri_xy[0],
        tri_xy[1],
        "s",
        color=SPD_GREEN,
        ms=8.0,
        zorder=6,
        label="Emergent triple (1)",
    )
    ax1.set(
        aspect="equal",
        xlim=(-0.92, 0.98),
        ylim=(-0.88, 1.28),
        title="2³ − 1 = 7 modes on SPD(2)",
        xlabel="Tangent coordinate u₁",
        ylabel="Tangent coordinate u₂",
    )
    ax1.legend(loc="upper left", frameon=False, fontsize=7.4, ncol=2)

    ax2.plot(
        spreads,
        err_eu,
        "s--",
        color=SPD_ORANGE,
        lw=2.1,
        ms=6,
        label="Ambient Euclidean mean",
    )
    ax2.plot(
        spreads,
        err_ai,
        "o-",
        color=SPD_BLUE,
        lw=2.3,
        ms=6,
        label="Intrinsic AIRM mean shift",
    )
    ax2.set(
        title="Asymmetric SPD(3) center recovery",
        xlabel="Asymmetric tangent spread a",
        ylabel="AIRM error to true Fréchet center",
        ylim=(-0.03, max(err_eu) * 1.24),
    )
    ax2.legend(loc="upper left", frameon=False, fontsize=8.0)
    style_axes((ax1, ax2), grid_axis="y", panel_letters="AB")


def plot_eeg_retrieval(durs, rec_dur, kappas, rec_kap):
    """Plot mean singleton-basin recall and its range over seeds (axis 0)."""
    _, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(8.6, 3.5), sharey=True, layout="constrained"
    )
    specs = (
        ("Intrinsic AIRM (E_geo)", "ai", SPD_BLUE, "o-"),
        ("Native Log-Euclidean", "le", SPD_PURPLE, "s--"),
        ("Native Frobenius", "eu", SPD_ORANGE, "^:"),
    )
    for lb, key, col, fmt in specs:
        for ax, xs, rec in ((ax1, durs, rec_dur[key]), (ax2, kappas, rec_kap[key])):
            ax.fill_between(xs, rec.min(0), rec.max(0), color=col, alpha=0.13, lw=0)
            ax.plot(xs, rec.mean(0), fmt, color=col, lw=2.2, ms=6.2, label=lb)
    ax2.set_xscale("log")
    ax1.set(
        title="Partial-window recall (synthetic)",
        xlabel="Query duration (seconds of 4 s trial)",
        ylabel="Target singleton-basin recall",
        xticks=durs,
        ylim=(-0.04, 1.18),
    )
    ax1.legend(loc="lower right", frameon=False, fontsize=8.0)
    ax2.set(
        title="2 s query under channel mixing C ↦ ACAᵀ",
        xlabel="Channel transform condition number κ(A)",
    )
    style_axes((ax1, ax2), grid_axis="y", panel_letters="AB")
