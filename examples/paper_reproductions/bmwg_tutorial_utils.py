# Copyright (c) 2024-now SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause
"""Figures and interactive explorer for the BMWG paper walkthrough."""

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


def plot_contours(W0, W_scale, W_rot, lam, V0):
    """Plot baseline, scale-shifted, and 45-deg rotated 2x2 contours."""
    _, ax = plt.subplots(figsize=(5.4, 3.7), layout="constrained")
    dtr = float((W_scale.trace() - W0.trace()).item())
    curves = (
        (W0, SPD_GREY, "--", 1.7, r"Baseline $W^{(0)}$"),
        (W_scale, SPD_PURPLE, "-.", 1.9, f"Scale shift (Δtr = {dtr:+.1f})"),
        (W_rot, SPD_BLUE, "-", 2.4, "45° rotation (Δtr = 0)"),
    )
    for mat, col, ls, lw, lb in curves:
        ex, ey = spd_ellipse(mat.numpy())
        if ls == "-":
            ax.fill(ex, ey, color=col, alpha=0.12)
        ax.plot(ex, ey, color=col, ls=ls, lw=lw, label=lb)
    modes = (
        (0, SPD_ORANGE, "η₁", (-1.46, 0.25), "right"),
        (1, SPD_GREEN, "η₂", (0.96, 1.24), "left"),
    )
    for k, col, tag, pos, ha in modes:
        u0 = W0.numpy() @ V0[:, k]
        u1 = float(lam[k].sqrt()) * u0
        um = u0 if k == 0 else u1
        ax.plot([-um[0], um[0]], [-um[1], um[1]], color=col, lw=1.2, alpha=0.4)
        ap = dict(arrowstyle="-|>", color=col, lw=2.0, mutation_scale=11)
        for s in (1.0, -1.0):
            ax.annotate("", xy=s * u1, xytext=s * u0, arrowprops=ap)
        eta = f"{tag} = {float(lam[k].log()):+.2f}"
        ax.text(*pos, eta, color=col, weight="bold", ha=ha, va="center")
    ax.set(aspect="equal", xlim=(-3.4, 3.4), ylim=(-1.85, 2.55))
    ax.set(xlabel="Feature 1", ylabel="Feature 2")
    ax.set_title(f"Coupling contours at fixed AIRM (D* = {lam.log().norm():g})")
    ax.legend(loc="upper left", frameon=False, fontsize=8.2)
    style_axes(ax, grid_axis="both")


def edge_shift_explorer(frames):
    """Keyboard-operated SVG slider sweeping scale shift to pure 45-deg rotation."""
    uid = f"bmwg_{uuid4().hex[:10]}"
    cx, cy, sc = 135.0, 104.0, 32.0
    data = []
    for f in frames:
        rays = []
        for idx, u_pt in enumerate(f["primal"]):
            ux, uy = float(u_pt[0]) * sc, float(u_pt[1]) * sc
            rays.append(
                [
                    round(cx - ux, 1),
                    round(cy + uy, 1),
                    round(cx + ux, 1),
                    round(cy - uy, 1),
                ]
            )
        tr_val = f["d_trace"]
        tr_str = "0.000" if abs(tr_val) < 5e-4 else f"{tr_val:+.3f}"
        data.append(
            dict(
                w0=_ellipse_svg_path(f["w0"], cx, cy, sc),
                w1=_ellipse_svg_path(f["w1"], cx, cy, sc),
                ax=rays,
                lbl=f["label"],
                d=f"{f['d_airm']:.3f}",
                tr=tr_str,
                eta=f"({f['eta'][0]:+.2f}, {f['eta'][1]:+.2f})",
            )
        )
    last, f0 = len(data) - 1, data[-1]
    a0, a1 = f0["ax"]
    svg = f"""
      <title>Coupling contour from one-direction scaling to pure rotation</title>
      <path d="M18 {cy}h234 M{cx} 22v164" fill="none" stroke="#E5E7EB"/>
      <path d="{f0["w0"]}" fill="none" stroke="{SPD_GREY}" stroke-width="1.8"
            stroke-dasharray="5 3"/>
      <path data-w1 d="{f0["w1"]}" fill="{SPD_BLUE}" fill-opacity="0.12"
            stroke="{SPD_BLUE}" stroke-width="2.6"/>
      <line data-a0 x1="{a0[0]}" y1="{a0[1]}" x2="{a0[2]}" y2="{a0[3]}"
            stroke="{SPD_ORANGE}" stroke-width="2.1"/>
      <line data-a1 x1="{a1[0]}" y1="{a1[1]}" x2="{a1[2]}" y2="{a1[3]}"
            stroke="{SPD_GREEN}" stroke-width="2.1"/>
      <text x="12" y="15" font-size="10.5" fill="{SPD_GREY}">-- W⁽⁰⁾</text>
      <text x="64" y="15" font-size="10.5" fill="{SPD_BLUE}"
            font-weight="600">— W⁽¹⁾</text>
      <text x="122" y="15" font-size="10.5" fill="{SPD_ORANGE}">— η₁ mode</text>
      <text x="192" y="15" font-size="10.5" fill="{SPD_GREEN}">— η₂ mode</text>"""
    controls = f"""
      <style>@media print {{ #{uid} [data-c] {{ display:none }} }}</style>
      <div data-c hidden style="margin-bottom:8px;">
        <label for="{uid}_s" style="font-weight:600;display:block;margin-bottom:4px;">
          Mix from scale shift to pure rotation</label>
        <input id="{uid}_s" type="range" min="0" max="{last}" value="{last}"
               aria-valuetext="{f0["lbl"]}" style="width:100%;accent-color:{SPD_BLUE};">
      </div>
      <div aria-live="polite" aria-atomic="true"
           style="padding:8px 10px;border-radius:6px;background:#F9FAFB;
                  font-family:ui-monospace,monospace;font-size:11.5px;">
        <div>Regime: <strong data-lbl>{f0["lbl"]}</strong></div>
        <div>AIRM distance: <strong data-d style="color:{SPD_BLUE};">{f0["d"]}</strong></div>
        <div>Scalar Δtr(W): <strong data-tr style="color:{SPD_PURPLE};">{f0["tr"]}</strong></div>
        <div>GEVD (η₁, η₂): <strong data-eta>{f0["eta"]}</strong></div>
      </div>"""
    script = f"""
      const r = document.getElementById("{uid}");
      const s = r.querySelector("input");
      const F = {json.dumps(data, separators=(",", ":"))};
      s.addEventListener("input", () => {{
        const f = F[+s.value];
        r.querySelector("[data-w1]").setAttribute("d", f.w1);
        ["a0", "a1"].forEach((k, i) => {{
          const el = r.querySelector(`[data-${{k}}]`);
          ["x1", "y1", "x2", "y2"].forEach((a, j) => el.setAttribute(a, f.ax[i][j]));
        }});
        ["lbl", "d", "tr", "eta"].forEach(k =>
          r.querySelector(`[data-${{k}}]`).textContent = f[k]);
        s.setAttribute("aria-valuetext", f.lbl);
      }});
      r.querySelector("[data-c]").hidden = false;"""
    return _widget_card(
        uid,
        f"Rotate the coupling axis at fixed AIRM distance (D* = {f0['d']})",
        "Move the slider from one-direction scaling (left) to a 45° rotation (right): "
        "Δtr(W) falls to 0, the AIRM distance stays fixed and η₁ and η₂ separate.",
        svg,
        controls,
        script,
        svg_w=270,
        svg_h=196,
    )


def plot_localization(labels, d_null, regimes, d_star, ch):
    """Compare null-calibrated posterior AIRM shifts D_e across both regimes."""
    _, axes = plt.subplots(1, 2, figsize=(8.6, 3.5), sharey=True, layout="constrained")
    x = np.arange(len(labels), dtype=float)
    qn = np.quantile(d_null, 0.95, axis=0)
    tops = np.max([qn, *(np.quantile(d, 0.95, axis=0) for _, d, _ in regimes)], axis=0)
    # The legend sits above the first two edges and needs more room there.
    y_max = max(1.23 * tops.max(), 1.23 * d_star, 1.6 * tops[:2].max())
    kw = dict(fmt="o", capsize=3.5, lw=1.7)
    for ax, (title, dists, r_e) in zip(axes, regimes):
        m = np.median(dists, axis=0)
        q05, q95 = np.quantile(dists, 0.05, axis=0), np.quantile(dists, 0.95, axis=0)
        ye = np.vstack([m - q05, q95 - m])
        ax.hlines(
            qn, x - 0.28, x + 0.28, colors=SPD_GREY, ls="--", label=r"Null $q_{0.95}$"
        )
        ax.errorbar(x[:ch], m[:ch], ye[:, :ch], color=SPD_GREY, label="Unchanged", **kw)
        ax.errorbar(ch + 0.1, m[ch], ye[:, ch:], color=SPD_BLUE, label="Changed", **kw)
        ax.plot(
            ch - 0.14,
            d_star,
            "*",
            ms=10,
            color=SPD_ORANGE,
            label=rf"Planted $D^*={d_star:g}$",
        )
        for e in range(len(labels)):
            xp, c = (ch + 0.1, SPD_BLUE) if e == ch else (x[e], SPD_GREY)
            w = "bold" if e == ch else "normal"
            ax.text(
                xp,
                max(q95[e], qn[e]) + 0.08,
                f"R={r_e[e]:.3f}",
                ha="center",
                size=8,
                color=c,
                weight=w,
            )
        ax.set(title=title, xticks=x, xlabel="Graph edge", ylim=(0, y_max))
        ax.set_xticklabels(labels)
    axes[0].set_ylabel(r"Posterior AIRM shift $D_e$")
    axes[0].legend(loc="upper left", frameon=False, fontsize=8)
    style_axes(axes)


def plot_recovery(methods_eta, errs):
    """Compare GEVD directional modes on the rotated edge and relative matrix error."""
    _, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.6, 3.4), layout="constrained")
    rows = np.arange(len(methods_eta))
    ax1.axvline(0.0, color=SPD_GREY, lw=0.9)
    for row, (label, e1, e2) in enumerate(methods_eta):
        iso = "Isotropic" in label
        ax1.hlines(row, min(e1, 0.0), max(e2, 0.0), color="#D1D5DB", lw=2.2, zorder=1)
        ax1.plot(
            e1,
            row,
            "o",
            color=SPD_GREY if iso else SPD_ORANGE,
            ms=6.5,
            label=r"$\eta_1$ (weakening)" if row == 0 else None,
        )
        c2 = SPD_GREY if iso else SPD_GREEN
        ax1.plot(
            e2,
            row,
            "s",
            color=c2,
            ms=6.5,
            label=r"$\eta_2$ (strengthening)" if row == 0 else None,
        )
    x_max = max(1.75, 1.1 * max(abs(eta) for _, *etas in methods_eta for eta in etas))
    ax1.set_yticks(rows, [m[0] for m in methods_eta])
    ax1.invert_yaxis()
    ax1.set(
        title="Rotated-edge GEVD modes (M0–M2)",
        xlabel=r"Directional log-ratio $\eta_k = \log \lambda_k$",
        xlim=(-x_max, x_max),
    )
    ax1.legend(loc="lower left", frameon=False, fontsize=8)

    ax2.axhline(1.0, color=SPD_GREY, ls=":", lw=0.9)
    ax2.text(0.5, 1.02, "No recovery (1.0)", ha="center", size=7.5, color=SPD_GREY)
    specs = (
        ("ConeMALA", SPD_BLUE),
        ("Lebesgue MAP", SPD_PURPLE),
        ("Isotropic BMWG", SPD_ORANGE),
    )
    gx = np.arange(2)
    for k, (lb, c) in enumerate(specs):
        pos = gx + (k - 1) * 0.25
        jitter = np.linspace(-0.05, 0.05, len(errs[lb]))[:, None]
        ax2.plot(pos + jitter, errs[lb], "o", color=c, ms=3.5, alpha=0.45)
        ax2.plot(pos, errs[lb].mean(0), "_", color=c, ms=17, mew=2.4, label=lb)
    ax2.set(
        title="Changed-edge matrix recovery",
        xticks=[0, 1],
        xlabel="Perturbation regime",
    )
    top = max(err.max() for err in errs.values())
    ax2.set(ylabel=r"Relative $\Delta W$ error", ylim=(0, max(1.5, 1.08 * top)))
    ax2.set_xticklabels(["One-direction", "Orientation (Δtr = 0)"])
    ax2.legend(loc="upper left", frameon=False, fontsize=8)
    style_axes((ax1, ax2), grid_axis="none")
    style_axes(ax2, grid_axis="y")
