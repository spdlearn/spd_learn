# Copyright (c) 2024-now SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause
"""Visualization utilities, figure style, and interactive widgets for SPD Learn.

Provides :func:`enable_style` and :func:`style_context` to apply SPD Learn's
clean scientific figure style (pure white canvas, sans-serif typography,
despined top/right axes, outward sparse ticks, bold panel letters, and a
fixed-hue color cycle), alongside high-level plot helpers and zero-dependency
interactive SVG/HTML widgets. ``matplotlib`` is imported lazily so core
``spd_learn`` remains dependency-free.
"""

from __future__ import annotations

import json

from contextlib import contextmanager
from typing import Any, Optional, Sequence, cast
from uuid import uuid4

import numpy as np


# Clean scientific palette (blue/orange pair + fixed feature hues + grey baseline)
SPD_BLUE = "#1F77B4"
SPD_ORANGE = "#FF7F0E"
SPD_GREEN = "#2CA02C"
SPD_PURPLE = "#9467BD"
SPD_RED = "#D62728"
SPD_GREY = "#7F7F7F"
SPD_INK = "#111827"
SPD_MUTED = "#6B7280"

SPD_PALETTE = [
    SPD_BLUE,
    SPD_ORANGE,
    SPD_GREEN,
    SPD_PURPLE,
    SPD_RED,
    SPD_GREY,
]

_SPD_RC: dict[str, Any] = {
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "savefig.facecolor": "#FFFFFF",
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 9.5,
    "text.color": SPD_INK,
    "axes.labelcolor": SPD_INK,
    "axes.edgecolor": SPD_INK,
    "axes.linewidth": 0.8,
    "xtick.color": SPD_INK,
    "ytick.color": SPD_INK,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.size": 3.5,
    "ytick.major.size": 3.5,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.minor.visible": False,
    "ytick.minor.visible": False,
    "axes.titlesize": 10.5,
    "axes.titleweight": "normal",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "axes.grid": False,
    "legend.frameon": False,
    "legend.fontsize": 8.5,
}


def _build_rc() -> dict[str, Any]:
    from cycler import cycler

    return {**_SPD_RC, "axes.prop_cycle": cycler(color=SPD_PALETTE)}


def enable_style() -> None:
    """Enable SPD Learn's clean scientific style on global matplotlib ``rcParams``."""
    import matplotlib.pyplot as plt

    plt.rcParams.update(cast(Any, _build_rc()))


@contextmanager
def style_context():
    """Context manager applying SPD Learn's figure style temporarily."""
    import matplotlib.pyplot as plt

    with plt.rc_context(_build_rc()):
        yield


def style_axes(
    axes,
    *,
    panel_letters: Optional[Sequence[str]] = None,
    grid_axis: str = "y",
    sparse_ticks: bool = True,
) -> None:
    """Apply clean despined axes, outward ticks, and optional bold panel letters.

    By convention, no suptitles, subtitles, or footers are drawn onto the
    figure canvas; keep contextual narration in the surrounding prose and
    figure caption.
    """
    from matplotlib.ticker import FixedLocator, LogLocator, MaxNLocator

    ax_list: list = list(np.atleast_1d(axes).ravel())
    for idx, ax in enumerate(ax_list):
        ax.set_facecolor("#FFFFFF")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(True)
        ax.spines["bottom"].set_visible(True)
        ax.spines["left"].set_color(SPD_INK)
        ax.spines["bottom"].set_color(SPD_INK)
        ax.spines["left"].set_linewidth(0.8)
        ax.spines["bottom"].set_linewidth(0.8)
        ax.tick_params(
            axis="both",
            which="major",
            direction="out",
            length=3.5,
            width=0.8,
            colors=SPD_INK,
        )
        ax.tick_params(axis="both", which="minor", length=0)

        if grid_axis == "y":
            ax.grid(True, axis="y", color="#D1D5DB", alpha=0.5, linewidth=0.6)
            ax.grid(False, axis="x")
        elif grid_axis == "both":
            ax.grid(True, axis="both", color="#D1D5DB", alpha=0.45, linewidth=0.6)
        else:
            ax.grid(False)

        if sparse_ticks:
            if not isinstance(ax.xaxis.get_major_locator(), FixedLocator):
                if ax.get_xscale() == "linear":
                    ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
                elif ax.get_xscale() == "log":
                    ax.xaxis.set_major_locator(LogLocator(base=10.0, numticks=5))
            if not isinstance(ax.yaxis.get_major_locator(), FixedLocator):
                if ax.get_yscale() == "linear":
                    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
                elif ax.get_yscale() == "log":
                    ax.yaxis.set_major_locator(LogLocator(base=10.0, numticks=5))

        if panel_letters is not None and idx < len(panel_letters):
            ax.text(
                -0.14,
                1.07,
                panel_letters[idx],
                transform=ax.transAxes,
                fontsize=12.5,
                fontweight="bold",
                color=SPD_INK,
                ha="left",
                va="bottom",
            )


def spd_ellipse(mat_2x2, n_pts: int = 200) -> np.ndarray:
    """Return ``(2, n_pts)`` contour of the 2D SPD ellipse ``x^T M^{-1} x = 1``."""
    arr = np.asarray(mat_2x2, dtype=np.float64)
    theta = np.linspace(0.0, 2.0 * np.pi, n_pts)
    circle = np.stack([np.cos(theta), np.sin(theta)], axis=0)
    evals, evecs = np.linalg.eigh(arr)
    return evecs @ np.diag(np.sqrt(np.maximum(evals, 0.0))) @ circle


def _resolve_color(item: dict[str, Any], cycle_idx: int) -> tuple[str, int]:
    """Resolve color from explicit key, ``baseline`` flag, or active color cycle."""
    if "color" in item:
        return item["color"], cycle_idx
    if item.get("baseline"):
        return SPD_GREY, cycle_idx
    if "color_idx" in item:
        return f"C{item['color_idx']}", cycle_idx
    return f"C{cycle_idx}", cycle_idx + 1


def plot_series_comparison(
    x: np.ndarray,
    series: Sequence[dict[str, Any]],
    *,
    xlabel: str = "",
    ylabel: str = "",
    panel_title: str = "",
    logx: bool = False,
    logy: bool = False,
    invert_x: bool = False,
    hlines: Sequence[tuple[float, str]] = (),
    legend_loc: Optional[str] = "upper left",
    legend_ncol: int = 1,
    ax=None,
):
    """Plot curves with optional shaded uncertainty bands and direct labels.

    Colors automatically follow matplotlib's active ``prop_cycle`` (set by
    :func:`enable_style`); pass ``baseline=True`` for a muted grey reference
    or ``color_idx=k`` to pair curves under the same hue.
    """
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(5.2, 3.8))

    plot_fn = (
        ax.loglog
        if (logx and logy)
        else (ax.semilogx if logx else (ax.semilogy if logy else ax.plot))
    )
    has_legend = False
    cycle_idx = 0
    for item in series:
        col, cycle_idx = _resolve_color(item, cycle_idx)
        lbl = item.get("label")
        if lbl:
            has_legend = True
        plot_fn(
            x,
            item["y"],
            color=col,
            ls=item.get("ls", "--" if item.get("baseline") else "-"),
            lw=item.get("lw", 2.0),
            marker=item.get("marker"),
            markevery=item.get("markevery", 1),
            ms=item.get("ms", 4.5),
            fillstyle=item.get("fillstyle", "full"),
            alpha=item.get("alpha", 0.95),
            label=lbl,
        )
        if "low" in item and "high" in item:
            ax.fill_between(x, item["low"], item["high"], color=col, alpha=0.16)
        if "direct_label" in item:
            dl = item["direct_label"]
            ax.annotate(
                dl["text"],
                xy=(dl["x"], dl["y"]),
                xytext=dl.get("offset", (4, 0)),
                textcoords="offset points",
                color=col,
                fontsize=8.5,
                fontweight=dl.get("weight", "normal"),
                va=dl.get("va", "center"),
                ha=dl.get("ha", "left"),
            )

    for y_ref, text in hlines:
        ax.axhline(y_ref, color=SPD_GREY, ls="--", lw=0.9, alpha=0.8)
        if text:
            ax.annotate(
                text,
                xy=(x[-1], y_ref),
                xytext=(-2, 4),
                textcoords="offset points",
                fontsize=8.0,
                color=SPD_GREY,
                ha="right",
                va="bottom",
            )

    if invert_x:
        ax.invert_xaxis()
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if panel_title:
        ax.set_title(panel_title, pad=10, loc="left")
    if has_legend and legend_loc is not None:
        ax.legend(loc=legend_loc, ncol=legend_ncol, frameon=False, fontsize=8.2)
    return ax


def _extract_bar_stats(grp: dict[str, Any]) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """Return ``(values, yerr)`` from either ``values``/``yerr`` or ``iqr`` triples."""
    if "iqr" in grp:
        triples = grp["iqr"]
        vals = np.asarray([t[0] for t in triples], dtype=float)
        yerr = np.vstack(
            [
                [max(t[0] - t[1], 0.0) for t in triples],
                [max(t[2] - t[0], 0.0) for t in triples],
            ]
        )
        return vals, yerr
    vals = np.asarray(grp["values"], dtype=float)
    yerr = grp.get("yerr")
    return vals, yerr


def plot_grouped_bars(
    categories: Sequence[str],
    groups: Sequence[dict[str, Any]],
    *,
    ylabel: str = "",
    panel_title: str = "",
    speedups: Optional[Sequence[str]] = None,
    ax=None,
):
    """Plot grouped bars with error bars and clean top-bar annotations.

    Each entry in ``groups`` accepts either ``values`` (plus optional ``yerr``)
    or ``iqr`` as a sequence of ``(median, q25, q75)`` triples. Pass
    ``baseline=True`` for a muted grey baseline bar; remaining bars follow the
    active color cycle.
    """
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(6.8, 3.8))

    n_groups = len(groups)
    x = np.arange(len(categories))
    width = 0.74 / max(n_groups, 1)
    offsets = (np.arange(n_groups) - (n_groups - 1) / 2.0) * width
    err_kw = {"lw": 1.0, "capsize": 2.5, "ecolor": SPD_INK}

    y_max = 0.0
    last_vals = np.zeros(len(categories))
    last_err: Optional[np.ndarray] = None
    cycle_idx = 0
    for idx, grp in enumerate(groups):
        vals, yerr = _extract_bar_stats(grp)
        col, cycle_idx = _resolve_color(grp, cycle_idx)
        default_alpha = 0.78 if grp.get("baseline") else 0.92
        ax.bar(
            x + offsets[idx],
            vals,
            width,
            yerr=yerr,
            error_kw=err_kw if yerr is not None else None,
            label=grp["label"],
            color=col,
            alpha=grp.get("alpha", default_alpha),
            edgecolor="none",
        )
        top = vals + (yerr[1] if yerr is not None else 0.0)
        y_max = max(y_max, float(top.max()))
        last_vals, last_err = vals, yerr

    if speedups is not None:
        for i, tag in enumerate(speedups):
            y_top = last_vals[i] + (last_err[1, i] if last_err is not None else 0.0)
            ax.text(
                x[i] + offsets[-1],
                y_top + 0.035 * y_max,
                tag,
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
                color=SPD_INK,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.set_ylabel(ylabel)
    if panel_title:
        ax.set_title(panel_title, pad=10, loc="left")
    ax.set_ylim(0, y_max * 1.32)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=n_groups,
        frameon=False,
        fontsize=8.5,
    )
    return ax


class _HTMLWidget:
    """Minimal self-contained HTML widget rendered by Sphinx-Gallery and Jupyter."""

    def __init__(self, html: str) -> None:
        self._html = html

    def _repr_html_(self) -> str:
        return self._html

    def __repr__(self) -> str:
        return "<SPDLearnInteractiveWidget>"


def _ellipse_svg_path(mat_2x2: np.ndarray, cx: float, cy: float, scale: float) -> str:
    ell = spd_ellipse(mat_2x2, n_pts=96)
    pts = [f"{cx + x * scale:.1f},{cy - y * scale:.1f}" for x, y in zip(ell[0], ell[1])]
    return "M" + "L".join(pts) + "Z"


def _widget_card(
    uid: str,
    title: str,
    caption: str,
    svg_body: str,
    controls_html: str,
    script_body: str,
    *,
    svg_w: int = 330,
    svg_h: int = 280,
) -> _HTMLWidget:
    """Wrap an interactive SVG/HTML explorer in a clean white scientific card."""
    card_style = (
        "border:1px solid #E5E7EB;border-radius:8px;padding:14px 16px;margin:14px 0;"
        "background:#FFFFFF;font-family:-apple-system,BlinkMacSystemFont,"
        "'Segoe UI',sans-serif;color:#111827;"
    )
    ttl_style = "font-size:13.5px;font-weight:600;color:#111827;margin-bottom:2px;"
    cap_style = f"font-size:12px;color:{SPD_MUTED};margin-bottom:10px;"
    svg_style = (
        "flex:0 0 auto;max-width:100%;height:auto;background:#FFFFFF;"
        "border:1px solid #F3F4F6;border-radius:6px;"
    )
    html = (
        f'<div id="{uid}" style="{card_style}">\n'
        f'  <div style="{ttl_style}">{title}</div>\n'
        f'  <div style="{cap_style}">{caption}</div>\n'
        f'  <div style="display:flex;flex-wrap:wrap;gap:18px;align-items:center;">\n'
        f'    <svg viewBox="0 0 {svg_w} {svg_h}" width="{svg_w}" height="{svg_h}" '
        f'style="{svg_style}">\n'
        f"{svg_body}\n"
        f"    </svg>\n"
        f'    <div style="flex:1 1 230px;font-size:12.5px;line-height:1.5;">\n'
        f"{controls_html}\n"
        f"    </div>\n"
        f"  </div>\n"
        f"</div>\n"
        f"<script>\n(function(){{\n{script_body}\n}})();\n</script>\n"
    )
    return _HTMLWidget(html)


def _slider_card(
    title: str,
    caption: str,
    svg_body: str,
    *,
    frames: list[dict[str, Any]],
    start: int,
    label: str,
    value_text: str,
    readout: str,
    update: str,
    svg_w: int = 272,
    svg_h: int = 192,
) -> _HTMLWidget:
    """Card with a slider over precomputed frames.

    `update` is the JavaScript that shows frame `f` in the card `r`; `s` is the
    slider. Without JavaScript, the card shows the frame `start` and no slider.
    """
    uid = f"slider_{uuid4().hex[:10]}"
    controls = f"""
      <style>@media print {{ #{uid} [data-c] {{ display:none }} }}</style>
      <div data-c hidden style="margin-bottom:8px;">
        <label for="{uid}_s" style="font-weight:600;display:block;margin-bottom:4px;">
          {label}</label>
        <input id="{uid}_s" type="range" min="0" max="{len(frames) - 1}" value="{start}"
               aria-valuetext="{value_text}" style="width:100%;accent-color:{SPD_BLUE};">
      </div>
      <div aria-live="polite" aria-atomic="true"
           style="padding:8px 10px;border-radius:6px;background:#F9FAFB;
                  font-family:ui-monospace,monospace;font-size:11.5px;">{readout}
      </div>"""
    script = f"""
      const r = document.getElementById("{uid}");
      const s = r.querySelector("input");
      const F = {json.dumps(frames, separators=(",", ":"))};
      s.addEventListener("input", () => {{
        const f = F[+s.value];{update}
      }});
      r.querySelector("[data-c]").hidden = false;"""
    return _widget_card(
        uid, title, caption, svg_body, controls, script, svg_w=svg_w, svg_h=svg_h
    )


def _btn_html(idx: int, label: str, color: str = SPD_MUTED, bold: bool = False) -> str:
    extra = f"color:{color};font-weight:600;" if bold else f"color:{SPD_INK};"
    style = (
        f"padding:3px 9px;border:1px solid {color};border-radius:4px;"
        f"background:#FFFFFF;cursor:pointer;font-size:11.5px;{extra}"
    )
    return f'<button type="button" data-idx="{idx}" style="{style}">{label}</button>'


def interactive_invariance_widget(*, n_steps: int = 21) -> _HTMLWidget:
    """Interactive 2x2 explorer of AIRM congruence invariance vs Euclidean distortion.

    Applies a non-orthogonal linear mixing ``X(alpha)`` (shear + anisotropic
    scaling) or matrix inversion ``M -> M^{-1}`` to two SPD matrices ``P`` and
    ``Q``, showing side by side that AIRM distance and the geodesic midpoint
    ``P # Q`` stay invariant/equivariant while Euclidean Frobenius distance
    drifts dramatically.
    """
    import torch

    from spd_learn.functional import airm_distance, airm_geometric_mean

    P = torch.tensor([[1.8, 0.45], [0.45, 0.55]], dtype=torch.float64)
    Q = torch.tensor([[0.6, -0.35], [-0.35, 1.75]], dtype=torch.float64)
    M = airm_geometric_mean(P, Q)
    d_airm_0 = float(airm_distance(P, Q).item())
    d_euc_0 = float((P - Q).norm().item())

    cx1, cx2, cy, scale = 118.0, 362.0, 142.0, 48.0
    p0_path = _ellipse_svg_path(P.numpy(), cx1, cy, scale)
    q0_path = _ellipse_svg_path(Q.numpy(), cx1, cy, scale)
    m0_path = _ellipse_svg_path(M.numpy(), cx1, cy, scale)

    alphas = np.linspace(0.0, 1.0, n_steps)
    frames = []
    for a in alphas:
        af = float(a)
        X = torch.tensor(
            [[1.0 + 0.35 * af, 0.65 * af], [-0.22 * af, 1.0 / (1.0 + 0.25 * af)]],
            dtype=torch.float64,
        )
        Px, Qx = X.mT @ P @ X, X.mT @ Q @ X
        Mx_direct = airm_geometric_mean(Px, Qx)
        Mx_equiv = X.mT @ M @ X
        d_airm_x = float(airm_distance(Px, Qx).item())
        d_euc_x = float((Px - Qx).norm().item())
        eq_err = float((Mx_direct - Mx_equiv).norm().item())
        frames.append(
            {
                "label": f"Mixing α = {af:.2f}",
                "right_title": "Mixed sensor space Xᵀ · X",
                "p": _ellipse_svg_path(Px.numpy(), cx2, cy, scale),
                "q": _ellipse_svg_path(Qx.numpy(), cx2, cy, scale),
                "m_dir": _ellipse_svg_path(Mx_direct.numpy(), cx2, cy, scale),
                "m_eq": _ellipse_svg_path(Mx_equiv.numpy(), cx2, cy, scale),
                "d_airm": f"{d_airm_x:.3f}",
                "airm_drift": f"{abs(d_airm_x - d_airm_0):.1e}",
                "d_euc": f"{d_euc_x:.2f}",
                "euc_drift": f"{(d_euc_x / d_euc_0 - 1.0) * 100.0:+.0f}%",
                "eq_err": f"{eq_err:.1e}",
            }
        )

    # Append inversion frame as final preset
    P_inv, Q_inv = torch.linalg.inv(P), torch.linalg.inv(Q)
    M_inv_dir = airm_geometric_mean(P_inv, Q_inv)
    M_inv_eq = torch.linalg.inv(M)
    d_airm_inv = float(airm_distance(P_inv, Q_inv).item())
    d_euc_inv = float((P_inv - Q_inv).norm().item())
    inv_frame = {
        "label": "Inversion M ↦ M⁻¹",
        "right_title": "Inverted space (·)⁻¹",
        "p": _ellipse_svg_path(P_inv.numpy(), cx2, cy, scale * 0.72),
        "q": _ellipse_svg_path(Q_inv.numpy(), cx2, cy, scale * 0.72),
        "m_dir": _ellipse_svg_path(M_inv_dir.numpy(), cx2, cy, scale * 0.72),
        "m_eq": _ellipse_svg_path(M_inv_eq.numpy(), cx2, cy, scale * 0.72),
        "d_airm": f"{d_airm_inv:.3f}",
        "airm_drift": f"{abs(d_airm_inv - d_airm_0):.1e}",
        "d_euc": f"{d_euc_inv:.2f}",
        "euc_drift": f"{(d_euc_inv / d_euc_0 - 1.0) * 100.0:+.0f}%",
        "eq_err": f"{float((M_inv_dir - M_inv_eq).norm().item()):.1e}",
    }

    uid = f"spd_inv_{uuid4().hex[:8]}"
    init_idx = n_steps // 2
    f0 = frames[init_idx]
    data_json = json.dumps({"mix": frames, "inv": inv_frame})

    svg_body = (
        f'<text x="{cx1}" y="18" text-anchor="middle" font-size="11.5" '
        f'font-weight="600" fill="{SPD_INK}">Original space</text>\n'
        f'<text class="rtitle" x="{cx2}" y="18" text-anchor="middle" '
        f'font-size="11.5" font-weight="600" fill="{SPD_INK}">'
        f"{f0['right_title']}</text>\n"
        f'<line x1="240" y1="24" x2="240" y2="255" '
        f'stroke="#E5E7EB" stroke-dasharray="4 3"/>\n'
        f'<path d="{p0_path}" fill="none" stroke="{SPD_GREY}" stroke-width="1.5"/>\n'
        f'<path d="{q0_path}" fill="none" stroke="{SPD_ORANGE}" '
        f'stroke-width="1.5" stroke-dasharray="5 3"/>\n'
        f'<path d="{m0_path}" fill="{SPD_BLUE}" fill-opacity="0.14" '
        f'stroke="{SPD_BLUE}" stroke-width="2.4"/>\n'
        f'<path class="rp" d="{f0["p"]}" fill="none" stroke="{SPD_GREY}" '
        f'stroke-width="1.5"/>\n'
        f'<path class="rq" d="{f0["q"]}" fill="none" stroke="{SPD_ORANGE}" '
        f'stroke-width="1.5" stroke-dasharray="5 3"/>\n'
        f'<path class="rm_dir" d="{f0["m_dir"]}" fill="{SPD_BLUE}" '
        f'fill-opacity="0.14" stroke="{SPD_BLUE}" stroke-width="2.6"/>\n'
        f'<path class="rm_eq" d="{f0["m_eq"]}" fill="none" stroke="{SPD_GREEN}" '
        f'stroke-width="1.6" stroke-dasharray="4 3"/>\n'
        f'<text x="16" y="258" font-size="10.5" fill="{SPD_GREY}">— P</text>\n'
        f'<text x="54" y="258" font-size="10.5" fill="{SPD_ORANGE}">-- Q</text>\n'
        f'<text x="98" y="258" font-size="10.5" fill="{SPD_BLUE}" '
        f'font-weight="600">— P # Q</text>\n'
        f'<text x="256" y="258" font-size="10.5" fill="{SPD_GREEN}">'
        f"-- transformed (P # Q) overlaps exactly</text>"
    )
    box_style = (
        "display:grid;grid-template-columns:1fr;gap:5px;padding:9px 11px;"
        "border-radius:6px;background:#F9FAFB;border:1px solid #F3F4F6;"
        "font-family:ui-monospace,SFMono-Regular,monospace;font-size:11.5px;"
    )
    btns = "\n".join(
        [
            _btn_html(0, "Identity (α=0)"),
            _btn_html(n_steps - 1, "Strong mixing (α=1)", SPD_BLUE, bold=True),
            _btn_html(-1, "Inversion M⁻¹", SPD_ORANGE, bold=True),
        ]
    )
    controls_html = (
        '<div style="margin-bottom:8px;">\n'
        f'  <label style="font-weight:600;display:block;margin-bottom:4px;">'
        f'Transformation: <span class="mval">{f0["label"]}</span></label>\n'
        f'  <input class="slider" type="range" min="0" max="{n_steps - 1}" '
        f'value="{init_idx}" style="width:100%;accent-color:{SPD_BLUE};"/>\n'
        '  <div style="display:flex;gap:6px;margin-top:6px;flex-wrap:wrap;">\n'
        f"    {btns}\n"
        "  </div>\n"
        "</div>\n"
        f'<div style="{box_style}">\n'
        f'  <div>AIRM δ_R: {d_airm_0:.3f} → <strong class="d_airm" '
        f'style="color:{SPD_BLUE};">{f0["d_airm"]}</strong> '
        f'(Δ=<span class="a_dr">{f0["airm_drift"]}</span>)</div>\n'
        f'  <div>Euclidean ||P−Q||: {d_euc_0:.2f} → <strong class="d_euc" '
        f'style="color:{SPD_ORANGE};">{f0["d_euc"]}</strong> '
        f'(<span class="e_dr">{f0["euc_drift"]}</span>)</div>\n'
        f"  <div>Midpoint equivariance err: "
        f'<strong class="eq_err">{f0["eq_err"]}</strong></div>\n'
        "</div>"
    )
    script_body = (
        f'var root = document.getElementById("{uid}");\n'
        f"var data = {data_json};\n"
        'var slider = root.querySelector(".slider");\n'
        "function draw(f) {\n"
        '  root.querySelector(".rtitle").textContent = f.right_title;\n'
        '  root.querySelector(".rp").setAttribute("d", f.p);\n'
        '  root.querySelector(".rq").setAttribute("d", f.q);\n'
        '  root.querySelector(".rm_dir").setAttribute("d", f.m_dir);\n'
        '  root.querySelector(".rm_eq").setAttribute("d", f.m_eq);\n'
        '  root.querySelector(".mval").textContent = f.label;\n'
        '  root.querySelector(".d_airm").textContent = f.d_airm;\n'
        '  root.querySelector(".a_dr").textContent = f.airm_drift;\n'
        '  root.querySelector(".d_euc").textContent = f.d_euc;\n'
        '  root.querySelector(".e_dr").textContent = f.euc_drift;\n'
        '  root.querySelector(".eq_err").textContent = f.eq_err;\n'
        "}\n"
        'slider.addEventListener("input", function() {\n'
        "  draw(data.mix[parseInt(slider.value, 10)]);\n"
        "});\n"
        'root.querySelectorAll("button[data-idx]").forEach(function(b) {\n'
        '  b.addEventListener("click", function() {\n'
        '    var k = parseInt(b.getAttribute("data-idx"), 10);\n'
        "    if (k < 0) { draw(data.inv); }\n"
        "    else { slider.value = k; draw(data.mix[k]); }\n"
        "  });\n"
        "});"
    )
    return _widget_card(
        uid,
        "Interactive symmetry test: congruence mixing and inversion",
        "Drag the sensor-mixing distortion α or click Inversion M⁻¹: AIRM "
        "distance stays fixed and the geodesic midpoint overlaps exactly "
        "while Euclidean distance drifts.",
        svg_body,
        controls_html,
        script_body,
        svg_w=480,
        svg_h=270,
    )


def interactive_geodesic_widget(P, Q, *, n_steps: int = 21) -> _HTMLWidget:
    """Interactive 2x2 geodesic explorer comparing AIRM and Cor. D.5 paths.

    Precomputes exact PyTorch geodesic frames along ``t in [0, 1]`` and renders
    a zero-dependency SVG/HTML slider showing that the congruence basis ``A``
    stays fixed while only the generalized eigenvalues evolve.
    """
    import torch

    n_steps = max(3, int(n_steps)) | 1  # enforce odd grid so t = 0.50 lands on mid
    P_t = torch.as_tensor(P, dtype=torch.float64)
    Q_t = torch.as_tensor(Q, dtype=torch.float64)
    L = torch.linalg.cholesky(P_t)
    C = torch.linalg.solve_triangular(
        L.mT,
        torch.linalg.solve_triangular(L, Q_t, upper=False),
        upper=True,
        left=False,
    )
    lam, U = torch.linalg.eigh(0.5 * (C + C.mT))
    A = (L @ U).mT
    dist_pq = float(lam.log().square().sum().sqrt().item())

    ts = np.linspace(0.0, 1.0, n_steps)
    cx, cy, scale = 165.0, 145.0, 70.0
    frames_airm, frames_ah = [], []
    for t in ts:
        tf = float(t)
        airm_lam = lam.pow(tf)
        m_airm = (A.mT @ (airm_lam.unsqueeze(-1) * A)).numpy()
        c = 2.0 ** (2.0 * tf - 1.0)
        ah_lam = c * (1.0 + lam).pow(1.0 - 2.0 * tf) * airm_lam
        m_ah = (A.mT @ (ah_lam.unsqueeze(-1) * A)).numpy()
        dist_ah = float(ah_lam.log().square().sum().sqrt().item())
        frames_airm.append(
            {
                "t": round(tf, 2),
                "path": _ellipse_svg_path(m_airm, cx, cy, scale),
                "l1": round(float(airm_lam[0].item()), 3),
                "l2": round(float(airm_lam[1].item()), 3),
                "det": round(float(np.linalg.det(m_airm)), 3),
                "dist": round(tf * dist_pq, 3),
            }
        )
        frames_ah.append(
            {
                "t": round(tf, 2),
                "path": _ellipse_svg_path(m_ah, cx, cy, scale),
                "l1": round(float(ah_lam[0].item()), 3),
                "l2": round(float(ah_lam[1].item()), 3),
                "det": round(float(np.linalg.det(m_ah)), 3),
                "dist": round(dist_ah, 3),
            }
        )

    p_path = _ellipse_svg_path(P_t.numpy(), cx, cy, scale)
    q_path = _ellipse_svg_path(Q_t.numpy(), cx, cy, scale)
    basis_lines = ""
    for row in A.numpy():
        v = row / (np.linalg.norm(row) + 1e-12) * 1.15
        basis_lines += (
            f'<line x1="{cx:.1f}" y1="{cy:.1f}" '
            f'x2="{cx + v[0] * scale:.1f}" y2="{cy - v[1] * scale:.1f}" '
            f'stroke="{SPD_GREY}" stroke-width="1.2" stroke-dasharray="3 3"/>'
        )

    uid = f"spd_geo_{uuid4().hex[:8]}"
    mid = n_steps // 2
    f0 = frames_airm[mid]
    data_json = json.dumps({"airm": frames_airm, "ah": frames_ah})

    svg_body = (
        f'<line x1="20" y1="{cy}" x2="310" y2="{cy}" '
        f'stroke="#E5E7EB" stroke-width="1"/>\n'
        f'<line x1="{cx}" y1="28" x2="{cx}" y2="270" '
        f'stroke="#E5E7EB" stroke-width="1"/>\n'
        f"{basis_lines}\n"
        f'<path d="{p_path}" fill="none" stroke="{SPD_GREY}" '
        f'stroke-width="1.6"/>\n'
        f'<path d="{q_path}" fill="none" stroke="{SPD_ORANGE}" '
        f'stroke-width="1.6" stroke-dasharray="5 3"/>\n'
        f'<path class="cur" d="{f0["path"]}" fill="{SPD_BLUE}" '
        f'fill-opacity="0.12" stroke="{SPD_BLUE}" stroke-width="2.5"/>\n'
        f'<text x="14" y="18" font-size="11" fill="{SPD_GREY}">— P (t=0)</text>\n'
        f'<text x="84" y="18" font-size="11" fill="{SPD_ORANGE}">-- Q (t=1)</text>\n'
        f'<text x="160" y="18" font-size="11" fill="{SPD_BLUE}" '
        f'font-weight="600">— γ(t)</text>\n'
        f'<text x="214" y="18" font-size="11" fill="{SPD_GREY}">⋯ basis A</text>'
    )
    grid_style = (
        "display:grid;grid-template-columns:1fr 1fr;gap:6px;padding:9px 10px;"
        "border-radius:6px;background:#F9FAFB;border:1px solid #F3F4F6;"
        "font-family:ui-monospace,SFMono-Regular,monospace;font-size:11.5px;"
    )
    btns = "\n".join(
        [
            _btn_html(0, "P (t=0)"),
            _btn_html(mid, "P # Q (t=0.5)", SPD_BLUE, bold=True),
            _btn_html(n_steps - 1, "Q (t=1)"),
        ]
    )
    sel_style = (
        "padding:3px 8px;border-radius:4px;border:1px solid #D1D5DB;"
        "background:#FFFFFF;font-size:12px;"
    )
    controls_html = (
        '<div style="margin-bottom:10px;">\n'
        '  <label style="font-weight:600;display:block;margin-bottom:4px;">'
        'Parameter <span class="tval">t = 0.50</span></label>\n'
        f'  <input class="slider" type="range" min="0" max="{n_steps - 1}" '
        f'value="{mid}" style="width:100%;accent-color:{SPD_BLUE};"/>\n'
        '  <div style="display:flex;gap:6px;margin-top:6px;flex-wrap:wrap;">\n'
        f"    {btns}\n"
        "  </div>\n"
        "</div>\n"
        '<div style="margin-bottom:10px;">\n'
        '  <label style="font-weight:600;margin-right:6px;">Path:</label>\n'
        f'  <select class="mode" style="{sel_style}">\n'
        '    <option value="airm">AIRM geodesic P #_t Q (Prop. 1)</option>\n'
        '    <option value="ah">Arith–Harmonic (Cor. D.5)</option>\n'
        "  </select>\n"
        "</div>\n"
        f'<div style="{grid_style}">\n'
        f'  <div>f(λ₁) = <strong class="l1">{f0["l1"]}</strong></div>\n'
        f'  <div>f(λ₂) = <strong class="l2">{f0["l2"]}</strong></div>\n'
        f'  <div>det γ(t) = <strong class="det">{f0["det"]}</strong></div>\n'
        f'  <div>δ_R(P, γ) = <strong class="dist">{f0["dist"]}</strong></div>\n'
        "</div>"
    )
    script_body = (
        f'var root = document.getElementById("{uid}");\n'
        f"var data = {data_json};\n"
        'var slider = root.querySelector(".slider");\n'
        'var mode = root.querySelector(".mode");\n'
        "function render() {\n"
        "  var f = data[mode.value][parseInt(slider.value, 10)];\n"
        '  root.querySelector(".cur").setAttribute("d", f.path);\n'
        '  root.querySelector(".tval").textContent = "t = " + f.t.toFixed(2);\n'
        '  root.querySelector(".l1").textContent = f.l1.toFixed(3);\n'
        '  root.querySelector(".l2").textContent = f.l2.toFixed(3);\n'
        '  root.querySelector(".det").textContent = f.det.toFixed(3);\n'
        '  root.querySelector(".dist").textContent = f.dist.toFixed(3);\n'
        "}\n"
        'slider.addEventListener("input", render);\n'
        'mode.addEventListener("change", render);\n'
        'root.querySelectorAll("button[data-idx]").forEach(function(b) {\n'
        '  b.addEventListener("click", function() {\n'
        '    slider.value = b.getAttribute("data-idx"); render();\n'
        "  });\n"
        "});"
    )
    return _widget_card(
        uid,
        "Interactive geodesic slice (Proposition 1)",
        "Move t along [0, 1]: the dashed congruence basis A remains fixed while "
        "only the generalized eigenvalues scale.",
        svg_body,
        controls_html,
        script_body,
        svg_h=280,
    )


def interactive_bn_transport_widget(*, n_angles: int = 19) -> _HTMLWidget:
    """Interactive 2x2 explorer of §2.3: Standard BN (Eq. 10) vs Direct PT (Eq. 31)."""
    import torch

    from spd_learn.functional import matrix_sqrt_inv, parallel_transport_airm

    n_angles = max(3, int(n_angles)) | 1  # enforce odd grid so 45° lands on init_idx
    G = torch.diag(torch.tensor([4.5, 0.25], dtype=torch.float64))
    _, G_is = matrix_sqrt_inv.apply(G)
    r150 = np.deg2rad(150.0)
    R150 = torch.tensor(
        [[np.cos(r150), -np.sin(r150)], [np.sin(r150), np.cos(r150)]],
        dtype=torch.float64,
    )
    Qk = R150 @ torch.diag(torch.tensor([2.5, 0.4], dtype=torch.float64)) @ R150.mT

    cx, cy, scale = 165.0, 148.0, 38.0
    qk_path = _ellipse_svg_path(Qk.numpy(), cx, cy, scale)
    angles = np.linspace(0.0, 90.0, n_angles)
    frames = []
    for deg in angles:
        rad = np.deg2rad(float(deg))
        R = torch.tensor(
            [[np.cos(rad), -np.sin(rad)], [np.sin(rad), np.cos(rad)]],
            dtype=torch.float64,
        )
        Gam = R @ G @ R.mT
        Gam_s, _ = matrix_sqrt_inv.apply(Gam)
        c_std = (Gam_s @ (G_is @ Qk @ G_is) @ Gam_s).numpy()
        c_dpt = parallel_transport_airm(Qk, G, Gam).numpy()
        rel_gap = float(np.linalg.norm(c_std - c_dpt) / np.linalg.norm(c_dpt)) * 100.0
        frames.append(
            {
                "deg": int(round(float(deg))),
                "std": _ellipse_svg_path(c_std, cx, cy, scale),
                "dpt": _ellipse_svg_path(c_dpt, cx, cy, scale),
                "gap": round(rel_gap, 1),
            }
        )

    uid = f"spd_bn_{uuid4().hex[:8]}"
    init_idx = n_angles // 2  # 45 deg
    f0 = frames[init_idx]
    data_json = json.dumps(frames)

    svg_body = (
        f'<line x1="20" y1="{cy}" x2="310" y2="{cy}" '
        f'stroke="#E5E7EB" stroke-width="1"/>\n'
        f'<line x1="{cx}" y1="28" x2="{cx}" y2="275" '
        f'stroke="#E5E7EB" stroke-width="1"/>\n'
        f'<path d="{qk_path}" fill="none" stroke="{SPD_GREY}" '
        f'stroke-width="1.4" stroke-dasharray="3 3"/>\n'
        f'<path class="std" d="{f0["std"]}" fill="{SPD_ORANGE}" fill-opacity="0.10" '
        f'stroke="{SPD_ORANGE}" stroke-width="2.3" stroke-dasharray="6 3"/>\n'
        f'<path class="dpt" d="{f0["dpt"]}" fill="{SPD_BLUE}" fill-opacity="0.10" '
        f'stroke="{SPD_BLUE}" stroke-width="2.5"/>\n'
        f'<text x="12" y="18" font-size="11" fill="{SPD_GREY}">⋯ Input Q_k</text>\n'
        f'<text x="96" y="18" font-size="11" '
        f'fill="{SPD_ORANGE}">-- Standard BN</text>\n'
        f'<text x="200" y="18" font-size="11" fill="{SPD_BLUE}" '
        f'font-weight="600">— Direct PT</text>'
    )
    btns = "\n".join(
        [
            _btn_html(0, "0° (commuting)"),
            _btn_html(init_idx, "45° (max tilt)", SPD_ORANGE, bold=True),
            _btn_html(n_angles - 1, "90° (commuting)"),
        ]
    )
    box_style = (
        "padding:9px 11px;border-radius:6px;background:#F9FAFB;"
        "border:1px solid #F3F4F6;font-family:ui-monospace,SFMono-Regular,"
        "monospace;font-size:12px;"
    )
    controls_html = (
        '<label style="font-weight:600;display:block;margin-bottom:4px;">'
        f'Angle between G and Γ: <span class="aval">{f0["deg"]}°</span></label>\n'
        f'<input class="slider" type="range" min="0" max="{n_angles - 1}" '
        f'value="{init_idx}" style="width:100%;accent-color:{SPD_ORANGE};"/>\n'
        '<div style="display:flex;gap:6px;margin:8px 0 10px 0;flex-wrap:wrap;">\n'
        f"  {btns}\n"
        "</div>\n"
        f'<div style="{box_style}">\n'
        "  Relative Frobenius gap:<br/>\n"
        f'  ||C_std − C_dpt|| / ||C_dpt|| = <strong class="gap" '
        f'style="color:{SPD_ORANGE};">{f0["gap"]}%</strong>\n'
        "</div>"
    )
    script_body = (
        f'var root = document.getElementById("{uid}");\n'
        f"var data = {data_json};\n"
        'var slider = root.querySelector(".slider");\n'
        "function render() {\n"
        "  var f = data[parseInt(slider.value, 10)];\n"
        '  root.querySelector(".std").setAttribute("d", f.std);\n'
        '  root.querySelector(".dpt").setAttribute("d", f.dpt);\n'
        '  root.querySelector(".aval").textContent = f.deg + "°";\n'
        '  root.querySelector(".gap").textContent = f.gap.toFixed(1) + "%";\n'
        "}\n"
        'slider.addEventListener("input", render);\n'
        'root.querySelectorAll("button[data-idx]").forEach(function(b) {\n'
        '  b.addEventListener("click", function() {\n'
        '    slider.value = b.getAttribute("data-idx"); render();\n'
        "  });\n"
        "});"
    )
    return _widget_card(
        uid,
        "Standard BatchNorm (Eq. 10) vs. direct parallel transport (Eq. 31)",
        "Rotate bias Γ relative to batch mean G: the two ellipses coincide at "
        "0° and 90° and separate by Lemma D.3's polar rotation in between.",
        svg_body,
        controls_html,
        script_body,
        svg_h=285,
    )


__all__ = [
    "SPD_BLUE",
    "SPD_GREEN",
    "SPD_GREY",
    "SPD_INK",
    "SPD_MUTED",
    "SPD_ORANGE",
    "SPD_PALETTE",
    "SPD_PURPLE",
    "SPD_RED",
    "enable_style",
    "interactive_bn_transport_widget",
    "interactive_geodesic_widget",
    "interactive_invariance_widget",
    "plot_grouped_bars",
    "plot_series_comparison",
    "spd_ellipse",
    "style_axes",
    "style_context",
]
