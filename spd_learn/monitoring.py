# Copyright (c) 2024-now SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause
import math

from collections import Counter, defaultdict
from contextlib import ExitStack
from functools import partial

import torch

from torch.nn.utils.parametrize import type_before_parametrizations

from . import modules as M
from .functional import eigvalsh
from .models.coratt import CorrAttention


_LAYERS = (
    {M.CovLayer, M.TraceNorm, M.Shrinkage, M.SPDDropout}
    | {M.BiMap, M.ExpEig, M.ReEig, M.LogEig}
    | {M.SPDBatchNormMean, M.SPDBatchNormMeanVar, M.SPDBatchNormBW}
    | {M.SPDBatchNormHarmonic, M.SPDBatchNormCholesky, M.SPDBatchNormLie}
)
# Column label, display format and required data.
_METRICS = {
    "min_eigenvalue": ("λmin", ".2e", "spectrum"),
    "condition_number": ("κ", ".2e", "spectrum"),
    "effective_rank": ("EffRank", ".1f", "spectrum"),
    "rectification_rate": ("Rectified", ".1%", "rectification"),
    "nonfinite": ("Nonfinite", "d", "matrix"),
    "asymmetric": ("Asymmetric", "d", "matrix"),
    "solver_failures": ("Solver failures", "d", "spectrum"),
    "invalid_inputs": ("Invalid inputs", "d", "rectification"),
    "indefinite": ("Indefinite", "d", "spectrum"),
    "near_singular": ("Near singular", "d", "spectrum"),
}


def _metrics(metrics):
    selected = {}
    for metric in metrics:
        name = getattr(metric, "__name__", None) if callable(metric) else metric
        if not isinstance(name, str) or not name or name in ("<lambda>", "sampled"):
            raise ValueError(f"Invalid or reserved metric name: {name}")
        if callable(metric) and name in _METRICS:
            raise ValueError(f"Reserved metric name: {name}")
        if not callable(metric) and name not in _METRICS:
            raise ValueError(f"Unknown metric: {name}")
        if name in selected:
            raise ValueError(f"Duplicate metric: {name}")
        selected[name] = metric
    if not selected:
        raise ValueError("Select at least one metric")
    return selected


def _record(counts, key, values):
    counts["sum", key] += values.cpu().double().sum().item()
    counts["n", key] += values.numel()


def _value(counts, key):
    if key in counts:
        return counts[key]
    n = counts["n", key]
    if not n:
        return None
    mean = counts["sum", key] / n
    return math.exp(mean) if key == "condition_number" else mean


class SPDMonitor:
    """Monitor real SPD activations in eager PyTorch models.

    Use as a context manager or call ``attach()`` and ``detach()``. Call
    ``end_epoch()`` after each epoch to group training and evaluation rows.
    See :ref:`howto-monitor-spdnet` for a worked example with custom metrics
    and plots of the training history.

    Parameters
    ----------
    model : torch.nn.Module
        Model or standalone SPD layer to monitor.
    every_n_steps : int, default=1
        Sample every Nth model forward, counting training and evaluation
        calls together. The first sample occurs on call N. If N is a multiple
        of the calls per epoch, only the last call of an epoch is ever sampled.
    metrics : iterable of str or callable, optional
        Defaults to ``min_eigenvalue``, ``condition_number``, ``effective_rank``
        and ``rectification_rate``. Optional counts are ``nonfinite``,
        ``asymmetric``, ``solver_failures``, ``invalid_inputs``, ``indefinite``
        and ``near_singular``. Named callables receive a detached copy of
        shape ``(n, d, d)`` and return one real value per matrix. The names of
        built-in metrics and ``sampled`` are reserved.
    max_samples : int, default=16
        Maximum number of matrices per sampled layer invocation, drawn at random.
    verbose : bool, default=False
        Print the running epoch summary after each sampled forward.

    Notes
    -----
    The monitor can capture CovLayer, TraceNorm, Shrinkage, BiMap, ExpEig, ReEig,
    LogEig, SPDDropout, and the SPDBatchNorm layers (Mean, MeanVar, BW,
    Harmonic, Cholesky, and Lie). LogEig reports its input before any fused
    clipping, and all other observed layers report their outputs.
    Rectification rate is the fraction of input eigenvalues strictly below
    the requested floor.

    Built-in metrics share a single eigenvalue computation per observed tensor.
    Minimum eigenvalue and effective rank are arithmetic means. The
    condition number is the geometric mean over numerically positive spectra.
    The positivity tolerance is the spectral radius times the matrix
    dimension times machine epsilon for the observed dtype. Custom
    callables run directly on the valid sampled matrices and are averaged over
    finite outputs.

    Subclasses of the layers above are not observed. Matrices that are not finite
    or not symmetric are left out of all means, singular ones out of the
    condition number, and indefinite ones out of the condition number and
    effective rank. The optional counts show how many. ``invalid_inputs`` counts
    the inputs left out of the rectification rate. Effective rank is the
    exponential of the entropy of the normalized eigenvalues. Call ``detach()``
    before copying the model: the copy would keep its own monitor.

    Examples
    --------
    >>> import torch
    >>> from spd_learn import SPDMonitor, SPDNet
    >>> model = SPDNet(n_chans=4, n_outputs=2, subspacedim=3)
    >>> with SPDMonitor(model, every_n_steps=2, verbose=True) as monitor:
    ...     for _ in range(2):
    ...         logits = model(torch.randn(8, 4, 128))
    ...     monitor.end_epoch()
    SPDMonitor - Epoch 1
    Layer                 Dim         λmin            κ      EffRank    Rectified
    ─────────────────────────────────────────────────────────────────────────────
    ...
    >>> monitor.history[0]["train", "cov", 4]["sampled"]
    8
    """

    def __init__(
        self,
        model,
        *,
        every_n_steps=1,
        metrics=(
            "min_eigenvalue",
            "condition_number",
            "effective_rank",
            "rectification_rate",
        ),
        max_samples=16,
        verbose=False,
    ):
        sizes = every_n_steps, max_samples
        if any(type(n) is not int or n < 1 for n in sizes):
            raise ValueError("Sampling intervals and sizes must be positive integers")
        self.model = model
        self.every_n_steps = every_n_steps
        self.max_samples = max_samples
        self.verbose = verbose
        self.metrics = _metrics(metrics)
        needs = {source for k, (_, _, source) in _METRICS.items() if k in self.metrics}
        self._needs_spectrum = "spectrum" in needs
        self._needs_rectification = "rectification" in needs
        self._hooks = None
        self.reset()

    def reset(self):
        """Clear measurements and restart sampling without removing hooks."""
        self._history = []
        self._step = 0
        self._closed = True
        self._sample = False
        self._stats = {}

    def _ensure_epoch(self):
        # Keep the last report available until the next observation.
        if self._closed:
            self._stats = defaultdict(Counter)
            self._history.append(self._stats)
            self._closed = False

    def attach(self):
        """Start collecting measurements."""
        if self._hooks:
            return self
        with ExitStack() as hooks:
            model = self.model
            hooks.enter_context(model.register_forward_pre_hook(self._start))
            tangent = {
                proj
                for m in model.modules()
                if isinstance(m, CorrAttention)
                for proj in (m.q_proj, m.k_proj, m.v_proj)
            }
            for path, layer in model.named_modules():
                kind = type_before_parametrizations(layer)
                if kind in _LAYERS and layer not in tangent:
                    observe = partial(self._observe, path or kind.__name__)
                    hooks.enter_context(
                        layer.register_forward_hook(observe, with_kwargs=True)
                    )
            hooks.enter_context(
                model.register_forward_hook(self._finish, always_call=True)
            )
            self._hooks = hooks.pop_all()
        return self

    __enter__ = attach

    def detach(self):
        """Remove hooks and retain measurements."""
        self._sample = False
        if self._hooks:
            self._hooks.close()
            self._hooks = None

    def __exit__(self, *exc):
        self.detach()

    def _start(self, module, args):
        self._step += 1
        self._sample = self._step % self.every_n_steps == 0
        self._calls = Counter()
        self._phase = "train" if module.training else "eval"

    def _finish(self, module, args, output):
        # Ignore helper calls and checkpoint replay outside the model forward.
        self._sample = False
        if self.verbose and output is not None and self._calls:
            try:
                print(self.summary())
            except UnicodeEncodeError:  # the output cannot encode Greek letters
                print(self.summary().encode("ascii", "replace").decode())

    def _matrices(self, x, solve):
        d = x.size(-1)
        total = math.prod(x.shape[:-2])
        x = x.detach()
        if total > self.max_samples:
            # A regular stride would always pick the same band or patch.
            rng = torch.Generator("cpu").manual_seed(self._step)
            idx = torch.randperm(total, generator=rng, device="cpu")
            idx = idx[: self.max_samples].to(x.device)
            x = x[idx] if x.ndim == 3 else x[torch.unravel_index(idx, x.shape[:-2])]
        else:
            x = x.reshape(total, d, d)
        # A BiMap output carries the rounding error of its larger input.
        symmetry_tol = torch.finfo(x.dtype).eps ** 0.5
        finite = x[x.isfinite().all((-2, -1))]
        error = (finite - finite.mT).abs().amax((-2, -1))
        valid = finite[error <= symmetry_tol * finite.abs().amax((-2, -1))]
        counts = Counter(
            sampled=len(x),
            nonfinite=len(x) - len(finite),
            asymmetric=len(finite) - len(valid),
        )
        s = ()
        if solve and len(valid):
            try:
                values = eigvalsh(valid * 0.5 + valid.mT * 0.5).cpu()
                s = values[values.isfinite().all(-1)]
            except RuntimeError:  # LinAlgError, or a dtype without a solver
                pass
            counts["solver_failures"] = len(valid) - len(s)
        return valid, s, counts

    @torch.no_grad()
    def _observe(self, name, module, args, kwargs, output):
        if not self._sample:
            return
        kind = type_before_parametrizations(module)
        source = args[0] if args else kwargs.get("X")
        floor = None
        if kind is M.ReEig:
            floor = module._get_threshold(source)
        elif kind is M.LogEig:
            floor = args[1] if len(args) > 1 else kwargs.get("clamp_min")
            output = source
            name += " [fused input]" if floor is not None else " [input]"
        if not output.is_floating_point():
            return
        self._ensure_epoch()
        self._calls[name] += 1
        if self._calls[name] > 1:
            name += f"#{self._calls[name]}"

        rectify = self._needs_rectification and floor is not None
        solve = self._needs_spectrum or (rectify and source is output)
        x, s, counts = self._matrices(output, solve)
        if self._needs_spectrum and len(s):
            self._spectral_stats(s, x.dtype, counts)
        if rectify:
            # Fused LogEig already reports the input spectrum.
            inputs = counts
            if source is not output:
                _, s, inputs = self._matrices(source, solve=True)
            counts["invalid_inputs"] = inputs["sampled"] - len(s)
            if len(s) and "rectification_rate" in self.metrics:
                _record(counts, "rectification_rate", s < floor.cpu())

        for key, metric in self.metrics.items():
            if callable(metric) and len(x):
                v = metric(x.clone())
                if not torch.is_tensor(v) or v.shape != (len(x),) or v.is_complex():
                    raise ValueError(f"{key} must return one real value per matrix")
                _record(counts, key, v[v.isfinite()])

        self._stats[self._phase, name, output.size(-1)].update(counts)

    def _spectral_stats(self, s, dtype, counts):
        lo, hi = s[:, 0], s[:, -1]
        tol = s.size(-1) * torch.finfo(dtype).eps * s.abs().amax(-1)
        counts["indefinite"] += int((lo < -tol).sum())
        counts["near_singular"] += int((lo.abs() <= tol).sum())
        if "min_eigenvalue" in self.metrics:
            _record(counts, "min_eigenvalue", lo)
        if "condition_number" in self.metrics:
            positive = lo > tol
            _record(counts, "condition_number", hi[positive].log() - lo[positive].log())
        if "effective_rank" in self.metrics:
            mass = s[(lo >= -tol) & (hi > 0)].clamp_min(0)
            mass = mass / mass[:, -1:]
            p = mass / mass.sum(-1, keepdim=True)
            _record(counts, "effective_rank", torch.special.entr(p).sum(-1).exp())

    def end_epoch(self):
        """Close the epoch and keep its report until the next observation."""
        self._ensure_epoch()
        self._closed = True
        self._sample = False

    def statistics(self):
        """Return counts and means by ``(phase, layer, dimension)``."""
        return self._statistics(self._stats)

    @property
    def history(self):
        """Return copies of each epoch's ``statistics()`` since reset, oldest first."""
        return [self._statistics(rows) for rows in self._history]

    def _statistics(self, rows):
        return {
            key: {
                "sampled": counts["sampled"],
                **{k: _value(counts, k) for k in self.metrics},
            }
            for key, counts in rows.items()
        }

    def summary(self):
        """Return a terminal report for the current or last completed epoch."""
        if not self._stats:
            return "SPDMonitor - no sampled SPD layers"
        width = max(12, *(len(name) + 6 for _, name, _ in self._stats))
        columns = [
            _METRICS[k][:2] if k in _METRICS else (k, ".2e") for k in self.metrics
        ]
        width_metric = max(11, *(len(label) for label, _ in columns))
        header = f"{'Layer':<{width}}  Dim"
        header += "".join(f"  {label:>{width_metric}}" for label, _ in columns)
        lines = [f"SPDMonitor - Epoch {len(self._history)}", header, "─" * len(header)]
        for (phase, name, d), values in self.statistics().items():
            label = f"{phase}/{name}"
            line = f"{label:<{width}} {d:4d}"
            for metric, (_, fmt) in zip(self.metrics, columns):
                value = values[metric]
                cell = "-" if value is None else format(value, fmt)
                line += f"  {cell:>{width_metric}}"
            lines.append(line)
        return "\n".join(lines)
