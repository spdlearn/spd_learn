# Copyright (c) 2024-now SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause
import io

from contextlib import redirect_stdout
from unittest.mock import Mock, patch

import pytest
import torch

from torch.nn.utils.parametrize import register_parametrization
from torch.utils.checkpoint import checkpoint

from spd_learn import LogEig, ReEig, SPDDropout, SPDMonitor, SPDNet, TSMNet
from spd_learn.models.coratt import CorrAttention


def test_metrics_and_callable():
    cond = torch.linalg.cond
    metrics = ["min_eigenvalue", "condition_number", "effective_rank", cond]
    with SPDMonitor(ReEig(1.0), metrics=metrics) as mon:
        mon.model(torch.diag_embed(torch.tensor([[1.0, 4.0], [2.0, 2.0]])))
    row = mon.statistics()["train", "ReEig", 2]
    assert row["min_eigenvalue"] == pytest.approx(1.5)
    assert row["condition_number"] == pytest.approx(2)  # geometric mean
    assert row[cond.__name__] == pytest.approx(2.5)  # arithmetic mean
    # The normalized spectra are (1/5, 4/5) and (1/2, 1/2).
    assert row["effective_rank"] == pytest.approx((5 / 4**0.8 + 2) / 2)


@pytest.mark.parametrize("fused", [False, True])
def test_spdnet_rectification(fused):
    cfg = dict(input_type="cov", n_chans=2, n_outputs=2, subspacedim=2)
    model = SPDNet(**cfg, threshold=0.5, fused_spectral=fused).double()
    x = torch.diag(torch.tensor([0.1, 1.0], dtype=torch.double))[None]
    ref = model(x)
    metrics = ["rectification_rate", "invalid_inputs"]
    with SPDMonitor(model, metrics=metrics) as mon:
        out = model(x)
        # One eigenvalue clipped across four matrices in unequal batches.
        model(torch.eye(2, dtype=x.dtype).repeat(3, 1, 1))
    torch.testing.assert_close(out, ref)
    rows = mon.statistics()
    name = "logeig [fused input]" if fused else "reeig"
    assert rows["train", name, 2]["rectification_rate"] == pytest.approx(1 / 8)
    assert rows["train", name, 2]["invalid_inputs"] == 0
    assert rows["train", "bimap", 2]["invalid_inputs"] is None


def test_sampling_and_history():
    model = ReEig(1.0)
    x = torch.eye(2).repeat(5, 1, 1)
    key = ("train", "ReEig", 2)
    with SPDMonitor(model, every_n_steps=2, max_samples=2) as mon:
        model(x)
        assert not mon.history
        model(x * 0.5)
        assert mon.statistics()[key]["sampled"] == 2
        mon.end_epoch()

        model(x)
        model(x)
        mon.end_epoch()

    first, second = mon.history
    assert first[key]["rectification_rate"] == 1
    assert second[key]["rectification_rate"] == 0
    mon.reset()
    assert not mon.history and not mon.statistics()


def test_layer_discovery():
    rect, log = ReEig(0.5), LogEig()
    register_parametrization(rect, "threshold_", torch.nn.Identity())
    register_parametrization(log, "autograd_", torch.nn.Identity())
    with SPDMonitor(torch.nn.Sequential(rect, log)) as mon:
        mon.model(torch.diag(torch.tensor([0.25, 1.0])))
    assert mon.statistics()["train", "0", 2]["rectification_rate"] == 0.5
    assert ("train", "1 [input]", 2) in mon.statistics()
    with SPDMonitor(CorrAttention(4)) as mon:
        mon.model(torch.eye(4).repeat(2, 3, 1, 1))
        assert not mon.statistics()  # tangent-space BiMaps
    model = TSMNet(4, n_spatiotemp_filters=8, n_bimap_filters=4, n_outputs=2)
    with SPDMonitor(model) as mon:
        model(torch.randn(4, 4, 128, generator=torch.Generator().manual_seed(0)))
    assert ("train", "spdbnorm", 4) in mon.statistics()


def test_invalid_spectra_and_tangent_output():
    values = torch.tensor([[-1.0, 2.0], [1e-310, 1.0]], dtype=torch.double)
    metrics = ["indefinite", "near_singular", "condition_number"]
    with SPDMonitor(LogEig(upper=False, flatten=False), metrics=metrics) as mon:
        mon.model(X=torch.diag_embed(values))
    row = mon.statistics()["train", "LogEig [input]", 2]
    assert row["condition_number"] is None
    assert row["indefinite"] == 1 and row["near_singular"] == 1


def test_invalid_matrices():
    x = torch.eye(2).repeat(3, 1, 1)
    x[1, 0, 0] = torch.nan
    x[2, 0, 1] = 0.5
    metrics = ["nonfinite", "asymmetric", "min_eigenvalue"]
    with SPDMonitor(SPDDropout().eval(), metrics=metrics) as mon:
        mon.model(x)
    row = mon.statistics()["eval", "SPDDropout", 2]
    assert row == {"sampled": 3, "nonfinite": 1, "asymmetric": 1, "min_eigenvalue": 1}


def test_summary(capsys):
    with SPDMonitor(ReEig(0.5), verbose=True) as mon:
        assert "no sampled" in mon.summary()
        mon.model(torch.diag(torch.tensor([0.1, 1.0])))
    assert "50.0%" in capsys.readouterr().out


def test_metric_errors_and_cleanup():
    model = ReEig()
    with pytest.raises(ValueError, match="positive integers"):
        SPDMonitor(model, every_n_steps=0)
    with pytest.raises(ValueError, match="at least one metric"):
        SPDMonitor(model, metrics=[])
    with pytest.raises(ValueError, match="Duplicate metric"):
        SPDMonitor(model, metrics=["effective_rank", "effective_rank"])
    with pytest.raises(ValueError, match="Unknown metric"):
        SPDMonitor(model, metrics=["unknown"])
    for name in ("sampled", "indefinite"):
        with pytest.raises(ValueError, match=name):
            SPDMonitor(model, metrics=[Mock(__name__=name)])
    with (
        pytest.raises(ValueError, match="one real value"),
        SPDMonitor(model, metrics=[torch.sum]),
    ):
        model(torch.eye(2))
    assert not model._forward_hooks and not model._forward_pre_hooks


def test_checkpoint_replay():
    class Net(torch.nn.Sequential):
        def forward(self, x):
            return checkpoint(self[0], x, use_reentrant=True)

    with SPDMonitor(Net(ReEig())) as mon:
        mon.model(torch.eye(2, requires_grad=True)).sum().backward()
    assert sum(row["sampled"] for row in mon.statistics().values()) == 1


def test_sampling_reaches_every_matrix():
    # 16 trials with 4 bands: matrix k is k times the identity.
    x = torch.eye(2) * torch.arange(64.0).reshape(16, 4, 1, 1)
    seen = set()

    def scale(x):
        seen.update(x[:, 0, 0].tolist())
        return x[:, 0, 0]

    with SPDMonitor(SPDDropout().eval(), metrics=[scale]) as mon:
        for _ in range(50):
            mon.model(x)
    assert len(seen) == 64


def test_float32_tolerances_and_default_floor():
    x = torch.diag_embed(torch.tensor([[-1e-8, 1.0], [1e-4, 1.0]]))
    x[1, 0, 1] = 1e-5  # rounding error of a BiMap, not an asymmetric matrix
    metrics = ["asymmetric", "indefinite", "near_singular"]
    with SPDMonitor(LogEig(), metrics=metrics) as mon:
        mon.model(x)
    row = mon.statistics()["train", "LogEig [input]", 2]
    assert row == dict(zip(["sampled", *metrics], [2, 0, 0, 1]))
    with SPDMonitor(ReEig()) as mon:
        mon.model(x)
    assert mon.statistics()["train", "ReEig", 2]["rectification_rate"] == 0.5


def test_solver_failures_are_counted():
    metrics = ["min_eigenvalue", "solver_failures", "invalid_inputs"]
    # Before torch 2.8, a dtype without a solver raises a plain RuntimeError.
    solver = patch("torch.linalg.eigvalsh", side_effect=RuntimeError)
    with solver, SPDMonitor(ReEig(), metrics=metrics) as mon:
        mon.model(torch.eye(2))
    row = mon.statistics()["train", "ReEig", 2]
    assert row == dict(zip(["sampled", *metrics], [1, None, 1, 1]))


def test_callable_gets_a_copy_and_reset_restarts_sampling():
    def erase(x):
        x.zero_()
        return torch.tensor([3.0, torch.nan])

    x = torch.eye(2).repeat(2, 1, 1)
    metrics = [erase, torch.linalg.det]
    with SPDMonitor(ReEig(), every_n_steps=2, metrics=metrics) as mon:
        mon.model(x)
        mon.reset()
        mon.model(x)
        assert not mon.statistics()
        mon.model(x)
    row = mon.statistics()["train", "ReEig", 2]
    assert row["erase"] == 3 and row[torch.linalg.det.__name__] == pytest.approx(1)


def test_verbose_on_a_console_without_greek_letters():
    console = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    with redirect_stdout(console), SPDMonitor(ReEig(), verbose=True) as mon:
        mon.model(torch.eye(2))
    console.flush()
    assert b"?min" in console.buffer.getvalue()
