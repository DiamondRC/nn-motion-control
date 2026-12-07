"""The plain-network integer model and its generated VHDL sources."""

from __future__ import annotations

import json

import pytest
import torch
from torch import nn

from nn_motion_control.deploy.network import (
    DESCRIPTION,
    IO_FRAC,
    PACKAGE,
    FixedPointNetwork,
    linear_chain,
    write_network_hdl,
)

N_IN, N_OUT = 6, 3
CALIBRATION = 512
# Worst output error the integer network may show, in output standard
# deviations.
TOLERANCE = 1e-3


def example(seed: int = 0, even: bool = False) -> tuple[nn.Module, dict]:
    torch.manual_seed(seed)
    model = nn.Sequential(
        nn.Linear(N_IN, 20),
        nn.ReLU(),
        nn.Dropout(0.1),
        nn.Linear(20, 12),
        nn.ReLU(),
        nn.Linear(12, N_OUT),
    ).double()
    model.eval()
    # Evenly scaled, small inputs can have the normalisation folded away.
    spread = (1.0, 2.0) if even else (1.0, 50.0)
    stats = {
        "input_mean": torch.randn(N_IN) * (1 if even else 100),
        "input_std": spread[0] + torch.rand(N_IN) * (spread[1] - spread[0]),
        "output_mean": torch.randn(N_OUT) * 1000,
        "output_std": torch.rand(N_OUT) * 500 + 10,
    }

    return model, stats


def physical_inputs(stats: dict, n: int) -> torch.Tensor:
    return stats["input_mean"] + stats["input_std"] * torch.randn(n, N_IN)


def build(seed: int = 0, even: bool = False, normalise=None):
    model, stats = example(seed, even)
    calib = physical_inputs(stats, CALIBRATION)
    net = FixedPointNetwork.from_module(
        model, calibration=calib, normalise=normalise, **stats
    )

    return model, stats, net


@pytest.mark.parametrize("even", [False, True])
def test_integer_network_tracks_float(even):
    model, stats, net = build(even=even)
    assert net.normalise != even
    x = physical_inputs(stats, 256)
    with torch.no_grad():
        y_norm = model(
            ((x - stats["input_mean"]) / stats["input_std"]).double()
        )
    y = y_norm * stats["output_std"] + stats["output_mean"]
    x_int = torch.round(x.double() * 2.0**IO_FRAC).long()
    y_int = net.forward(x_int).double() / 2.0**IO_FRAC
    err = ((y_int - y).abs() / stats["output_std"]).max()

    assert float(err) < TOLERANCE


def test_chain_reads_relus_and_skips_passive_modules():
    model, _ = example()
    chain = linear_chain(model)

    assert [r for _, r in chain] == [True, True, False]


def test_chain_refuses_other_arithmetic():
    with pytest.raises(ValueError, match="Conv1d"):
        linear_chain(nn.Sequential(nn.Linear(2, 2), nn.Conv1d(1, 1, 1)))


def test_write_network_hdl(tmp_path):
    _, stats, net = build()
    x = torch.round(physical_inputs(stats, 4).double() * 2.0**IO_FRAC).long()
    desc = write_network_hdl(net, tmp_path, vectors=x, lanes=4)
    text = (tmp_path / PACKAGE).read_text()
    saved = json.loads((tmp_path / DESCRIPTION).read_text())

    assert (
        "NET_LAYER_ACT : nn_act_vec := (ACT_RELU, ACT_RELU, ACT_NONE)" in text
    )
    assert saved["rows"] == [20, 12, N_OUT] == desc["rows"]
    assert saved["vectors"]["y"] == net.forward(x).tolist()
    assert len(list(tmp_path.glob("weights_lane*.mem"))) == 4


def test_folding_refused_for_uneven_inputs():
    with pytest.raises(ValueError, match="fold"):
        build(normalise=False)


def test_folded_package_drops_normalisation(tmp_path):
    _, _, net = build(even=True)
    write_network_hdl(net, tmp_path, lanes=4)

    assert (
        "NET_NORMALISE : boolean := false" in (tmp_path / PACKAGE).read_text()
    )
