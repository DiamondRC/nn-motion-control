"""
A plain feed-forward network in integer arithmetic, as nn_network computes
it, and its generated VHDL sources.

The network is any chain of Linear layers, each optionally followed by a
ReLU, with no controller around it: physical inputs are normalised onto the
input grid, run through the layers on 16-bit per-tensor weights and
calibrated hidden grids, and the raw outputs are mapped back to physical
units. Every rescale is an integer multiplier and a right shift rounded half
away from zero, so 'FixedPointNetwork.forward' defines nn_network bit for
bit.

'write_network_hdl' writes nn_network_consts.vhd (every generic of an
nn_network instance), the lane-banked weight and bias .mem files, and
network.json, the integer description plus test vectors that the VHDL
testbench replays.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from nn_motion_control.deploy.export import ACC_BITS, bits_needed, write_mem
from nn_motion_control.deploy.fixed_point import (
    INPUT_BITS,
    INPUT_FRAC,
    Scale,
    round_shift,
    saturate,
    scale_tensors,
)
from nn_motion_control.deploy.hdl import (
    AUTHOR,
    DEFAULT_LANES,
    ROUND_MODE,
    WEIGHT_BITS,
    lane_banks,
)

PACKAGE = "nn_network_consts.vhd"
DESCRIPTION = "network.json"
# Hidden activations: signed width, and the calibrated peak's share of it.
ACT_BITS = 24
ACT_HEADROOM = 4.0
# Raw outputs: normalised units at Q.RAW_FRAC, carried in RAW_BITS. The
# hardware wraps rather than saturates them, so RAW_BITS leaves room for
# 2^15 standard deviations, past any real output.
RAW_FRAC = 24
RAW_BITS = 40
# Physical inputs and outputs: binary point and widths.
IO_FRAC = 10
IN_BITS = 48
OUT_BITS = 32
# Folding the normalisation into the first layer scales each weight column
# by its input's factor: it is done only when the factors span at most this
# many bits, so per-tensor weights keep their precision.
FOLD_SPAN_BITS = 2
# Modules that carry no arithmetic at inference.
PASSIVE = (nn.Identity, nn.Dropout, nn.Flatten)


@dataclass
class FixedPointNetwork:
    """
    The integer constants of a plain network: input and output scalings
    and the dense layers, built by 'from_module'.
    """

    in_frac: int
    out_frac: int
    # With 'normalise', inputs are normalised to Q.INPUT_FRAC in INPUT_BITS
    # by the constants below; without it the first layer has absorbed the
    # normalisation and takes the inputs as they are, saturated.
    normalise: bool
    input_mean: torch.Tensor  # [I] Q.in_frac
    input_mult: torch.Tensor  # [I]
    input_shift: torch.Tensor  # [I]
    # Dense layers: weights, biases (accumulator units), each output's
    # rescale to the next grid (the last, to Q.RAW_FRAC), ReLU after each.
    weights: list[torch.Tensor]  # [out, in]
    biases: list[torch.Tensor]  # [out]
    requant: list[Scale]
    relu: list[bool]
    # De-normalisation per output: raw * mult / 2^shift + offset, Q.out_frac.
    output_mult: torch.Tensor  # [O]
    output_shift: torch.Tensor  # [O]
    output_offset: torch.Tensor  # [O] Q.out_frac

    @classmethod
    def from_module(
        cls,
        model: nn.Module,
        input_mean: torch.Tensor,
        input_std: torch.Tensor,
        output_mean: torch.Tensor,
        output_std: torch.Tensor,
        calibration: torch.Tensor,
        in_frac: int = IO_FRAC,
        out_frac: int = IO_FRAC,
        normalise: bool | None = None,
    ) -> FixedPointNetwork:
        """
        Quantise 'model', which maps normalised inputs to normalised
        outputs. 'calibration' [N, I] holds physical inputs whose hidden
        activations set each hidden grid. 'normalise' keeps a normalisation
        stage (True), folds it into the first layer (False), or folds it
        when 'can_fold' allows (None).
        """

        layers = linear_chain(model)
        mean, std = input_mean.double(), input_std.double()
        foldable = can_fold(std, calibration, in_frac)
        if normalise is None:
            normalise = not foldable
        elif not normalise and not foldable:
            raise ValueError(
                "The inputs are too wide or too unevenly scaled to fold the "
                "normalisation into the first layer"
            )
        n_in = int(mean.numel())
        if normalise:
            input_mult, input_shift = scale_tensors(
                [
                    Scale.of(2.0 ** (INPUT_FRAC - in_frac) / float(s))
                    for s in std
                ]
            )
            input_mean = torch.round(mean * 2.0**in_frac).long()
            in_scale = 2.0**-INPUT_FRAC
        else:
            input_mult = torch.ones(n_in, dtype=torch.long)
            input_shift = torch.zeros(n_in, dtype=torch.long)
            input_mean = torch.zeros(n_in, dtype=torch.long)
            in_scale = 2.0**-in_frac
        x = (calibration.double() - mean) / std
        weights, biases, requant, relu = [], [], [], []
        top = (1 << (WEIGHT_BITS - 1)) - 1

        for i, (linear, has_relu) in enumerate(layers):
            w = linear.weight.detach().double()
            b = linear.bias.detach().double()
            if i == 0 and not normalise:
                # Physical inputs: W (x - mean) / std.
                b = b - w @ (mean / std)
                w = w / std
                x = calibration.double()
            w_scale = float(w.abs().max()) / top
            weights.append(torch.round(w / w_scale).long().clamp(-top, top))
            acc_scale = in_scale * w_scale
            biases.append(torch.round(b / acc_scale).long())
            x = x @ w.T + b
            if has_relu:
                x = x.clamp(min=0)
            if i + 1 < len(layers):
                amax = max(float(x.abs().max()), 1e-12)
                out_scale = ACT_HEADROOM * amax / ((1 << (ACT_BITS - 1)) - 1)
            else:
                out_scale = 2.0**-RAW_FRAC
            requant.append(Scale.of(acc_scale / out_scale))
            relu.append(has_relu)
            in_scale = out_scale
        output_mult, output_shift = scale_tensors(
            [
                Scale.of(float(s) * 2.0 ** (out_frac - RAW_FRAC))
                for s in output_std.double()
            ]
        )
        net = cls(
            in_frac=in_frac,
            out_frac=out_frac,
            normalise=normalise,
            input_mean=input_mean,
            input_mult=input_mult,
            input_shift=input_shift,
            weights=weights,
            biases=biases,
            requant=requant,
            relu=relu,
            output_mult=output_mult,
            output_shift=output_shift,
            output_offset=torch.round(
                output_mean.double() * 2.0**out_frac
            ).long(),
        )
        net.check()

        return net

    def check(self) -> None:
        """The constants fit the hardware's widths and generics."""

        if any(r.shift < 0 for r in self.requant):
            raise ValueError("A layer rescale needs a negative shift")
        if any(bits_needed(w) > WEIGHT_BITS for w in self.weights):
            raise ValueError(f"Weights do not fit {WEIGHT_BITS} bits")
        if any(bits_needed(b) > ACC_BITS for b in self.biases):
            raise ValueError(f"Biases do not fit {ACC_BITS} bits")
        # Generics are 32-bit VHDL integers.
        if bits_needed(self.input_mean) > 32:
            raise ValueError("Input means do not fit a VHDL integer")
        if bits_needed(self.output_offset) > OUT_BITS:
            raise ValueError(f"Output offsets do not fit {OUT_BITS} bits")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Physical inputs [B, I] Q.in_frac to outputs [B, O] Q.out_frac."""

        if self.normalise:
            x = (x - self.input_mean) * self.input_mult
            x = round_shift(x, self.input_shift)
        x = saturate(x, INPUT_BITS)
        last = len(self.weights) - 1

        for i, (w, b) in enumerate(zip(self.weights, self.biases, strict=True)):
            # Exact: every product is under 2^40, every sum under 2^53.
            acc = (x.double() @ w.double().T).round().long() + b
            x = self.requant[i].apply(acc)
            if i < last:
                x = saturate(x, ACT_BITS)
            if self.relu[i]:
                x = x.clamp(min=0)
        x = saturate(x, RAW_BITS)
        y = round_shift(x * self.output_mult, self.output_shift)

        return saturate(y + self.output_offset, OUT_BITS)


def can_fold(
    std: torch.Tensor, calibration: torch.Tensor, in_frac: int
) -> bool:
    """
    Whether the first layer can absorb the normalisation: the input scales
    span at most FOLD_SPAN_BITS and the inputs fit the input grid as they
    are.
    """

    span = math.log2(float(std.max()) / float(std.min()))
    peak = float(calibration.abs().max()) * 2.0**in_frac
    fits = peak < (1 << (INPUT_BITS - 1)) / ACT_HEADROOM

    return span <= FOLD_SPAN_BITS and fits


def linear_chain(model: nn.Module) -> list[tuple[nn.Linear, bool]]:
    """
    Each Linear of 'model' in order and whether a ReLU follows it; any
    other module with arithmetic is refused.
    """

    chain: list[tuple[nn.Linear, bool]] = []

    for module in model.modules():
        if list(module.children()) or isinstance(module, PASSIVE):
            continue
        if isinstance(module, nn.Linear):
            chain.append((module, False))
        elif isinstance(module, nn.ReLU) and chain and not chain[-1][1]:
            chain[-1] = (chain[-1][0], True)
        else:
            raise ValueError(
                f"nn_network takes Linear layers and ReLUs, not "
                f"{type(module).__name__}"
            )
    if not chain:
        raise ValueError("The model has no Linear layers")

    return chain


def _vhdl_ints(values) -> str:
    body = ", ".join(str(int(v)) for v in values)

    return f"(0 => {body})" if len(values) == 1 else f"({body})"


def _vhdl_acts(relu: list[bool]) -> str:
    acts = ["ACT_RELU" if r else "ACT_NONE" for r in relu]

    return f"(0 => {acts[0]})" if len(acts) == 1 else f"({', '.join(acts)})"


def describe(net: FixedPointNetwork, lanes: int) -> dict:
    """Every nn_network generic and table, as plain integers."""

    _, bases = lane_banks(net.weights, lanes)

    return {
        "n_inputs": int(net.weights[0].shape[1]),
        "normalise": net.normalise,
        "in_w": IN_BITS,
        "in_frac": net.in_frac,
        "in_mean": net.input_mean.tolist(),
        "in_mult": net.input_mult.tolist(),
        "in_shift": net.input_shift.tolist(),
        "act_bits": INPUT_BITS,
        "act_w": ACT_BITS,
        "rows": [int(w.shape[0]) for w in net.weights],
        "cols": [int(w.shape[1]) for w in net.weights],
        "bases": bases,
        "mult": [r.mult for r in net.requant],
        "shift": [r.shift for r in net.requant],
        "out_w": [ACT_BITS] * (len(net.weights) - 1) + [RAW_BITS],
        "acts": ["ACT_RELU" if r else "ACT_NONE" for r in net.relu],
        "lanes": lanes,
        "weight_w": WEIGHT_BITS,
        "acc_w": ACC_BITS,
        "raw_w": RAW_BITS,
        "out_bits": OUT_BITS,
        "out_frac": net.out_frac,
        "out_mult": net.output_mult.tolist(),
        "out_shift": net.output_shift.tolist(),
        "out_offset": net.output_offset.tolist(),
        "round": ROUND_MODE,
        "weights": [w.tolist() for w in net.weights],
        "biases": [b.tolist() for b in net.biases],
    }


def package_text(desc: dict, depth: int) -> str:
    n_layers = len(desc["rows"])
    lines = [
        "-" * 80,
        f"--  File:   {PACKAGE}",
        "--  Desc:   Generics of a deployed nn_network, generated by",
        "--          nn_motion_control.deploy.network: do not edit.",
        f"--  Author: {AUTHOR}",
        "-" * 80,
        "",
        "use work.fp_utils.all;",
        "use work.nn_act_types.all;",
        "",
        "package nn_network_consts is",
        f"    constant NET_INPUTS : positive := {desc['n_inputs']};",
        f"    constant NET_IN_W : positive := {desc['in_w']};",
        f"    -- Inputs Q.{desc['in_frac']}, normalised to Q.{INPUT_FRAC}",
        f"    constant NET_IN_MEAN : integer_vector := "
        f"{_vhdl_ints(desc['in_mean'])};",
        f"    constant NET_IN_MULT : integer_vector := "
        f"{_vhdl_ints(desc['in_mult'])};",
        f"    constant NET_IN_SHIFT : integer_vector := "
        f"{_vhdl_ints(desc['in_shift'])};",
        f"    constant NET_ACT_BITS : positive := {desc['act_bits']};",
        "    -- False: the first layer absorbed the normalisation",
        f"    constant NET_NORMALISE : boolean := "
        f"{str(desc['normalise']).lower()};",
        f"    constant NET_ACT_W : positive := {desc['act_w']};",
        f"    constant NET_LAYERS : positive := {n_layers};",
        f"    constant NET_LAYER_ROWS : integer_vector := "
        f"{_vhdl_ints(desc['rows'])};",
        f"    constant NET_LAYER_COLS : integer_vector := "
        f"{_vhdl_ints(desc['cols'])};",
        f"    constant NET_LAYER_BASE : integer_vector := "
        f"{_vhdl_ints(desc['bases'])};",
        f"    constant NET_LAYER_MULT : integer_vector := "
        f"{_vhdl_ints(desc['mult'])};",
        f"    constant NET_LAYER_SHIFT : integer_vector := "
        f"{_vhdl_ints(desc['shift'])};",
        f"    constant NET_LAYER_OUT_W : integer_vector := "
        f"{_vhdl_ints(desc['out_w'])};",
        f"    constant NET_LAYER_ACT : nn_act_vec := "
        f"{_vhdl_acts([a == 'ACT_RELU' for a in desc['acts']])};",
        f"    constant NET_LANES : positive := {desc['lanes']};",
        f"    constant NET_WEIGHT_W : positive := {desc['weight_w']};",
        f"    constant NET_ACC_W : positive := {desc['acc_w']};",
        f"    constant NET_WEIGHT_DEPTH : positive := {depth};",
        f"    constant NET_RAW_W : positive := {desc['raw_w']};",
        f"    -- Outputs Q.{desc['out_frac']}",
        f"    constant NET_OUT_BITS : positive := {desc['out_bits']};",
        f"    constant NET_OUT_MULT : integer_vector := "
        f"{_vhdl_ints(desc['out_mult'])};",
        f"    constant NET_OUT_SHIFT : integer_vector := "
        f"{_vhdl_ints(desc['out_shift'])};",
        f"    constant NET_OUT_OFFSET : integer_vector := "
        f"{_vhdl_ints(desc['out_offset'])};",
        f"    constant NET_ROUND : round_mode := {desc['round']};",
        "end package nn_network_consts;",
        "",
    ]

    return "\n".join(lines)


def write_network_hdl(
    net: FixedPointNetwork,
    out_dir: str | Path,
    vectors: torch.Tensor | None = None,
    lanes: int = DEFAULT_LANES,
) -> dict:
    """
    The generated sources for 'net' in 'out_dir', and 'vectors' (physical
    inputs [N, I] Q.in_frac) with their outputs in network.json for the
    testbench. Returns the description written.
    """

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    banks, _ = lane_banks(net.weights, lanes)
    words = int(banks[0].numel())
    depth = 1 << max(1, (words - 1).bit_length())

    for lane, bank in enumerate(banks):
        write_mem(out / f"weights_lane{lane}.mem", bank, WEIGHT_BITS)

    for i, b in enumerate(net.biases):
        write_mem(out / f"layer{i}_bias.mem", b, ACC_BITS)
    desc = describe(net, lanes)
    desc["depth"] = depth
    if vectors is not None:
        desc["vectors"] = {
            "x": vectors.tolist(),
            "y": net.forward(vectors).tolist(),
        }
    (out / PACKAGE).write_text(package_text(desc, depth))
    (out / DESCRIPTION).write_text(json.dumps(desc))

    return desc
