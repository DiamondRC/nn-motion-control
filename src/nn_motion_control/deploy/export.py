"""
Write a fixed-point controller out for the FPGA build and its testbenches.

'export_controller' writes a manifest (every format, width and constant, the
one source the HDL generator reads), BRAM initialisation files for the
weights, biases and tanh table (two's-complement hex, one word per line),
and optionally test vectors: closed-loop runs of the integer controller on
the plant under measured noise, recorded tick by tick so a testbench can
replay the inputs and demand the same outputs bit for bit.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch

from nn_motion_control.control.config import ControllerConfig
from nn_motion_control.control.disturbance import (
    CommandDisturbance,
    DisturbanceSpectrum,
    MeasuredStage,
    NoisySensor,
)
from nn_motion_control.core.config import RunConfiguration
from nn_motion_control.deploy import fixed_point as fp
from nn_motion_control.deploy.fixed_point import (
    ControllerState,
    FixedPointController,
    FixedPointPolicy,
    Scale,
)
from nn_motion_control.eval import controller_suite as suite
from nn_motion_control.plant.plant import Plant

# Accumulator width of a layer's sum and bias (the DSP's accumulator).
ACC_BITS = 48
# Width of the tanh table's values and slopes: Q.TANH_FRAC up to one.
TANH_BITS = fp.TANH_FRAC + 2
# Suite cases recorded as vectors, rows from each, and their length (ticks).
VECTOR_CASES = (
    "hold near rest",
    "hold far",
    "PID-scale move 200 um",
    "line",
    "spiral",
)
VECTOR_ROWS = 4
VECTOR_TICKS = 4000
MANIFEST = "manifest.json"
SCHEMA = 1


def bits_needed(x: torch.Tensor) -> int:
    """Signed width holding every value of 'x'."""

    top = int(x.abs().max()) if x.numel() else 0

    return max(2, top.bit_length() + 1)


def write_mem(path: Path, words: torch.Tensor, bits: int) -> None:
    """
    One two's-complement hex word per line, in row-major order, the format
    VHDL textio and Vivado BRAM initialisation read.
    """

    if bits_needed(words) > bits:
        raise ValueError(f"Values in {path.name} do not fit {bits} bits")
    digits = math.ceil(bits / 4)
    mask = (1 << bits) - 1
    lines = [f"{int(w) & mask:0{digits}x}" for w in words.flatten()]
    path.write_text("\n".join(lines) + "\n")


def _scale(s: Scale) -> dict:
    return {"mult": s.mult, "shift": s.shift}


def _list(x: torch.Tensor) -> list:
    return x.tolist()


def write_manifest(
    ctrl: FixedPointController,
    out: Path,
    source: str,
    memories: bool = True,
) -> dict:
    """
    The manifest and, with 'memories', the memory files it names, written
    to 'out'.
    """

    out.mkdir(parents=True, exist_ok=True)
    layers = []

    for i, (w, b, rq) in enumerate(
        zip(ctrl.weights, ctrl.biases, ctrl.requant, strict=True)
    ):
        w_bits = bits_needed(w)
        if memories:
            write_mem(out / f"layer{i}_weights.mem", w, w_bits)
            write_mem(out / f"layer{i}_bias.mem", b, ACC_BITS)
        last = i + 1 == len(ctrl.weights)
        layers.append(
            {
                "inputs": int(w.shape[1]),
                "outputs": int(w.shape[0]),
                "weight_bits": w_bits,
                "weights_file": f"layer{i}_weights.mem",
                "bias_bits": ACC_BITS,
                "bias_file": f"layer{i}_bias.mem",
                "requant": _scale(rq),
                "activation": "none" if last else "relu",
                "output_bits": fp.RAW_BITS if last else ctrl.act_bits[i],
                "output_frac": fp.RAW_FRAC if last else None,
            }
        )
    if memories:
        write_mem(out / "tanh_values.mem", ctrl.tanh_values, TANH_BITS)
        write_mem(out / "tanh_slopes.mem", ctrl.tanh_slopes, TANH_BITS)
    slots = [*fp.INPUT_FEATURES]
    slots += [f"leaky{i}" for i in range(ctrl.decay.numel())] + ["integral"]
    lags = range(1, ctrl.history_taps + 1)
    slots += [f"read_minus{j * ctrl.history_stride}" for j in lags]
    slots += [f"command_minus{j * ctrl.history_stride}" for j in lags]
    manifest = {
        "schema": SCHEMA,
        "source_checkpoint": source,
        "servo_rate_hz": ctrl.servo_rate_hz,
        "axes": ctrl.n_axes,
        "fractions": {
            "position": fp.POS_FRAC,
            "taps": fp.TAP_FRAC,
            "coefficients": fp.COEF_FRAC,
            "inputs": fp.INPUT_FRAC,
            "raw": fp.RAW_FRAC,
            "tanh": fp.TANH_FRAC,
            "output": fp.OUTPUT_FRAC,
            "command": fp.CMD_FRAC,
            "hold_gain": fp.HOLD_GAIN_FRAC,
        },
        "widths": {
            "inputs": fp.INPUT_BITS,
            "taps": fp.TAP_BITS,
            "raw": fp.RAW_BITS,
            "multipliers": fp.MULT_BITS,
            "accumulator": ACC_BITS,
            "tanh": TANH_BITS,
        },
        "rounding": "half away from zero, saturating",
        "error_memory": {
            "decay": _list(ctrl.decay),
            "gain": _list(ctrl.gain),
            "integral_gain": ctrl.integral_gain,
            "integral_limit": ctrl.integral_limit,
        },
        "error_clip": {
            "scale_nm": ctrl.error_clip,
            "to_unit": _scale(ctrl.to_clip_unit),
            "from_unit": _scale(ctrl.from_clip_unit),
        },
        "history": {
            "taps": ctrl.history_taps,
            "stride": ctrl.history_stride,
            "bits": fp.HISTORY_BITS,
            "reads": "reading[k - lag] - reading[k], Q.position nm",
            "commands": "command[k - lag] - command[k-1], Q.command counts, "
            "the command before DAC rounding",
            "init": "both lines start full of the first tick's reading and "
            "the held command, so every history input starts at 0",
        },
        "inputs": {
            "slots_per_axis": slots,
            "mean": _list(ctrl.input_mean),
            "mult": _list(ctrl.input_mult),
            "shift": _list(ctrl.input_shift),
        },
        "layers": layers,
        "integral_out": {
            "mult": _list(ctrl.integral_mult),
            "shift": _list(ctrl.integral_shift),
        },
        "tanh": {
            "segments": fp.TANH_SEGMENTS,
            "range": fp.TANH_RANGE,
            "values_file": "tanh_values.mem",
            "slopes_file": "tanh_slopes.mem",
        },
        "hold_gain": _list(ctrl.hold_gain),
        "safe_range_counts": {
            "lo": _list(ctrl.safe_lo),
            "hi": _list(ctrl.safe_hi),
        },
    }
    if memories:
        (out / MANIFEST).write_text(json.dumps(manifest, indent=1))

    return manifest


class RecordingPolicy(FixedPointPolicy):
    """
    A FixedPointPolicy that keeps its take-over state and, every tick, its
    integer inputs, command and DAC word.
    """

    def __init__(self, ctrl: FixedPointController):
        super().__init__(ctrl)
        self.start: ControllerState | None = None
        self.ticks: list[torch.Tensor] = []

    def take_over(self, position, reference, velocity, reference_velocity):
        self.start = super().take_over(
            position, reference, velocity, reference_velocity
        )

        return self.start

    def __call__(self, position, velocity, reference, reference_velocity):
        dac = super().__call__(
            position, velocity, reference, reference_velocity
        )
        state = self._state
        if state is None:
            raise RuntimeError("The policy has not stepped")
        self.ticks.append(
            torch.cat(
                [state.position, state.reference, state.command, dac.long()],
                dim=1,
            )
        )

        return dac


VECTOR_HEADER = (
    "# take-over line: previous position (3), previous reference (3), held "
    "command (3)\n"
    "# tick lines: position (3), reference (3) in; command (3), DAC (3) out\n"
    "# position and reference Q.{pos} nm, command Q.{cmd} counts, DAC counts\n"
    "# input history (if any) starts full of the first tick's position and "
    "the held command\n"
)


def write_vectors(
    ctrl: FixedPointController,
    suite_config: str,
    noise_capture: str,
    out: Path,
    device: str,
) -> list[str]:
    """
    Record VECTOR_ROWS rows of each of VECTOR_CASES, VECTOR_TICKS long,
    under the suite's measured noise; returns the files written.
    """

    cfg = ControllerConfig(suite_config)
    plant_cfg = RunConfiguration(cfg.plant_config_path)
    plant = Plant.from_checkpoint(plant_cfg, cfg.plant_checkpoint, device)
    spectrum = DisturbanceSpectrum.from_capture(
        noise_capture,
        MeasuredStage.from_dataset(plant_cfg.datafile_dir, tuple(cfg.axes)),
        cfg.servo_rate_hz,
        len(cfg.axes),
    )
    cases = suite.suite_cases(cfg, plant_cfg, plant, device)
    vec_dir = out / "vectors"
    vec_dir.mkdir(parents=True, exist_ok=True)
    written = []

    for j, case in enumerate(cases):
        if case.name not in VECTOR_CASES:
            continue
        gens = [
            torch.Generator(device=device).manual_seed(
                suite.NOISE_SEED + 2 * j + k
            )
            for k in range(2)
        ]
        policy = RecordingPolicy(ctrl)
        ticks = min(VECTOR_TICKS, case.reference.shape[1])
        with torch.no_grad():
            plant.closed_loop_rollout(
                case.warmup[:VECTOR_ROWS],
                case.reference[:VECTOR_ROWS, :ticks],
                policy,
                ticks,
                reference_velocity=case.reference_velocity[
                    :VECTOR_ROWS, :ticks
                ],
                sensor=NoisySensor(spectrum.sensor_std, generator=gens[1]),
                actuator=CommandDisturbance(spectrum, generator=gens[0]),
            )
        start = policy.start
        if start is None:
            raise RuntimeError("The rollout did not start the controller")
        lines = torch.stack(policy.ticks, dim=1).cpu()  # [B, H, 12]
        head = torch.cat(
            [start.position, start.reference, start.command], dim=1
        ).cpu()
        slug = case.name.replace(" ", "_")

        for row in range(lines.shape[0]):
            path = vec_dir / f"{slug}_row{row}.txt"
            body = [" ".join(str(int(v)) for v in head[row])]
            body += [" ".join(str(int(v)) for v in t) for t in lines[row]]
            path.write_text(
                VECTOR_HEADER.format(pos=fp.POS_FRAC, cmd=fp.CMD_FRAC)
                + "\n".join(body)
                + "\n"
            )
            written.append(str(path))

    return written


def export_controller(
    checkpoint: str,
    out_dir: str,
    vectors: tuple[str, str] | None = None,
    device: str = "cpu",
) -> dict:
    """
    Build the fixed-point controller from 'checkpoint' and write it to
    'out_dir'; 'vectors' (suite config, noise capture) also records test
    vectors.
    """

    ctrl = FixedPointController.from_checkpoint(checkpoint)
    out = Path(out_dir)
    manifest = write_manifest(ctrl, out, checkpoint)
    if vectors is not None:
        manifest["vectors"] = [
            str(Path(p).relative_to(out))
            for p in write_vectors(ctrl, vectors[0], vectors[1], out, device)
        ]
        (out / MANIFEST).write_text(json.dumps(manifest, indent=1))

    return manifest
