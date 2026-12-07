"""
control.linear: the linear reference controller's response and policy.
"""

import math

import numpy as np
import pytest
import torch

from nn_motion_control.control.linear import (
    LinearAxis,
    LinearDesign,
    LinearPolicy,
    axis_response,
    is_linear_design,
    linear_response,
)
from nn_motion_control.control.pid import PidGains

RATE = 10_000.0


def _gains(**over):
    base = {
        "kp": 0.0,
        "kv": 0.0,
        "ki": 0.0,
        "kd": 0.0,
        "kvff": 0.0,
        "kaff": 0.0,
        "kpff0": 0.0,
        "kpff1": 0.0,
        "k_tot": 1.0,
        "dt": 1.0,
        "dt_inv": 1.0,
        "max_integral": 1e12,
        "max_output": 1e12,
    }
    base.update(over)

    return PidGains(**base)


def test_unfiltered_response_is_the_pid_law():
    freqs = torch.tensor([5.0, 100.0, 2000.0])
    kp, ki, kv = 0.004, 0.0002, 0.9
    t = torch.tensor
    c = axis_response(t(kp), t(ki), t(kv), [], freqs, RATE)
    z1 = torch.exp(-2j * math.pi * freqs.double() / RATE)
    torch.testing.assert_close(c, kp + ki / (1 - z1) + kv * (1 - z1))
    # The measured-FRF convention is u = C y, the negative.
    axis = LinearAxis(kp, ki, kv)
    torch.testing.assert_close(
        linear_response([axis], freqs, RATE)[:, 0, 0], -c
    )


def test_policy_matches_its_transfer_function():
    axis = LinearAxis(
        kp=0.05,
        ki=0.001,
        kv=0.9,
        lowpass_hz=800.0,
        lowpass_damping=0.6,
        notch_hz=950.0,
        notch_depth=0.2,
        notch_q=3.0,
    )
    design = LinearDesign([axis], RATE, "", {})
    policy = LinearPolicy(design, _gains(), torch.ones(1))
    f, amp, steps = 300.0, 2.0e4, 6000
    k = np.arange(steps)
    y = amp * np.sin(2 * np.pi * f * k / RATE)
    zero = torch.zeros(1, 1, dtype=torch.float64)
    u = np.array(
        [
            float(
                policy(
                    torch.tensor([[v]], dtype=torch.float64), zero, zero, zero
                )
            )
            for v in y
        ]
    )
    # Fit the settled command to a sine at f (plus the integral's offset).
    keep = k >= steps // 2
    basis = np.stack(
        [
            np.sin(2 * np.pi * f * k[keep] / RATE),
            np.cos(2 * np.pi * f * k[keep] / RATE),
            np.ones(keep.sum()),
        ],
        axis=1,
    )
    s, c, _ = np.linalg.lstsq(basis, u[keep], rcond=None)[0]
    measured = complex(s, c) / amp
    expected = complex(
        linear_response([axis], torch.tensor([f]), RATE)[0, 0, 0]
    )
    # u = C y with y = amp sin: the sine and cosine parts give C's phasor.
    assert abs(measured - expected) < 1e-3 * abs(expected)


def test_prime_takes_over_bumplessly():
    axis = LinearAxis(
        0.01, 0.0005, 0.5, lowpass_hz=1000.0, notch_hz=900.0, notch_depth=0.3
    )
    design = LinearDesign([axis, axis], RATE, "", {})
    policy = LinearPolicy(design, _gains(), torch.ones(2))
    policy.reset(1, "cpu")
    held = torch.tensor([[123.0, -45.0]])
    policy.prime(held)
    pos = torch.tensor([[10.0, -5.0]])
    first = policy(pos, torch.zeros(1, 2), pos + 3.0, torch.zeros(1, 2))
    torch.testing.assert_close(first, held)


def test_design_round_trip(tmp_path):
    axis = LinearAxis(0.01, 0.0005, 0.5, lowpass_hz=1000.0)
    design = LinearDesign([axis], RATE, "capture", {"peak_db": 6.0})
    path = tmp_path / "linear.json"
    design.save(path)
    assert is_linear_design(str(path))
    assert LinearDesign.load(path) == design
    other = tmp_path / "other.json"
    other.write_text("{}")
    assert not is_linear_design(str(other))
    with pytest.raises(ValueError, match="not a linear controller"):
        LinearDesign.load(other)


def test_state_space_matches_the_response():
    from nn_motion_control.control.linear import (
        axis_state_space,
        lowpass_biquad,
        notch_biquad,
    )

    t = torch.tensor
    kp, ki, kv = (
        t(0.02, dtype=torch.float64),
        t(0.001, dtype=torch.float64),
        t(0.7, dtype=torch.float64),
    )
    filters = [
        lowpass_biquad(
            t(900.0, dtype=torch.float64), t(0.5, dtype=torch.float64), RATE
        ),
        notch_biquad(
            t(950.0, dtype=torch.float64),
            t(0.3, dtype=torch.float64),
            t(4.0, dtype=torch.float64),
            RATE,
        ),
    ]
    a, b, c, d = axis_state_space(kp, ki, kv, filters)
    freqs = torch.tensor([10.0, 250.0, 940.0, 3000.0], dtype=torch.float64)
    expected = axis_response(kp, ki, kv, filters, freqs, RATE)

    for f, want in zip(freqs, expected, strict=True):
        z = torch.exp(
            torch.tensor(2j * math.pi * float(f) / RATE, dtype=torch.complex128)
        )
        eye = torch.eye(a.shape[0], dtype=torch.complex128)
        got = (
            c.to(z.dtype)
            @ torch.linalg.solve(z * eye - a.to(z.dtype), b.to(z.dtype))
            + d
        )
        assert abs(complex(got[0, 0]) - complex(want)) < 1e-9 * abs(
            complex(want)
        )
