"""
Closed-loop stability of a policy on the plant at a hold.

A controller trained by rollout is only ever scored over its training
horizon, so a loop that is slowly unstable at a hold looks fine until it is
run for longer. Here the loop is linearised instead: at a held seed, one
step of plant and policy together is a map of the full loop state (the
plant's window, the integrator taps and the fed-back command), and the
eigenvalue magnitudes of its Jacobian say whether a small disturbance dies
out (below 1) or grows. They are differentiable in the policy's weights, so
they can be trained against directly.
"""

from __future__ import annotations

import math
from typing import cast

import torch
from torch.func import jacrev

from nn_motion_control.control.controller import NNPolicy
from nn_motion_control.plant.plant import Plant

# Eigenvalues tracked per loop: a loop near the stability edge has several
# modes there at once, and pushing on the largest alone lets the next one
# take over.
DEFAULT_MODES = 16
# Below this an eigenvalue's magnitude has no direction to differentiate.
MAGNITUDE_FLOOR = 1e-12


def leading_magnitudes(
    jacobian: torch.Tensor, modes: int = DEFAULT_MODES
) -> torch.Tensor:
    """
    The 'modes' largest eigenvalue magnitudes of a square matrix, largest
    first, each differentiable.

    A full eigendecomposition cannot be backpropagated through repeated
    eigenvalues, and a windowed loop has many (its shift register's zeros).
    The leading eigenvalues are simple in practice: each one's first-order
    change is y^H dJ x / y^H x for its right and left eigenvectors x and y,
    so every magnitude carries exactly that gradient.
    """

    with torch.no_grad():
        # Each eig gets its own copy: on CUDA this build's eig of a view (the
        # adjoint below) writes into the storage it shares with 'jacobian'.
        # The left vectors take a second eig: in single precision inverse
        # iteration and the inverse of the right vectors both lose them (a
        # windowed loop's right vectors are near-singular).
        values, right = torch.linalg.eig(jacobian.clone())
        order = values.abs().argsort(descending=True)[: min(modes, len(values))]
        lam = values[order]
        x = right[:, order]
        left_values, left = torch.linalg.eig(jacobian.mH.clone())
        match = (left_values[:, None] - lam.conj()[None, :]).abs().argmin(dim=0)
        y = left[:, match]
        scale = (y.conj() * x).sum(dim=0)
        # A zero or defective eigenvalue (the window's repeated zeros) has
        # no first-order change to follow: it carries no gradient.
        simple = (lam.abs() > MAGNITUDE_FLOOR) & (scale.abs() > MAGNITUDE_FLOOR)
        scale = torch.where(simple, scale, torch.ones_like(scale))
    delta = (jacobian - jacobian.detach()).to(x.dtype)
    change = (y.conj() * (delta @ x)).sum(dim=0) / scale
    change = torch.where(simple, change, torch.zeros_like(change))
    magnitude = lam.abs()

    return magnitude + (lam.conj() * change).real / magnitude.clamp_min(
        MAGNITUDE_FLOOR
    )


def equilibrium_shift(
    jacobian: torch.Tensor,
    residual: torch.Tensor,
    integral: list[int],
    limit: float | None,
) -> torch.Tensor:
    """
    The first-order shift from the linearisation state to where the loop
    settles: 'z0 + shift' with 'shift = J shift + residual', residual being
    f(z0) - z0.

    'integral' indexes the true-integral states, each at rest (zero) in z0.
    A pure integral has an eigenvalue at 1 that the net cancels, so it is
    solved as a free equilibrium state while it settles inside +-'limit'.
    One the net ignores (its column of I - J is zero, so the system is
    singular in it) stays at rest, and one that would settle past the limit
    is held at the limit, the rest of the loop settling around it.
    """

    n = residual.numel()
    system = torch.eye(n, device=jacobian.device, dtype=jacobian.dtype)
    system = system - jacobian
    pinned = {
        i: 0.0
        for i in integral
        if float(system[:, i].detach().abs().max()) <= MAGNITUDE_FLOOR
    }

    while True:
        free = [i for i in range(n) if i not in pinned]
        fixed = list(pinned)
        rhs = residual[free]
        if fixed:
            values = residual.new_tensor([pinned[i] for i in fixed])
            rhs = rhs + jacobian[free][:, fixed] @ values
        sol = torch.linalg.solve(system[free][:, free], rhs)
        at = {i: k for k, i in enumerate(free)}
        past = [
            i
            for i in integral
            if i in at
            and limit is not None
            and abs(float(sol[at[i]].detach())) > limit
        ]
        if not past:
            break

        for i in past:
            pinned[i] = math.copysign(
                cast(float, limit), float(sol[at[i]].detach())
            )
    shift = residual.new_zeros(n)
    shift[free] = sol
    if fixed:
        shift[fixed] = residual.new_tensor([pinned[i] for i in fixed])

    return shift


def spectral_radius(jacobian: torch.Tensor) -> torch.Tensor:
    """
    Largest eigenvalue magnitude of a square matrix, differentiable.
    """

    return leading_magnitudes(jacobian, modes=1)[0]


def stationary_window(plant: Plant, warmup: torch.Tensor) -> torch.Tensor:
    """
    The hold each seed window [B, F, W] ends on, as a window at rest: its
    last frame repeated, velocity zero.
    """

    position, _ = plant.observe(warmup)
    frame = plant.encode_inputs(
        position, torch.zeros_like(position), plant.seed_command(warmup)
    )

    return frame[:, :, None].expand(-1, -1, warmup.shape[2]).contiguous()


def closed_loop_analysis(
    plant: Plant,
    policy: NNPolicy,
    warmup: torch.Tensor,
    modes: int = DEFAULT_MODES,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Each seed's closed loop linearised at its hold (the position the seed
    window [B, F, W] ends on, the command it ends on, the integrator at
    rest): the 'modes' largest eigenvalue magnitudes [B, modes] and the
    predicted steady-state position offset [B, A] (position unit).

    The hold state is made stationary, the window's last frame repeated with
    the velocity zero: a recorded window's ripple is not a hold, and the
    offset's solve would amplify it into a phantom one.

    The offset is where the loop settles if left to hold, to first order:
    for one step z' = f(z) with Jacobian J at the seed state z0, the
    equilibrium lies at z0 + (I - J)^-1 (f(z0) - z0). A loop can be stable
    and still settle far from its reference, which the radius cannot see.
    It means nothing for a loop that is not stable (radius 1 or more).

    The policy's net runs in eval mode here, on its fixed activation ranges:
    the training-mode range observers update buffers in place, which the
    vectorised Jacobian cannot carry. Gradients still reach the weights.
    """

    warmup = stationary_window(plant, warmup)
    position, _ = plant.observe(warmup)
    command = plant.seed_command(warmup)
    n_axes = position.shape[1]
    n_taps = policy.n_taps
    width_s = getattr(policy, "state_width", n_taps)
    window_size = warmup.shape[1] * warmup.shape[2]
    width = warmup.shape[2]
    # The window's newest position entry for each axis.
    newest = torch.as_tensor(
        [c * width + width - 1 for c in plant.layout.pos_cols],
        device=warmup.device,
    )
    # Each axis's true integral, the last of its taps.
    integral = (
        [window_size + a * width_s + n_taps - 1 for a in range(n_axes)]
        if getattr(policy, "has_integral", False)
        else []
    )
    limit = getattr(policy, "integral_limit", None)
    rows, offsets = [], []
    training = policy.net.training
    policy.net.eval()
    try:
        for b in range(warmup.shape[0]):
            reference = position[b : b + 1]

            def loop(z: torch.Tensor, reference=reference) -> torch.Tensor:
                window = z[:window_size].reshape(1, *warmup.shape[1:])
                taps = z[window_size : window_size + n_axes * width_s]
                last = z[window_size + n_axes * width_s :].reshape(1, n_axes)
                p, v = plant.observe(window)
                u, taps_next = policy.step(
                    p,
                    v,
                    reference,
                    torch.zeros_like(reference),
                    taps.reshape(1, n_axes, width_s) if width_s else None,
                    last,
                )
                parts = [plant.one_step(window, u).reshape(-1)]
                if taps_next is not None:
                    parts.append(taps_next.reshape(-1))
                parts.append(u.reshape(-1))

                return torch.cat(parts)

            z0 = torch.cat(
                [
                    warmup[b].reshape(-1),
                    hold_state(policy, position[b], command[b]),
                    command[b],
                ]
            )
            jacobian = cast(torch.Tensor, jacrev(loop)(z0))
            rows.append(leading_magnitudes(jacobian, modes))
            shift = equilibrium_shift(jacobian, loop(z0) - z0, integral, limit)
            offsets.append(shift[newest] * plant.pos_std)
    finally:
        policy.net.train(training)

    return torch.stack(rows), torch.stack(offsets)


def hold_state(
    policy: NNPolicy, position: torch.Tensor, command: torch.Tensor
) -> torch.Tensor:
    """
    The controller state [A * state_width] at a hold: the taps at rest, the
    history lines full of the held reading 'position' [A] and of the
    command [A] holding it, as a hold the controller has sat at for a while.
    """

    taps = getattr(policy, "n_taps", 0)
    span = getattr(policy, "history_span", 0)
    parts = [position.new_zeros(position.shape[0], taps)]
    if span:
        parts.append(position[:, None].expand(-1, span))
        parts.append(command.to(position)[:, None].expand(-1, span))

    return torch.cat(parts, dim=1).reshape(-1)


def closed_loop_magnitudes(
    plant: Plant,
    policy: NNPolicy,
    warmup: torch.Tensor,
    modes: int = DEFAULT_MODES,
) -> torch.Tensor:
    """
    The 'modes' largest eigenvalue magnitudes [B, modes] of each seed's
    closed loop at its hold (see 'closed_loop_analysis').
    """

    return closed_loop_analysis(plant, policy, warmup, modes)[0]


def closed_loop_radius(
    plant: Plant, policy: NNPolicy, warmup: torch.Tensor
) -> torch.Tensor:
    """
    Spectral radius [B] of each seed's closed loop at its hold (see
    'closed_loop_magnitudes').
    """

    return closed_loop_magnitudes(plant, policy, warmup, modes=1)[:, 0]


def controller_response(
    policy: NNPolicy,
    position: torch.Tensor,
    command: torch.Tensor,
    freqs: torch.Tensor,
    servo_rate_hz: float,
    velocity: torch.Tensor | None = None,
    reference: torch.Tensor | None = None,
    reference_velocity: torch.Tensor | None = None,
    taps: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    The controller's frequency response [F, A, A]: command per measured
    position (command unit per position unit) at each frequency 'freqs'
    [F] (Hz), linearised at an operating point. By default that is a hold:
    'position' [1, A] on its reference, the command [1, A] holding it, no
    velocity, the taps at rest and the history lines full of the hold
    ('hold_state'). A moving point sets its 'velocity', 'reference',
    'reference_velocity' (each [1, A]) and its state 'taps' [1, A, n].

    One step is a linear system in the position, its first difference (the
    velocity input) and the state (the taps and the fed-back command), so
    C(z) = select_u (I - A z^-1)^-1 (B_p + B_v (1 - z^-1)). Differentiable
    in the policy's weights. The net runs in eval mode, as in
    'closed_loop_analysis'.
    """

    n_axes = position.shape[1]
    width = getattr(policy, "state_width", policy.n_taps)
    n_state = n_axes * width
    zero = torch.zeros_like(position)
    vel = zero if velocity is None else velocity
    ref = position if reference is None else reference
    ref_v = zero if reference_velocity is None else reference_velocity
    tap0 = (
        hold_state(policy, position[0], command[0])
        if taps is None or not width
        else taps.reshape(-1).to(position)
    )

    def step(x: torch.Tensor) -> torch.Tensor:
        # x stacks the position, the velocity, the taps and the last command.
        p, v = x[:n_axes][None], x[n_axes : 2 * n_axes][None]
        taps = x[2 * n_axes : 2 * n_axes + n_state]
        u = x[2 * n_axes + n_state :][None]
        out, nxt = policy.step(
            p,
            v,
            ref,
            ref_v,
            taps.reshape(1, n_axes, width) if width else None,
            u,
        )
        parts = [] if nxt is None else [nxt.reshape(-1)]

        return torch.cat([*parts, out.reshape(-1)])

    x0 = torch.cat([position[0], vel[0], tap0, command[0]])
    training = policy.net.training
    policy.net.eval()
    try:
        jac = cast(torch.Tensor, jacrev(step)(x0))
    finally:
        policy.net.train(training)
    jp, jv = jac[:, :n_axes], jac[:, n_axes : 2 * n_axes]
    jt, ju = jac[:, 2 * n_axes : 2 * n_axes + n_state], jac[:, -n_axes:]
    a = torch.cat([jt, ju], dim=1).to(torch.complex64)
    n = a.shape[0]
    z1 = torch.exp(-2j * math.pi * freqs.to(a.device) / servo_rate_hz)
    z1 = z1.to(torch.complex64)[:, None, None]
    eye = torch.eye(n, dtype=a.dtype, device=a.device)
    b = jp.to(a.dtype)[None] + jv.to(a.dtype)[None] * (1 - z1)
    state = torch.linalg.solve(eye[None] - a[None] * z1, b)

    return state[:, -n_axes:, :]


def sensitivity_peak_db(
    response: torch.Tensor, frf: torch.Tensor
) -> torch.Tensor:
    """
    Peak sensitivity (dB) of the loop closed on the measured plant: the
    largest singular value over frequency of S = (I - H C)^-1, with 'frf'
    H [F, A, A] (position per command, output by input) and 'response' C
    [F, A, A] (command per position, u = C y). About 6 dB keeps a loop's
    phase margin near 30 degrees.
    """

    n = frf.shape[-1]
    eye = torch.eye(n, dtype=frf.dtype, device=frf.device)
    s = torch.linalg.inv(eye[None] - frf @ response.to(frf.dtype))
    peak = torch.linalg.svdvals(s)[:, 0].max()

    return 20.0 * torch.log10(peak)
