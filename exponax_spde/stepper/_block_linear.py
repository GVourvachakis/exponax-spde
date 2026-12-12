"""Matrix functions and stochastic convolutions for per-mode channel pairs."""

import math

import numpy as np

_I = np.eye(2)


def _adjoint(matrix):
    return matrix.swapaxes(-1, -2).conj()


def _split(matrix):
    tau = (matrix[..., 0, 0] + matrix[..., 1, 1]) / 2
    half_difference = (matrix[..., 0, 0] - matrix[..., 1, 1]) / 2
    centred = matrix.copy()
    centred[..., 0, 0] = half_difference
    centred[..., 1, 1] = -half_difference
    # This identity avoids the cancellation in tr(B)^2/4 - det(B).
    delta_sq = half_difference**2 + matrix[..., 0, 1] * matrix[..., 1, 0]
    return tau, centred, delta_sq


def _assemble(a, b, centred):
    return a[..., None, None] * _I + b[..., None, None] * centred


def _exponential(matrix):
    """exp(A) in the two-dimensional Cayley–Hamilton basis."""
    tau, centred, delta_sq = _split(np.asarray(matrix, dtype=np.complex128))
    delta = np.sqrt(delta_sq)
    small = np.abs(delta) < 0.01
    safe = np.where(small, 1, delta)
    plus, minus = np.exp(tau + delta), np.exp(tau - delta)
    # Pair eigenvalue exponentials for large gaps without forming cosh(delta)
    # separately from exp(tau). For small gaps use the even Jordan-limit series.
    sq = np.where(small, delta_sq, 0)
    centre = np.exp(np.where(small, tau, 0))
    cosh = centre * (1 + sq * (1 / 2 + sq * (1 / 24 + sq / 720)))
    sinhc = centre * (1 + sq * (1 / 6 + sq * (1 / 120 + sq / 5040)))
    a = np.where(small, cosh, (plus + minus) / 2)
    b = np.where(small, sinhc, (plus - minus) / (2 * safe))
    return _assemble(a, b, centred)


def _scalar_phi(z, order):
    small = np.abs(z) <= 1
    series = np.zeros_like(z)
    reduced = np.where(small, z, 0)
    for term in range(19, -1, -1):
        series = 1 / math.factorial(order + term) + reduced * series
    safe = np.where(small, 1, z)
    recurrence = np.expm1(safe) / safe
    for j in range(1, order):
        recurrence = (recurrence - 1 / math.factorial(j)) / safe
    return np.where(small, series, recurrence)


def _phi(matrix, order):
    """Use spectral divided differences with a confluent contour at small gaps."""
    original = np.asarray(matrix, dtype=np.complex128)
    tau, centred, delta_sq = _split(original.reshape((-1, 2, 2)))
    delta = np.sqrt(delta_sq)
    close = np.abs(delta) <= 0.25
    a = np.empty_like(tau)
    b = np.empty_like(tau)
    separate = ~close
    shift, gap = tau[separate], delta[separate]
    plus = _scalar_phi(shift + gap, order)
    minus = _scalar_phi(shift - gap, order)
    a[separate], b[separate] = (plus + minus) / 2, (plus - minus) / (2 * gap)
    if np.any(close):
        # Cauchy integration of the 2×2 resolvent, with |delta| <= 1/4.
        centre = tau[close]
        sq = delta_sq[close]
        ac = np.zeros_like(centre)
        bc = np.zeros_like(centre)
        for z in np.exp(2j * np.pi * (np.arange(32) + 0.5) / 32):
            moment = _scalar_phi(centre + z, order) * z / (z * z - sq)
            ac += z * moment
            bc += moment
        a[close], b[close] = ac / 32, bc / 32
    return _assemble(a, b, centred).reshape(original.shape)


def _confluent_covariance(matrix, power):
    """Evaluate phi1 of X -> A X + X Aᴴ by a scaled 2×2 recurrence."""
    norm = np.max(np.sum(np.abs(matrix), axis=(-2, -1)))
    shifts = max(0, math.ceil(math.log2(max(1, 2 * norm))))
    short = matrix / (2**shifts)
    short_adjoint = _adjoint(short)
    term = power / (2**shifts)
    covariance = term.copy()
    for j in range(2, 22):
        term = (short @ term + term @ short_adjoint) / j
        covariance += term
    transition = _exponential(short)
    for _ in range(shifts):
        covariance += transition @ covariance @ _adjoint(transition)
        transition = transition @ transition
    return covariance


def _kick_covariance(blocks, power, dt):
    """Integrate a 2×2 covariance using spectral projectors and their limit.

    The four projector terms are P_i Q P_jᴴ times h phi1(h(λ_i+conj(λ_j))).
    At close or ill-conditioned roots evaluate the same entire function
    of the Sylvester operator by its confluent series and interval doubling.
    """
    shape = blocks.shape
    matrix = dt * np.asarray(blocks, dtype=np.complex128).reshape((-1, 2, 2))
    power = np.asarray(power, dtype=np.complex128).reshape(matrix.shape)
    tau, centred, delta_sq = _split(matrix)
    delta = np.sqrt(delta_sq)
    size = np.max(np.abs(centred), axis=(-2, -1))
    # Zero power gives zero covariance even when a projector weight overflows.
    active = np.any(power != 0, axis=(-2, -1))
    separate = active & (np.abs(delta) > 0.25) & (size <= 4 * np.abs(delta))
    covariance = np.zeros_like(matrix)

    gap = delta[separate]
    quotient = centred[separate] / gap[:, None, None]
    projectors = ((_I + quotient) / 2, (_I - quotient) / 2)
    eigenvalues = (tau[separate] + gap, tau[separate] - gap)
    for left, left_value in zip(projectors, eigenvalues, strict=True):
        for right, right_value in zip(projectors, eigenvalues, strict=True):
            weight = _scalar_phi(left_value + right_value.conj(), 1)
            covariance[separate] += weight[:, None, None] * (
                left @ power[separate] @ _adjoint(right)
            )
    confluent = active & ~separate
    if np.any(confluent):
        covariance[confluent] = _confluent_covariance(
            matrix[confluent], power[confluent]
        )
    covariance *= dt
    return ((covariance + _adjoint(covariance)) / 2).reshape(shape)


def _kick_factor(covariance):
    """The unique principal square root preserves conjugate Fourier partners."""
    values, vectors = np.linalg.eigh(covariance)
    scale = np.max(np.abs(values), axis=-1, keepdims=True)
    if np.any(values < -64 * np.finfo(values.dtype).eps * scale):
        raise ValueError("Block kick covariance must be positive semidefinite.")
    return (vectors * np.sqrt(np.maximum(values, 0))[..., None, :]) @ _adjoint(vectors)


def _validate_reality(array, n, d):
    """Check stored rFFT planes, where both partners occur in the array."""
    partners = -np.arange(n) % n
    for last in (0, n // 2) if n % 2 == 0 else (0,):
        plane = np.take(array, last, axis=d - 1)
        conjugate = plane.conj()
        for axis in range(d - 1):
            conjugate = np.take(conjugate, partners, axis=axis)
        if not np.array_equal(plane, conjugate):
            raise ValueError("Fourier blocks must have conjugate symmetry.")


def _roll_blocks(n, length, mu):
    """Internal 2-D Newell–Whitehead–Segel symbol, with odd Nyquist removed."""
    q = np.fft.fftfreq(n, length / n) * (2 * np.pi)
    p = np.fft.rfftfreq(n, length / n) * (2 * np.pi)
    odd_q = q.copy()
    if n % 2 == 0:
        odd_q[n // 2] = 0
    diagonal = mu - 4 * q[:, None] ** 2 - p**4
    coupling = -4j * odd_q[:, None] * p**2
    return diagonal[..., None, None] * _I + np.stack(
        (
            np.stack((np.zeros_like(coupling), coupling), axis=-1),
            np.stack((coupling.conj(), np.zeros_like(coupling)), axis=-1),
        ),
        axis=-2,
    )
