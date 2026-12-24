"""Helpers shared by the experimental increment consumers."""

import jax.numpy as jnp
from jax.tree_util import tree_flatten


def _validate_increment(increment, expected, *, stacked=False):
    """Check a concrete array signature without inspecting traced values."""
    leaves, structure = tree_flatten(increment)
    specs, expected_structure = tree_flatten(expected)
    if structure != expected_structure:
        raise ValueError(
            f"Expected increment structure {expected_structure} with leaf shapes "
            f"{[spec.shape for spec in specs]}, got {structure}."
        )

    length = None
    for i, (leaf, spec) in enumerate(zip(leaves, specs, strict=True)):
        shape = getattr(leaf, "shape", ())
        if stacked:
            if len(shape) != len(spec.shape) + 1 or shape[1:] != spec.shape:
                raise ValueError(
                    f"Expected stacked increment shape (r, *{spec.shape}) "
                    f"for leaf {i} of {structure}, got {shape}."
                )
            if shape[0] < 2 or (length is not None and shape[0] != length):
                raise ValueError(
                    f"Expected r >= 2 and a common leading axis for {structure} "
                    f"with leaf shapes {[spec.shape for spec in specs]}."
                )
            length = shape[0]
        if (not stacked and shape != spec.shape) or getattr(
            leaf, "dtype", None
        ) != spec.dtype:
            raise ValueError(
                f"Expected increment shape {spec.shape} and dtype {spec.dtype} "
                f"for leaf {i} of {structure}, got {shape} and "
                f"{getattr(leaf, 'dtype', None)}."
            )


def _keep_real_field(u_hat, num_spatial_dims, num_points):
    """Remove the part of raw rFFT coefficients that no real field can have.

    In two or more dimensions, the zero and Nyquist columns of the halved axis
    hold both members of each conjugate pair. Round-off separates the members, and
    linearly unstable modes amplify the difference, because the inverse transform
    hides it from the nonlinear term. In one dimension there is no such pair.
    """
    if num_spatial_dims == 1:
        return u_hat
    axes = tuple(range(1 - num_spatial_dims, 0))
    for column in (0,) if num_points % 2 else (0, num_points // 2):
        plane = u_hat[..., column]
        partner = jnp.roll(jnp.flip(plane, axes), 1, axes).conj()
        # Halve before adding, so that large finite values do not overflow.
        u_hat = u_hat.at[..., column].set(0.5 * plane + 0.5 * partner)
    return u_hat
