"""Static validation of multi-leaf increment signatures."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import pytest

from exponax_spde._increments import _validate_increment


class _Pair(NamedTuple):
    spatial: jax.Array
    scalar: jax.Array


def test_pytree_increment_validation():
    signature = _Pair(
        jax.ShapeDtypeStruct((2, 3), jnp.float32),
        jax.ShapeDtypeStruct((), jnp.complex64),
    )
    first = jnp.zeros((2, 3), jnp.float32)
    second = jnp.zeros((), jnp.complex64)
    _validate_increment(_Pair(first, second), signature)
    with pytest.raises(ValueError, match="increment structure"):
        _validate_increment((first, second), signature)
    with pytest.raises(ValueError, match="increment shape"):
        _validate_increment(_Pair(first.T, second), signature)
    with pytest.raises(ValueError, match="dtype complex64"):
        _validate_increment(_Pair(first, second.real), signature)
    with pytest.raises(ValueError, match="r >= 2"):
        _validate_increment(_Pair(first[None], second[None]), signature, stacked=True)
    with pytest.raises(ValueError, match="common leading axis"):
        _validate_increment(
            _Pair(jnp.stack([first] * 2), jnp.stack([second] * 3)),
            signature,
            stacked=True,
        )
