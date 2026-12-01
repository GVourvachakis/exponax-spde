"""Validation shared by the experimental increment consumers."""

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
