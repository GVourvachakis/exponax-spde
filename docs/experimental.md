# Experimental

!!! warning "Hybrid SSA–SPDE scaffold"
    The SSA half-steps call Python. Each hybrid step returns to the host and
    the full time loop cannot be JIT-compiled. The spectral substep can be
    compiled separately.

This scaffold composes compartment updates with a spectral PDE step. For
exact reaction and diffusion substeps within Allen–Cahn, select the
[Allen–Cahn splitting scheme](noise_model.md#exact-flow-allencahn-splitting).

::: exponax_spde.strang_split_step
