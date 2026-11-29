# Steppers

Choose the equation, domain and noise from the [generated capability matrix](../capabilities.md).
The linear steppers advance their deterministic part exactly. The nonlinear
and reaction steppers use exponential time-differencing for the drift.

- [Linear](linear.md) covers diffusion and advection–diffusion.
- [Nonlinear](nonlinear.md) covers Burgers, Kuramoto–Sivashinsky and vorticity.
- [Reaction](reaction.md) covers Allen–Cahn, Cahn–Hilliard and Swift–Hohenberg.
- [Bounded](bounded.md) covers cell-centred Neumann and Dirichlet steppers.

A stochastic call takes a field and a PRNG key. The
[increment API](../noise_model.md#experimental-increment-api) also lets you
sample, replay and coarsen noise on coupled paths.
