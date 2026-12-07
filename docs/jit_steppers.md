# Compile a stochastic stepper

Use just-in-time compilation (JIT) to run repeated steps with the same
configuration. Keep the stepper fixed and pass the initial field and
pseudorandom key as arguments.

## Compile a rollout

`stochastic_rollout` returns a function that advances the same stepper
for a fixed number of steps. By default the trajectory includes the
initial state.

```python
import jax
import jax.numpy as jnp

from exponax_spde import StochasticDiffusion, stochastic_rollout

stepper = StochasticDiffusion(1, 1.0, 16, 0.01, diffusivity=0.1, sigma=0.2)
u0 = jnp.zeros((1, 16))
key = jax.random.key(42)

run = jax.jit(stochastic_rollout(stepper, 4))
states = run(u0, key)
```

## Compile one step in a function

Close over the stepper in a plain function. Hand the function an explicit
key at each call.

```python
@jax.jit
def advance(state, step_key):
    return stepper(state, key=step_key)


key, step_key = jax.random.split(key)
u1 = advance(u0, step_key)
```

Jitting a callable stepper or its bound Equinox method directly can make
the compilation cache try to hash the bound object. Its array leaves
are not hashable. A plain function avoids making the stepper a static
argument and leaves the field and key as traced inputs. Reuse that
compiled function for new keys with the same input shapes and types.

Alternatively, `equinox.filter_jit` lets you pass the stepper as an argument.
It traces the array leaves and treats the other leaves as static.

```python
import equinox as eqx


@eqx.filter_jit
def advance_filtered(model, state, step_key):
    return model(state, key=step_key)


u1_filtered = advance_filtered(stepper, u0, step_key)
```

See [linear steppers](steppers/linear.md) and the [Quickstart](examples/quickstart.ipynb).
