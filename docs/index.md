# Getting started

exponax-spde adds stochastic forcing, ensembles and verification tools to
[exponax](https://fkoehler.site/exponax/). The steppers compose with JAX
transforms and take explicit random keys.

```bash
pip install exponax-spde
```

This site describes main, including the 0.4 development features. Install main
when following an example that uses one of those features.

```bash
pip install 'exponax-spde @ git+https://github.com/GVourvachakis/exponax-spde'
```

```python
import jax
import jax.numpy as jnp
import exponax_spde as spde

step = spde.StochasticDiffusion(1, 1.0, 64, 0.01, sigma=0.1)
initial = jnp.zeros((1, 64))
trajectory = jax.jit(spde.stochastic_rollout(step, 100))(initial, jax.random.key(0))
```

Try the [quickstart notebook](examples/quickstart.ipynb) for periodic, reflected,
bounded and vector examples. The [capability matrix](capabilities.md) describes
supported combinations. The [validation summary](validation_summary.md) records
the exact-law checks and diagnostics.

Use exponax's documentation for
[grids](https://fkoehler.site/exponax/api/utilities/grid_generation/),
[initial conditions](https://fkoehler.site/exponax/api/utilities/initial_conditions/gaussian_random_field/),
[interpolation](https://fkoehler.site/exponax/api/utilities/interpolation/),
[metrics](https://fkoehler.site/exponax/api/utilities/metrics/spatial/),
[plotting](https://fkoehler.site/exponax/api/utilities/visualization/plot_states/),
[normalised steppers](https://fkoehler.site/exponax/api/utilities/normalized_and_difficulty/)
and [forced steppers](https://fkoehler.site/exponax/api/utilities/forced_stepper/).

## Build the documentation

From a repository checkout, install the locked extras, then build with
Python 3.13. Add `--execute` to run the default notebook presets before
rendering. Notebook outputs are written into a temporary staging directory.

```bash
poetry env use python3.13
poetry install --all-extras
poetry run python .github/scripts/build_docs.py
```
