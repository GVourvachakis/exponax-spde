# Contributing

Development supports Python 3.12–3.14 and uses Poetry 2.5.2. From a checkout,
install the locked extras and build the site with Python 3.13. Add `--execute`
to run the default notebook presets before rendering. Notebook outputs are written into a temporary staging directory.

```bash
poetry env use python3.13
poetry install --all-extras
poetry run python .github/scripts/build_docs.py
```

[Release checklist](../CONTRIBUTING.md)

## Exponax guides

Use exponax's documentation for
[grids](https://fkoehler.site/exponax/api/utilities/grid_generation/),
[initial conditions](https://fkoehler.site/exponax/api/utilities/initial_conditions/gaussian_random_field/),
[interpolation](https://fkoehler.site/exponax/api/utilities/interpolation/),
[metrics](https://fkoehler.site/exponax/api/utilities/metrics/spatial/),
[plotting](https://fkoehler.site/exponax/api/utilities/visualization/plot_states/),
[normalised steppers](https://fkoehler.site/exponax/api/utilities/normalized_and_difficulty/)
and [forced steppers](https://fkoehler.site/exponax/api/utilities/forced_stepper/).
