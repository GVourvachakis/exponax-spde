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

## Project health

[![OpenSSF Best Practices](https://www.bestpractices.dev/projects/17335/badge)](https://www.bestpractices.dev/projects/17335)
[![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/GVourvachakis/exponax-spde/badge)](https://scorecard.dev/viewer/?uri=github.com/GVourvachakis/exponax-spde)

The OpenSSF Best Practices passing badge records that the project meets the programme’s passing criteria for open-source development and security practices.
OpenSSF Scorecard reports automated checks of the repository’s security and software supply chain practices.

## Exponax guides

Use exponax's documentation for
[grids](https://fkoehler.site/exponax/api/utilities/grid_generation/),
[initial conditions](https://fkoehler.site/exponax/api/utilities/initial_conditions/gaussian_random_field/),
[interpolation](https://fkoehler.site/exponax/api/utilities/interpolation/),
[metrics](https://fkoehler.site/exponax/api/utilities/metrics/spatial/),
[plotting](https://fkoehler.site/exponax/api/utilities/visualization/plot_states/),
[normalised steppers](https://fkoehler.site/exponax/api/utilities/normalized_and_difficulty/)
and [forced steppers](https://fkoehler.site/exponax/api/utilities/forced_stepper/).
