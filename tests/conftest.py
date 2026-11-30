"""Configure the headless test environment before collection."""

import os

os.environ["MPLBACKEND"] = "Agg"
