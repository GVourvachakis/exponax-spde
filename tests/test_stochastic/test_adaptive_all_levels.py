"""Gate predictable direct draws on all six dyadic step sizes."""

import json

import numpy as np
import pytest
from test_adaptive_direct import check_geometric, check_heat


@pytest.mark.slow
@pytest.mark.parametrize("computed", [False, True], ids=("gather", "compute"))
@pytest.mark.parametrize("law", ["heat", "geometric"])
def test_direct_all_levels(law, computed):
    """Use the exact heat modal OU law or the exact geometric log-normal law."""
    check = check_heat if law == "heat" else check_geometric
    levels = check(computed, scrambled=True)
    occupancy = levels / levels.sum()
    print(json.dumps(dict(law=law, computed=computed, occupancy=occupancy.tolist())))
    assert np.all(occupancy >= 0.05)


@pytest.mark.slow
@pytest.mark.parametrize("law", ["heat", "geometric"])
def test_shared_all_level_law(law):
    """Gate the public rollout's direct-draw kernel on disjoint paths."""
    check = check_heat if law == "heat" else check_geometric
    levels = check(False, scrambled=True, seed=602500)
    occupancy = levels / levels.sum()
    print(json.dumps(dict(law=law, occupancy=occupancy.tolist())))
    assert np.all(occupancy >= 0.05)
