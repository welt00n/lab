"""Checks for the coin-toss study: the deterministic regime.

Dropped from low height with no spin, the coin cannot turn over before it settles,
so it lands on the face it started on.
"""

import numpy as np
import pytest

from lab.experiments.coin_toss import HEADS, TAILS, toss_coin

LOW = 0.05  # m: about 0.1 s of fall, far too short to turn over


@pytest.mark.parametrize("tilt, face", [
    (0.0, HEADS),            # flat, heads up
    (0.4, HEADS),            # tilted, still heads side up
    (np.pi - 0.4, TAILS),    # tilted, tails side up
    (np.pi, TAILS),          # flat, tails up: failed before the contact fix
])
def test_low_drop_lands_on_starting_face(tilt, face):
    result = toss_coin(height=LOW, tilt_axis="x", tilt_angle=tilt,
                       dt=0.001, restitution=0.3)
    assert result == face
