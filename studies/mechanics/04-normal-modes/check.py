"""Checks for the normal-modes study: the simulation must match the prediction.

Each test states one prediction from README.md and measures it in the simulation.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import normal_modes as nm  # noqa: E402

M, K = nm.matrices()
OMEGAS, MODES = nm.prediction()


@pytest.fixture(scope="module")
def kicked():
    """Item (c): x = 0, the 2m mass kicked with speed 1."""
    return nm.simulate(v0=[0.0, 1.0], duration=200.0)


def test_hand_result_matches_linear_algebra():
    omegas, modes = nm.eigenmodes(M, K)
    assert omegas == pytest.approx(OMEGAS, rel=1e-12)
    # A mode is a direction: compare after scaling both to first component 1.
    assert modes == pytest.approx(MODES / MODES[:, :1], rel=1e-12)


def test_modes_are_orthogonal_through_M_but_not_perpendicular():
    a1, a2 = MODES
    assert a1 @ M @ a2 == pytest.approx(0.0, abs=1e-12)
    assert a1 @ a2 == pytest.approx(1.0)   # the plain dot product is not zero


def test_spectrum_peaks_at_predicted_frequencies(kicked):
    for coord in (0, 1):
        measured = nm.peak_frequencies(kicked.t, kicked.q[:, coord])
        # 200 time units resolve a peak to ~0.03 in ω; interpolation does far better.
        assert measured == pytest.approx(OMEGAS, rel=2e-3)


def test_energy_splits_two_thirds_one_third(kicked):
    E = nm.mode_energies(kicked, M, OMEGAS, MODES)
    share = E / E.sum(axis=0)
    # Leapfrog conserves a slightly shifted energy; the shift is ~(ω dt)² ≈ 3e-4.
    assert share[0] == pytest.approx(np.full(share.shape[1], 2 / 3), abs=1e-3)
    assert share[1] == pytest.approx(np.full(share.shape[1], 1 / 3), abs=1e-3)
    assert E.sum(axis=0) == pytest.approx(np.full(E.shape[1], 1.0), rel=1e-3)  # ½(2m)(1)²


def test_equal_velocities_excite_only_the_slow_mode():
    ds = nm.simulate(v0=[1.0, 1.0], duration=50.0)
    E = nm.mode_energies(ds, M, OMEGAS, MODES)
    assert np.max(E[1]) < 1e-20 * np.max(E[0])
    assert ds.q[:, 0] == pytest.approx(ds.q[:, 1], abs=1e-12)   # the masses move together
