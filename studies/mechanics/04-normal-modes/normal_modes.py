"""
Two masses and three springs: the model, the prediction, and the measurements.

    wall ─ k ─ [m] ─ k ─ [2m] ─ 2k ─ wall

Shared by run.py (figures) and check.py (the comparison).  Units: m = k = 1, so
frequencies come out in units of sqrt(k/m).
"""

import numpy as np

from lab.core.experiment import Experiment
from lab.systems.oscillators import coupled

MASSES = np.array([1.0, 2.0])          # m, 2m


def matrices(m=1.0, k=1.0):
    """Mass and stiffness matrices: T = ½ ẋᵀMẋ, V = ½ xᵀKx."""
    M = np.diag([m, 2.0 * m])
    K = np.array([[2.0 * k, -k],
                  [-k, 3.0 * k]])
    return M, K


def prediction(m=1.0, k=1.0):
    """The on-paper result of det(K − ω²M) = 0: frequencies and mode vectors (rows)."""
    omegas = np.sqrt(np.array([1.0, 2.5]) * k / m)
    modes = np.array([[1.0, 1.0],
                      [2.0, -1.0]])
    return omegas, modes


def eigenmodes(M, K):
    """The same problem by linear algebra, K a = ω² M a, sorted by frequency.

    Mode vectors are rows, scaled so the first component is 1.
    """
    w2, vecs = np.linalg.eig(np.linalg.solve(M, K))
    order = np.argsort(w2)
    vecs = vecs[:, order].T
    return np.sqrt(w2[order]), vecs / vecs[:, :1]


def simulate(v0, m=1.0, k=1.0, dt=0.01, duration=400.0):
    """Start at x = 0 with velocities v0; integrate with leapfrog."""
    H = coupled(m1=m, m2=2.0 * m, k1=k, k2=2.0 * k, kc=k)
    p0 = np.array([m, 2.0 * m]) * np.asarray(v0, dtype=float)
    return Experiment(H, [0.0, 0.0], p0, dt=dt, duration=duration,
                      integrator="leapfrog").run()


def mode_energies(ds, M, omegas, modes):
    """Energy in each mode along the trajectory: shape (n_modes, n_times).

    The modal coordinate is the M-projection ξ = aᵀMx / aᵀMa; each mode is an
    independent oscillator with energy ½ aᵀMa (ξ̇² + ω² ξ²).
    """
    x = ds.q
    v = ds.p / np.diag(M)
    out = []
    for w, a in zip(omegas, modes):
        norm = a @ M @ a
        xi = x @ M @ a / norm
        xi_dot = v @ M @ a / norm
        out.append(0.5 * norm * (xi_dot**2 + w**2 * xi**2))
    return np.array(out)


def spectrum(t, x):
    """Angular frequencies and amplitude spectrum of x(t), with a Hann window."""
    dt = t[1] - t[0]
    amp = np.abs(np.fft.rfft((x - x.mean()) * np.hanning(len(x))))
    omega = 2.0 * np.pi * np.fft.rfftfreq(len(x), d=dt)
    return omega, amp


def peak_frequencies(t, x, n_peaks=2):
    """The n strongest spectral peaks of x(t), refined by parabolic interpolation."""
    omega, amp = spectrum(t, x)
    inner = np.arange(1, len(amp) - 1)
    is_peak = (amp[inner] > amp[inner - 1]) & (amp[inner] > amp[inner + 1])
    peaks = inner[is_peak]
    peaks = peaks[np.argsort(amp[peaks])[::-1][:n_peaks]]
    dw = omega[1] - omega[0]
    refined = []
    for i in peaks:
        a, b, c = np.log(amp[i - 1:i + 2])
        refined.append(omega[i] + dw * 0.5 * (a - c) / (a - 2.0 * b + c))
    return np.sort(np.array(refined))
