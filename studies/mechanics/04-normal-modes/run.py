"""Normal modes of two masses and three springs: figures and measured numbers.

Run: python run.py   (or: make study S=mechanics/04-normal-modes)
Writes figures/normal_modes.png and a results.json (with provenance) under $LAB_DATA.
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import normal_modes as nm  # noqa: E402
from lab.runs import provenance, run_dir  # noqa: E402

FIGURES = Path(__file__).parent / "figures"

# Palette: fixed categorical order (masses take slots 1-2, modes slots 3-4).
X1, X2 = "#2a78d6", "#eb6834"
SLOW, FAST = "#1baf7a", "#eda100"
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3de", "#fcfcfb"


def style(ax, title):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", color=INK, fontsize=11, pad=8)
    ax.grid(color=GRID, linewidth=0.8)
    ax.tick_params(colors=INK2, labelsize=9)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK2)
    ax.xaxis.label.set_color(INK2)
    ax.yaxis.label.set_color(INK2)


def main():
    M, K = nm.matrices()
    omegas, modes = nm.prediction()

    kicked = nm.simulate(v0=[0.0, 1.0])          # item (c): only the 2m mass moves
    together = nm.simulate(v0=[1.0, 1.0], duration=50.0)   # item (d)

    measured = {c: nm.peak_frequencies(kicked.t, kicked.q[:, i]).tolist()
                for i, c in enumerate(("x1", "x2"))}
    E = nm.mode_energies(kicked, M, omegas, modes)
    share = E / E.sum(axis=0)
    E_together = nm.mode_energies(together, M, omegas, modes)

    FIGURES.mkdir(exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.2), facecolor="white")
    (a, b), (c, d) = axes

    # (a) configuration space: modes are straight lines, the general motion is not.
    style(a, "(a) Configuration space: kicked start (c)")
    a.plot(kicked.q[:6000, 0], kicked.q[:6000, 1], color=INK2, lw=0.7, alpha=0.55,
           label="trajectory, t ≤ 60")
    s = 1.25
    for vec, color, name in ((modes[0], SLOW, "slow mode (1, 1)"),
                             (modes[1], FAST, "fast mode (2, −1)")):
        u = vec / np.linalg.norm(vec) * s
        a.plot([-u[0], u[0]], [-u[1], u[1]], color=color, lw=2.2, label=name)
        a.annotate(name, xy=(u[0], u[1]), xytext=(4, 2), textcoords="offset points",
                   color=INK, fontsize=9)
    a.set_xlabel("x₁ (mass m)")
    a.set_ylabel("x₂ (mass 2m)")
    a.set_aspect("equal")
    a.legend(loc="lower right", fontsize=8.5, frameon=False, labelcolor=INK)

    # (b) time series.
    style(b, "(b) Displacements after the kick (c)")
    n = int(40 / (kicked.t[1] - kicked.t[0]))
    b.plot(kicked.t[:n], kicked.q[:n, 0], color=X1, lw=1.8, label="x₁ (mass m)")
    b.plot(kicked.t[:n], kicked.q[:n, 1], color=X2, lw=1.8, label="x₂ (mass 2m)")
    b.set_xlabel("t  (units of √(m/k))")
    b.set_ylabel("displacement")
    b.set_ylim(-1.3, 1.65)
    b.legend(loc="upper left", fontsize=8.5, frameon=False, labelcolor=INK, ncol=2)

    # (c) spectrum with the predicted lines.
    style(c, "(c) Spectrum: peaks at the predicted ω")
    for i, (color, name) in enumerate(((X1, "x₁"), (X2, "x₂"))):
        w, amp = nm.spectrum(kicked.t, kicked.q[:, i])
        keep = w < 2.6
        c.semilogy(w[keep], amp[keep] / amp.max(), color=color, lw=1.6, label=name)
    for w0, name, side in zip(omegas, ("ω₁ = 1", "ω₂ = √(5/2) ≈ 1.581"),
                              ("right", "left")):
        c.axvline(w0, color=INK2, lw=1, ls="--")
        c.annotate(f"predicted {name}", xy=(w0, 1.4),
                   xytext=(-4 if side == "right" else 4, 0),
                   textcoords="offset points", color=INK, fontsize=8.5,
                   va="bottom", ha=side)
    c.set_ylim(1e-6, 8)
    c.set_xlabel("ω  (units of √(k/m))")
    c.set_ylabel("amplitude (relative)")
    c.legend(loc="lower right", fontsize=8.5, frameon=False, labelcolor=INK)

    # (d) energy per mode.
    style(d, "(d) Energy per mode stays fixed")
    d.plot(kicked.t, share[0], color=SLOW, lw=2, label="slow mode")
    d.plot(kicked.t, share[1], color=FAST, lw=2, label="fast mode")
    for y, name in ((2 / 3, "predicted 2/3"), (1 / 3, "predicted 1/3")):
        d.axhline(y, color=INK2, lw=1, ls=":")
        d.annotate(name, xy=(kicked.t[-1], y), xytext=(-4, 4),
                   textcoords="offset points", ha="right", color=INK, fontsize=8.5)
    d.set_ylim(0, 1)
    d.set_xlabel("t  (units of √(m/k))")
    d.set_ylabel("share of the total energy")
    d.legend(loc="center right", fontsize=8.5, frameon=False, labelcolor=INK)

    fig.tight_layout(h_pad=2.2, w_pad=2.0)
    fig.savefig(FIGURES / "normal_modes.png", dpi=150)

    results = {
        "predicted_omegas": omegas.tolist(),
        "measured_omegas": measured,
        "energy_share_mean": share.mean(axis=1).tolist(),
        "energy_share_max_deviation": np.abs(share - [[2 / 3], [1 / 3]]).max().item(),
        "total_energy_max_relative_error": float(np.abs(E.sum(axis=0) - 1.0).max()),
        "equal_start_fast_mode_energy_max": float(E_together[1].max()),
        "provenance": provenance(),
    }
    out = run_dir("normal-modes") / "results.json"
    out.write_text(json.dumps(results, indent=2) + "\n")

    print(f"{'':16}{'predicted':>12}{'from x1':>12}{'from x2':>12}")
    for i, name in enumerate(("ω slow", "ω fast")):
        print(f"{name:16}{omegas[i]:12.5f}{measured['x1'][i]:12.5f}{measured['x2'][i]:12.5f}")
    print(f"energy share    slow {share[0].mean():.5f} (2/3)   fast {share[1].mean():.5f} (1/3)")
    print(f"equal start: max energy in the fast mode = {E_together[1].max():.1e}")
    print(f"figure: {FIGURES / 'normal_modes.png'}\nresults: {out}")


if __name__ == "__main__":
    main()
