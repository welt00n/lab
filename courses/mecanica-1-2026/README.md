# Mecânica I (2026, second semester)

Analytical mechanics: the Lagrangian side (first exam, Lists 1–3) and the Hamiltonian
side (second exam, List 4). Books: Lemos, *Analytical Mechanics*; Landau and Lifshitz,
*Mechanics*.

The course is grouped here by the **move you make** in a problem, not by chapter. The
Hamiltonian half continues the Lagrangian half, and the rigid body reuses the same moves
once its kinematics is in place.

## Study guides

Standalone HTML pages in Portuguese, the language the course is taught in. Open them in
a browser straight from this folder; the formulas load MathJax from a CDN, so they need
an internet connection.

| Guide | What it covers |
|---|---|
| [guides/guia-substitutiva.html](guides/guia-substitutiva.html) | The whole semester by method (the moves below): every item of both exams solved, a study plan, and a one-page summary |
| [guides/guia-lista04.html](guides/guia-lista04.html) | List 4 exercise by exercise (canonical transformations, Hamilton–Jacobi), plus the second exam's review |
| [guides/resolucao-lista04.html](guides/resolucao-lista04.html) | List 4 answers only, for checking |

| # | Move | What you do | Study |
|---|---|---|---|
| 1 | Set up L and H | T, V, L; p = ∂L/∂q̇; H = pq̇ − L; Hamilton's equations; check against Newton | planned: `mechanics/01-hamilton` |
| 2 | Symmetry and conservation | Cyclic coordinates, energy function h, when H = E, {F, H} = 0, gauge | planned: `mechanics/02-conservation` (charged particle: p_φ vs L_z) |
| 3 | Reduce to 1D | Eliminate conserved momenta in the energy: effective potential | planned: `mechanics/03-effective-potential` (central force with γ/2r²) |
| 4 | Equilibrium and stability | V′ = 0, V″ > 0, ω² = V″/m; normal modes; linearization | [`mechanics/04-normal-modes`](../../studies/mechanics/04-normal-modes/) |
| 5 | Phase space | Poisson brackets, canonical transformations, action-angle, Hamilton–Jacobi | planned: `mechanics/05-phase-space` |
| R | Rotations | Euler angles, ω in the body frame, Euler's equations, heavy top | planned: `mechanics/R-rotations` (intermediate-axis instability) |

Related: [`mechanics/chaos-coin-toss`](../../studies/mechanics/chaos-coin-toss/) (rigid-body
contact and chaos).

## Lists

| List | Topic | Moves |
|---|---|---|
| 1 | Lagrangian mechanics, generalized potentials, Euler's theorem (2T = Σ q̇ ∂L/∂q̇) | 1, 2, 3 |
| 2 | Rigid body: Euler angles, Euler's equations, symmetric top | R, 2, 3, 4 |
| 3 | Small oscillations | 4 |
| 4 | Canonical transformations, Hamilton–Jacobi | 5 |
