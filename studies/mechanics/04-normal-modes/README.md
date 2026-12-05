# Normal modes: two masses, three springs

**Field:** mechanics · **Concept:** small oscillations, normal modes, energy per mode ·
**Status:** checked

```
wall ─ k ─ [ m ] ─ k ─ [ 2m ] ─ 2k ─ wall
```

Mecânica I 2026, first exam, question 6 (List 3, exercise 2, is the same kind).

## Question

Two masses that pull on each other through a spring move in a complicated way. Is
there a way to see that motion as a sum of simple oscillations, and how much of the
energy goes into each?

- What are the frequencies at which the system can oscillate as a whole?
- What does each of those motions (mode) look like?
- Start with both masses at rest in place and kick the heavier one with speed *a*. How
  is the energy shared between the modes, and does the share change in time?
- Which starting velocities excite the slow mode alone?

## Prediction

Try it on paper first: write T and V, read off the matrices M and K, and solve
det(K − ω²M) = 0.

<details>
<summary>The derivation</summary>

With displacements x₁ (mass m) and x₂ (mass 2m):

- T = ½ m ẋ₁² + ½ (2m) ẋ₂², so **M = diag(m, 2m)**.
- V = ½ k x₁² + ½ k (x₂ − x₁)² + ½ (2k) x₂², so **K = [[2k, −k], [−k, 3k]]**:
  the diagonal adds the springs touching each mass; off the diagonal goes minus the
  spring between them.

Trying x = a cos(ωt) in M ẍ = −K x gives (K − ω²M) a = 0. With λ = mω²/k:

(2 − λ)(3 − 2λ) − 1 = 2λ² − 7λ + 5 = 0, so λ = 1 or 5/2.

| Mode | ω | Shape a | What it looks like |
|---|---|---|---|
| slow | √(k/m) | (1, 1) | the masses move together; the middle spring never stretches |
| fast | √(5k/2m) | (2, −1) | they move against each other, m with twice the amplitude; the centre of mass m·2 + 2m·(−1) = 0 stays put |

The modes are orthogonal **through M**: (1, 1) · M · (2, −1) = 2m − 2m = 0. Their plain
dot product is 1, so in the (x₁, x₂) plane they are not perpendicular.

**Kick (x = 0, ẋ = (0, a)).** Write x(t) = A₁(1, 1) sin ω₁t + A₂(2, −1) sin ω₂t. The
velocities at t = 0 give A₁ω₁ = 2a/3 and A₂ω₂ = −a/3. The energy of mode n is
½ ω_n² A_n² (aᵀMa)_n, with aᵀMa = 3m and 6m:

E_slow = ⅔ m a², E_fast = ⅓ m a², sum m a² = ½ (2m) a².

The modes do not exchange energy, so the shares stay at **2/3 and 1/3 forever**.

**Slow mode alone.** The start must be proportional to (1, 1): ẋ₁(0) = ẋ₂(0).
</details>

## Simulation

[normal_modes.py](normal_modes.py) builds the system with the engine's
`lab.systems.oscillators.coupled(m₁ = m, m₂ = 2m, k₁ = k, k₂ = 2k, k_c = k)` and integrates
Hamilton's equations with leapfrog (dt = 0.01, 400 time units, m = k = 1).
[run.py](run.py) measures:

- the spectrum of x₁(t) and x₂(t) (Hann window, peaks refined by parabolic
  interpolation);
- the energy in each mode, by projecting the state onto each mode through M:
  ξ = aᵀMx / aᵀMa, then E = ½ aᵀMa (ξ̇² + ω² ξ²).

![Configuration space, displacements, spectrum, and energy per mode](figures/normal_modes.png)

## Comparison

| Quantity | Predicted | Measured |
|---|---|---|
| ω slow | 1 | 0.99976 (from x₁ and from x₂) |
| ω fast | √2.5 = 1.58114 | 1.58091 |
| energy share, slow mode | 2/3 | 0.66666 |
| energy share, fast mode | 1/3 | 0.33334 |
| fast-mode energy, equal start ẋ₁ = ẋ₂ | 0 | 0 (exactly) |

[check.py](check.py) asserts each row: frequencies within 0.2%, energy shares within
10⁻³ at every instant, and the hand result equal to `numpy.linalg.eig` of M⁻¹K.

**Where the small differences come from.** A record of 400 time units resolves frequency
in bins of 2π/400 ≈ 0.016; interpolation locates a peak to about 1.5% of a bin, which is
the 2 × 10⁻⁴ above. Leapfrog's own frequency shift, (ω dt)²/24 ≈ 10⁻⁵, is smaller. The
energy shares wobble by about (ω dt)², because leapfrog conserves a slightly shifted
energy rather than the exact one. And for a linear system leapfrog keeps the modes
exactly uncoupled, so a pure slow-mode start never leaks into the fast mode.

## Lesson

- **A normal mode is a straight line in configuration space** (panel a). Any other
  motion is a sum of two such lines oscillating at different rates. Because
  ω_fast/ω_slow = √2.5 is irrational, the trajectory never closes: it fills the
  parallelogram whose sides are the two mode directions.
- **Orthogonal is not perpendicular.** The modes are orthogonal in the inner product
  that M defines, not in the picture. With equal masses they would also look
  perpendicular.
- **Energy per mode is conserved separately** (panel d). Each mode is its own harmonic
  oscillator, which is why the mode decomposition turns one coupled problem into two
  uncoupled ones.
- **A mode shows up in a coordinate in proportion to its shape** (panel c): the fast
  peak is smaller in x₂ because the fast mode moves x₂ half as much as x₁.
- The same recipe (M, K, det(K − ω²M) = 0, one row for the shape) solves every problem
  in List 3, and the 1D version, ω² = V″/m, gives the radial frequency of a circular
  orbit and the nutation of a top.

## References

- Lemos, *Analytical Mechanics*: 5.4 Small oscillations, general case (p. 163);
  5.5 Normal modes of vibration (p. 165); 5.6 Normal coordinates (p. 170).
- Landau and Lifshitz, *Mechanics*: §23, oscillations of systems with more than one
  degree of freedom.
- Related: List 3, exercises 1, 2 and 4; first exam, question 5 (coupled pendulums: the
  same mode shapes, with every ω² shifted by g/l).
