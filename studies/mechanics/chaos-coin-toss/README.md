# Coin toss: randomness or deterministic chaos?

**Field:** mechanics · **Concept:** sensitivity to initial conditions in a rigid-body drop ·
**Status:** exploratory; the deterministic regime is checked

## Question

A dropped coin obeys deterministic equations. So why does the outcome look random? At
what drop height does "which face lands up" stop being predictable from the initial tilt?

## Prediction

- **Low drops:** the coin hits the floor before it can turn over. The outcome is the
  face that started on top: heads for tilts below π/2, tails above. The boundary between
  the two is a single line at θ = π/2.
- **Higher drops:** each bounce converts fall energy into rotation. Small changes in the
  tilt change where the coin first touches, which changes the spin it picks up. The
  heads/tails boundary should fold into ever finer structure as the height grows.

## Simulation

The drops run in three implementations of the same physics: Python objects, a Numba JIT
batch stepper, and a CUDA kernel with one thread per drop. Rigid-body rotation uses
quaternions; the floor applies a normal impulse with restitution, Coulomb friction and
rolling resistance.

```bash
python main.py coin                  # CPU sweep over height × tilt, saves an outcome map
python main.py coin --gpu            # the same sweep on the GPU
python main.py coin --live           # live 3D dashboard
```

[coin_toss.ipynb](coin_toss.ipynb) walks through single tosses, the outcome map,
P(heads) against height, and the energy lost per bounce.

## Comparison

[check.py](check.py) checks the deterministic regime: from 5 cm, with no spin, the coin
must land on the face it started on, for tilts on both sides of the boundary and for a
coin lying exactly flat.

The flat case once failed. A flat face has many points at the same height, and the
contact code picked one of them by floating-point noise. The floor impulse then hit
off-centre and flipped a tails-up coin to heads. The contact is now the centroid of
every point tied for lowest, which is where the distributed force acts.

## Lesson

To write once the outcome maps are read: where does the boundary first stop being a
single line, and how does that height depend on restitution?

## References

- [docs/chaos.md](../../../docs/chaos.md): chaos, Lyapunov exponents, fractal basins.
- [docs/drop_experiment.md](../../../docs/drop_experiment.md): the sweep's design.
- [docs/contact_model.md](../../../docs/contact_model.md): the floor constraint.
- Lemos 4.8 (p. 131), Euler's equations and free rotation.
