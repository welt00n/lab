# lab

A personal scientific computing lab. Each **study** takes one physical idea and turns it
into a question you can settle: predict the answer on paper, simulate it, and compare
the two. The `lab` package is the engine underneath; the studies are the point.

## How a study works

Every study folder answers the same five things, in this order:

1. **Question.** One concept, asked as something you can measure.
2. **Prediction.** Worked out on paper *before* running anything.
3. **Simulation.** `run.py` produces the figures.
4. **Comparison.** `check.py` asserts that the simulation matches the prediction.
5. **Lesson.** What the comparison taught, and where the idea shows up again.

Because every comparison is a test, `make check` re-verifies the whole lab: the
engine *and* the physics. A study whose simulation drifts from its theory fails.

The template is in [studies/TEMPLATE.md](studies/TEMPLATE.md).

## Studies

| Field | Study | Concept | Status |
|---|---|---|---|
| Mechanics | [04-normal-modes](studies/mechanics/04-normal-modes/) | Small oscillations: equilibrium, normal modes, energy per mode | checked |
| Mechanics | [chaos-coin-toss](studies/mechanics/chaos-coin-toss/) | Deterministic chaos in a coin drop (CPU and CUDA sweeps) | exploratory; deterministic regime checked |
| Statistical mechanics | [brownian-motion](studies/statmech/brownian-motion/) | Random walks and diffusion (Einstein 1905) | in progress; ⟨x²⟩ ∝ t checked |

More fields (electromagnetism, quantum mechanics, astrophysics, experimental physics)
get their folder under `studies/` with their first study.

## Layout

```
lab/
├── studies/            one folder per study, grouped by field
│   ├── TEMPLATE.md
│   ├── mechanics/
│   └── statmech/
├── courses/            each course: which studies serve it, plus its study guides
├── lab/                the engine (import lab)
│   ├── core/           states, Hamiltonians, integrators, quaternions, rigid-body JIT
│   ├── systems/        ready-made models: oscillators, pendulums, orbits, fields, rigid bodies
│   ├── analysis/       spectra, phase space, Poincaré sections, energy
│   ├── visualization/  plots, animations, 3D scenes, dashboards
│   ├── experiments/    the rigid-body drop sweeps (CPU, live, CUDA)
│   └── runs.py         where runs write ($LAB_DATA) and what they record
├── docs/               how the engine works: numerics, GPU, contact model
├── readings/           reading list (PDFs stay local)
├── tests/              engine tests
└── main.py             launcher for the drop experiments (python main.py coin)
```

**When code moves into `lab/`.** A function starts inside the study that needs it. It
moves into the engine when a second study needs it too. That keeps the engine small and
honest.

## Quick start

```bash
make install                              # .venv with lab (editable) and pytest
make check                                # engine tests + every study's check
make study S=mechanics/04-normal-modes    # run one study and write its figures
make help                                 # everything else
```

The same environment on any machine, including a cluster:

```bash
conda env create -f environment.yml && conda activate lab
```

## Computing

- **CPU:** NumPy, with Numba JIT for the hot loops.
- **GPU:** Numba CUDA. Tested on an RTX 5070 Laptop GPU; `make install-gpu` adds the pip
  CUDA toolkit on machines without a system one.
- **Cluster:** set `LAB_DATA` to scratch space. Every run writes to a dated folder under
  it (default `results/`, which git ignores) and records its git commit, device and
  library versions (`lab.runs.provenance()`), so any figure can be traced back to the
  code that made it. Job templates arrive with the first cluster run.

## Further reading

- [docs/README.md](docs/README.md): the engine's documentation.
- [courses/](courses/): course-by-course maps onto the studies.
- [readings/README.md](readings/README.md): the reading list.
- [CHANGELOG.md](CHANGELOG.md): what changed and when.
