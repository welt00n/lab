# Study template

Copy this layout into `studies/<field>/<study>/`:

```
<study>/
├── README.md     question, prediction, simulation, comparison, lesson, references
├── run.py        produces the figures (python run.py, or make study S=<field>/<study>)
├── check.py      the comparison, as pytest tests (run by make check)
└── figures/      the figures the README shows (small PNG or SVG; commit them)
```

Code that both `run.py` and `check.py` need goes in a module named after the study
(for example `normal_modes.py`), imported after adding the study folder to `sys.path`.
A unique name matters: pytest loads every study's `check.py` in one session.

Raw data and videos never go in the study folder: `run.py` writes them under
`lab.runs.run_dir(...)`, which lands in `$LAB_DATA` (default `results/`, ignored by git).

## README.md

```markdown
# <Title>

**Field:** <field> · **Concept:** <one line> · **Status:** <checked | in progress | exploratory>

## Question
One concept, asked as something measurable.

## Prediction
Worked out on paper before running anything. Put the derivation inside
<details> so a reader can try it first.

## Simulation
What run.py integrates, with which parameters and which method, and why that method.

## Comparison
What check.py asserts, with the tolerances and why they are what they are.
The figure that shows the agreement (or the disagreement).

## Lesson
What the comparison taught. Where the same idea shows up again.

## References
Book sections (author, section, page) and related studies.
```

## run.py

```python
"""<Title>: <one-line description>.  Run: python run.py"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIGURES = Path(__file__).parent / "figures"


def main():
    FIGURES.mkdir(exist_ok=True)
    ...  # simulate, then plot
    fig.savefig(FIGURES / "<name>.png", dpi=150)


if __name__ == "__main__":
    main()
```

## check.py

```python
"""Checks for <study>: the simulation must match the prediction."""


def test_<what_is_predicted>():
    ...  # simulate (small and fast), compare to the formula, assert within a stated tolerance
```

Keep checks fast (a few seconds): they run on every `make check`.
