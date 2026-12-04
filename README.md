# Physics-Informed Neural Networks (PINNs)

Code for the PINN project in **02456 Deep Learning, DTU Compute, Fall 2026 (Group 101)**.

## Structure

| File | Contents |
|---|---|
| `src/ex1.ipynb` | Task 1: drafts of the analytical network derivatives |
| `src/ex2.ipynb` | Task 2: damped harmonic oscillator (data and FFN fit, hand-derived gradients and finite-difference check, training with different regularization, autograd comparison, hard enforcement) |
| `src/ex3.ipynb` | Task 3: PINN for the time-dependent Schrödinger equation (quantum harmonic oscillator) |
| `src/plotting_helpers/` | Standalone scripts: derivative cost benchmark (Task 1.2), FFN fit (Tasks 2.1–2.2), gradient check (Task 2.4) |
| `src/Figs/` | Figures used in the report |

## Setup

The project uses [uv](https://docs.astral.sh/uv/):

```bash
uv sync
uv run jupyter lab
```

## Usage

Run the notebooks in order (`ex1` → `ex2` → `ex3`), executing the cells from top to bottom.
The parameters for each task are set at the start of its cell block and can be changed,
but some must match earlier tasks, so change them together.

Training in Task 3 (100k iterations) takes about 30 min on a GPU.