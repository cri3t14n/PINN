# Physics-Informed Neural Networks (PINNs)

This repository contains the code appendecies of the project for Physics-informed neural networks, for the course **02456 Deep Learning, DTU Compute, Fall 2026 — Group 101**.


## Repository Structure

- `exs/ex2.ipynb` — PINN for the damped harmonic oscillator, including:
    - Data generation for the damped harmonic oscillator function and a simple FFN fit
    - Implentation of hand-derived parameter gradients and their verification of numerical finite differences.
    - Training of the PINN network with hand-derived gradients on different regularization configurations
    - Training of the PINN network using Autograd, with comparisons to the hand-derivied network
    - Training of the PINN network with Hard-enforcement.
- `exs/ex3.ipynb` — Implementation of a PINN network for the time-dependent Schrödinger equation of a quantum harmonic oscillator.
- `exs/*.py` — Drafted Python implementations.
- `exs/ex1.ipynb` — Drafts for analytical network derivatives.
- `exs/Figs/` — Generated figures, used in the report.

## Dependencies

```bash
pip install -r requirements.txt
```

## Usage

Open and execute the Jupyter notebooks in descending and chronological cell order. The notebooks contain all the network implementations, training loops, numerical experiments and visualizations. The parameters used in each task are outlined clearly in the begining of each cell sequence. Feel free to change the parameters to your liking. (Be aware that some parameters must match preceeding tasks, please do not decouple the choice of those)