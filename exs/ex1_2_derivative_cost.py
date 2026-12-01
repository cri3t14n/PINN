import time
import numpy as np
import matplotlib.pyplot as plt

M = 64
N = 1000
DIMS = [2**k for k in range(16)]
REPEATS = 10
MAX_MEMORY_GB = 1.0

rng = np.random.default_rng(0)


def make_params(d):
    W1 = rng.standard_normal((M, d)) / np.sqrt(d)
    b1 = rng.standard_normal(M)
    W2 = rng.standard_normal((1, M)) / np.sqrt(M)
    b2 = rng.standard_normal()
    return W1, b1, W2, b2


def forward(x, W1, b1, W2, b2):
    z = np.tanh(x @ W1.T + b1)                  # (N, M)
    return z @ W2.T + b2                        # (N, 1)

def first_derivative(x, W1, b1, W2, b2):
    z = np.tanh(x @ W1.T + b1)                  # (N, M)
    return ((1 - z**2) * W2) @ W1               # W2 diag(1 - z^2) W1    -> (N, d)

def second_derivative(x, W1, b1, W2, b2):
    z = np.tanh(x @ W1.T + b1)                  # (N, M)
    s = W2 * z * (1 - z**2)                     # W2^T * z * (1 - z^2)   -> (N, M)
    return -2 * W1.T @ (s[:, :, None] * W1)     # -2 W1^T diag(s) W1     -> (N, d, d)


def measure(fn, *args):
    fn(*args)                                   # warm-up run
    times = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        fn(*args)
        times.append(time.perf_counter() - t0)
    return 1000 * np.median(times)



t_forward, t_first, t_second = [], [], []

for d in DIMS:
    params = make_params(d)
    x = rng.standard_normal((N, d))

    t_forward.append(measure(forward, x, *params))
    t_first.append(measure(first_derivative, x, *params))

    hessian_gb = N * d * d * 8 / 1e9            # size of (N, d, d) in GB
    if hessian_gb <= MAX_MEMORY_GB:
        t_second.append(measure(second_derivative, x, *params))
        second = f"{t_second[-1]:9.3f} ms   (2nd / 1st = {t_second[-1] / t_first[-1]:.1f})"
    else:
        t_second.append(np.nan)                 # too big to compute
        second = f"skipped (would need {hessian_gb:,.0f} GB)"

    print(f"d = {d:6d}   forward {t_forward[-1]:9.3f} ms   "
          f"1st {t_first[-1]:9.3f} ms   2nd {second}")


#----- Plot
plt.figure(figsize=(7, 5))
plt.loglog(DIMS, t_forward, "o-", label="forward pass  y")
plt.loglog(DIMS, t_first, "o-", label="1st derivative  dy/dx")
plt.loglog(DIMS, t_second, "o-", label="2nd derivative  d²y/dx²")
plt.xscale("log", base=2)
plt.xlabel("input dimension d")
plt.ylabel("time [ms]")
plt.title(f"Closed-form derivatives (N={N} points, M={M} neurons)")
plt.grid(alpha=0.3, which="both")
plt.legend()
plt.tight_layout()
plt.savefig("ex1_2_derivative_cost.png", dpi=150)
plt.show()
