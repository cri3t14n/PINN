import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 14})

rng = np.random.default_rng(42)


# Oscillator, data points (as in Task 2.1) and collocation points
m, mu, k = 1, 5, 500

delta = mu / (2 * m)
omega_0 = np.sqrt(k)
omega = np.sqrt(omega_0**2 - delta**2)
phi = np.arctan(-delta / omega)
A = 1 / (2 * np.cos(phi))


def x_exact(t):
    return np.exp(-delta * t) * (2 * A * np.cos(phi + omega * t))


epsilon = 1e-5
Nd = 10
Nc = 5
t_data = np.linspace(0, 0.5, Nd + 2)[1:-1]   # same 10 points as Task 2.1
x_data = x_exact(t_data)
t_colloc = np.linspace(0, 1, Nc)             # physics is enforced on the whole domain

lambda_phys = 1.0
lambda_IC = 1.0


# Randomly initialised network
M = 10
w = rng.normal(size=(M, 1))    # W1
b1 = rng.normal(size=(M, 1))
u = rng.normal(size=(M, 1))    # W2^T
b2 = 0.1


def hidden(t):
    z = np.tanh(w * t + b1)
    s = 1 - z**2
    q = 1 - 3 * z**2
    return z, s, q


def forward(t):
    z, s, _ = hidden(t)
    x_hat = np.sum(u * z) + b2                 # u^T z + b2
    x_dot = np.sum(u * w * s)                  # u^T (w * s)
    x_ddot = -2 * np.sum(u * w**2 * z * s)     # -2 u^T (w^2 * z * s)
    return x_hat, x_dot, x_ddot



# Table 1: derivatives of (x_hat, x_dot, x_ddot) with respect to w
def derivatives_w(t):
    z, s, q = hidden(t)
    return (t * u * s,
            u * s * (1 - 2 * t * w * z),
            -2 * u * (2 * w * z * s + t * w**2 * s * q))


# Loss and its analytical gradient
def loss():
    L_data = 0
    for ti, xi in zip(t_data, x_data):
        x_hat, _, _ = forward(ti)
        L_data += (x_hat - xi)**2 / Nd

    L_phys = 0
    for tj in t_colloc:
        x_hat, x_dot, x_ddot = forward(tj)
        r = x_ddot + mu / m * x_dot + k / m * x_hat
        L_phys += r**2 / Nc

    x0, x_dot0, _ = forward(0)
    L_IC = (x0 - 1)**2 + x_dot0**2

    return L_data + lambda_phys * L_phys + lambda_IC * L_IC


def analytical_gradient():
    grad = np.zeros_like(w)

    # Data loss: 2/Nd * sum (x_hat - x_i) * dx_hat
    for ti, xi in zip(t_data, x_data):
        x_hat, _, _ = forward(ti)
        dx, _, _ = derivatives_w(ti)
        grad += 2 / Nd * (x_hat - xi) * dx

    # Physics loss: 2*lambda_phys/Nc * sum r * dr
    for tj in t_colloc:
        x_hat, x_dot, x_ddot = forward(tj)
        dx, dx_dot, dx_ddot = derivatives_w(tj)
        r = x_ddot + mu / m * x_dot + k / m * x_hat
        dr = dx_ddot + mu / m * dx_dot + k / m * dx
        grad += 2 * lambda_phys / Nc * r * dr

    # Initial condition loss: 2*lambda_IC * [(x_hat(0) - 1) * dx_hat(0) + x_dot(0) * dx_dot(0)]
    x0, x_dot0, _ = forward(0)
    dx0, dx_dot0, _ = derivatives_w(0)
    grad += 2 * lambda_IC * ((x0 - 1) * dx0 + x_dot0 * dx_dot0)

    return grad


# Finite differences, eq. (8)
def numerical_gradient(eps):
    # w is changed in place, so loss() sees the perturbed value
    grad = np.zeros_like(w)
    for i in range(M):
        original = w[i, 0]

        w[i, 0] = original + eps
        L_plus = loss()

        w[i, 0] = original - eps
        L_minus = loss()

        w[i, 0] = original
        grad[i, 0] = (L_plus - L_minus) / (2 * eps)
    return grad


def relative_error(a, b):
    return np.linalg.norm(a - b) / max(np.linalg.norm(a), np.linalg.norm(b))


# Task 2.4: compare the two

grad_analytical = analytical_gradient()
grad_numerical = numerical_gradient(epsilon)

print("dL/dw     analytical       numerical")
for a, n in zip(grad_analytical.flatten(), grad_numerical.flatten()):
    print(f"      {a:14.6f}  {n:14.6f}")
print(f"\nRelative error (w):  {relative_error(grad_analytical, grad_numerical):.1e}")



# Relative error for different eps (extra, not asked)

epsilons = np.logspace(-12, -1, 23)
errors = [relative_error(grad_analytical, numerical_gradient(eps)) for eps in epsilons]

plt.figure(figsize=(8, 5))
plt.loglog(epsilons, errors, "o-")
plt.axvline(1e-5, color="gray", linestyle="--", label=r"$\epsilon = 10^{-5}$")
plt.xlabel(r"$\epsilon$")
plt.ylabel("Relative error")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("ex2_4.png", dpi=150)
plt.show()
