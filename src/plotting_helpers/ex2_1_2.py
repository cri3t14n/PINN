import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

torch.manual_seed(672345)
plt.rcParams.update({"font.size": 14})

m, mu, k = 1, 5, 500

delta = mu / (2 * m)
omega_0 = np.sqrt(k)
omega = np.sqrt(omega_0**2 - delta**2)
phi = np.arctan(-delta / omega)
A = 1 / (2 * np.cos(phi))


def x_exact(t):
    return np.exp(-delta * t) * (2 * A * np.cos(phi + omega * t))


n = 10
t_data = np.linspace(0, 0.5, n + 2)[1:-1]   # 10 points in (0, 0.5)
x_data = x_exact(t_data)


#------> Task 2.2: fit a 1-hidden-layer tanh network to the 10 points (MSE loss)
hidden_units = 32
model = nn.Sequential(
    nn.Linear(1, hidden_units),
    nn.Tanh(),
    nn.Linear(hidden_units, 1),
)

t_train = torch.tensor(t_data, dtype=torch.float32).reshape(-1, 1)
x_train = torch.tensor(x_data, dtype=torch.float32).reshape(-1, 1)

optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
criterion = nn.MSELoss()

for epoch in range(3000):
    optimizer.zero_grad()
    loss = criterion(model(t_train), x_train)
    loss.backward()
    optimizer.step()

print(f"Final training loss: {loss.item():.2e}")   # should be close to 0

# Predict on (0, 1)
t_plot = np.linspace(0, 1, 500)
with torch.no_grad():
    x_pred = model(torch.tensor(t_plot, dtype=torch.float32).reshape(-1, 1)).numpy().flatten()


plt.figure(figsize=(8, 3.5))
plt.axvspan(0.5, 1, color="gray", alpha=0.15, label="No training data")
plt.plot(t_plot, x_exact(t_plot), color="black", linestyle="--", label="Exact solution")
plt.scatter(t_data, x_data, color="red", zorder=3, label="Training data (Task 2.1)")
plt.plot(t_plot, x_pred, label="Network prediction (Task 2.2)")
plt.xlabel("Time t")
plt.ylabel("x(t)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("ex2_1_2.png", dpi=150)
plt.show()
