import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

x = np.array([1, 2, 3, 4], dtype=float)
y = np.array([3, 4, 6, 7], dtype=float)
w0 = w1 = 0.0
alpha = 0.01

plt.scatter(x, y, label="Actual data", color="black")
for i in range(3):
    y_pred = w0 + w1 * x
    error = y_pred - y
    dw0 = 2 * np.mean(error)
    dw1 = 2 * np.mean(error * x)
    w0 -= alpha * dw0
    w1 -= alpha * dw1
    mse = np.mean((w0 + w1 * x - y) ** 2)
    print(f"Iteration {i+1}: w0={w0:.7f}, w1={w1:.7f}, MSE={mse:.7f}")
    plt.plot(x, w0 + w1 * x, label=f"Iteration {i+1}")

plt.xlabel("x")
plt.ylabel("y")
plt.title("Linear Regression using Gradient Descent")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(Path(__file__).with_name("regression_plot.png"), dpi=150)
plt.show()
