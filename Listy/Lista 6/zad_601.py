# lista 6 zadanie 1 Kaszcz

import numpy as np
import matplotlib.pyplot as plt


n = 10_000
phi = 0.2
X_0 = 0
sigma_2 = 0.4

Z = np.random.normal(0, np.sqrt(sigma_2), n)

X = np.empty(n, dtype=float)
X[0] = phi*X_0 + Z[0]

for i in range(1,n):
    X[i] = phi*X[i-1] + Z[i]


def empirical_cov(X, h):
    n = np.size(X)
    x_bar = np.mean(X)

    return np.sum((X[:n-np.abs(h)] - x_bar) * (X[np.abs(h):] - x_bar)) / n

H = np.arange(0, 21, 1)

Gamma_hat = np.empty(np.size(H), dtype=float)
Gamma = np.empty(np.size(H), dtype=float)

for i,h in enumerate(H):
    Gamma_hat[i] = empirical_cov(X, h)
    Gamma[i] = phi**np.abs(h) * sigma_2 * (1 / (1 - phi**2))

plt.stem(H, Gamma, label=r"$\gamma$", linefmt="C0-", basefmt="C0-")
plt.stem(H, Gamma_hat, label=r"estymator $\hat{\gamma}$", linefmt="C1--", basefmt="C1--")

plt.title(r"$X_t = \phi X_{t-1} + Z_t$")
plt.xticks(H)
plt.legend()
plt.show()