# lista 4 zadanie 4 Kaszcz

import numpy as np
import matplotlib.pyplot as plt

def empirical_cov(X, h):
    n = np.size(X)
    x_bar = np.mean(X)

    return np.sum((X[:n-np.abs(h)] - x_bar) * (X[np.abs(h):] - x_bar)) / n

n = 10_000
Z = np.random.normal(0,1,n)

theta = 0.5
X = Z[:n-1] + theta * Z[1:]
H = np.arange(-10, 11, 1)

Gamma_hat = np.empty(np.size(H), dtype=float)
for i,h in enumerate(H):
    Gamma_hat[i] = empirical_cov(X,h)

Gamma0_hat = empirical_cov(X,0)

Rho_hat = Gamma_hat / Gamma0_hat

Rho = np.zeros(np.size(H))
Rho[9] = theta / (1 + theta**2)
Rho[10] = 1
Rho[11] = theta / (1 + theta**2)

plt.plot(H, Rho_hat, label=r"$\hat{\rho}$", color="C1")
plt.stem(H, Rho, label=r"$\gamma$")
plt.legend()
plt.show()