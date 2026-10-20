# lista 4 zadanie 5 Kaszcz

import numpy as np
import matplotlib.pyplot as plt


def empirical_cov(X, h):
    n = np.size(X)
    x_bar = np.mean(X)

    return np.sum((X[:n-np.abs(h)] - x_bar) * (X[np.abs(h):] - x_bar)) / n

def quadrant_cov(X, h):
    n = np.size(X)
    sum = 0

    for j in range(n-h-2):
        for i in range(j, n-h-1):
            sum += np.sign((X[i] - X[j]) * (X[i+h] - X[j+h]))

    return np.sin((np.pi * sum) / ((n - h) * (n - h - 1)))

n = 1_001
theta = 0.5
a = 15
p  = 0.02

Z = np.random.normal(0, 1, n)
X = Z[:n-1] + theta * Z[1:]

H = np.arange(0, 11, 1)

Gamma_hat = np.empty(np.size(H), dtype=float)
Rho_quadrant = np.empty(np.size(H), dtype=float)
for i,h in enumerate(H):
    Gamma_hat[i] = empirical_cov(X,h)
    Rho_quadrant[i] = quadrant_cov(X,h)

Gamma0_hat = empirical_cov(X,0)
quadrant0_hat = quadrant_cov(X,0)

Rho_hat = Gamma_hat / Gamma0_hat

Rho = np.zeros(np.size(H))
Rho[0] = 1
Rho[1] = theta / (1 + theta**2)

plt.stem(H, Rho, label=r"$\rho$", linefmt="C0-", basefmt="C0-")
plt.stem(H, Rho_hat, label=r"estymator klasyczny $\hat{\rho}$", linefmt="C1--", basefmt="C1--")
plt.stem(H, Rho_quadrant, label=r"estymator odporny $\hat{\rho}$", linefmt="C2-.", basefmt="C2-.")

plt.title(r"$X_t = Z_t + \theta \, Z_{t-1}$")
plt.xticks(H)
plt.legend()
plt.show()

ksi = np.random.choice([-a, 0, a], n-1, p=[p/2, 1-p, p/2])
X = Z[:n-1] + theta * Z[1:] + ksi

Gamma_hat = np.empty(np.size(H), dtype=float)
Rho_quadrant = np.empty(np.size(H), dtype=float)
for i,h in enumerate(H):
    Gamma_hat[i] = empirical_cov(X,h)
    Rho_quadrant[i] = quadrant_cov(X,h)

Gamma0_hat = empirical_cov(X,0)
quadrant0_hat = quadrant_cov(X,0)

Rho_hat = Gamma_hat / Gamma0_hat

Rho = np.zeros(np.size(H))
Rho[0] = 1
Rho[1] = theta / (1 + theta**2)

plt.stem(H, Rho, label=r"$\rho$", linefmt="C0-", basefmt="C0-")
plt.stem(H, Rho_hat, label=r"estymator klasyczny $\hat{\rho}$", linefmt="C1--", basefmt="C1--")
plt.stem(H, Rho_quadrant, label=r"estymator odporny $\hat{\rho}$", linefmt="C2-.", basefmt="C2-.")

plt.title(r"$X_t = Z_t + \theta \, Z_{t-1} + \xi_t$")
plt.xticks(H)
plt.legend()
plt.show()