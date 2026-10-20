# lista 6 zadanie 2 Kaszcz

import numpy as np
import matplotlib.pyplot as plt


def empirical_cov(X, h):
    n = np.size(X)
    x_bar = np.mean(X)

    return np.sum((X[:n-np.abs(h)] - x_bar) * (X[np.abs(h):] - x_bar)) / n

n = 1_000
phi = 0.2
X_0 = 0
sigma_2 = 0.4
M = 1_000

H = np.arange(0, 11, 1)
Gamma_hat = np.empty(np.size(H), dtype=float)
Rho = np.empty((M, np.size(H)), dtype=float)

for i in range(M):
    Z = np.random.normal(0, np.sqrt(sigma_2), n)

    X = np.empty(n, dtype=float)
    X[0] = phi*X_0 + Z[0]

    for j in range(1,n):
        X[j] = phi*X[j-1] + Z[j]

    for j,h in enumerate(H):
        Gamma_hat[j] = empirical_cov(X, h)

    Rho[i,:] = Gamma_hat / Gamma_hat[0]

plt.plot(H, np.quantile(Rho, q = 0.05 / 2, axis=0), color='C0', label='przedział ufności')
plt.plot(H, np.quantile(Rho, q = 1 - 0.05 / 2, axis=0), color='C0')

Z = np.random.normal(0, np.sqrt(sigma_2), n)

X = np.empty(n, dtype=float)
X[0] = phi*X_0 + Z[0]

for j in range(1,n):
    X[j] = phi*X[j-1] + Z[j]

for j,h in enumerate(H):
    Gamma_hat[j] = empirical_cov(X, h)

plt.scatter(H, Gamma_hat / Gamma_hat[0], color='C1', label=r'estymator $\hat{\rho}$')
plt.legend()
plt.show()


phi = 0.5

plt.plot(H, np.quantile(Rho, q = 0.05 / 2, axis=0), color='C0', label=r'przedział ufności dla $\phi = 0.2$')
plt.plot(H, np.quantile(Rho, q = 1 - 0.05 / 2, axis=0), color='C0')

for i in range(M):
    Z = np.random.normal(0, np.sqrt(sigma_2), n)

    X = np.empty(n, dtype=float)
    X[0] = phi*X_0 + Z[0]

    for j in range(1,n):
        X[j] = phi*X[j-1] + Z[j]

    for j,h in enumerate(H):
        Gamma_hat[j] = empirical_cov(X, h)

    Rho[i,:] = Gamma_hat / Gamma_hat[0]

plt.plot(H, np.quantile(Rho, q = 0.05 / 2, axis=0), color='C1', label=r'przedział ufności dla $\phi = 0.5$')
plt.plot(H, np.quantile(Rho, q = 1 - 0.05 / 2, axis=0), color='C1')

plt.legend()
plt.show()