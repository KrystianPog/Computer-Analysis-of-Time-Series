# lista 4 zadanie 3 Kaszcz

import numpy as np
import matplotlib.pyplot as plt


def empirical_cov(X, h):
    n = np.size(X)
    x_bar = np.mean(X)

    return np.sum((X[:n-np.abs(h)] - x_bar) * (X[np.abs(h):] - x_bar)) / n


X = np.random.normal(0, np.sqrt(2), 10_000)
H = np.arange(-20, 21, 1)

Gamma_hat = np.empty(np.size(H), dtype=float)
for i,h in enumerate(H):
    Gamma_hat[i] = empirical_cov(X,h)

Gamma = np.zeros(np.size(H))
Gamma[20] = 2

plt.stem(H, Gamma, label=r"$\gamma$")
plt.plot(H, Gamma_hat, label=r"$\hat{\gamma}$", color="C1")
plt.legend()
plt.show()

MSE = []

for n in [1_000, 10_000, 100_000]:
    Error = np.zeros(100, dtype=float)

    for i in range(100):
        X = np.random.normal(0, np.sqrt(2), n)

        Gamma_hat = np.empty(np.size(H), dtype=float)
        for i,h in enumerate(H):
            Gamma_hat[i] = empirical_cov(X,h)

        Error[i] = np.mean((Gamma - Gamma_hat)**2)

    MSE.append(np.mean(Error))

print(f'MSE dla n = 1_000: {MSE[0]}')
print(f'MSE dla n = 10_000: {MSE[1]}')
print(f'MSE dla n = 100_000: {MSE[2]}')