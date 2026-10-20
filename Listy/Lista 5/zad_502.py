# lista 5 zadanie 2b Kaszcz

import numpy as np
import matplotlib.pyplot as plt

n = 10_001

theta = 0.5
sigma = np.sqrt(2)

Z = np.random.normal(0, sigma, n)
W = np.random.normal(0, 1, n - 1)

Y = Z[:n-1] + theta * Z[1:] + W

plt.plot(Y)
plt.show()


def empirical_cov(X, h):
    n = np.size(X)
    x_bar = np.mean(X)

    return np.sum((X[:n-np.abs(h)] - x_bar) * (X[np.abs(h):] - x_bar)) / n

H = np.arange(0, 21, 1)

Gamma_hat = np.empty(np.size(H), dtype=float)

for i,h in enumerate(H):
    Gamma_hat[i] = empirical_cov(Y, h)


plt.stem(H, Gamma_hat, linefmt="C0-", basefmt="C0--")

plt.xticks(H)
plt.show()