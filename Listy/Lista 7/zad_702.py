# lista 7 zadanie 2 Kaszcz


import numpy as np
import matplotlib.pyplot as plt


def phi_MNW(X):
    n = np.size(X)
    return np.sum(X[1:]*X[:n-1]) / np.sum(X[:n-1]**2)

def phi_YW(X):
    n = np.size(X)
    x_bar = np.mean(X)
    return np.sum((X[1:] - x_bar) * (X[:n-1] - x_bar)) / np.sum((X - x_bar)**2)


n = 1_000
phi = 0.2
X_0 = 0
sigma_2 = 0.4
M = 1_000

phi_1 = np.empty(1000, dtype=float)
phi_2 = np.empty(1000, dtype=float)


for i in range(M):
    Z = np.random.normal(0, np.sqrt(sigma_2), n)

    X = np.empty(n, dtype=float)
    X[0] = phi*X_0 + Z[0]

    for j in range(1,n):
        X[j] = phi*X[j-1] + Z[j]

    phi_1[i] = phi_MNW(X)
    phi_2[i] = phi_YW(X)

plt.boxplot([phi_1, phi_2], labels=["MNW", "YW"])
plt.hlines(phi, xmin = 0, xmax = 3, color="C3", label=r"$\phi = 0.2$")

plt.legend()
plt.show()