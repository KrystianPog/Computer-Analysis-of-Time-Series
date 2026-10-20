# lista 7 zadanie 1 Kaszcz

import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.arima_process import ArmaProcess


def empirical_cov(X, h):
    n = np.size(X)
    x_bar = np.mean(X)

    return np.sum((X[:n-np.abs(h)] - x_bar) * (X[np.abs(h):] - x_bar)) / n


Phi_1 = np.empty(1000, dtype=float)
Phi_2 = np.empty(1000, dtype=float)
Sigma_2 = np.empty(1000, dtype=float)

phi_1 = 0.4
phi_2 = 0.2
X_0 = 0
sigma_2 = 4

for i in range(1000):
    ar_coef0 = np.array([1, -phi_1, -phi_2])
    ma_coef0 = np.array([1])
    X = ArmaProcess(ar_coef0, ma_coef0).generate_sample(nsample=1000, scale=2)

    gamma_0, gamma_1, gamma_2 = empirical_cov(X,0), empirical_cov(X,1), empirical_cov(X,2)

    Phi_1[i] = (gamma_0*gamma_1 - gamma_1*gamma_2) / (gamma_0**2 - gamma_1**2)
    Phi_2[i] = (gamma_0*gamma_2 - gamma_1**2) / (gamma_0**2 - gamma_1**2)
    Sigma_2[i] = gamma_0 - Phi_1[i]*gamma_1 - Phi_2[i]*gamma_2



plt.boxplot(Phi_1)
plt.hlines(phi_1, 0, 2)
plt.show()

plt.boxplot(Phi_2)
plt.hlines(phi_2, 0, 2)
plt.show()

plt.boxplot(Sigma_2)
plt.hlines(sigma_2, 0, 2)
plt.show()