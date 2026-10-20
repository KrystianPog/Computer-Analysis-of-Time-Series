# lista 7 zadanie 4 Kaszcz

import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.arima_process import ArmaProcess


def empirical_cov(X, h):
    n = np.size(X)
    x_bar = np.mean(X)

    return np.sum((X[:n-np.abs(h)] - x_bar) * (X[np.abs(h):] - x_bar)) / n


Gamma = np.empty(20, dtype=float)


phi_1 = 0.4
phi_2 = 0.2
X_0 = 0
sigma_2 = 4

Gamma_hat = np.empty(20, dtype=float)

ar_coef0 = np.array([1, -phi_1, -phi_2])
ma_coef0 = np.array([1])
X = ArmaProcess(ar_coef0, ma_coef0).generate_sample(nsample=1000, scale=2)

for i in range(20):
    Gamma[i] = empirical_cov(X, i)

Gamma_hat[0] = sigma_2*(1 - phi_2) / (1 - phi_2 - phi_1**2 - phi_2*phi_1**2 - phi_2**2 + phi_2**3)
Gamma_hat[1] = phi_1*Gamma_hat[0] / (1 - phi_2)

for i in range(2,20):
    Gamma_hat[i] = phi_1*Gamma_hat[i - 1] + phi_2 * Gamma_hat[i-2]


plt.plot(range(20), Gamma)
plt.plot(range(20), Gamma_hat)
plt.show()