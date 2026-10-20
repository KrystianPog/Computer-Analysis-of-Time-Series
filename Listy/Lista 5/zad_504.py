# lista 5 zadanie 4 Kaszcz

import numpy as np
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt


n = 10_001

t = np.arange(1, n, 1)

m = lambda t: 0.002 * t + 100
s = lambda t: 3*np.sin(0.004*t)

theta = 0.5
sigma = 2
Z = np.random.normal(0, sigma, n)
Y = Z[:n-1] + theta * Z[1:]

X = m(t) + s(t) + Y

plt.plot(t, X)
plt.show()


def empirical_cov(X, h):
    n = np.size(X)
    x_bar = np.mean(X)

    return np.sum((X[:n-np.abs(h)] - x_bar) * (X[np.abs(h):] - x_bar)) / n

H = np.arange(0, 21, 1)

Gamma_hat = np.empty(np.size(H), dtype=float)

for i,h in enumerate(H):
    Gamma_hat[i] = empirical_cov(X, h)

Gamma0_hat = empirical_cov(X, 0)

Rho_hat = Gamma_hat / Gamma0_hat

plt.stem(H, Rho_hat, label=r"estymator $\hat{\rho}$", linefmt="C0-", basefmt="C0--")

plt.title(r"$X_t = m(t) + s(t) Y$")
plt.xticks(H)
plt.legend()
plt.show()


def calculate_b(data_x, data_y):
    b1 = np.sum((data_x - np.mean(data_x))*data_y)/np.sum((data_x - np.mean(data_x))**2)
    b0 = np.mean(data_y) - b1*np.mean(data_x)

    return b0, b1

b, a = calculate_b(t, X)

X_star = X - (a*t + b)

plt.plot(t, X_star)
plt.show()


func = lambda x,c,d,e: c*np.sin(d*x + e)

c, d, e = curve_fit(func, t, X_star, p0=[3, 0.004, 0])[0]
X_tylda = X_star - c*np.sin(d*t + e)

plt.plot(t, X_tylda)
plt.show()

Gamma_hat = np.empty(np.size(H), dtype=float)

for i,h in enumerate(H):
    Gamma_hat[i] = empirical_cov(X_tylda, h)

Gamma0_hat = empirical_cov(X_tylda, 0)

Rho_hat = Gamma_hat / Gamma0_hat

Rho = np.zeros(np.size(H))
Rho[0] = 1
Rho[1] = 0.4

plt.stem(H, Rho, label=r"$\rho$", linefmt="C0-", basefmt="C0-")
plt.stem(H, Rho_hat, label=r"estymator $\hat{\rho}$", linefmt="C1--", basefmt="C1--")

plt.xticks(H)
plt.legend()
plt.show()