# lista 3 zadanie 3 Kaszcz

import numpy as np
import scipy.stats as stats
import matplotlib.pyplot as plt


def calculate_b(data_x, data_y):
    b1 = np.sum((data_x - np.mean(data_x))*data_y)/np.sum((data_x - np.mean(data_x))**2)
    b0 = np.mean(data_y) - b1*np.mean(data_x)

    return b0, b1

def mi_known_sigma(X, x0, sigma, alpha, mi0_hat):
    n = np.size(X)
    z = stats.norm.ppf(1- alpha/2)
    low = mi0_hat - z * sigma * np.sqrt(1/n + (x0 - np.mean(X))**2 / np.sum((X - np.mean(X))**2))
    high = mi0_hat + z * sigma * np.sqrt(1/n + (x0 - np.mean(X))**2 / np.sum((X - np.mean(X))**2))

    return low, high

def mi_unknown_sigma(X, x0, S, alpha, mi0_hat):
    n = np.size(X)
    t = stats.t.ppf(1 - alpha/2, n-2)
    low = mi0_hat - t * S * np.sqrt(1/n + (x0 - np.mean(X))**2 / np.sum((X - np.mean(X))**2))
    high = mi0_hat + t * S * np.sqrt(1/n + (x0 - np.mean(X))**2 / np.sum((X - np.mean(X))**2))

    return low, high

def func(Sigma, N):
    b0 = 2
    b1 = 3
    alpha = 0.05
    Gamma = np.arange(-25, 26, 1)
    Mi_hat_known_sigma = []
    Mi_hat_unknown_sigma = []
    Color = ["C0", "C1"]


    for sigma in Sigma:

        for n in N:
            X = np.linspace(0, 50, n)
            Y = b0 + b1 * X + np.random.normal(0, sigma, n)

            b0_hat , b1_hat = calculate_b(X, Y)
            Y_hat = b0_hat + b1_hat*X

            S = np.sqrt(np.sum((Y - Y_hat)**2) / (n-2))

            mi_hat_known_sigma = np.empty((np.size(Gamma), 2), dtype=float)
            mi_hat_unknown_sigma = np.empty((np.size(Gamma), 2), dtype=float)

            for i, gamma in enumerate(Gamma):
                x0 = np.mean(X) + gamma
                mi0_hat = b0_hat + b1_hat*x0

                mi_hat_known_sigma[i,:] = mi_known_sigma(X, x0, sigma, alpha, mi0_hat)
                mi_hat_unknown_sigma[i,:] = mi_unknown_sigma(X, x0, S, alpha, mi0_hat)

            Mi_hat_known_sigma.append(mi_hat_known_sigma)
            Mi_hat_unknown_sigma.append(mi_hat_unknown_sigma)

    for i,mi_hat_known_sigma in enumerate(Mi_hat_known_sigma):
        plt.plot(Gamma, mi_hat_known_sigma, color=Color[i])

    plt.title(rf'Przedziały ufności dla znanej $\sigma = {Sigma}$, $n = {N}$')
    plt.xlabel(r'$\gamma$')
    plt.ylabel(r'$\hat{\mu_0}$')
    plt.show()

    for i,mi_hat_unknown_sigma in enumerate(Mi_hat_unknown_sigma):
        plt.plot(Gamma, mi_hat_unknown_sigma, color=Color[i])

    plt.title(rf'Przedziały ufności dla nieznanej $\sigma = {Sigma}$, $n = {N}$')
    plt.xlabel(r'$\gamma$')
    plt.ylabel(r'$\hat{\mu_0}$')
    plt.show()


func([20], [50, 500])
func([10, 20], [50])