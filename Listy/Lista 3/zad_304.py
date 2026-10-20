# lista 3 zadanie 4 Kaszcz

import numpy as np
import scipy.stats as stats
import matplotlib.pyplot as plt

def calculate_b(data_x, data_y):
    b1 = np.sum((data_x - np.mean(data_x))*data_y)/np.sum((data_x - np.mean(data_x))**2)
    b0 = np.mean(data_y) - b1*np.mean(data_x)

    return b0, b1

def Y_known_sigma(X, x0, sigma, alpha, Y0_hat):
    n = np.size(X)
    z = stats.norm.ppf(1- alpha/2)
    low = Y0_hat - z * sigma * np.sqrt(1+ 1/n + (x0 - np.mean(X))**2 / np.sum((X - np.mean(X))**2))
    high = Y0_hat + z * sigma * np.sqrt(1+ 1/n + (x0 - np.mean(X))**2 / np.sum((X - np.mean(X))**2))

    return low, high

def Y_unknown_sigma(X, x0, S, alpha, Y0_hat):
    n = np.size(X)
    t = stats.t.ppf(1 - alpha/2, n-2)
    low = Y0_hat - t * S * np.sqrt(1 + 1/n + (x0 - np.mean(X))**2 / np.sum((X - np.mean(X))**2))
    high = Y0_hat + t * S * np.sqrt(1 + 1/n + (x0 - np.mean(X))**2 / np.sum((X - np.mean(X))**2))

    return low, high

b0 = 3
b1 = 2
alpha = 0.05
sigma = 1

X = np.linspace(0, 10, 1000)
Y = b0 + b1 * X + np.random.normal(0, sigma, 1000)

b0_hat , b1_hat = calculate_b(X[:990], Y[:990])
Y_hat = b0_hat + b1_hat*X[:990]

S = np.sqrt(np.sum((Y[:990] - Y_hat)**2) / (np.size(X[:990])-2))

Y0_hat_known_sigma = np.empty((np.size(X[990:]), 2), dtype=float)
Y0_hat_unknown_sigma = np.empty((np.size(X[990:]), 2), dtype=float)

for i,x0 in enumerate(X[990:]):
    Y0_hat = b0_hat + b1_hat*x0

    Y0_hat_known_sigma[i,:] = Y_known_sigma(X[:990], x0, sigma, alpha, Y0_hat)
    Y0_hat_unknown_sigma[i,:] = Y_unknown_sigma(X[:990], x0, S, alpha, Y0_hat)

plt.plot(X[990:], Y0_hat_known_sigma, color="C0")
plt.plot(X[990:], Y0_hat_unknown_sigma, color="C1")
plt.scatter(X[990:], Y[990:], color="C3")

plt.xlabel("x")
plt.ylabel("y")
plt.show()