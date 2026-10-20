# lista 3 zadanie 1 i 2 Kaszcz

import numpy as np
import scipy.stats as stats


def calculate_b(data_x, data_y):
    b1 = np.sum((data_x - np.mean(data_x))*data_y)/np.sum((data_x - np.mean(data_x))**2)
    b0 = np.mean(data_y) - b1*np.mean(data_x)

    return b0, b1

def b1_known_sigma(X, b1_hat, sigma, alpha):
    z = stats.norm.ppf(1- alpha/2)
    low = b1_hat - z * sigma / np.sqrt(np.sum((X - np.mean(X))**2))
    high = b1_hat + z * sigma / np.sqrt(np.sum((X - np.mean(X))**2))

    return low, high

def b1_unknown_sigma(X, b1_hat, S, alpha):
    n = np.size(X)
    t = stats.t.ppf(1 - alpha/2, n-2)
    low = b1_hat - t * S / np.sqrt(np.sum((X - np.mean(X))**2))
    high = b1_hat + t * S / np.sqrt(np.sum((X - np.mean(X))**2))

    return low, high

def b0_known_sigma(X, b0_hat, sigma, alpha):
    n = np.size(X)
    z = stats.norm.ppf(1- alpha/2)
    low = b0_hat - z * sigma * np.sqrt(1/n + np.mean(X)**2 / np.sum((X - np.mean(X))**2))
    high = b0_hat + z * sigma * np.sqrt(1/n + np.mean(X)**2 / np.sum((X - np.mean(X))**2))

    return low, high

def b0_unknown_sigma(X, b0_hat, S, alpha):
    n = np.size(X)
    t = stats.t.ppf(1 - alpha/2, n-2)
    low = b0_hat - t * S * np.sqrt(1/n + np.mean(X)**2 / np.sum((X - np.mean(X))**2))
    high = b0_hat + t * S * np.sqrt(1/n + np.mean(X)**2 / np.sum((X - np.mean(X))**2))

    return low, high

M = 10_000
b0 = 3
b1 = 2

n = 100
sigma = 1
Alpha = [0.01, 0.05, 0.1]


print('Dla różnych alpha:')
print('(b1 sigma znane, b1 sigma nieznane, b0 sigma znane, b0 sigma nieznane)')

for alpha in Alpha:
    hit_b1_known_sigma = 0
    hit_b1_unknown_sigma = 0
    hit_b0_known_sigma = 0
    hit_b0_unknown_sigma = 0

    for i in range(M):
        X = np.arange(n)
        Y = b0 + b1 * X + np.random.normal(0, sigma, n)

        b0_hat , b1_hat = calculate_b(X, Y)
        Y_hat = b0_hat + b1_hat*X

        S = np.sqrt(np.sum((Y - Y_hat)**2) / (n-2))

        low, high = b1_known_sigma(X, b1_hat, sigma, alpha)
        if b1 > low and b1 < high:
            hit_b1_known_sigma += 1

        low, high = b1_unknown_sigma(X, b1_hat, S, alpha)
        if b1 > low and b1 < high:
            hit_b1_unknown_sigma += 1

        low, high = b0_known_sigma(X, b0_hat, sigma, alpha)
        if b0 > low and b0 < high:
            hit_b0_known_sigma += 1

        low, high = b0_unknown_sigma(X, b0_hat, S, alpha)
        if b0 > low and b0 < high:
            hit_b0_unknown_sigma += 1

    print((hit_b1_known_sigma/M, hit_b1_unknown_sigma/M, hit_b0_known_sigma/M, hit_b0_unknown_sigma/M))



n = 100
Sigma = [0.01, 0.5, 1]
alpha = 0.05

print('\nDla różnych sigma:')
print('(b1 sigma znane, b1 sigma nieznane, b0 sigma znane, b0 sigma nieznane)')

for sigma in Sigma:
    hit_b1_known_sigma = 0
    hit_b1_unknown_sigma = 0
    hit_b0_known_sigma = 0
    hit_b0_unknown_sigma = 0

    for i in range(M):
        X = np.arange(n)
        Y = b0 + b1 * X + np.random.normal(0, sigma, n)

        b0_hat , b1_hat = calculate_b(X, Y)
        Y_hat = b0_hat + b1_hat*X

        S = np.sqrt(np.sum((Y - Y_hat)**2) / (n-2))

        low, high = b1_known_sigma(X, b1_hat, sigma, alpha)
        if b1 > low and b1 < high:
            hit_b1_known_sigma += 1

        low, high = b1_unknown_sigma(X, b1_hat, S, alpha)
        if b1 > low and b1 < high:
            hit_b1_unknown_sigma += 1

        low, high = b0_known_sigma(X, b0_hat, sigma, alpha)
        if b0 > low and b0 < high:
            hit_b0_known_sigma += 1

        low, high = b0_unknown_sigma(X, b0_hat, S, alpha)
        if b0 > low and b0 < high:
            hit_b0_unknown_sigma += 1

    print((hit_b1_known_sigma/M, hit_b1_unknown_sigma/M, hit_b0_known_sigma/M, hit_b0_unknown_sigma/M))


N = [100, 200, 300]
sigma = 1
alpha = 0.05

print('\nDla różnych n:')
print('(b1 sigma znane, b1 sigma nieznane, b0 sigma znane, b0 sigma nieznane)')

for n in N:
    hit_b1_known_sigma = 0
    hit_b1_unknown_sigma = 0
    hit_b0_known_sigma = 0
    hit_b0_unknown_sigma = 0

    for i in range(M):
        X = np.arange(n)
        Y = b0 + b1 * X + np.random.normal(0, sigma, n)

        b0_hat , b1_hat = calculate_b(X, Y)
        Y_hat = b0_hat + b1_hat*X

        S = np.sqrt(np.sum((Y - Y_hat)**2) / (n-2))

        low, high = b1_known_sigma(X, b1_hat, sigma, alpha)
        if b1 > low and b1 < high:
            hit_b1_known_sigma += 1

        low, high = b1_unknown_sigma(X, b1_hat, S, alpha)
        if b1 > low and b1 < high:
            hit_b1_unknown_sigma += 1

        low, high = b0_known_sigma(X, b0_hat, sigma, alpha)
        if b0 > low and b0 < high:
            hit_b0_known_sigma += 1

        low, high = b0_unknown_sigma(X, b0_hat, S, alpha)
        if b0 > low and b0 < high:
            hit_b0_unknown_sigma += 1

    print((hit_b1_known_sigma/M, hit_b1_unknown_sigma/M, hit_b0_known_sigma/M, hit_b0_unknown_sigma/M))