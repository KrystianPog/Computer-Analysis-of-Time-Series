# lista 2 zadanie 5 Kaszcz

import numpy as np
import seaborn as sns
import scipy.stats as stats
import matplotlib.pyplot as plt


def calculate_b(data_x, data_y):
    b1 = np.sum((data_x - np.mean(data_x))*data_y)/np.sum((data_x - np.mean(data_x))**2)
    b0 = np.mean(data_y) - b1*np.mean(data_x)

    return b0, b1

def X_vector(n, k, sigma1, sigma2):
    X = np.random.normal(0, sigma1, k)
    Y = np.random.normal(0, sigma2, n-k)

    return np.concatenate([X, Y])

M = 100
n = 2000

sigma1 = 2
sigma2_vector = [3, 4, 10]

boxplot_vector = []

for sigma2 in sigma2_vector:
    l_vector = np.empty(M, dtype=float)

    for i in range(M):
        X = X_vector(n, 800, sigma1, sigma2)
        C = np.cumsum(X**2)
        V_vector = []

        for k in range(2,n-1):
            C1 = C[:k]
            C2 = C[k:]

            b0_C1 , b1_C1 = calculate_b(np.arange(k), C1)
            b0_C2 , b1_C2 = calculate_b(np.arange(k, np.size(C)), C2)

            V_vector.append(np.sum((C1 - b0_C1 - b1_C1 * np.arange(k))**2) + np.sum((C2 - b0_C2 - b1_C2 * np.arange(k, np.size(C)))**2))

        l_vector[i] = np.argmin(V_vector)

    boxplot_vector.append(l_vector)

plt.boxplot(boxplot_vector, labels=[fr'$\sigma_2 = {sigma2_vector[i]}^2$' for i in range(3)])
plt.show()