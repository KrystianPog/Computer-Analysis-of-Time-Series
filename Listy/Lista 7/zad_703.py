# lista 7 zadanie 3 Kaszcz

import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import pacf


n = 1_001
sigma_2 = 1
theta = 0.6

H = np.arange(11)
Alpha_hat = np.empty((1000, 11), dtype=float)

for i in range(1000):
    Z = np.random.normal(0, np.sqrt(sigma_2), n)
    X = Z[:n-1] + theta * Z[1:]

    Alpha_hat[i,:] = pacf(X, nlags=10)

alpha = 0.05

low = np.quantile(Alpha_hat, alpha/2, axis=0)
high = np.quantile(Alpha_hat, 1 - alpha/2, axis=0)

Alpha = np.empty(11, dtype=float)
Alpha[0] = 1
for h in range(1,11):
    Alpha[h] = -(-theta)**h / np.sum([theta**(2*i) for i in range(h+1)])

plt.scatter(H, Alpha)
plt.plot(H, low, color="C1")
plt.plot(H, high, color="C1")

plt.show()
