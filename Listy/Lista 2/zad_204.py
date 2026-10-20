# lista 2 zadanie 4 Kaszcz

import numpy as np
import seaborn as sns
import scipy.stats as stats
import matplotlib.pyplot as plt

def calculate_b_hat(data_x, data_y):
    b_1 = np.sum((data_x - np.mean(data_x))*data_y) / np.sum((data_x - np.mean(data_x))**2)
    b_0 = np.mean(data_y) - b_1*np.mean(data_x)

    return b_0, b_1

def calculate_b_stand(data_x, data_y, b_0, b_1):
    b_0hat, b_1hat = calculate_b_hat(data_x, data_y)

    n = np.size(data_y)
    S = np.sqrt(np.sum((data_y - (b_0hat + b_1hat*data_x))**2) / (n - 2))

    b_0st = (b_0hat - b_0) / (S * np.sqrt(1/n + np.mean(data_x)**2 / np.sum((data_x - np.mean(data_x))**2)))
    b_1st = (b_1hat - b_1) / (S / np.sqrt(np.sum((data_x - np.mean(data_x))**2)))

    return b_0st, b_1st

X = np.linspace(0,10,1000)
b_0 = 3
b_1 = 2
sigma = 1
n = 1000

B0_list = np.empty(1000, dtype=float)
B1_list = np.empty(1000, dtype=float)

for i in range(1000):
    Y = b_0 + b_1*X + np.random.normal(0, 1, n)

    B0_list[i], B1_list[i] = calculate_b_stand(X, Y, b_0, b_1)


x0 = np.linspace(-3,3,1000)
F0 = stats.t.cdf(x0,1000-2)

sns.ecdfplot(B0_list, label='Dystrybuanta empiryczna')
plt.plot(x0, F0, label='Dystrybuanta teoretyczna')

plt.title(r'$\hat{\beta_0}^{st}$')
plt.xlabel(r'$x$')
plt.ylabel(r'$F_{\beta_0}(x)$')
plt.legend()
plt.show()

x1 = np.linspace(-3,3,1000)
F1 = stats.t.cdf(x1,1000-2)

sns.ecdfplot(B1_list, label='Dystrybuanta empiryczna')
plt.plot(x1, F1, label='Dystrybuanta teoretyczna')

plt.title(r'$\hat{\beta_1}^{st}$')
plt.xlabel(r'$x$')
plt.ylabel(r'$F_{\beta_1}(x)$')
plt.legend()
plt.show()