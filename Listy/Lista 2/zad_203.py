# lista 2 zadanie 3 Kaszcz

import numpy as np
import seaborn as sns
import scipy.stats as stats
import matplotlib.pyplot as plt

def calculate_b(data_x, data_y):
    b_1 = np.sum((data_x - np.mean(data_x))*data_y)/np.sum((data_x - np.mean(data_x))**2)
    b_0 = np.mean(data_y) - b_1*np.mean(data_x)

    return b_0, b_1

def Var_b(data_x, n):
    sigma_2 = 1
    var_0 = sigma_2 * (1/n + np.mean(data_x)**2 / np.sum((data_x - np.mean(data_x))**2))
    var_1 = (sigma_2 / np.sum((data_x - np.mean(data_x))**2))

    return var_0, var_1


X = np.linspace(0,10,1000)
b_0 = 3
b_1 = 2
sigma = 1

B0_list = np.empty(1000, dtype=float)
B1_list = np.empty(1000, dtype=float)

for i in range(1000):
    epsilon = np.random.normal(0,1,1000)

    Y = b_0 + b_1*X + epsilon

    B0_list[i], B1_list[i] = calculate_b(X,Y)

Var_b0, Var_b1 = Var_b(X,1000)

print(f'Średnia teoretyczna b_0: {b_0}, średnia empiryczna: {np.mean(B0_list)}')
print(f'Wariancja teoretyczna b_0: {Var_b0}, wariancja empiryczna: {np.var(B0_list)}')

x0 = np.linspace(2.8,3.2,1000)

sns.ecdfplot(B0_list, label='Dystrybuanta empiryczna')
plt.plot(x0, stats.norm.cdf(x0, b_0, np.sqrt(Var_b0)), label='Dystrybuanta teoretyczna')

plt.xlabel(r'$x$')
plt.ylabel(r'$F_{b_0}(x)$')
plt.legend()
plt.show()


print(f'Średnia teoretyczna b_1: {b_1}, średnia empiryczna: {np.mean(B1_list)}')
print(f'Wariancja teoretyczna b_1: {Var_b1}, wariancja empiryczna: {np.var(B1_list)}')

x1 = np.linspace(1.9,2.1,1000)

sns.ecdfplot(B1_list, label='Dystrybuanta teoretyczna')
plt.plot(x1, stats.norm.cdf(x1, b_1, np.sqrt(Var_b1)), label='Dystrybuanta teoretyczna')

plt.xlabel(r'$x$')
plt.ylabel(r'$F_{b_1}(x)$')
plt.legend()
plt.show()