# lista 2 zadanie 2 Kaszcz

import numpy as np
import matplotlib.pyplot as plt

def calculate_b1(data_x, data_y):
    return np.sum(data_x*data_y)/np.sum(data_x**2)

def calculate_Var_b1(data_x, sigma):
    return sigma**2 / np.sum(data_x**2)

n = 100
sigma = [10, 20, 30]
b_1 = 3

X = np.linspace(1,100,n)
boxplot = []

for s in sigma:
    B1_list = np.empty(1000, dtype=float)

    for i in range(1000):
        Y = b_1*X + np.random.normal(0, s, n)

        B1_list[i] = calculate_b1(X,Y)

    boxplot.append(B1_list)

    print(f'Średnia teoretyczna b_1, dla sigma = {s}: {b_1}, średnia empiryczna: {np.mean(B1_list)}')
    print(f'Wariancja teoretyczna b_1, dla sigma = {s}: {calculate_Var_b1(X, s)}, wariancja empiryczna: {np.var(B1_list)} \n')

plt.boxplot(boxplot, labels=[f'sigma = {sigma[i]}' for i in range(3)])
plt.show()


N = [100, 500, 1000]
sigma = 20
b_1 = 3

boxplot = []

for n in N:
    B1_list = np.empty(1000, dtype=float)
    X = np.linspace(1,100,n)

    for i in range(1000):
        Y = b_1*X + np.random.normal(0, sigma, n)

        B1_list[i] = calculate_b1(X,Y)

    boxplot.append(B1_list)

    print(f'Średnia teoretyczna b_1, dla n = {n}: {b_1}, średnia empiryczna: {np.mean(B1_list)}')
    print(f'Wariancja teoretyczna b_1, dla n = {n}: {calculate_Var_b1(X, sigma)}, wariancja empiryczna: {np.var(B1_list)} \n')

plt.boxplot(boxplot, labels=[f'n = {N[i]}' for i in range(3)])
plt.show()