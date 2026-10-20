# lista 2 zadanie 1 Kaszcz

import numpy as np
import matplotlib.pyplot as plt


def E_b(data_x, data_y):
    b_1 = np.sum((data_x - np.mean(data_x))*data_y)/np.sum((data_x - np.mean(data_x))**2)
    b_0 = np.mean(data_y) - b_1*np.mean(data_x)

    return b_0, b_1

def Var_b(data_x, n, d):
    sigma_2 = d / (d - 2)
    var_0 = sigma_2 * (1/n + np.mean(data_x)**2 / np.sum((data_x - np.mean(data_x))**2))
    var_1 = (sigma_2 / np.sum((data_x - np.mean(data_x))**2))

    return var_0, var_1


def func(N, D):
    b_0 = 3
    b_1 = 2
    M = 5000

    if np.size(N) == 1:
        X = np.linspace(0,5,N)

        B_0 = np.empty(M, dtype=float)
        B_1 = np.empty(M, dtype=float)

        y1 = np.array([])
        y2 = np.array([])
        y3 = np.array([])
        y4 = np.array([])

        Var_b0 = np.array([])
        Var_b1 = np.array([])

        for d in D:
            for i in range(M):
                epsilon = np.random.standard_t(d,N)

                Y = b_0 + b_1*X + epsilon

                E_b0, E_b1 = E_b(X, Y)

                B_0[i] = E_b0
                B_1[i] = E_b1

            Var_b0 = np.append(Var_b0, Var_b(X, N, d)[0])
            Var_b1 = np.append(Var_b1, Var_b(X, N, d)[1])

            y1 = np.append(y1, np.mean(B_0))
            y2 = np.append(y2, np.mean(B_1))
            y3 = np.append(y3, np.var(B_0))
            y4 = np.append(y4, np.var(B_1))

        plt.scatter(D, y1)
        plt.plot([D[0], D[-1]], [b_0, b_0])
        plt.show()

        plt.scatter(D, y2)
        plt.plot([D[0], D[-1]], [b_1, b_1])
        plt.show()

        plt.scatter(D, y3)
        plt.plot(D, Var_b0)
        plt.show()

        plt.scatter(D, y4)
        plt.plot(D, Var_b1)
        plt.show()


    else:
        B_0 = np.empty(M, dtype=float)
        B_1 = np.empty(M, dtype=float)

        y1 = np.array([])
        y2 = np.array([])
        y3 = np.array([])
        y4 = np.array([])

        Var_b0 = np.array([])
        Var_b1 = np.array([])

        for n in N:
            X = np.linspace(0,5,n)

            for i in range(M):
                epsilon = np.random.standard_t(D,n)

                Y = b_0 + b_1*X + epsilon

                E_b0, E_b1 = E_b(X, Y)

                B_0[i] = E_b0
                B_1[i] = E_b1

            Var_b0 = np.append(Var_b0, Var_b(X, n, D)[0])
            Var_b1 = np.append(Var_b1, Var_b(X, n, D)[1])

            y1 = np.append(y1, np.mean(B_0))
            y2 = np.append(y2, np.mean(B_1))
            y3 = np.append(y3, np.var(B_0))
            y4 = np.append(y4, np.var(B_1))

        plt.scatter(N, y1)
        plt.plot([N[0], N[-1]], [b_0, b_0])
        plt.show()

        plt.scatter(N, y2)
        plt.plot([N[0], N[-1]], [b_1, b_1])
        plt.show()

        plt.scatter(N, y3)
        plt.plot(N, Var_b0)
        plt.show()

        plt.scatter(N, y4)
        plt.plot(N, Var_b1)
        plt.show()


func(200, np.arange(5, 51, 5))
func(np.arange(50,501,50), 20)