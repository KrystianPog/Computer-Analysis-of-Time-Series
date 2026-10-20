# lista 1 zadanie 1

import matplotlib.pyplot as plt
import numpy as np
import scipy.optimize as optimise


data = np.loadtxt('Listy/Lista 1/dane/dane_zad1.txt')

data_x = data[:,0]
data_y = data[:,1]

func = lambda x,a,b,c: a*x**b + c
popt, pcov = optimise.curve_fit(func, data_x, data_y)

plt.scatter(data_x, data_y, s=3, label='dane')

x = np.linspace(np.min(data_x),np.max(data_x))
plt.plot(x, func(x,*popt), color='C1', label=rf'dopasowanie do funkcji ${popt[0]:.2f}x^{chr(123)}{popt[1]:.2f}{chr(125)} + {popt[2]:.2f}$')

plt.title('Wykres', fontweight='bold')
plt.xlabel('x')
plt.ylabel('y')
plt.legend()
plt.show()