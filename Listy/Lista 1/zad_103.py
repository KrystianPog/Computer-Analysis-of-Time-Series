# lista 1 zadanie 3

import numpy as np
import matplotlib.pyplot as plt


data_x = np.loadtxt('Listy/Lista 1/dane/dane_zad2.txt')
data_y = np.loadtxt('Listy/Lista 1/dane/dane_zad3.txt')

b_1 = np.sum((data_x - np.mean(data_x))*data_y)/np.sum((data_x - np.mean(data_x))**2)
b_0 = np.mean(data_y) - b_1*np.mean(data_x)

x = np.linspace(np.min(data_x), np.max(data_x))
func = lambda x,a,b: a*x + b

plt.scatter(data_x, data_y, s=3, label='dane')
plt.plot(x,func(x,b_1,b_0), color='C1', label=f'{b_1:.2f}*x + {b_0:.2f}')

plt.title('Regresja liniowa', fontweight='bold')
plt.xlabel('x')
plt.ylabel('y')
plt.legend()
plt.show()


n = np.size(data_x)
x25 = np.empty(n-24, dtype=float)

for i in range(n-24):
    x25[i] = np.mean(data_x[i:i+25])

y25 = data_y[12:np.size(data_y)-12]

b_1 = np.sum((x25 - np.mean(x25))*y25)/np.sum((x25 - np.mean(x25))**2)
b_0 = np.mean(y25) - b_1*np.mean(x25)

x = np.linspace(np.min(x25), np.max(x25))
func = lambda x,a,b: a*x + b

plt.scatter(x25, y25, s=3, label='dane')
plt.plot(x,func(x,b_1,b_0), color='C1', label=f'{b_1:.2f}*x + {b_0:.2f}')

plt.title('Regresja liniowa', fontweight='bold')
plt.xlabel('x')
plt.ylabel('y')
plt.legend()
plt.show()