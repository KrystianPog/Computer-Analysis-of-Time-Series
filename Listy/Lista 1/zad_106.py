# lista 1 zadanie 6

import numpy as np
import matplotlib.pyplot as plt
import scipy.optimize as optimise


data = np.loadtxt('Listy/Lista 1/dane/dane_zad6.txt')

data_x = data[:,0]
data_y = data[:,1]

new_y = np.log(data_y)

func_1 = lambda x,a,b: a*x + b

b_1 = np.sum((data_x - np.mean(data_x))*new_y)/np.sum((data_x - np.mean(data_x))**2)
b_0 = np.mean(new_y) - b_1*np.mean(data_x)

x = np.linspace(np.min(data_x), np.max(data_x))

plt.scatter(data_x, new_y, s=3, label='przetransformowane dane')
plt.plot(x, func_1(x,b_0,b_1), color='C1', label=rf'dopasowanie do funkcji ${b_0:.2f}x + {b_1:.2f}$')

plt.title('Wykres', fontweight='bold')
plt.xlabel('x')
plt.ylabel('y')
plt.legend()
plt.show()

r = np.sum((func_1(data_x,b_1,b_0) - np.mean(new_y))**2) / np.sum((new_y - np.mean(new_y))**2)
print(f'R^2 dla przetransformowanych danych to: {r}')


func_2 = lambda x,a,b: a*np.exp(x*b)
popt, pcov = optimise.curve_fit(func_2, data_x, data_y)

plt.scatter(data_x, data_y, s=3, label='dane')

x = np.linspace(np.min(data_x),np.max(data_x))
plt.plot(x, func_2(x,*popt), color='C1', label=rf'dopasowanie do funkcji ${popt[0]:.2f}e^{chr(123)}{popt[1]:.2f}x{chr(125)}$ przez scipy')
plt.plot(x, func_2(x,np.exp(b_0),b_1), color='C2', label=rf'dopasowanie do funkcji ${np.exp(b_0):.2f}e^{chr(123)}{b_1:.2f}x{chr(125)}$ przeze mnie')

plt.title('Wykres', fontweight='bold')
plt.xlabel('x')
plt.ylabel('y')
plt.legend()
plt.show()