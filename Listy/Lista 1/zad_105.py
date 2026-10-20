# lista 1 zadanie 5

import numpy as np
import matplotlib.pyplot as plt


data = np.loadtxt('Listy/Lista 1/dane/dane_zad4.txt')

cut_data = data[:990]

data_x = cut_data[:,0]
data_y = cut_data[:,1]

b_1 = np.sum((data_x - np.mean(data_x))*data_y)/np.sum((data_x - np.mean(data_x))**2)
b_0 = np.mean(data_y) - b_1*np.mean(data_x)

last_data = data[990:]
last_x = last_data[:,0]
last_y = last_data[:,1]

func = lambda x,a,b: a*x + b
pred_error = np.array([])

for x,y in zip(last_x,last_y):
    error = y - func(x,b_1,b_0)
    pred_error = np.append(pred_error, error)

print(pred_error)

x = np.linspace(np.min(data_x), np.max(data_x))

plt.scatter(data_x, data_y, s=3, label='dane', alpha=0.5)
plt.plot(x,func(x,b_1,b_0), color='C1', label=f'{b_1:.2f}*x + {b_0:.2f}')
plt.scatter(last_x, last_y, label='ostatnie 10 danych', color='C2')

plt.title('Regresja liniowa', fontweight='bold')
plt.xlabel('x')
plt.ylabel('y')
plt.legend()
plt.show()