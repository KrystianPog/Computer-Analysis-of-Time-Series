# lista 1 zadanie 4

import numpy as np
import matplotlib.pyplot as plt
import scipy.stats as stats


data = np.loadtxt('Listy/Lista 1/dane/dane_zad4.txt')

data_x = data[:,0]
data_y = data[:,1]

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

residua = data_y - func(data_x,b_1,b_0)
plt.boxplot(residua)
plt.title('Wykres pudełkowy dla residułów', fontweight='bold')
plt.show()

n = np.size(residua)
min_y = np.quantile(residua, 0.25) - 1.5*stats.iqr(residua)
max_y = np.quantile(residua, 0.75) + 1.5*stats.iqr(residua)

indecies = np.array([], dtype=int)
for i in range(n):

    if np.abs(data_y[i] - func(data_x,b_1,b_0)[i]) < min_y or np.abs(data_y[i] - func(data_x,b_1,b_0)[i]) > max_y:
        indecies = np.append(indecies, i)


new_x = np.delete(data_x, indecies)
new_y = np.delete(data_y, indecies)
x = np.linspace(np.min(new_x), np.max(new_x))

b_1_new = np.sum((new_x - np.mean(new_x))*new_y)/np.sum((new_x - np.mean(new_x))**2)
b_0_new = np.mean(new_y) - b_1_new*np.mean(new_x)

plt.scatter(new_x, new_y, s=3, label='dane')
plt.plot(x,func(x,b_1_new,b_0_new), color='C1', label=f'{b_1_new:.2f}*x + {b_0_new:.2f}')

plt.title('Regresja liniowa bez odstających danych', fontweight='bold')
plt.xlabel('x')
plt.ylabel('y')
plt.legend()
plt.show()

r = np.sum((func(data_x,b_1,b_0) - np.mean(data_y))**2) / np.sum((data_y - np.mean(data_y))**2)
r_new = np.sum((func(new_x,b_1_new,b_0_new) - np.mean(new_y))**2) / np.sum((new_y - np.mean(new_y))**2)

print(f'R^2 dla oryginalnych danych to: {r}')
print(f'R^2 dla danych bez odstających obserwacji to: {r_new}')