# lista 1 zadanie 2

import matplotlib.pyplot as plt
import numpy as np


data = np.loadtxt('Listy/Lista 1/dane/dane_zad2.txt')
n = np.size(data)

y11 = np.empty(n-10, dtype=float)

for i in range(n-10):
    y11[i] = np.mean(data[i:i+11])

y25 = np.empty(n-24, dtype=float)

for i in range(n-24):
    y25[i] = np.mean(data[i:i+25])

y101 = np.empty(n-100, dtype=float)

for i in range(n-100):
    y101[i] = np.mean(data[i:i+101])

plt.scatter(range(1,n+1), data, s=3, label='dane')
plt.scatter(range(6,np.size(y11)+6), y11, s=3, label='dla podstawy 11')
plt.scatter(range(13,np.size(y25)+13), y25, s=3, label='dla podstawy 25')
plt.scatter(range(51,np.size(y101)+51), y101, s=3, label='dla podstawy 101')

plt.title('Dane wygładzone średnią ruchomą', fontweight='bold')
plt.xlabel('indeks')
plt.ylabel('y')
plt.legend()
plt.show()
