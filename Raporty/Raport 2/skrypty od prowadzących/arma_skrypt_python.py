from statsmodels.tsa.arima_process import arma_generate_sample
from statsmodels.tsa.arima.model import ARIMA
import numpy as np
np.random.seed(12345) #dla odtwarzalnosci wyników 

#symulacja trajektorii ARMA(2,2)
#phi1 = 0.4, phi2 = -0.5, theta1 = 0.6, theta2 = 0.3, sigma = 2
ar = np.array([1, -0.4, 0.5]) #[1, -phi1, -phi2] (uwaga na konwencję!)
ma = np.array([1, 0.6, 0.3]) #[1, theta1, theta2]
y = arma_generate_sample(ar, ma, nsample = 10000 ,scale = 2) #szum z N(0, std=2)

#dobieranie modelu ARMA do danych (dla wybranych rzędów p=2,q=2)
#(załóżmy, że dane to wysymulowana wczesniej trajektoria y)
p1 = 2
q1 = 2
y = y - np.mean(y) #zalecane odjęcie sredniej od danych
model = ARIMA(y, order=(p1, 0, q1)).fit()

print(model.summary()) #ogólne "podsumowanie" dobranego modelu

coefficients = model.params #wartosci współczynników dobranego modelu (w kolejnosci jak w summary: stała, współczynniki phi, współczynniki theta, sigma^2)
BIC_value = model.bic #wartosc kryterium informacyjnego BIC (analogicznie AIC, HQIC)

residuals = model.resid #wektor residuów

