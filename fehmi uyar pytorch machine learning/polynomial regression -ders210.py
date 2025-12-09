#doğrusal olmayan bir veriyi lineer regresyonla işleyemeyiz bu yüzden farklı veriler için farklı öğrenme yöntemleri kullanırız
#verileri nonlineer (eğrisel) yöntemle analiz eder


# Machine Learning: Polynomial Regression , scikit learn
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import r2_score

x = [1, 2, 3, 5, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 21, 22]
y = [100, 90, 80, 60, 60, 55, 60, 65, 70, 70, 75, 76, 78, 79, 90, 99, 99, 100]

# Model Oluşturma (3. Dereceden Polinom)
my_model = np.poly1d(np.polyfit(x, y, 3))#poly1d my_model ı bir fonksiyona çevirdi

# Çizgi için X değerleri üretme (1'den 22'ye kadar 100 nokta)
my_line = np.linspace(1, 22, 100)

# Görselleştirme
plt.scatter(x, y) # noktaları tek tek basar
plt.plot(my_line, my_model(my_line)) # Modelin tahmin çizgisini çiz
plt.show()

print(r2_score,(y,my_model(x)))#verilerin polinom regresyonu kullanmak için uygun olup olmadığını test ettik
#0 hiç ilişki yok 1 güçlü ilşki var 
speed=my_model(17)
print(speed)