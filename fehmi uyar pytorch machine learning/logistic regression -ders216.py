#LOgistic Regression
#örn projeler bir kişinin tümor olup olmadığını tahmin etmek 1 ya da 0 döndürür yani bu tümor iyi mi kötü mü
#bunu 2 adımda yapar ilk adım doğrusal regresyon sonra logistic bir fonksiyonun içine sokar bunu
# Machine Learning: Logistic Regression
import numpy as np
from sklearn import linear_model

# Verileri numpy dizisi olarak tanımlıyoruz
# .reshape(-1, 1) komutu, veriyi yan yana değil alt alta (sütun) dizer.
# Sklearn modelleri genellikle X verisini bu formatta ister.
x = np.array([3.78, 2.44, 2.09, 0.14, 1.72, 1.65, 4.92, 4.37, 4.96, 4.52, 3.69, 5.88]).reshape(-1, 1)

# Y verisi (Hedefler): 0 (Yok/Negatif) veya 1 (Var/Pozitif)
y = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1])

# Modeli oluşturma ve eğitme
logr = linear_model.LogisticRegression()
logr.fit(x, y)

# Tahmin Yapma
# 3.46 değeri için tahmin istiyoruz. Bunu da reshape yapmamız lazım.
result= logr.predict(np.array([3.46]).reshape(-1, 1))

print(result)
if result[0]==0:
    print("hasta tümörlü")
if result[0]==1:
    print("hasta tümörlü değil ")

odds=np.exp(logr.coef_)#tümörün çapı 1 birim artarsa tümörün kanser olma olasılığı ne kadar artar 
print(odds)

def logitP(logr, x):
    # Log-Odds formülü: b1*x + b0
    log_odds = logr.coef_ * x + logr.intercept_
    
    # Odds (Oran) hesabı: e üzeri log_odds
    odds = np.exp(log_odds)
    
    # Olasılık Formülü: odds / (1 + odds)
    probability = odds / (1 + odds)
    return probability

# Fonksiyonu test edelim (x yerine tahmin etmek istediğin değeri yaz)

print(logitP(logr, 3.46))