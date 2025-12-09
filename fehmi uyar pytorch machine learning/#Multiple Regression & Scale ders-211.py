#Multiple Regression & Scale
#lineer regresyonda bir tane bağımsız değişken var multiple regressionda birden fazla bağımısz veriye dayanarak tahmin yapılır
# Machine Learning: Multiple Regression & Scale
import numpy as np
import pandas as pd
from sklearn import linear_model
from sklearn.preprocessing import MinMaxScaler #scaling1 için 
from sklearn.preprocessing import StandardScaler #scaling2 için 
df = pd.read_csv("data.csv")

# X (Bağımsız Değişkenler): Tahmin yapmak için kullanacağımız veriler (Ağırlık ve Hacim)
X = df[['Weight', 'Volume']]

# y (Bağımlı Değişken): Tahmin etmeye çalıştığımız sonuç (CO2 Salınımı)
y = df['CO2']

regr = linear_model.LinearRegression()
regr.fit(X,y)#modeli asıl eğittiğimiz kısım
new_Data=pd.DataFrame([[2300,1300]],columns=["Weight","Volume"])
result=regr.predict(new_Data)
print(result)

print(f"Intercept(b0):{regr.intercept_}")
print(f"Coefficients(b1,b2):{regr.coef_}")


#SCALE
#NORMALDE KARŞILAŞTIRMASI ZOR OLAN VERİLERİN DAHA KARŞILATIRILABİLİR YENİ DEĞERLERE ÖLÇEKLENDİRİLMESİ
#örneğin rakım ve kg normalde karşılaştıramayaız
#KNN,loogistic regression , kümeleme, yapay sinir ağları gibi algoritmalarda scale (ölçeklendirme) kullanmak gerekebilir 
# yaygın olan 2 scaling yöntemi var 

#1. min-max normalizasyonu

notes=np.array([[50],[60],[70],[80],[90]])
scaler=MinMaxScaler()
result=scaler.fit_transform(notes)
print(result)

#2. Z-score 

data = {
    "Height": [160, 170, 180, 190],
    "Weight": [60, 70, 80, 90]
}

df = pd.DataFrame(data)

scaler = StandardScaler()
result = scaler.fit_transform(df)

# Sonucu daha okunaklı görmek için tekrar DataFrame'e çevirip basıyoruz
print(pd.DataFrame(result, columns=["Height", "Weight"]))