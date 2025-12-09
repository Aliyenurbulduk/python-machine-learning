#train & test yapısı 
#train modeli eğitmek için verdiğimiz veriler test modelin daha önce hiç görmediği test verileri
#train verisiyle test yaparsan model sadece belli bir veri havuzunda kısıtlı kalır ve ezberlemiş olur bu da overfeeding dediğimiz olaya yol açar
#örneğin elinde 1000 veri varsa 800 ile makineyi eğitip 200 ile makineyi test ederiz

import pandas as pd 
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
df=pd.read_csv("data.csv")
X=df[["weight","volume"]]
y=df["CO2"]
X_train, X_test, y_train, y_test = train_test_split(X, y,test_size=0.2,random_state=42)#veriyi train ve test diye bölümlere ayırıyoruz
#test size=0.2 vermemiz verinin %20 sinin test için kullanılacağı anlamına gelir 
#random_state yazmassan kod her çalıştığında test gurubu değişebilir ama yazarsan sadece bir kere rastgele seçer ve öyle kalır
model=LinearRegression()
model.fit(X_train,y_train)
y_pred=model.predict(X_test)#tahmin etme
score=r2_score(y_test,y_pred)#karşılaştırma
print("r2:",score)
comparison=pd.DataFrame({"GERÇEK CO2:": y_test,"TAHMİNİ CO2":y_pred})
print(comparison)

